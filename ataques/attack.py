import argparse

import torch
import torch.nn.functional as F

from sinalnet.predict import (
    DEVICE,
    _top_k,
    carregar_modelo,
    imprimir_resultado,
    preparar_imagem,
    probabilidades,
    tensor_para_imagem,
)


def fgsm(model, x, y, eps, direcionado=False):
    # x e y ja devem estar no mesmo device do modelo
    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    perda = F.cross_entropy(logits, y)
    perda.backward()
    # nao-direcionado: sobe a perda (afasta de y); direcionado: desce (aproxima de y)
    sinal = -1 if direcionado else 1
    return (x + sinal * eps * x.grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, alpha, passos, direcionado=False, parar_ao_atingir_alvo=False):
    # parar_ao_atingir_alvo: congela cada amostra assim que ela atinge o alvo, em vez de
    # sempre empurrar o pixel para a borda da bola eps. So faz sentido pro ataque ao vivo
    # (reduz o ruido visivel); no treino adversarial e na avaliacao de robustez queremos
    # sempre o pior caso em "passos" iteracoes, entao o padrao fica desligado.
    x_orig = x.clone().detach()
    x_adv = x_orig.clone()
    sinal = -1 if direcionado else 1
    ativos = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    for _ in range(passos):
        if parar_ao_atingir_alvo and not ativos.any():
            break
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        perda = F.cross_entropy(logits[ativos], y[ativos]) if parar_ao_atingir_alvo else F.cross_entropy(logits, y)
        grad = torch.autograd.grad(perda, x_adv)[0]
        x_adv = (x_adv + sinal * alpha * grad.sign()).detach()
        # projeta de volta na bola eps em torno da imagem original
        x_adv = torch.max(torch.min(x_adv, x_orig + eps), x_orig - eps).clamp(0, 1)
        if parar_ao_atingir_alvo:
            with torch.no_grad():
                preds = model(x_adv).argmax(dim=1)
                concluido = (preds == y) if direcionado else (preds != y)
                ativos = ativos & ~concluido
    return x_adv


def ocultar(model, x, eps, alpha, passos, limiar=None):
    # em vez de trocar a placa por outra, espalha a confianca entre todas as classes
    # (aproxima a saida da distribuicao uniforme) ate nenhuma passar do limiar de
    # reconhecimento: para o sistema e como se nao houvesse placa nenhuma.
    # limiar=None roda todos os passos; com limiar, cada amostra para quando some.
    x_orig = x.clone().detach()
    x_adv = x_orig.clone()
    ativos = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    for _ in range(passos):
        if limiar is not None and not ativos.any():
            break
        x_adv.requires_grad_(True)
        log_probs = F.log_softmax(model(x_adv), dim=1)
        perda = -log_probs[ativos].mean()  # entropia cruzada contra a uniforme
        grad = torch.autograd.grad(perda, x_adv)[0]
        x_adv = (x_adv - alpha * grad.sign()).detach()
        x_adv = torch.max(torch.min(x_adv, x_orig + eps), x_orig - eps).clamp(0, 1)
        if limiar is not None:
            with torch.no_grad():
                sumiu = F.softmax(model(x_adv), dim=1).max(dim=1).values < limiar
                ativos = ativos & ~sumiu
    return x_adv


def atacar(model, imagem, eps=0.03, classe_real=None, top_k=3,
           metodo="fgsm", alpha=None, passos=10, direcionado=False):
    x = preparar_imagem(imagem).to(DEVICE)
    original = _top_k(probabilidades(model, x), top_k)

    if direcionado:
        if classe_real is None:
            raise ValueError("ataque direcionado precisa de --classe (a classe que se quer forcar)")
        rotulo = classe_real
    else:
        # sem rotulo verdadeiro, ataca a propria predicao do modelo
        rotulo = classe_real if classe_real is not None else original[0]["classe"]
    y = torch.tensor([rotulo], device=DEVICE)

    if metodo == "fgsm":
        x_adv = fgsm(model, x, y, eps, direcionado)
    else:
        x_adv = pgd(model, x, y, eps, alpha or eps / 4, passos, direcionado)

    adversario = _top_k(probabilidades(model, x_adv), top_k)
    return original, adversario, x_adv


def main():
    parser = argparse.ArgumentParser(description="ataques adversariais (FGSM/PGD) contra a SinalNet")
    parser.add_argument("arquivo", help="imagem da placa")
    parser.add_argument("--modelo", default="sinalnet.pt")
    parser.add_argument("--metodo", choices=["fgsm", "pgd"], default="fgsm")
    parser.add_argument("--eps", type=float, default=0.03, help="tamanho maximo da perturbacao (0 a 1)")
    parser.add_argument("--alpha", type=float, default=None, help="passo do PGD (padrao eps/4)")
    parser.add_argument("--passos", type=int, default=10, help="iteracoes do PGD")
    parser.add_argument("--classe", type=int, default=None,
                         help="sem --direcionado: classe verdadeira (opcional). "
                              "com --direcionado: classe que se quer forcar")
    parser.add_argument("--direcionado", action="store_true",
                         help="forca o modelo a prever --classe, em vez de so errar")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--salvar", default="adversario.png", help="onde salvar a imagem perturbada")
    args = parser.parse_args()

    model = carregar_modelo(args.modelo)
    original, adversario, x_adv = atacar(
        model, args.arquivo, args.eps, args.classe, args.top_k,
        args.metodo, args.alpha, args.passos, args.direcionado,
    )

    print("predicao original:")
    imprimir_resultado(original)
    print(f"\npredicao apos {args.metodo.upper()} (eps={args.eps}):")
    imprimir_resultado(adversario)

    tensor_para_imagem(x_adv).save(args.salvar)
    print(f"\nimagem perturbada salva em {args.salvar}")


if __name__ == "__main__":
    main()
