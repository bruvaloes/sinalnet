# Logica do ataque ao vivo, separada do servidor para poder ser testada sem rede:
# decodifica o frame que veio da vitima, aplica o ataque configurado pelo
# console e mede o resultado.

import base64
import binascii
import io
import math
import time
from dataclasses import asdict, dataclass

import torch
from PIL import Image

from ataques.attack import fgsm, ocultar, pgd
from sinalnet.model import NUM_CLASSES
from sinalnet.predict import DEVICE, LIMIAR_PADRAO, classificar_tensor, desconhecido, preparar_imagem

from .acoes import acao_do_veiculo, severidade

EPS_MAX = 0.1
PASSOS_MAX = 50
METODOS = ("pgd", "fgsm")
# alvo especial: em vez de trocar a placa, faz o sistema nao reconhecer placa nenhuma
IGNORAR = -1

# o frame chega de um cliente na rede, entao limitamos tamanho antes de decodificar
MAX_BYTES_IMAGEM = 512 * 1024
MAX_PIXELS_IMAGEM = 1920 * 1920


@dataclass
class ConfigAtaque:
    ativo: bool = False
    alvo: int = IGNORAR
    eps: float = 0.03
    metodo: str = "pgd"
    passos: int = 10
    modelo: str = "normal"

    def atualizar(self, dados, modelos_disponiveis):
        # valida tudo antes de mudar qualquer campo, para nao ficar meio atualizado
        novo = asdict(self)
        for chave, valor in dados.items():
            if chave not in novo:
                raise ValueError(f"campo desconhecido: {chave}")
            novo[chave] = valor
        if not isinstance(novo["ativo"], bool):
            raise ValueError("ativo deve ser true/false")
        # type(...) is int para nao aceitar true/false como 1/0
        if type(novo["alvo"]) is not int or not (novo["alvo"] == IGNORAR or 0 <= novo["alvo"] < NUM_CLASSES):
            raise ValueError(f"alvo deve ser {IGNORAR} (ignorar placa) ou uma classe entre 0 e {NUM_CLASSES - 1}")
        if type(novo["eps"]) not in (int, float) or not 0 < novo["eps"] <= EPS_MAX:
            raise ValueError(f"eps deve estar entre 0 e {EPS_MAX}")
        if novo["metodo"] not in METODOS:
            raise ValueError(f"metodo deve ser um de {METODOS}")
        if type(novo["passos"]) is not int or not 1 <= novo["passos"] <= PASSOS_MAX:
            raise ValueError(f"passos deve estar entre 1 e {PASSOS_MAX}")
        if novo["modelo"] not in modelos_disponiveis:
            raise ValueError(f"modelo deve ser um de {sorted(modelos_disponiveis)}")
        novo["eps"] = float(novo["eps"])
        for chave, valor in novo.items():
            setattr(self, chave, valor)


def decodificar_data_url(data_url, tipos=("image/png", "image/jpeg")):
    if not isinstance(data_url, str) or not data_url.startswith("data:"):
        raise ValueError("imagem deve ser um data URL")
    cabecalho, _, dados = data_url.partition(",")
    tipo = cabecalho[len("data:"):].removesuffix(";base64")
    if tipo not in tipos or not cabecalho.endswith(";base64"):
        raise ValueError(f"tipo de imagem nao aceito: {tipo}")
    if len(dados) > MAX_BYTES_IMAGEM * 4 // 3 + 4:
        raise ValueError("imagem grande demais")
    try:
        bruto = base64.b64decode(dados, validate=True)
    except binascii.Error as e:
        raise ValueError("base64 invalido") from e
    return bruto


def abrir_imagem(data_url):
    bruto = decodificar_data_url(data_url)
    try:
        imagem = Image.open(io.BytesIO(bruto))
        if imagem.width * imagem.height > MAX_PIXELS_IMAGEM:
            raise ValueError("imagem com pixels demais")
        imagem.load()
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError("nao foi possivel decodificar a imagem") from e
    return imagem.convert("RGB")


def tensor_para_data_url(x, tamanho=192):
    x = x.detach().cpu().squeeze(0).clamp(0, 1)
    imagem = Image.fromarray((x.permute(1, 2, 0).numpy() * 255).round().astype("uint8"))
    imagem = imagem.resize((tamanho, tamanho), Image.NEAREST)
    buffer = io.BytesIO()
    imagem.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def psnr(x, x_adv):
    # quanto maior, menos visivel a perturbacao; acima de ~40 dB e imperceptivel
    mse = float(((x_adv - x) ** 2).mean())
    return math.inf if mse == 0 else 10 * math.log10(1 / mse)


def gerar_payload(model, x, config):
    if config.alvo == IGNORAR:
        # fgsm = um passo do tamanho do orcamento inteiro
        if config.metodo == "fgsm":
            return ocultar(model, x, config.eps, config.eps, 1)
        return ocultar(model, x, config.eps, config.eps / 4, config.passos, limiar=LIMIAR_PADRAO)
    y = torch.tensor([config.alvo], device=DEVICE)
    if config.metodo == "fgsm":
        x_adv = fgsm(model, x, y, config.eps, direcionado=True)
        model.zero_grad(set_to_none=True)  # fgsm usa backward(), que acumula grad nos pesos
        return x_adv
    return pgd(model, x, y, config.eps, config.eps / 4, config.passos, direcionado=True,
               parar_ao_atingir_alvo=True)


def processar_frame(model, imagem, config):
    """Recebe o recorte da camera da vitima e devolve o que cada lado precisa ver."""
    x = preparar_imagem(imagem).to(DEVICE)
    limpo = classificar_tensor(model, x)

    inicio = time.perf_counter()
    x_adv = gerar_payload(model, x, config) if config.ativo else x
    latencia_ms = (time.perf_counter() - inicio) * 1000
    atacado = classificar_tensor(model, x_adv) if config.ativo else limpo

    classe_real = None if desconhecido(limpo) else limpo[0]["classe"]
    classe_vitima = None if desconhecido(atacado) else atacado[0]["classe"]
    acao_real = acao_do_veiculo(classe_real)
    acao_vitima = acao_do_veiculo(classe_vitima)

    if config.ativo:
        # ruido ampliado: 0 vira cinza medio, +eps branco, -eps preto
        ruido = ((x_adv - x) / (2 * config.eps) + 0.5).clamp(0, 1)
    else:
        ruido = torch.full_like(x, 0.5)

    return {
        "limpo": limpo,
        "atacado": atacado,
        "classe_real": classe_real,
        "classe_vitima": classe_vitima,
        "acao_real": acao_real,
        "acao_vitima": acao_vitima,
        "severidade": severidade(acao_real, acao_vitima),
        "sucesso": config.ativo and (classe_vitima is None if config.alvo == IGNORAR
                                     else atacado[0]["classe"] == config.alvo),
        "latencia_ms": latencia_ms,
        "psnr": psnr(x, x_adv) if config.ativo else None,
        "x": x,
        "x_adv": x_adv,
        "ruido": ruido,
    }
