import base64
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from interface.acoes import acao_do_veiculo, severidade
import os

from interface.motor import IGNORAR, ConfigAtaque, abrir_imagem, processar_frame
from interface.servidor import criar_app
from sinalnet.model import SinalNet
from sinalnet.predict import DEVICE, carregar_modelo

TOKEN = "segredo-de-teste"


def _data_url(imagem, formato="PNG"):
    buffer = io.BytesIO()
    imagem.save(buffer, format=formato)
    tipo = "png" if formato == "PNG" else "jpeg"
    return f"data:image/{tipo};base64," + base64.b64encode(buffer.getvalue()).decode()


def _imagem_aleatoria(tamanho=48):
    return Image.fromarray((np.random.rand(tamanho, tamanho, 3) * 255).astype("uint8"))


@pytest.fixture
def modelo():
    torch.manual_seed(0)
    return SinalNet().to(DEVICE).eval()


@pytest.fixture(scope="module")
def modelo_treinado():
    # um modelo com pesos aleatorios quase nao reage a entrada; para ver o ataque
    # acertar o alvo precisamos dos pesos de verdade
    try:
        return carregar_modelo("sinalnet.pt")
    except FileNotFoundError:
        pytest.skip("sinalnet.pt nao encontrado")


def test_pare_manda_frear_e_120_manda_acelerar():
    assert acao_do_veiculo(14)["tipo"] == "parar"
    assert acao_do_veiculo(14)["velocidade"] == 0
    assert acao_do_veiculo(8) == {"texto": "Ajustar velocidade para 120 km/h", "velocidade": 120, "tipo": "acelerar"}
    assert acao_do_veiculo(None)["texto"] == "Nenhuma placa reconhecida"


def test_todas_as_classes_tem_acao():
    for classe in range(43):
        acao = acao_do_veiculo(classe)
        assert acao["tipo"] in {"parar", "reduzir", "seguir", "acelerar"}


def test_severidade():
    pare, v120, v30 = acao_do_veiculo(14), acao_do_veiculo(8), acao_do_veiculo(1)
    assert severidade(pare, pare) == "nenhuma"
    assert severidade(pare, v120) == "crítica"
    assert severidade(v30, v120) == "alta"
    assert severidade(v120, v30) == "média"


def test_config_rejeita_valores_invalidos_sem_mudar_nada():
    config = ConfigAtaque()
    for dados in ({"alvo": 43}, {"alvo": -2}, {"alvo": True}, {"eps": 0}, {"eps": 0.5}, {"metodo": "cw"},
                  {"passos": 0}, {"modelo": "outro"}, {"ativo": "sim"}, {"campo": 1}):
        with pytest.raises(ValueError):
            config.atualizar({"ativo": True, **dados}, {"normal"})
        assert config == ConfigAtaque()


def test_config_aceita_valores_validos():
    config = ConfigAtaque()
    config.atualizar({"ativo": True, "alvo": 14, "eps": 0.05, "metodo": "fgsm", "modelo": "robusto"}, {"normal", "robusto"})
    assert (config.ativo, config.alvo, config.eps, config.metodo, config.modelo) == (True, 14, 0.05, "fgsm", "robusto")
    config.atualizar({"alvo": IGNORAR}, {"normal", "robusto"})
    assert config.alvo == IGNORAR


def test_abrir_imagem_rejeita_entradas_invalidas():
    for entrada in (None, "nao e data url", "data:text/html;base64,PGgxPg==", "data:image/png;base64,@@@",
                    "data:image/png;base64," + base64.b64encode(b"nao e png").decode()):
        with pytest.raises(ValueError):
            abrir_imagem(entrada)
    assert abrir_imagem(_data_url(_imagem_aleatoria())).size == (48, 48)


def test_processar_frame_sem_ataque_nao_altera_imagem(modelo):
    r = processar_frame(modelo, _imagem_aleatoria(), ConfigAtaque(ativo=False))
    assert torch.equal(r["x"], r["x_adv"])
    assert r["limpo"] == r["atacado"]
    assert r["severidade"] == "nenhuma" and r["psnr"] is None and not r["sucesso"]


@pytest.mark.parametrize("alvo", [8, IGNORAR])
@pytest.mark.parametrize("metodo", ["pgd", "fgsm"])
def test_processar_frame_respeita_orcamento_eps(modelo, metodo, alvo):
    config = ConfigAtaque(ativo=True, alvo=alvo, eps=0.03, metodo=metodo, passos=5)
    r = processar_frame(modelo, _imagem_aleatoria(), config)
    assert (r["x_adv"] - r["x"]).abs().max() <= 0.03 + 1e-6
    assert r["x_adv"].min() >= 0 and r["x_adv"].max() <= 1
    assert r["psnr"] > 0
    assert all(p.grad is None for p in modelo.parameters())  # fgsm nao deixa grad acumulado


def test_ataque_direcionado_forte_atinge_o_alvo(modelo_treinado):
    config = ConfigAtaque(ativo=True, alvo=8, eps=0.1, passos=40)
    r = processar_frame(modelo_treinado, _imagem_aleatoria(), config)
    assert r["atacado"][0]["classe"] == 8 and r["sucesso"]


PLACA_PARE = "data/gtsrb/GTSRB/Final_Test/Images/08965.ppm"


def test_ignorar_placa_faz_o_pare_sumir(modelo_treinado):
    if not os.path.exists(PLACA_PARE):
        pytest.skip("imagens de teste do GTSRB nao encontradas")
    config = ConfigAtaque(ativo=True, alvo=IGNORAR, eps=0.06, passos=40)
    r = processar_frame(modelo_treinado, Image.open(PLACA_PARE), config)
    assert r["classe_real"] == 14  # Pare
    assert r["classe_vitima"] is None and r["sucesso"]
    assert r["acao_vitima"]["texto"] == "Nenhuma placa reconhecida"
    assert r["severidade"] == "crítica"


def test_console_exige_token(modelo):
    client = TestClient(criar_app({"normal": modelo}, TOKEN))
    with pytest.raises(WebSocketDisconnect) as erro:
        with client.websocket_connect("/ws/console?token=errado") as ws:
            ws.receive_json()
    assert erro.value.code == 1008


def test_fluxo_vitima_console(modelo_treinado):
    client = TestClient(criar_app({"normal": modelo_treinado}, TOKEN))
    with client.websocket_connect(f"/ws/console?token={TOKEN}") as console:
        estado = console.receive_json()
        assert estado["tipo"] == "estado" and not estado["vitima_conectada"] and len(estado["classes"]) == 43

        console.send_json({"tipo": "config", "config": {"ativo": True, "alvo": 8, "eps": 0.1, "passos": 40}})
        assert console.receive_json()["config"]["ativo"] is True

        console.send_json({"tipo": "config", "config": {"eps": 9}})
        assert console.receive_json()["tipo"] == "erro"

        with client.websocket_connect("/ws/vitima") as vitima:
            assert console.receive_json()["vitima_conectada"] is True
            vitima.send_json({
                "recorte": _data_url(_imagem_aleatoria()),
                "previa": _data_url(_imagem_aleatoria(64), "JPEG"),
                "guia": {"x": 0.2, "y": 0.1, "w": 0.6, "h": 0.8},
            })
            decisao = vitima.receive_json()
            assert decisao["tipo"] == "decisao" and "revelado" not in decisao  # a vitima nao sabe do ataque
            assert set(decisao) == {"tipo", "placa", "acao"}

            frame = console.receive_json()
            assert frame["tipo"] == "frame" and frame["sucesso"]
            assert frame["previa"].startswith("data:image/jpeg;base64,")
            assert frame["recorte_adv"].startswith("data:image/png;base64,")
            assert frame["taxa_sucesso"] == 1.0

            console.send_json({"tipo": "revelar", "valor": True})
            assert console.receive_json()["revelar"] is True
            vitima.send_json({"recorte": _data_url(_imagem_aleatoria()), "previa": "data:text/html;base64,PGgxPg=="})
            assert "revelado" in vitima.receive_json()
            assert console.receive_json()["previa"] is None  # previa que nao e JPEG nao e repassada

            vitima.send_text("isso nao e json")
            assert vitima.receive_json()["tipo"] == "erro"
