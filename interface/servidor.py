# Servidor da demonstracao com dois dispositivos:
#   /vitima  -> celular da vitima (camera + decisao do "assistente de direcao")
#   /console -> computador do atacante (ve a camera, escolhe o alvo, injeta o ruido)
# O servidor fica no meio do caminho entre a camera e o classificador, que e
# exatamente a posicao do atacante na "superficie digital" do SECURITY.md.

import argparse
import asyncio
import json
import math
import secrets
import socket
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse

from sinalnet.model import CLASSES
from sinalnet.predict import DEVICE, carregar_modelo

from .motor import ConfigAtaque, abrir_imagem, decodificar_data_url, processar_frame, tensor_para_data_url

ESTATICOS = Path(__file__).parent / "static"
JANELA_SUCESSO = 30


class Sessao:
    def __init__(self, modelos):
        self.modelos = modelos
        self.config = ConfigAtaque(modelo=next(iter(modelos)))
        self.revelar = False
        self.consoles = set()
        self.vitimas = 0
        self.sucessos = deque(maxlen=JANELA_SUCESSO)
        self.lock = asyncio.Lock()

    def estado(self):
        return {
            "tipo": "estado",
            "config": asdict(self.config),
            "revelar": self.revelar,
            "vitima_conectada": self.vitimas > 0,
            "modelos": list(self.modelos),
            "classes": CLASSES,
        }

    async def transmitir(self, mensagem):
        for ws in list(self.consoles):
            try:
                await ws.send_json(mensagem)
            except Exception:
                self.consoles.discard(ws)


def _previa_valida(previa):
    # a previa so e repassada ao console, mas validamos para nao virar canal de
    # qualquer conteudo: precisa ser um JPEG em data URL de tamanho limitado
    try:
        decodificar_data_url(previa, tipos=("image/jpeg",))
        return previa
    except ValueError:
        return None


def _guia_valida(guia):
    if not isinstance(guia, dict):
        return None
    try:
        valores = {k: float(guia[k]) for k in ("x", "y", "w", "h")}
    except (KeyError, TypeError, ValueError):
        return None
    return valores if all(0 <= v <= 1 for v in valores.values()) else None


async def _receber(ws):
    # JSON malformado vira {} (e cai na validacao) em vez de derrubar a conexao
    try:
        msg = json.loads(await ws.receive_text())
    except json.JSONDecodeError:
        return {}
    return msg if isinstance(msg, dict) else {}


def criar_app(modelos, token):
    app = FastAPI(title="SinalNet - ataque ao vivo", docs_url=None, redoc_url=None, openapi_url=None)
    sessao = Sessao(modelos)
    app.state.sessao = sessao

    @app.get("/")
    async def raiz():
        return RedirectResponse("/vitima")

    @app.get("/vitima")
    async def pagina_vitima():
        return FileResponse(ESTATICOS / "vitima.html")

    @app.get("/console")
    async def pagina_console():
        # a pagina em si nao tem nada secreto; o token e exigido no WebSocket
        return FileResponse(ESTATICOS / "console.html")

    @app.websocket("/ws/console")
    async def ws_console(ws: WebSocket):
        if not secrets.compare_digest(ws.query_params.get("token", ""), token):
            await ws.close(code=1008)
            return
        await ws.accept()
        sessao.consoles.add(ws)
        await ws.send_json(sessao.estado())
        try:
            while True:
                msg = await _receber(ws)
                try:
                    if msg.get("tipo") == "config":
                        sessao.config.atualizar(msg.get("config", {}), sessao.modelos)
                        sessao.sucessos.clear()
                    elif msg.get("tipo") == "revelar":
                        sessao.revelar = bool(msg.get("valor"))
                    else:
                        raise ValueError("tipo de mensagem desconhecido")
                except ValueError as e:
                    await ws.send_json({"tipo": "erro", "mensagem": str(e)})
                    continue
                await sessao.transmitir(sessao.estado())
        except WebSocketDisconnect:
            pass
        finally:
            sessao.consoles.discard(ws)

    @app.websocket("/ws/vitima")
    async def ws_vitima(ws: WebSocket):
        await ws.accept()
        sessao.vitimas += 1
        await sessao.transmitir(sessao.estado())
        try:
            while True:
                msg = await _receber(ws)
                try:
                    imagem = abrir_imagem(msg.get("recorte"))
                except ValueError as e:
                    await ws.send_json({"tipo": "erro", "mensagem": str(e)})
                    continue

                config = ConfigAtaque(**asdict(sessao.config))  # copia: o console pode mudar no meio
                model = sessao.modelos[config.modelo]
                async with sessao.lock:
                    r = await asyncio.to_thread(processar_frame, model, imagem, config)

                resposta = {
                    "tipo": "decisao",
                    "placa": None if r["classe_vitima"] is None else CLASSES[r["classe_vitima"]],
                    "acao": r["acao_vitima"],
                }
                # a vitima so descobre o ataque quando o console decide revelar
                if sessao.revelar and config.ativo:
                    resposta["revelado"] = {
                        "placa_real": None if r["classe_real"] is None else CLASSES[r["classe_real"]],
                        "adulterado": r["classe_vitima"] != r["classe_real"],
                    }
                await ws.send_json(resposta)

                if config.ativo:
                    sessao.sucessos.append(r["sucesso"])
                if sessao.consoles:
                    psnr = r["psnr"]
                    await sessao.transmitir({
                        "tipo": "frame",
                        "previa": _previa_valida(msg.get("previa")),
                        "guia": _guia_valida(msg.get("guia")),
                        "recorte": tensor_para_data_url(r["x"]),
                        "recorte_adv": tensor_para_data_url(r["x_adv"]),
                        "ruido": tensor_para_data_url(r["ruido"]),
                        "limpo": r["limpo"],
                        "atacado": r["atacado"],
                        "acao_real": r["acao_real"],
                        "acao_vitima": r["acao_vitima"],
                        "placa_vitima": resposta["placa"],
                        "severidade": r["severidade"],
                        "sucesso": r["sucesso"],
                        "taxa_sucesso": (sum(sessao.sucessos) / len(sessao.sucessos)) if sessao.sucessos else None,
                        "latencia_ms": r["latencia_ms"],
                        "psnr": None if psnr is None or math.isinf(psnr) else psnr,
                        "config": asdict(config),
                    })
        except WebSocketDisconnect:
            pass
        finally:
            sessao.vitimas -= 1
            await sessao.transmitir(sessao.estado())

    return app


def _ip_local():
    # conectar um socket UDP nao envia nada; so faz o SO escolher a interface de rede
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def main():
    parser = argparse.ArgumentParser(description="demonstracao ao vivo: console do atacante + celular da vitima")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--modelo", default="sinalnet.pt")
    parser.add_argument("--robusto", default="sinalnet_robusto.pt",
                        help="pesos do modelo com adversarial training (a mitigacao)")
    parser.add_argument("--cert", help="certificado TLS (a camera do celular exige HTTPS)")
    parser.add_argument("--key", help="chave privada do certificado TLS")
    parser.add_argument("--token", default=None, help="token de acesso ao console (padrao: aleatorio)")
    args = parser.parse_args()
    if bool(args.cert) != bool(args.key):
        parser.error("--cert e --key precisam ser usados juntos")

    import uvicorn

    modelos = {"normal": carregar_modelo(args.modelo)}
    if Path(args.robusto).exists():
        modelos["robusto"] = carregar_modelo(args.robusto)
    else:
        print(f"aviso: {args.robusto} nao encontrado, so o modelo normal estara disponivel")

    token = args.token or secrets.token_urlsafe(12)
    esquema = "https" if args.cert else "http"
    ip = _ip_local()
    print(f"dispositivo: {DEVICE}")
    print(f"vitima (celular): {esquema}://{ip}:{args.port}/vitima")
    print(f"console (atacante): {esquema}://localhost:{args.port}/console?token={token}")
    if not args.cert:
        print("aviso: sem --cert/--key o celular nao libera a camera (so funciona em localhost)")

    uvicorn.run(criar_app(modelos, token), host=args.host, port=args.port,
                ssl_certfile=args.cert, ssl_keyfile=args.key, log_level="warning")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
