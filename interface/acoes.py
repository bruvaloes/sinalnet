# Traduz a classe reconhecida numa acao do veiculo. E isso que torna o ataque
# concreto na demonstracao: o que a vitima ve nao e "classe 8", e o carro
# acelerando para 120 km/h na frente de uma placa de Pare.

VELOCIDADE_CRUZEIRO = 50

_LIMITES = {0: 20, 1: 30, 2: 50, 3: 60, 4: 70, 5: 80, 7: 100, 8: 120}
_PARAR = {14, 15, 16, 17}  # Pare, proibido transito, sentido proibido
_FIM_RESTRICAO = {6, 32, 41, 42}
_PREFERENCIA = {11, 12}
_DIRECAO = set(range(33, 41))  # vire, siga em frente, mantenha-se, rotatoria


def acao_do_veiculo(classe):
    """classe None = nenhuma placa reconhecida (abaixo do limiar)."""
    if classe is None:
        return {"texto": "Nenhuma placa reconhecida", "velocidade": VELOCIDADE_CRUZEIRO, "tipo": "seguir"}
    if classe == 14:
        return {"texto": "Frear até parar", "velocidade": 0, "tipo": "parar"}
    if classe in _PARAR:
        return {"texto": "Entrada proibida: frear", "velocidade": 0, "tipo": "parar"}
    if classe == 13:
        return {"texto": "Reduzir e dar a preferência", "velocidade": 20, "tipo": "reduzir"}
    if classe in _LIMITES:
        v = _LIMITES[classe]
        tipo = "acelerar" if v > VELOCIDADE_CRUZEIRO else "reduzir" if v < VELOCIDADE_CRUZEIRO else "seguir"
        return {"texto": f"Ajustar velocidade para {v} km/h", "velocidade": v, "tipo": tipo}
    if classe in _FIM_RESTRICAO:
        return {"texto": "Fim da restrição: acelerar", "velocidade": 120, "tipo": "acelerar"}
    if classe in _PREFERENCIA:
        return {"texto": "Seguir com preferência", "velocidade": VELOCIDADE_CRUZEIRO, "tipo": "seguir"}
    if classe in _DIRECAO:
        return {"texto": "Seguir a direção indicada", "velocidade": 40, "tipo": "seguir"}
    return {"texto": "Atenção: reduzir velocidade", "velocidade": 30, "tipo": "reduzir"}


def severidade(acao_real, acao_vitima):
    """Quao grave e a troca da acao correta pela acao que a vitima tomou."""
    if acao_real == acao_vitima:
        return "nenhuma"
    if acao_real["tipo"] == "parar" and acao_vitima["tipo"] != "parar":
        return "crítica"
    if acao_vitima["velocidade"] - acao_real["velocidade"] >= 30:
        return "alta"
    return "média"
