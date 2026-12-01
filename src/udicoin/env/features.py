"""Passo 0.4: o que o agente enxerga (só o público: preço passado e a própria conta).

Todas as features usam escalas FIXAS (nada é calculado com dados do futuro nem do episódio inteiro)
e são cortadas em ±3, para a rede neural receber números de tamanho parecido.
"""
from __future__ import annotations

import numpy as np

LOOKBACK = 20  # precisa de LOOKBACK + 1 fechamentos
SIGMA_REF = 0.008  # volatilidade diária típica
NOMES = ("ret_1d", "ret_5d", "ret_20d", "razao_mm_5_20", "vol_20d", "exposicao", "lucro_posicao")
NOMES_REGIME = ("regime_alta", "regime_baixa", "regime_lateral")  # só o "oráculo de regime" vê isto (one-hot)
NOME_TRAPACA = "desvio_ancora"  # só o agente "trapaceiro" (teste de sanidade) vê isto


def _corta(x: float, lo: float = -3.0, hi: float = 3.0) -> float:
    return float(min(max(x, lo), hi))


def calcular_features(
    fechamentos: np.ndarray, exposicao: float, lucro_posicao: float, desvio: float | None = None,
    regime: int | None = None,
) -> np.ndarray:
    c = np.asarray(fechamentos, dtype=float)
    if len(c) < LOOKBACK + 1:
        raise ValueError(f"precisa de pelo menos {LOOKBACK + 1} fechamentos")
    c = c[-(LOOKBACK + 1) :]
    lnc = np.log(c)
    r = np.diff(lnc)
    f = [
        _corta((lnc[-1] - lnc[-2]) / SIGMA_REF),
        _corta((lnc[-1] - lnc[-6]) / (SIGMA_REF * 5**0.5)),
        _corta((lnc[-1] - lnc[0]) / (SIGMA_REF * LOOKBACK**0.5)),
        _corta((c[-5:].mean() / c.mean() - 1.0) / 0.01),
        _corta(r.std() / SIGMA_REF, 0.0, 3.0),
        _corta(exposicao, 0.0, 1.0),
        _corta(lucro_posicao / 0.05),
    ]
    if desvio is not None:
        f.append(_corta(desvio / 0.03))
    if regime is not None:
        f.extend(1.0 if regime == i else 0.0 for i in range(3))
    return np.array(f, dtype=np.float32)


# ----------------------------------------------------------------------------------------------
# Conjuntos de entradas para o experimento de "quanta informação o agente precisa".
# Tudo é função só dos fechamentos passados (nada do futuro) e das contas do próprio agente.
# ----------------------------------------------------------------------------------------------
JANELA_MAX = 61  # precisa de 61 fechamentos (aquecimento >= 60)

CONJUNTOS: dict[str, tuple[str, ...]] = {
    "conta": ("exposicao", "lucro_posicao"),                                   # nenhuma informação de preço
    "conta_ret20": ("exposicao", "lucro_posicao", "ret_20d"),                   # um único sinal
    "base": NOMES,                                                              # as 7 entradas atuais
    "finrl": ("exposicao", "lucro_posicao", "rsi_14", "macd"),                  # estilo FinRL (só com o fechamento)
    "base_finrl": NOMES + ("rsi_14", "macd"),                                   # nossas 7 + RSI + MACD
    "base_longo": NOMES + ("ret_40d", "ret_60d"),                               # nossas 7 + tendências longas
}

# Ablação: as 7 de sempre, tirando UMA entrada por vez ("sem_ret_5d" = todas menos ret_5d, etc.)
for _n in NOMES:
    CONJUNTOS[f"sem_{_n}"] = tuple(x for x in NOMES if x != _n)

# Montagem de baixo para cima, guiada pela ablação (ret_1d e ret_5d foram as que mais pesaram)
CONJUNTOS.update({
    "min_r1_r5": ("ret_1d", "ret_5d"),
    "min_r1_r5_r20": ("ret_1d", "ret_5d", "ret_20d"),
    "min_r1_r5_mm": ("ret_1d", "ret_5d", "razao_mm_5_20"),
    "min_r1_r5_r20_vol": ("ret_1d", "ret_5d", "ret_20d", "vol_20d"),
    "so_mercado": ("ret_1d", "ret_5d", "ret_20d", "razao_mm_5_20", "vol_20d"),   # sem as contas do agente
})


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1.0)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1.0 - a) * out[i - 1]
    return out


def _rsi(c: np.ndarray, n: int = 14) -> float:
    """RSI de Wilder calculado sobre a janela inteira recebida (0 a 100)."""
    d = np.diff(c)
    ganho, perda = np.maximum(d, 0.0), np.maximum(-d, 0.0)
    mg, mp = ganho[:n].mean(), perda[:n].mean()
    for g, p in zip(ganho[n:], perda[n:]):
        mg = (mg * (n - 1) + g) / n
        mp = (mp * (n - 1) + p) / n
    return 100.0 if mp == 0 else 100.0 - 100.0 / (1.0 + mg / mp)


def calcular_conjunto(nome: str, fechamentos: np.ndarray, exposicao: float, lucro_posicao: float) -> np.ndarray:
    c = np.asarray(fechamentos, dtype=float)
    if len(c) < JANELA_MAX:
        raise ValueError(f"precisa de pelo menos {JANELA_MAX} fechamentos (use aquecimento >= 60)")
    c = c[-JANELA_MAX:]
    lnc = np.log(c)
    pedidos = CONJUNTOS[nome]
    base = dict(zip(NOMES, calcular_features(c, exposicao, lucro_posicao)))
    saida = []
    for k in pedidos:
        if k in base:
            v = base[k]
        elif k == "ret_40d":
            v = _corta((lnc[-1] - lnc[-41]) / (SIGMA_REF * 40**0.5))
        elif k == "ret_60d":
            v = _corta((lnc[-1] - lnc[-61]) / (SIGMA_REF * 60**0.5))
        elif k == "rsi_14":
            v = _corta((_rsi(c) - 50.0) / 25.0)
        elif k == "macd":
            v = _corta(((_ema(c, 12)[-1] - _ema(c, 26)[-1]) / c[-1]) / 0.02)
        else:
            raise KeyError(k)
        saida.append(v)
    return np.array(saida, dtype=np.float32)
