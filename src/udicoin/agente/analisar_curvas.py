"""Olha as curvas de aprendizado já salvas e diz se cada algoritmo ainda estava subindo no fim do treino.

    python -m udicoin.agente.analisar_curvas

Lê resultados/comparacao/*_s*.json (nada é treinado). Para cada algoritmo, calcula a média das sementes em cada
checkpoint e compara a média dos últimos 4 checkpoints com a dos 4 anteriores. Ganho perto de 0 = estabilizou.
Obs.: a curva usa 30 episódios de validação por checkpoint (ruidosa); a média das sementes ajuda a limpar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[3]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pasta", default=str(RAIZ / "resultados" / "comparacao"))
    p.add_argument("--janela", type=int, default=4, help="quantos checkpoints por bloco")
    a = p.parse_args()
    pasta = Path(a.pasta)
    por_algo: dict[str, list] = {}
    for f in sorted(pasta.glob("*_s*.json")):
        r = json.loads(f.read_text())
        por_algo.setdefault(r["algo"], []).append(r["curva"])
    if not por_algo:
        print("Nenhum JSON encontrado em", pasta); return
    medias, xs = {}, None
    for algo, curvas in por_algo.items():
        n = min(len(c) for c in curvas)
        medias[algo] = np.array([[l["val_pct"] for l in c[:n]] for c in curvas]).mean(0)
        if xs is None or n < len(xs):
            xs = [l["episodio"] for l in curvas[0][:n]]
    n = len(xs)
    algos = list(medias)
    print("Média das sementes na validação (%), por checkpoint")
    print(f"{'ep':>6} " + " ".join(f"{k:>9}" for k in algos))
    for i, x in enumerate(xs):
        print(f"{x:6d} " + " ".join(f"{medias[k][i]:9.2f}" for k in algos))
    w = a.janela
    print(f"\nGanho: média dos últimos {w} checkpoints menos a dos {w} anteriores")
    for k in algos:
        m = medias[k][:n]
        ult, ant = m[-w:].mean(), m[-2 * w:-w].mean()
        print(f"  {k:9s} anteriores {ant:+6.2f} | últimos {ult:+6.2f} | ganho {ult - ant:+5.2f} pontos")
    print("\nLeitura: ganho acima de ~1-2 pontos = ainda subindo (vale treinar mais); perto de 0 = estabilizou.")


if __name__ == "__main__":
    main()
