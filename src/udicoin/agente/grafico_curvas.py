"""Gráfico limpo: curva de aprendizado do PPO contra o A2C, em dois painéis (3 ações | exposição contínua).

    python -m udicoin.agente.grafico_curvas
    python -m udicoin.agente.grafico_curvas --pasta resultados\\comparacao_longo --saida meu_grafico.png

Lê os JSON de resultados/comparacao (nada é treinado). Linha = média das sementes; faixa = do pior ao melhor.
Cada ponto da curva usa 30 episódios de validação; o nível pode diferir do resultado final (100 episódios novos).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[3]
COR = {"a2c": "#e4572e", "ppo": "#2a9d8f"}


def _curvas(pasta: Path, algo: str):
    cs = [json.loads(f.read_text())["curva"] for f in sorted(pasta.glob(f"{algo}_s*.json"))]
    if not cs:
        return None
    n = min(len(c) for c in cs)
    xs = np.array([l["episodio"] for l in cs[0][:n]])
    Y = np.array([[l["val_pct"] for l in c[:n]] for c in cs])
    return xs, Y


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pasta", default=str(RAIZ / "resultados" / "comparacao"))
    p.add_argument("--saida", default=None)
    a = p.parse_args()
    pasta = Path(a.pasta)
    paineis = [("3 ações (0%, 50%, 100%)", "a2c_lr3", "ppo_disc"), ("Exposição contínua (0% a 100%)", "a2c_cont", "ppo")]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    bh = None
    for ax, (titulo, k_a2c, k_ppo) in zip(axs, paineis):
        for nome, k in (("A2C", k_a2c), ("PPO", k_ppo)):
            r = _curvas(pasta, k)
            if r is None:
                print(f"[aviso] sem resultados para {k}"); continue
            xs, Y = r
            cor = COR["a2c" if nome == "A2C" else "ppo"]
            ax.fill_between(xs, Y.min(0), Y.max(0), color=cor, alpha=0.18, lw=0)
            ax.plot(xs, Y.mean(0), color=cor, lw=2.6, label=f"{nome} (média de {len(Y)} sementes)")
            ax.annotate(f"{Y.mean(0)[-1]:.1f}%", (xs[-1], Y.mean(0)[-1]), textcoords="offset points", xytext=(6, -3), color=cor, fontsize=10, weight="bold")
        ax.set_title(titulo, fontsize=12)
        ax.set_xlabel("episódios de treino")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
        ax.margins(x=0.1)
    axs[0].set_ylabel("retorno médio na validação (%)")
    fig.suptitle("Aprendizado: PPO × A2C (tendência 5×, faixa = melhor e pior semente)", fontsize=13)
    fig.tight_layout()
    saida = Path(a.saida) if a.saida else pasta / "curva_ppo_vs_a2c.png"
    fig.savefig(saida, dpi=160)
    print("Gráfico salvo em", saida)


if __name__ == "__main__":
    main()
