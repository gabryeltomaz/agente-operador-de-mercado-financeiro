"""Compara DQN e A2C com VÁRIAS sementes de treino (só validação; o teste 2023+ não é tocado).

    python -m udicoin.agente.comparar_algoritmos --sementes 0 1 2 3 4 --episodios 3000

Para cada (algoritmo, semente): treina, e no fim mede o agente FINAL (sem escolher o melhor ponto)
em 100 episódios novos da validação (sementes 5000-5099, as MESMAS para todos: comparação pareada).
Cada resultado vai para resultados/comparacao/{algo}_s{semente}.json; se o arquivo já existe, pula
(assim dá para continuar depois de uma queda do Colab, ou dividir sementes entre processos).
No fim gera resultados/comparacao/comparacao.png e resumo.csv com o que existir na pasta.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from udicoin.agente.a2c import treinar_a2c
from udicoin.agente.avaliar_dqn import episodios
from udicoin.agente.dqn import AgenteDQN
from udicoin.agente.experimentos_q import _bh
from udicoin.agente.treino_dqn_longo import treinar_longo
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv
from udicoin.market.price_model import ConfigMercado

RAIZ = Path(__file__).resolve().parents[3]
SEEDS_FINAIS = range(5000, 5100)


def _rodar(algo, et, ev, nivel, episodios_n, aval, semente, pesos_dir):
    t0 = time.time()
    if algo == "dqn":
        ag, linhas = treinar_longo(et, ev, nivel=nivel, episodios=episodios_n, avaliar_a_cada=aval,
                                   semente=semente, saida=pesos_dir)
    else:
        ag, linhas = treinar_a2c(et, ev, nivel=nivel, episodios=episodios_n, avaliar_a_cada=aval,
                                 semente=semente, saida=pesos_dir)
    rets, exps = episodios(ev, lambda o: ag.agir(o, 0.0), SEEDS_FINAIS)
    bh = np.array([_bh(ev, s) for s in SEEDS_FINAIS])
    return dict(algo=algo, semente=semente, episodios=episodios_n, nivel=nivel,
                final_media=float(rets.mean()), final_exposicao=float(exps.mean()),
                retornos=[round(float(x), 3) for x in rets], comprar_segurar=[round(float(x), 3) for x in bh],
                curva=linhas, segundos=round(time.time() - t0))


def resumir(pasta: Path):
    res = [json.loads(p.read_text()) for p in sorted(pasta.glob("*_s*.json"))]
    if not res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cores = {"dqn": "#4c78a8", "a2c": "#e4572e"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    linhas_csv = []
    for algo in ("dqn", "a2c"):
        rs = [r for r in res if r["algo"] == algo]
        if not rs:
            continue
        n = min(len(r["curva"]) for r in rs)
        xs = [l["episodio"] for l in rs[0]["curva"][:n]]
        Y = np.array([[l["val_pct"] for l in r["curva"][:n]] for r in rs])
        for y in Y:
            ax1.plot(xs, y, color=cores[algo], alpha=0.25, lw=1)
        ax1.plot(xs, Y.mean(0), color=cores[algo], lw=2.5, label=f"{algo.upper()} (média de {len(rs)} sementes)")
        finais = np.array([r["final_media"] for r in rs])
        ax2.bar(algo.upper(), finais.mean(), yerr=finais.std(ddof=1) if len(finais) > 1 else 0, color=cores[algo], alpha=0.8, capsize=6)
        ax2.scatter([algo.upper()] * len(finais), finais, color="black", zorder=3, s=22)
        linhas_csv.append(dict(algo=algo, n_sementes=len(rs), media=round(finais.mean(), 2),
                               desvio_entre_sementes=round(finais.std(ddof=1), 2) if len(finais) > 1 else "",
                               min=round(finais.min(), 2), max=round(finais.max(), 2)))
    bh = np.mean(res[0]["comprar_segurar"])
    ax2.axhline(bh, color="gray", ls="--", label=f"comprar e segurar ({bh:+.1f}%)")
    ax1.axhline(bh, color="gray", ls="--")
    ax1.set_xlabel("episódios de treino"); ax1.set_ylabel("retorno médio na validação (%)")
    ax1.set_title("Aprendizado (linha grossa = média; finas = cada semente)")
    ax2.set_ylabel("retorno final, 100 episódios novos (%)"); ax2.set_title("Resultado final por semente (pontos) e média ± desvio")
    ax1.legend(); ax2.legend()
    ax1.grid(alpha=0.3); ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(pasta / "comparacao.png", dpi=130)
    with open(pasta / "resumo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0])); w.writeheader(); w.writerows(linhas_csv)
    print("\nRESUMO (validação, agente final, 100 episódios novos por semente)")
    for l in linhas_csv:
        print(f"  {l['algo'].upper():4s} média {l['media']:+.2f}% | desvio entre sementes {l['desvio_entre_sementes']} | min {l['min']:+.2f} max {l['max']:+.2f} | {l['n_sementes']} sementes")
    print(f"Gráfico: {pasta / 'comparacao.png'}")


def main() -> None:
    p = argparse.ArgumentParser(description="DQN vs A2C com várias sementes")
    p.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--algoritmos", nargs="+", default=["dqn", "a2c"], choices=["dqn", "a2c"])
    p.add_argument("--episodios", type=int, default=3000)
    p.add_argument("--avaliar-a-cada", type=int, default=250)
    p.add_argument("--nivel", type=float, default=5)
    p.add_argument("--csv", default=None, help="caminho do usdbrl.csv (padrão: data/usdbrl.csv)")
    p.add_argument("--saida", default=str(RAIZ / "resultados" / "comparacao"))
    p.add_argument("--so-resumir", action="store_true")
    a = p.parse_args()
    pasta = Path(a.saida); pasta.mkdir(parents=True, exist_ok=True)
    if not a.so_resumir:
        base = ConfigMercado()
        cfg = ConfigMercado(mu=tuple(x * a.nivel for x in base.mu))
        et = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="treino", mercado=cfg), caminho=a.csv)
        ev = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="validacao", mercado=cfg), caminho=a.csv)
        for s in a.sementes:
            for algo in a.algoritmos:
                arq = pasta / f"{algo}_s{s}.json"
                if arq.exists():
                    print(f"[pulando] {arq.name} já existe"); continue
                print(f"\n===== {algo.upper()} semente {s} =====", flush=True)
                r = _rodar(algo, et, ev, a.nivel, a.episodios, a.avaliar_a_cada, s, pasta / "pesos")
                arq.write_text(json.dumps(r))
                print(f"-> {algo} s{s}: final {r['final_media']:+.2f}% em {r['segundos']}s", flush=True)
    resumir(pasta)


if __name__ == "__main__":
    main()
