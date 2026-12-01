"""Quanta informação o agente precisa? Mesmo agente (A2C, 3 ações), mesmo mercado; muda só o QUE ele enxerga.

    python -m udicoin.agente.comparar_entradas --sementes 0 1 2 3 4 --episodios 2000

Conjuntos (ver features.CONJUNTOS):
  conta        exposição e lucro da posição (nenhuma informação de preço)        -> piso
  conta_ret20  conta + retorno de 20 dias (um único sinal)
  base         as 7 entradas que usamos até agora                                 -> referência
  finrl        conta + RSI(14) + MACD, só com o fechamento (estilo FinRL)
  base_finrl   as 7 + RSI + MACD
  base_longo   as 7 + retornos de 40 e 60 dias
  min_*        montagem de baixo para cima: min_r1_r5, min_r1_r5_r20, min_r1_r5_mm, min_r1_r5_r20_vol, so_mercado
  sem_X        as 7 menos a entrada X (ablação, uma por vez): sem_ret_1d, sem_ret_5d, sem_ret_20d,
               sem_razao_mm_5_20, sem_vol_20d, sem_exposicao, sem_lucro_posicao

Todos usam aquecimento de 60 dias (para caber MACD/RSI/60d), inclusive o "base", então a comparação é justa.
Só validação (o teste 2023+ não é tocado). Resultados em resultados/entradas/{conjunto}_s{semente}.json
(se já existir, pula: dá para continuar depois ou dividir sementes entre terminais).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from udicoin.agente.avaliar_dqn import episodios
from udicoin.agente.experimentos_q import _bh
from udicoin.agente.ppo import treinar_pg
from udicoin.env.features import CONJUNTOS
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv
from udicoin.market.price_model import ConfigMercado

RAIZ = Path(__file__).resolve().parents[3]
SEEDS_FINAIS = range(5000, 5100)
ROTULOS = {"conta": "só conta\n(sem preço)", "conta_ret20": "conta +\nretorno 20d", "base": "nossas 7\n(referência)",
           "finrl": "estilo FinRL\n(RSI+MACD)", "base_finrl": "nossas 7 +\nRSI+MACD", "base_longo": "nossas 7 +\n40d e 60d"}
for _n in ("ret_1d", "ret_5d", "ret_20d", "razao_mm_5_20", "vol_20d", "exposicao", "lucro_posicao"):
    ROTULOS[f"sem_{_n}"] = f"sem\n{_n}"
ROTULOS.update({"min_r1_r5": "só ret_1d\n+ ret_5d", "min_r1_r5_r20": "ret_1d, 5d\n+ 20d", "min_r1_r5_mm": "ret_1d, 5d\n+ razão MM",
                "min_r1_r5_r20_vol": "ret_1d,5d,20d\n+ vol", "so_mercado": "5 de mercado\n(sem contas)"})
_PAL = ["#264653", "#2a9d8f", "#8ab17d", "#e9c46a", "#f4a261", "#e76f51", "#6d597a"]
CORES = {"conta": "#9aa0a6", "conta_ret20": "#c8a165", "base": "#e4572e", "finrl": "#2a9d8f",
         "base_finrl": "#457b9d", "base_longo": "#8e6bbf"}
CORES.update({"min_r1_r5": "#1b9aaa", "min_r1_r5_r20": "#06d6a0", "min_r1_r5_mm": "#ffc43d", "min_r1_r5_r20_vol": "#ef476f", "so_mercado": "#118ab2"})
CORES.update({f"sem_{n}": _PAL[i] for i, n in enumerate(("ret_1d", "ret_5d", "ret_20d", "razao_mm_5_20", "vol_20d", "exposicao", "lucro_posicao"))})


def _envs(nivel, conjunto, csv_path):
    cfg = ConfigMercado(mu=tuple(x * nivel for x in ConfigMercado().mu))
    return tuple(UdiCoinEnv.do_csv(ConfigAmbiente(divisao=d, mercado=cfg, conjunto=conjunto, aquecimento=60),
                                   caminho=csv_path) for d in ("treino", "validacao"))


def _rodar(conjunto, nivel, episodios_n, aval, semente, pesos_dir, csv_path):
    t0 = time.time()
    et, ev = _envs(nivel, conjunto, csv_path)
    ag, linhas = treinar_pg(et, ev, nivel=nivel, episodios=episodios_n, avaliar_a_cada=aval, semente=semente,
                            politica="discreta", atualizacao="a2c", etiqueta_base=f"ent_{conjunto}", saida=pesos_dir)
    rets, exps = episodios(ev, lambda o: ag.agir(o, 0.0), SEEDS_FINAIS)
    bh = np.array([_bh(ev, s) for s in SEEDS_FINAIS])
    return dict(conjunto=conjunto, semente=semente, episodios=episodios_n, nivel=nivel, n_entradas=et.dim_obs,
                final_media=float(rets.mean()), final_exposicao=float(exps.mean()),
                retornos=[round(float(x), 3) for x in rets], comprar_segurar=[round(float(x), 3) for x in bh],
                curva=linhas, segundos=round(time.time() - t0))


def resumir(pasta: Path, conjuntos):
    res = [json.loads(p.read_text()) for p in sorted(pasta.glob("*_s*.json"))]
    res = [r for r in res if r["conjunto"] in conjuntos]
    if not res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.1, 1]})
    tabela, finais = [], {}
    for k in conjuntos:
        rs = [r for r in res if r["conjunto"] == k]
        if not rs:
            continue
        f = np.array([r["final_media"] for r in rs]); finais[k] = f
        n = min(len(r["curva"]) for r in rs)
        xs = [l["episodio"] for l in rs[0]["curva"][:n]]
        Y = np.array([[l["val_pct"] for l in r["curva"][:n]] for r in rs])
        ax1.plot(xs, Y.mean(0), color=CORES[k], lw=2.4, label=ROTULOS[k].replace("\n", " "))
        ax2.bar(ROTULOS[k], f.mean(), yerr=f.std(ddof=1) if len(f) > 1 else 0, color=CORES[k], alpha=0.85, capsize=5)
        ax2.scatter([ROTULOS[k]] * len(f), f, color="black", s=18, zorder=3)
        tabela.append(dict(conjunto=k, n_entradas=rs[0]["n_entradas"], n_sementes=len(rs), media=round(f.mean(), 2),
                           desvio=round(f.std(ddof=1), 2) if len(f) > 1 else "", min=round(f.min(), 2), max=round(f.max(), 2)))
    bh = float(np.mean(res[0]["comprar_segurar"]))
    ax1.axhline(bh, color="gray", ls="--"); ax2.axhline(bh, color="gray", ls="--", label=f"comprar e segurar ({bh:+.1f}%)")
    ax1.set_xlabel("episódios de treino"); ax1.set_ylabel("retorno médio na validação (%)")
    ax1.set_title("Aprendizado por conjunto de entradas (média das sementes)")
    ax2.set_ylabel("retorno final, 100 episódios novos (%)"); ax2.set_title("Resultado final por semente (pontos) e média ± desvio")
    ax2.tick_params(axis="x", labelsize=8); ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    ax1.grid(alpha=0.3); ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(pasta / "comparacao_entradas.png", dpi=130)
    with open(pasta / "resumo_entradas.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tabela[0])); w.writeheader(); w.writerows(tabela)
    print("\nRESUMO (validação, A2C 3 ações, agente final, 100 episódios novos por semente)")
    for t in tabela:
        extra = ""
        if "base" in finais and t["conjunto"] != "base" and len(finais[t["conjunto"]]) > 1 and len(finais["base"]) > 1:
            a, b = finais[t["conjunto"]], finais["base"]
            dif, ep = a.mean() - b.mean(), np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            extra = f" | vs nossas 7: {dif:+.2f} (erro ±{ep:.2f})"
        print(f"  {t['conjunto']:12s} {t['n_entradas']:2d} entradas | média {t['media']:+6.2f}% | desvio {t['desvio']} | min {t['min']:+.2f} max {t['max']:+.2f}{extra}")
    print(f"  (comprar e segurar nesses episódios: {bh:+.2f}%)")
    print(f"Gráfico: {pasta / 'comparacao_entradas.png'}")


def main() -> None:
    p = argparse.ArgumentParser(description="Compara conjuntos de entradas do agente")
    p.add_argument("--conjuntos", nargs="+", default=["conta", "conta_ret20", "base", "finrl", "base_finrl", "base_longo"], choices=list(CONJUNTOS))
    p.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--episodios", type=int, default=2000)
    p.add_argument("--avaliar-a-cada", type=int, default=250)
    p.add_argument("--nivel", type=float, default=5)
    p.add_argument("--csv", default=None)
    p.add_argument("--saida", default=str(RAIZ / "resultados" / "entradas"))
    p.add_argument("--so-resumir", action="store_true")
    a = p.parse_args()
    pasta = Path(a.saida); pasta.mkdir(parents=True, exist_ok=True)
    if not a.so_resumir:
        for s in a.sementes:
            for k in a.conjuntos:
                arq = pasta / f"{k}_s{s}.json"
                if arq.exists():
                    print(f"[pulando] {arq.name} já existe"); continue
                print(f"\n===== {k} semente {s} =====", flush=True)
                r = _rodar(k, a.nivel, a.episodios, a.avaliar_a_cada, s, pasta / "pesos", a.csv)
                arq.write_text(json.dumps(r))
                print(f"-> {k} s{s}: final {r['final_media']:+.2f}% em {r['segundos']}s", flush=True)
    resumir(pasta, a.conjuntos)


if __name__ == "__main__":
    main()
