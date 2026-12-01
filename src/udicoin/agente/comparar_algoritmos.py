"""Compara DQN e A2C com VÁRIAS sementes de treino (só validação; o teste 2023+ não é tocado).

    python -m udicoin.agente.comparar_algoritmos --sementes 0 1 2 3 4 --episodios 3000   # padrão: a2c e ppo

Para cada (algoritmo, semente): treina, e no fim mede o agente FINAL (sem escolher o melhor ponto)
em 100 episódios novos da validação (sementes 5000-5099, as MESMAS para todos: comparação pareada).
Cada resultado vai para resultados/comparacao/{algo}_s{semente}.json; se o arquivo já existe, pula
(assim dá para continuar depois de uma queda do Colab, ou dividir sementes entre processos).
No fim gera comparacao_<algos>.png e resumo_<algos>.csv (ex.: comparacao_a2c_ppo.png) com o que existir na pasta.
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
import torch

from udicoin.agente.ppo import AgentePG, AmbienteContinuo, treinar_pg
from udicoin.agente.experimentos_q import _bh
from udicoin.agente.treino_dqn_longo import treinar_longo
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv
from udicoin.market.price_model import ConfigMercado

RAIZ = Path(__file__).resolve().parents[3]
SEEDS_FINAIS = range(5000, 5100)

# nome -> (política, atualização). Todas com lr 3e-4; só o "a2c" original usa 7e-4 (A2C simples, a2c.py).
VARIANTES = {
    "a2c_lr3": ("discreta", "a2c"),    # A2C, 3 ações   (controle: mesmo lr dos outros)
    "ppo_disc": ("discreta", "ppo"),   # PPO, 3 ações
    "a2c_cont": ("continua", "a2c"),   # A2C, exposição contínua
    "ppo": ("continua", "ppo"),        # PPO, exposição contínua
    # TESTE DO ORÁCULO: o agente também enxerga o desvio escondido d (8ª entrada). Limite superior, não é um agente real.
    "oraculo_a2c": ("discreta", "a2c"),
    "oraculo_ppo": ("discreta", "ppo"),
    # ORÁCULO DE REGIME: o agente enxerga o regime atual (alta/baixa/lateral, one-hot, +3 entradas). Mede o teto de verdade.
    "regime_a2c": ("discreta", "a2c"),
    "regime_ppo": ("discreta", "ppo"),
}
ROTULOS = {"dqn": "DQN", "a2c": "A2C original\n(3 ações, lr 7e-4)", "a2c_lr3": "A2C\n3 ações",
           "ppo_disc": "PPO\n3 ações", "a2c_cont": "A2C\ncontínuo", "ppo": "PPO\ncontínuo",
           "oraculo_a2c": "ORÁCULO\nA2C 3 ações", "oraculo_ppo": "ORÁCULO\nPPO 3 ações",
           "regime_a2c": "REGIME\nA2C 3 ações", "regime_ppo": "REGIME\nPPO 3 ações"}
CORES = {"dqn": "#4c78a8", "a2c": "#e4572e", "a2c_lr3": "#f4a259", "ppo_disc": "#8ab17d",
         "a2c_cont": "#b56576", "ppo": "#2a9d8f",
         "oraculo_a2c": "#6a4c93", "oraculo_ppo": "#9d4edd",
         "regime_a2c": "#1d3557", "regime_ppo": "#457b9d"}


def _rodar(algo, et, ev, nivel, episodios_n, aval, semente, pesos_dir, especiais=None):
    t0 = time.time()
    if algo.split("_")[0] in (especiais or {}):          # oraculo_* / regime_*: ambientes com entradas extras
        et, ev = especiais[algo.split("_")[0]]
    if algo == "dqn":
        ag, linhas = treinar_longo(et, ev, nivel=nivel, episodios=episodios_n, avaliar_a_cada=aval,
                                   semente=semente, saida=pesos_dir)
    elif algo == "a2c":
        ag, linhas = treinar_a2c(et, ev, nivel=nivel, episodios=episodios_n, avaliar_a_cada=aval,
                                 semente=semente, saida=pesos_dir)
    else:
        pol, atu = VARIANTES[algo]
        ag, linhas = treinar_pg(et, ev, nivel=nivel, episodios=episodios_n, avaliar_a_cada=aval, semente=semente,
                                politica=pol, atualizacao=atu, etiqueta_base=algo, saida=pesos_dir)
    ev_av = AmbienteContinuo(ev) if algo in VARIANTES and VARIANTES[algo][0] == "continua" else ev
    rets, exps = episodios(ev_av, lambda o: ag.agir(o, 0.0), SEEDS_FINAIS)
    bh = np.array([_bh(ev, s) for s in SEEDS_FINAIS])
    return dict(algo=algo, semente=semente, episodios=episodios_n, nivel=nivel,
                final_media=float(rets.mean()), final_exposicao=float(exps.mean()),
                retornos=[round(float(x), 3) for x in rets], comprar_segurar=[round(float(x), 3) for x in bh],
                curva=linhas, segundos=round(time.time() - t0))


def resumir(pasta: Path, algos=("a2c", "a2c_lr3", "ppo_disc", "a2c_cont", "ppo"), ev=None, nivel=5.0):
    res = [json.loads(p.read_text()) for p in sorted(pasta.glob("*_s*.json"))]
    res = [r for r in res if r["algo"] in algos]
    if not res:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cores = CORES
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    linhas_csv = []
    for algo in algos:
        rs = [r for r in res if r["algo"] == algo]
        if not rs:
            continue
        n = min(len(r["curva"]) for r in rs)
        xs = [l["episodio"] for l in rs[0]["curva"][:n]]
        Y = np.array([[l["val_pct"] for l in r["curva"][:n]] for r in rs])
        for y in Y:
            ax1.plot(xs, y, color=cores[algo], alpha=0.25, lw=1)
        ax1.plot(xs, Y.mean(0), color=cores[algo], lw=2.5, label=f"{ROTULOS[algo].replace(chr(10), ' ')} (média de {len(rs)})")
        finais = np.array([r["final_media"] for r in rs])
        ax2.bar(ROTULOS[algo], finais.mean(), yerr=finais.std(ddof=1) if len(finais) > 1 else 0, color=cores[algo], alpha=0.8, capsize=6)
        ax2.scatter([ROTULOS[algo]] * len(finais), finais, color="black", zorder=3, s=22)
        linhas_csv.append(dict(algo=algo, n_sementes=len(rs), media=round(finais.mean(), 2),
                               desvio_entre_sementes=round(finais.std(ddof=1), 2) if len(finais) > 1 else "",
                               min=round(finais.min(), 2), max=round(finais.max(), 2),
                               exposicao_media=round(float(np.mean([r["final_exposicao"] for r in rs])), 2),
                               ganha_de_bh=round(float(np.mean([np.mean(np.array(r["retornos"]) > np.array(r["comprar_segurar"])) for r in rs])), 2)))
    bh = np.mean(res[0]["comprar_segurar"])
    ax2.axhline(bh, color="gray", ls="--", label=f"comprar e segurar ({bh:+.1f}%)")
    ax1.axhline(bh, color="gray", ls="--")
    ax1.set_xlabel("episódios de treino"); ax1.set_ylabel("retorno médio na validação (%)")
    ax1.set_title("Aprendizado (linha grossa = média; finas = cada semente)")
    ax2.set_ylabel("retorno final, 100 episódios novos (%)"); ax2.set_title("Resultado final por semente (pontos) e média ± desvio")
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    ax2.tick_params(axis='x', labelsize=8)
    ax1.grid(alpha=0.3); ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(pasta / f"comparacao_{'_'.join(algos)}.png", dpi=130)
    with open(pasta / f"resumo_{'_'.join(algos)}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0])); w.writeheader(); w.writerows(linhas_csv)
    print("\nRESUMO (validação, agente final, 100 episódios novos por semente)")
    for l in linhas_csv:
        print(f"  {l['algo']:9s} média {l['media']:+.2f}% | desvio entre sementes {l['desvio_entre_sementes']} | min {l['min']:+.2f} max {l['max']:+.2f} | exposição média {l['exposicao_media']:.2f} | ganha de comprar e segurar em {l['ganha_de_bh']:.0%} dos episódios | {l['n_sementes']} sementes")
    print(f"Gráfico: {pasta / ('comparacao_' + '_'.join(algos) + '.png')}")
    if ev is not None:
        histogramas(pasta, algos, ev, nivel)


def _carregar(algo, semente, nivel, pesos):
    """Reconstrói o agente treinado a partir do arquivo de pesos (None se não achar)."""
    if algo == "a2c":
        arq, pol = pesos / f"a2c_{nivel:g}x_s{semente}_final.pt", "discreta"
    elif algo in VARIANTES and not algo.startswith(("oraculo", "regime")):
        arq, pol = pesos / f"{algo}_{nivel:g}x_s{semente}_final_completo.pt", VARIANTES[algo][0]
    else:
        return None
    if not arq.exists():
        return None
    ck = torch.load(arq, map_location="cpu")
    ag = AgentePG(pol)
    ag.rede.load_state_dict(ck["ator"] if "ator" in ck else ck)
    return ag


def histogramas(pasta: Path, algos, ev, nivel, n_ep=30):
    """Mostra que exposições cada agente escolhe de fato (30 episódios novos por semente; agente determinístico)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dados = {}
    for algo in algos:
        exps = []
        for sem in range(20):
            ag = _carregar(algo, sem, nivel, pasta / "pesos")
            if ag is None:
                continue
            for sd in range(5000, 5000 + n_ep):
                obs, _ = ev.reset(seed=sd)
                fim = False
                while not fim:
                    a = ag.agir(obs, 0.0)
                    obs, _, _, fim, info = ev.step_continuo(a) if ag.politica == "continua" else ev.step(a)
                    exps.append(info["exposicao"])
        if exps:
            dados[algo] = np.array(exps)
    if not dados:
        return
    fig, axs = plt.subplots(1, len(dados), figsize=(3.2 * len(dados), 3.6), sharey=True, squeeze=False)
    print("\nEXPOSIÇÃO ESCOLHIDA (fração dos dias)")
    for ax, (algo, e) in zip(axs[0], dados.items()):
        ax.hist(e, bins=np.linspace(0, 1, 11), weights=np.full(len(e), 1 / len(e)), color=CORES[algo], edgecolor="white")
        ax.set_title(ROTULOS[algo], fontsize=9); ax.set_xlabel("exposição no dia")
        print(f"  {algo:9s} média {e.mean():.2f} | dias com exposição <10%: {np.mean(e < 0.1):.0%} | >90%: {np.mean(e > 0.9):.0%} | entre 10% e 90%: {np.mean((e >= 0.1) & (e <= 0.9)):.0%}")
    axs[0][0].set_ylabel("fração dos dias")
    fig.tight_layout(); fig.savefig(pasta / f"exposicao_{'_'.join(algos)}.png", dpi=130)
    print(f"Histograma: {pasta / ('exposicao_' + '_'.join(algos) + '.png')}")


def main() -> None:
    p = argparse.ArgumentParser(description="Compara algoritmos (DQN, A2C, PPO e variantes) com várias sementes")
    p.add_argument("--sementes", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--algoritmos", nargs="+", default=["a2c", "a2c_lr3", "ppo_disc", "a2c_cont", "ppo"], choices=["dqn", "a2c", *VARIANTES])
    p.add_argument("--episodios", type=int, default=3000)
    p.add_argument("--avaliar-a-cada", type=int, default=250)
    p.add_argument("--nivel", type=float, default=5)
    p.add_argument("--csv", default=None, help="caminho do usdbrl.csv (padrão: data/usdbrl.csv)")
    p.add_argument("--saida", default=str(RAIZ / "resultados" / "comparacao"))
    p.add_argument("--so-resumir", action="store_true")
    a = p.parse_args()
    pasta = Path(a.saida); pasta.mkdir(parents=True, exist_ok=True)
    base = ConfigMercado()
    cfg = ConfigMercado(mu=tuple(x * a.nivel for x in base.mu))
    et = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="treino", mercado=cfg), caminho=a.csv)
    ev = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="validacao", mercado=cfg), caminho=a.csv)
    especiais = {}
    for nome, kw in (("oraculo", dict(trapaceiro=True)), ("regime", dict(oraculo_regime=True))):
        if any(x.startswith(nome) for x in a.algoritmos):      # ambientes com entradas extras (só para medir o teto)
            especiais[nome] = tuple(UdiCoinEnv.do_csv(ConfigAmbiente(divisao=d, mercado=cfg, **kw), caminho=a.csv)
                                    for d in ("treino", "validacao"))
    if not a.so_resumir:
        for s in a.sementes:
            for algo in a.algoritmos:
                arq = pasta / f"{algo}_s{s}.json"
                if arq.exists():
                    print(f"[pulando] {arq.name} já existe"); continue
                print(f"\n===== {algo} semente {s} =====", flush=True)
                r = _rodar(algo, et, ev, a.nivel, a.episodios, a.avaliar_a_cada, s, pasta / "pesos", especiais)
                arq.write_text(json.dumps(r))
                print(f"-> {algo} s{s}: final {r['final_media']:+.2f}% em {r['segundos']}s", flush=True)
    resumir(pasta, tuple(a.algoritmos), ev, a.nivel)


if __name__ == "__main__":
    main()
