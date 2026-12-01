"""AVALIAÇÃO FINAL (2023+) de A2C e PPO, no mesmo molde da do DQN. Rode UMA ÚNICA VEZ.

    python -m udicoin.agente.avaliar_teste_pg --listar     (só mostra os pesos achados; não gasta o teste)
    python -m udicoin.agente.avaliar_teste_pg              (a avaliação de verdade)

Regras fixadas ANTES de ver qualquer número do teste:
  - agentes: A2C e PPO de 3 ações (os dois que o site usa), mais as versões de exposição contínua e o DQN
    (para fechar a tabela). Sempre o checkpoint FINAL de cada semente 0 a 4, sem escolher o melhor;
  - mesmos 200 episódios do teste do DQN (sementes 9000-9199), então a comparação é pareada;
  - cenário 5x: pesos treinados no 5x. Cenário 1x: pesos treinados no 1x (e, à parte, os pesos de 5x sem retreinar,
    como foi feito com o DQN);
  - cada algoritmo é resumido pela média das 5 sementes e pelo desvio ENTRE sementes (o que importa para dizer se
    o treino é confiável); o erro padrão dos 200 episódios só mede o sorteio de mercado;
  - nada é ajustado depois de ver os números.
Saída: resultados/teste_final_pg.json, resultados/teste_final_pg.png e a trava resultados/teste_final_pg.TRAVA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import torch

from udicoin.agente.avaliar_dqn import episodios
from udicoin.agente.dqn import AgenteDQN
from udicoin.agente.ppo import AgentePG, AmbienteContinuo
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv
from udicoin.market.price_model import ConfigMercado

RAIZ = Path(__file__).resolve().parents[3]
SEEDS = range(9000, 9200)
SEMENTES = range(5)
# nome no resultado -> variante do comparar_algoritmos (None = DQN)
AGENTES = {"A2C (3 ações)": "a2c_lr3", "PPO (3 ações)": "ppo_disc", "A2C contínuo": "a2c_cont", "PPO contínuo": "ppo", "DQN": None}


def cfg_nivel(nivel):
    return ConfigMercado(mu=tuple(x * nivel for x in ConfigMercado().mu))


_NOME = re.compile(r"^(?P<alg>.+)_(?P<nv>\d+(?:\.\d+)?)x_s(?P<s>\d+)_final(?P<comp>_completo)?\.pt$")
POLITICA = {"a2c_lr3": "discreta", "ppo_disc": "discreta", "a2c_cont": "continua", "ppo": "continua"}


class Acervo:
    """Acha os pesos finais onde quer que estejam (pesos/ e resultados/**/pesos/), sem depender de uma pasta fixa."""

    def __init__(self, raizes):
        self.raizes = [Path(r) for r in raizes if Path(r).exists()]
        self.achados = {}                       # (algoritmo, nivel, semente) -> [caminhos]
        for raiz in self.raizes:
            for arq in raiz.rglob("*_final*.pt"):
                m = _NOME.match(arq.name)
                if not m:
                    continue
                chave = (m["alg"], float(m["nv"]), int(m["s"]))
                self.achados.setdefault(chave, []).append(arq)

    def caminho(self, alg, nivel, sem):
        c = self.achados.get((alg, float(nivel), sem), [])
        # DQN grava "_final.pt"; as variantes de gradiente de política gravam "_final_completo.pt"
        pref = [a for a in c if a.name.endswith("_final_completo.pt")] if alg in POLITICA else [a for a in c if not a.name.endswith("_completo.pt")]
        return pref or c

    @staticmethod
    def sem_copias(cand):
        """Tira os arquivos de conteúdo idêntico (a mesma cópia em duas pastas não é ambiguidade)."""
        vistos, out = set(), []
        for c in cand:
            h = hashlib.sha256(Path(c).read_bytes()).hexdigest()
            if h not in vistos:
                vistos.add(h); out.append(c)
        return out

    def agente(self, variante, sem, nivel):
        cand = self.caminho("dqn" if variante is None else variante, nivel, sem)
        if not cand:
            return None
        cand = self.sem_copias(cand)
        if len(cand) > 1 and variante is None:
            # DQN semente 0 existe em pesos/ (o do teste antigo e do site) e em resultados/**: vale o de pesos/
            top = [c for c in cand if c.parent == RAIZ / "pesos"]
            if len(top) == 1:
                print(f"(DQN {nivel:g}x semente {sem}: cópias diferentes, uso {top[0]})")
                cand = top
        if len(cand) > 1:
            raise RuntimeError(f"pesos repetidos para {variante or 'dqn'} {nivel:g}x semente {sem}:\n  " + "\n  ".join(map(str, cand))
                               + "\nApague os que não valem ou aponte a pasta certa com --pesos.")
        ck = torch.load(cand[0], map_location="cpu")
        if variante is None:
            ag = AgenteDQN(); ag.rede.load_state_dict(ck); return ag
        ag = AgentePG(POLITICA[variante])
        ag.rede.load_state_dict(ck["ator"] if "ator" in ck else ck)
        return ag


def avaliar(ev, nivel_pesos, acervo):
    """{agente: [(semente, retornos, exposicoes)]} para os pesos treinados em nivel_pesos."""
    out = {}
    for nome, var in AGENTES.items():
        lista = []
        for s in SEMENTES:
            ag = acervo.agente(var, s, nivel_pesos)
            if ag is None:
                continue
            amb = AmbienteContinuo(ev) if getattr(ag, "politica", None) == "continua" else ev
            r, e = episodios(amb, lambda o: ag.agir(o, 0.0), SEEDS)
            lista.append((s, r, e))
        out[nome] = lista
    return out


def resumir(nome_cen, ev_ret_bh, blocos):
    print(f"\n=== TESTE (2023+) · {nome_cen} · {len(SEEDS)} episódios ===")
    bh = ev_ret_bh
    print(f"comprar e segurar: {bh.mean():+.2f}%")
    print(f"{'agente':>16} | {'sem.':>4} | {'média das sementes':>18} | {'desvio entre sem.':>17} | {'por semente':>34} | {'exp':>5} | ganha b&h")
    res = {"comprar e segurar": {"media": float(bh.mean()), "erro_padrao": float(bh.std() / np.sqrt(len(bh)))}}
    for nome, lista in blocos.items():
        if not lista:
            print(f"{nome:>16} | (sem pesos)"); continue
        m = np.array([r.mean() for _, r, _ in lista])
        ex = np.mean([e.mean() for _, _, e in lista])
        gb = np.mean([np.mean(r > bh) for _, r, _ in lista]) * 100
        dp = m.std(ddof=1) if len(m) > 1 else float("nan")
        por = " ".join(f"{x:+.1f}" for x in m)
        print(f"{nome:>16} | {len(m):>4} | {m.mean():+17.2f}% | {dp:16.2f}  | {por:>34} | {ex:5.2f} | {gb:5.0f}%")
        res[nome] = {"media": float(m.mean()), "desvio_sementes": None if len(m) < 2 else float(dp), "por_semente": [float(x) for x in m],
                     "exposicao": float(ex), "ganha_bh_pct": float(gb), "n_sementes": len(m)}
    return res


def grafico(res, caminho):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cen = list(res["cenarios"])
    fig, axs = plt.subplots(1, len(cen), figsize=(6.5 * len(cen), 5), squeeze=False)
    cores = {"A2C (3 ações)": "#e4572e", "PPO (3 ações)": "#2a9d8f", "A2C contínuo": "#f4a259", "PPO contínuo": "#8ab17d", "DQN": "#4c78a8"}
    for ax, c in zip(axs[0], cen):
        d = res["cenarios"][c]
        nomes = [k for k in d if k != "comprar e segurar" and "media" in d[k]]
        for i, k in enumerate(nomes):
            ax.bar(i, d[k]["media"], color=cores.get(k, "gray"), alpha=0.85)
            ax.scatter([i] * len(d[k]["por_semente"]), d[k]["por_semente"], color="black", s=18, zorder=3)
        ax.axhline(d["comprar e segurar"]["media"], color="gray", ls="--", label="comprar e segurar")
        ax.set_xticks(range(len(nomes))); ax.set_xticklabels([n.replace(" (", "\n(") for n in nomes], fontsize=8)
        ax.set_title(c, fontsize=10); ax.set_ylabel("retorno médio no teste (%)"); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    fig.suptitle("Teste final (2023+): barra = média das sementes, pontos = cada semente", fontsize=11)
    fig.tight_layout(); fig.savefig(caminho, dpi=130)


def main(pesos=None, csv=None, saida=None, forcar=False, listar=False, so_5x=False):
    saida = Path(saida) if saida else RAIZ / "resultados"; saida.mkdir(exist_ok=True)
    raizes = [Path(pesos)] if pesos else [RAIZ / "pesos", RAIZ / "resultados"]
    acervo = Acervo(raizes)
    niveis = (5.0,) if so_5x else (5.0, 1.0)
    obrigatorios = [(v, nv, s) for v in ("a2c_lr3", "ppo_disc") for nv in niveis for s in SEMENTES]
    if listar:
        print("Pesos finais encontrados em: " + ", ".join(str(r) for r in acervo.raizes))
        for (alg, nv, s), cam in sorted(acervo.achados.items()):
            print(f"  {alg:10s} {nv:g}x s{s}: " + " | ".join(str(c.relative_to(RAIZ)) if str(c).startswith(str(RAIZ)) else str(c) for c in cam))
        print("\nFaltando para o teste: " + (", ".join(f"{v}_{nv:g}x_s{s}" for v, nv, s in obrigatorios if not acervo.caminho(v, nv, s)) or "nada"))
        return
    trava = saida / "teste_final_pg.TRAVA"
    if trava.exists() and not forcar:
        print("A avaliação de teste de A2C/PPO JÁ foi feita (veja resultados/teste_final_pg.json). Repetir invalida o teste.")
        return
    faltando = [f"{v}_{nv:g}x_s{s}" for v, nv, s in obrigatorios if not acervo.caminho(v, nv, s)]
    if faltando and not forcar:
        print("Faltam pesos (o teste NÃO foi gasto, nada foi avaliado):\n  " + "\n  ".join(faltando))
        print(f"Procurei em: {', '.join(str(r) for r in acervo.raizes)}")
        print("Rode com --listar para ver o que foi encontrado, ou --so-5x se o 1× não foi treinado.")
        return
    repetidos = [(v, nv, s) for v, nv, s in obrigatorios if len(acervo.sem_copias(acervo.caminho(v, nv, s))) > 1]
    if repetidos:
        for v, nv, s in repetidos:
            print(f"pesos repetidos para {v} {nv:g}x s{s}: " + " | ".join(map(str, acervo.caminho(v, nv, s))))
        print("O teste NÃO foi gasto. Deixe só uma cópia de cada ou aponte a pasta certa com --pesos.")
        return
    res = {"data": str(date.today()), "episodios": len(SEEDS), "sementes_de_treino": list(SEMENTES), "cenarios": {}}
    ev5 = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="teste", mercado=cfg_nivel(5.0)), caminho=csv)
    ev1 = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="teste", mercado=cfg_nivel(1.0)), caminho=csv)
    plano = [("tendência 5× (pesos treinados no 5×)", ev5, 5.0), ("tendência 1× (pesos treinados no 1×)", ev1, 1.0),
             ("tendência 1× (pesos do 5×, sem retreinar)", ev1, 5.0)]
    if so_5x:
        plano = [("tendência 5× (pesos treinados no 5×)", ev5, 5.0), ("tendência 1× (pesos do 5×, sem retreinar)", ev1, 5.0)]
    for nome, ev, nv in plano:
        bh = episodios(ev, lambda o: 2, SEEDS)[0]
        res["cenarios"][nome] = resumir(nome, bh, avaliar(ev, nv, acervo))
    (saida / "teste_final_pg.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    grafico(res, saida / "teste_final_pg.png")
    trava.write_text("teste final de A2C/PPO já usado em " + res["data"], encoding="utf-8")
    print(f"\nSalvo em {saida / 'teste_final_pg.json'} e .png. Não rode de novo e não ajuste nada com base nisto.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pesos", default=None)
    p.add_argument("--csv", default=None)
    p.add_argument("--saida", default=None)
    p.add_argument("--listar", action="store_true", help="só mostra os pesos encontrados, sem avaliar (não gasta o teste)")
    p.add_argument("--so-5x", action="store_true", help="não exige pesos treinados no 1×")
    p.add_argument("--forcar", action="store_true", help="ignora a trava (NÃO use: invalida o teste)")
    a = p.parse_args()
    main(a.pesos, a.csv, a.saida, a.forcar, a.listar, a.so_5x)
