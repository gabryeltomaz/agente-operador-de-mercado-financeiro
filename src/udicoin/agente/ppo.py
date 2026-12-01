"""PPO (Proximal Policy Optimization) com exposição CONTÍNUA.

    python -m udicoin.agente.ppo --nivel 5 --episodios 3000

Diferenças para o A2C (a2c.py):
  1. Ação contínua: em vez de escolher 0%, 50% ou 100%, o ator devolve os dois parâmetros (α, β) de uma
     distribuição Beta em [0, 1]; a exposição do dia é sorteada dela. Na avaliação usa a média α/(α+β).
  2. O "freio" do PPO: guarda o log π da política que gerou os dados (π_velha) e usa
         razão = π_nova(a|s) / π_velha(a|s)
         perda_ator = -min( razão·A , clip(razão, 1-ε, 1+ε)·A )
     Se a política já mudou demais (razão fora da faixa), aquele exemplo para de empurrar.
  3. Por causa do freio, o mesmo lote é reaproveitado por várias épocas de mini-lotes.

O resto é igual ao A2C: crítico V(s), vantagem por GAE(λ), 8 mercados em paralelo, bônus de entropia.
"""
from __future__ import annotations

import argparse
import copy
import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical

from udicoin.agente.a2c import calcular_gae
from udicoin.agente.dqn import RedeQ, medir_dqn
from udicoin.agente.experimentos_q import _bh
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv
from udicoin.market.price_model import ConfigMercado

RAIZ = Path(__file__).resolve().parents[3]
EPS = 1e-4


class AmbienteContinuo:
    """Embrulha o ambiente para que step(a) receba a exposição (0..1). Assim medir_dqn/episodios funcionam."""

    def __init__(self, env) -> None:
        self.env = env

    def __getattr__(self, nome):
        return getattr(self.env, nome)

    def step(self, a):
        return self.env.step_continuo(float(a))


def _beta(saida: torch.Tensor) -> Beta:
    # softplus + 1 deixa α, β ≥ 1: a distribuição tem um pico só (sem "U")
    ab = nn.functional.softplus(saida) + 1.0
    return Beta(ab[..., 0], ab[..., 1])


class AgentePG:
    """Ator-crítico de gradiente de política. `politica`: 'continua' (Beta, 2 saídas) ou 'discreta' (3 ações)."""

    def __init__(self, politica: str = "continua", dim_obs: int = 7, lr: float = 3e-4,
                 dispositivo: str = "cpu", semente: int = 0) -> None:
        torch.manual_seed(semente)
        self.politica = politica
        self.disp = torch.device(dispositivo)
        self.rede = RedeQ(dim_obs, 2 if politica == "continua" else 3).to(self.disp)   # ator
        self.critico = RedeQ(dim_obs, 1).to(self.disp)
        self.otim = torch.optim.Adam(list(self.rede.parameters()) + list(self.critico.parameters()), lr=lr)

    def dist(self, saida: torch.Tensor):
        return _beta(saida) if self.politica == "continua" else Categorical(logits=saida)

    @torch.no_grad()
    def agir(self, obs, epsilon: float = 0.0, amostrar: bool = False):
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.disp)
        d = self.dist(self.rede(x))
        if self.politica == "continua":
            return float(d.sample()) if amostrar else float(d.mean)
        return int(d.sample()) if amostrar else int(torch.argmax(d.logits))


class AgentePPO(AgentePG):
    def __init__(self, dim_obs: int = 7, lr: float = 3e-4, dispositivo: str = "cpu", semente: int = 0) -> None:
        super().__init__("continua", dim_obs, lr, dispositivo, semente)


def treinar_pg(et, ev, nivel=5, episodios=3000, avaliar_a_cada=250, semente=0, politica="continua",
               atualizacao="ppo", etiqueta_base="ppo", n_envs=8, n_passos=32, gama=0.99, lam=0.95, lr=3e-4,
               clip=0.2, epocas=4, n_minilotes=4, alvo_kl=0.03, coef_entropia=None, coef_valor=0.5,
               escala_recompensa=100.0, dispositivo="cpu", saida=None):
    """Treino genérico. politica: 'continua'|'discreta'. atualizacao: 'ppo' (recorte + várias épocas) ou
    'a2c' (1 época, 1 lote, sem recorte, sem parada por KL)."""
    assert politica in ("continua", "discreta") and atualizacao in ("ppo", "a2c")
    continua = politica == "continua"
    if coef_entropia is None:
        coef_entropia = 0.003 if continua else 0.01
    if atualizacao == "a2c":
        epocas, n_minilotes, clip, alvo_kl = 1, 1, None, None
    saida = Path(saida) if saida else RAIZ / "pesos"
    saida.mkdir(parents=True, exist_ok=True)
    etiqueta = f"{etiqueta_base}_{nivel:g}x_s{semente}"
    seeds_val = range(1000, 1030)
    bh = float(np.mean([_bh(ev, s) for s in seeds_val]))
    evc = AmbienteContinuo(ev) if continua else ev
    ag = AgentePG(politica, dim_obs=et.dim_obs, lr=lr, dispositivo=dispositivo, semente=semente)
    disp = ag.disp
    rng = np.random.default_rng(semente)
    envs = [copy.deepcopy(et) for _ in range(n_envs)]
    contador = 0

    def novo(i):
        nonlocal contador
        contador += 1
        return envs[i].reset(seed=semente * 100_000 + contador)[0]

    obs = np.stack([novo(i) for i in range(n_envs)]).astype(np.float32)
    soma_ep = np.zeros(n_envs)
    recentes, linhas, feitos, proximo_aval, t0 = [], [], 0, avaliar_a_cada, time.time()
    print(f"{etiqueta_base} ({politica}, atualização {atualizacao}) nível {nivel}x | comprar e segurar na validação: {bh:+.2f}% | {dispositivo}")
    print(f"{'ep':>6} | {'treino(log, últ.50)':>19} | {'val%':>7} {'exp':>5} | {'régua':>7} | tempo")

    def avaliar(ep):
        val, exp = medir_dqn(evc, ag, seeds_val)
        linhas.append(dict(episodio=ep, treino_log=round(float(np.mean(recentes)) if recentes else 0.0, 4),
                           val_pct=round(val, 2), exposicao=round(exp, 3), comprar_segurar=round(bh, 2)))
        print(f"{ep:6d} | {(np.mean(recentes) if recentes else 0.0):+19.3f} | {val:+7.2f} {exp:5.2f} | {bh * exp:+7.2f} | {time.time() - t0:.0f}s", flush=True)

    while feitos < episodios:
        S, A, R, F, LP = [], [], [], [], []
        for _ in range(n_passos):
            x = torch.as_tensor(obs, device=disp)
            with torch.no_grad():
                d = ag.dist(ag.rede(x))
                a = d.sample()
                if continua:
                    a = a.clamp(EPS, 1 - EPS)
                lp = d.log_prob(a)
            a_np = a.cpu().numpy()
            novas, rs, fins = np.zeros_like(obs), np.zeros(n_envs, dtype=np.float32), np.zeros(n_envs, dtype=np.float32)
            for i, e in enumerate(envs):
                o2, r, _, fim, _ = e.step_continuo(float(a_np[i])) if continua else e.step(int(a_np[i]))
                rs[i] = r * escala_recompensa
                soma_ep[i] += r
                if fim:
                    fins[i] = 1.0
                    recentes = (recentes + [soma_ep[i]])[-50:]
                    soma_ep[i] = 0.0
                    feitos += 1
                    o2 = novo(i)
                novas[i] = o2
            S.append(obs); A.append(a_np); R.append(rs); F.append(fins); LP.append(lp.cpu().numpy())
            obs = novas.astype(np.float32)
        S_t = torch.as_tensor(np.stack(S), device=disp)                     # (T,N,7)
        A_t = torch.as_tensor(np.stack(A), device=disp)                     # (T,N)
        LP_t = torch.as_tensor(np.stack(LP), device=disp)                   # log π_velha
        R_t = torch.as_tensor(np.stack(R), device=disp)
        F_t = torch.as_tensor(np.stack(F), device=disp)
        with torch.no_grad():
            v_velho = ag.critico(S_t).squeeze(-1)
            v_final = ag.critico(torch.as_tensor(obs, device=disp)).squeeze(-1)
            adv, ret = calcular_gae(R_t, v_velho, v_final, F_t, gama, lam)
        n = S_t.shape[0] * S_t.shape[1]
        Sf, Af, LPf, advf, retf = S_t.reshape(n, -1), A_t.reshape(n), LP_t.reshape(n), adv.reshape(n), ret.reshape(n)
        parar = False
        for _ in range(epocas):
            idx = torch.as_tensor(rng.permutation(n), device=disp)
            for mb in idx.chunk(n_minilotes):
                d = ag.dist(ag.rede(Sf[mb]))
                lp_novo = d.log_prob(Af[mb])
                a_mb = advf[mb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                if clip is None:                                  # A2C: gradiente de política puro
                    perda_pol = -(lp_novo * a_mb).mean()
                else:                                             # PPO: razão com recorte
                    razao = torch.exp(lp_novo - LPf[mb])
                    perda_pol = -torch.min(razao * a_mb, torch.clamp(razao, 1 - clip, 1 + clip) * a_mb).mean()
                perda_val = nn.functional.mse_loss(ag.critico(Sf[mb]).squeeze(-1), retf[mb])
                perda = perda_pol + coef_valor * perda_val - coef_entropia * d.entropy().mean()
                ag.otim.zero_grad()
                perda.backward()
                nn.utils.clip_grad_norm_(list(ag.rede.parameters()) + list(ag.critico.parameters()), 0.5)
                ag.otim.step()
                if alvo_kl is not None:
                    with torch.no_grad():
                        kl = (LPf[mb] - lp_novo).mean().item()
                    if kl > alvo_kl:      # a política já andou demais neste lote: para
                        parar = True
                        break
            if parar:
                break
        if feitos >= proximo_aval:
            avaliar(feitos)
            proximo_aval += avaliar_a_cada
    if not linhas or linhas[-1]["episodio"] < feitos:
        avaliar(feitos)
    torch.save({"ator": ag.rede.state_dict(), "critico": ag.critico.state_dict(), "politica": politica},
               saida / f"{etiqueta}_final_completo.pt")
    with open(saida / f"{etiqueta}_curva.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    print(f"\nFinal: validação {linhas[-1]['val_pct']:+.2f}%. Pesos e curva em {saida}")
    return ag, linhas


def treinar_ppo(et, ev, **kw):
    """PPO com exposição contínua (a versão original)."""
    return treinar_pg(et, ev, politica="continua", atualizacao="ppo", etiqueta_base="ppo", **kw)


def main() -> None:
    p = argparse.ArgumentParser(description="Treina um PPO com exposição contínua no udiCOIN")
    p.add_argument("--nivel", type=float, default=5)
    p.add_argument("--episodios", type=int, default=3000)
    p.add_argument("--avaliar-a-cada", type=int, default=250)
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-passos", type=int, default=32)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epocas", type=int, default=4)
    p.add_argument("--entropia", type=float, default=0.003)
    p.add_argument("--dispositivo", default="cpu")
    a = p.parse_args()
    base = ConfigMercado()
    cfg = ConfigMercado(mu=tuple(x * a.nivel for x in base.mu))
    et = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="treino", mercado=cfg))
    ev = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="validacao", mercado=cfg))
    treinar_ppo(et, ev, nivel=a.nivel, episodios=a.episodios, avaliar_a_cada=a.avaliar_a_cada, semente=a.semente,
                n_envs=a.n_envs, n_passos=a.n_passos, lam=a.lam, lr=a.lr, clip=a.clip, epocas=a.epocas,
                coef_entropia=a.entropia, dispositivo=a.dispositivo)


if __name__ == "__main__":
    main()
