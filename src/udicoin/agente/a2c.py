"""A2C (Advantage Actor-Critic) com GAE.

    python -m udicoin.agente.a2c --nivel 5 --episodios 10000

Diferença para o DQN:
  DQN   aprende "quanto vale cada ação" (notas Q) e escolhe a maior.
  A2C   tem DUAS redes:
          ator    (7 -> 64 -> 64 -> 3)  devolve a PROBABILIDADE de cada ação; a política em si
          crítico (7 -> 64 -> 64 -> 1)  devolve V(s): "quão boa é esta situação, em média"

Vantagem  A = (o que realmente aconteceu) - V(s)
  A > 0: a ação foi melhor que o esperado -> aumenta a probabilidade dela
  A < 0: foi pior                         -> diminui

GAE(λ) calcula a vantagem misturando passos curtos (pouco ruído, mais viés) e longos (muito ruído, pouco viés):
  δ_t = r_t + γ·V(s_{t+1}) - V(s_t)       A_t = δ_t + γλ·δ_{t+1} + (γλ)²·δ_{t+2} + ...
  λ=0 -> só o próximo passo; λ=1 -> retorno completo.

Entropia: um bônus por manter a política "aberta", para ela não travar numa ação cedo demais.

É on-policy: usa cada experiência uma vez e joga fora (o DQN reaproveita da memória). Por isso costuma pedir mais episódios.
O ator tem as mesmas camadas do DQN (RedeQ), então o exportador para o site funciona igual.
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
from torch.distributions import Categorical

from udicoin.agente.dqn import RedeQ, medir_dqn
from udicoin.agente.experimentos_q import _bh
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv
from udicoin.market.price_model import ConfigMercado

RAIZ = Path(__file__).resolve().parents[3]


def calcular_gae(r, v, v_final, fim, gama, lam):
    """r, v, fim: tensores (T, N); v_final: (N,) valor após o último passo. Devolve (vantagens, retornos-alvo)."""
    T = r.shape[0]
    adv = torch.zeros_like(r)
    ultimo = torch.zeros_like(v_final)
    for t in reversed(range(T)):
        v_prox = v_final if t == T - 1 else v[t + 1]
        nao_fim = 1.0 - fim[t]
        delta = r[t] + gama * v_prox * nao_fim - v[t]
        ultimo = delta + gama * lam * nao_fim * ultimo
        adv[t] = ultimo
    return adv, adv + v


class AgenteA2C:
    def __init__(self, dim_obs: int = 7, n_acoes: int = 3, lr: float = 7e-4, dispositivo: str = "cpu", semente: int = 0) -> None:
        torch.manual_seed(semente)
        self.disp = torch.device(dispositivo)
        self.rede = RedeQ(dim_obs, n_acoes).to(self.disp)      # ator (nome 'rede' para o exportador/medir_dqn)
        self.critico = RedeQ(dim_obs, 1).to(self.disp)
        self.otim = torch.optim.Adam(list(self.rede.parameters()) + list(self.critico.parameters()), lr=lr)

    @torch.no_grad()
    def agir(self, obs, epsilon: float = 0.0, amostrar: bool = False) -> int:
        """epsilon existe só por compatibilidade com medir_dqn; na avaliação usa a ação mais provável."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.disp)
        logits = self.rede(x)
        if amostrar:
            return int(Categorical(logits=logits).sample())
        return int(torch.argmax(logits))


def treinar_a2c(et, ev, nivel=5, episodios=10_000, avaliar_a_cada=500, semente=0, n_envs=8, n_passos=32,
                gama=0.99, lam=0.95, lr=7e-4, coef_entropia=0.01, coef_valor=0.5, escala_recompensa=100.0,
                dispositivo="cpu", saida=None):
    saida = Path(saida) if saida else RAIZ / "pesos"
    saida.mkdir(parents=True, exist_ok=True)
    etiqueta = f"a2c_{nivel:g}x_s{semente}"
    seeds_val = range(1000, 1030)
    bh = float(np.mean([_bh(ev, s) for s in seeds_val]))
    ag = AgenteA2C(lr=lr, dispositivo=dispositivo, semente=semente)
    disp = ag.disp
    envs = [copy.deepcopy(et) for _ in range(n_envs)]
    contador = 0

    def novo(i):
        nonlocal contador
        contador += 1
        return envs[i].reset(seed=semente * 100_000 + contador)[0]

    obs = np.stack([novo(i) for i in range(n_envs)]).astype(np.float32)
    soma_ep = np.zeros(n_envs)
    recentes, linhas, feitos, proximo_aval, t0 = [], [], 0, avaliar_a_cada, time.time()
    print(f"A2C nível {nivel}x | comprar e segurar na validação: {bh:+.2f}% | dispositivo {dispositivo}")
    print(f"{'ep':>6} | {'treino(log, últ.50)':>19} | {'val%':>7} {'exp':>5} | {'régua':>7} | tempo")

    def avaliar(ep):
        val, exp = medir_dqn(ev, ag, seeds_val)
        linhas.append(dict(episodio=ep, treino_log=round(float(np.mean(recentes)) if recentes else 0.0, 4),
                           val_pct=round(val, 2), exposicao=round(exp, 3), comprar_segurar=round(bh, 2)))
        print(f"{ep:6d} | {(np.mean(recentes) if recentes else 0.0):+19.3f} | {val:+7.2f} {exp:5.2f} | {bh * exp:+7.2f} | {time.time() - t0:.0f}s", flush=True)

    while feitos < episodios:
        S, A, R, F = [], [], [], []
        for _ in range(n_passos):
            x = torch.as_tensor(obs, device=disp)
            with torch.no_grad():
                acao = Categorical(logits=ag.rede(x)).sample().cpu().numpy()
            novas, rs, fins = np.zeros_like(obs), np.zeros(n_envs, dtype=np.float32), np.zeros(n_envs, dtype=np.float32)
            for i, e in enumerate(envs):
                o2, r, _, fim, _ = e.step(int(acao[i]))
                rs[i] = r * escala_recompensa
                soma_ep[i] += r
                if fim:
                    fins[i] = 1.0
                    recentes = (recentes + [soma_ep[i]])[-50:]
                    soma_ep[i] = 0.0
                    feitos += 1
                    o2 = novo(i)
                novas[i] = o2
            S.append(obs); A.append(acao); R.append(rs); F.append(fins)
            obs = novas.astype(np.float32)
        S_t = torch.as_tensor(np.stack(S), device=disp)                    # (T,N,7)
        A_t = torch.as_tensor(np.stack(A), device=disp)                    # (T,N)
        R_t = torch.as_tensor(np.stack(R), device=disp)
        F_t = torch.as_tensor(np.stack(F), device=disp)
        v = ag.critico(S_t).squeeze(-1)                                    # (T,N)
        with torch.no_grad():
            v_final = ag.critico(torch.as_tensor(obs, device=disp)).squeeze(-1)
            adv, ret = calcular_gae(R_t, v.detach(), v_final, F_t, gama, lam)
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist = Categorical(logits=ag.rede(S_t))
        perda_pol = -(dist.log_prob(A_t) * adv_n).mean()
        perda_val = nn.functional.mse_loss(v, ret)
        entropia = dist.entropy().mean()
        perda = perda_pol + coef_valor * perda_val - coef_entropia * entropia
        ag.otim.zero_grad()
        perda.backward()
        nn.utils.clip_grad_norm_(list(ag.rede.parameters()) + list(ag.critico.parameters()), 0.5)
        ag.otim.step()
        if feitos >= proximo_aval:
            avaliar(feitos)
            proximo_aval += avaliar_a_cada
    if not linhas or linhas[-1]["episodio"] < feitos:
        avaliar(feitos)
    torch.save({"ator": ag.rede.state_dict(), "critico": ag.critico.state_dict()}, saida / f"{etiqueta}_final_completo.pt")
    torch.save(ag.rede.state_dict(), saida / f"{etiqueta}_final.pt")
    with open(saida / f"{etiqueta}_curva.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    print(f"\nFinal: validação {linhas[-1]['val_pct']:+.2f}%. Pesos e curva em {saida}")
    return ag, linhas


def main() -> None:
    p = argparse.ArgumentParser(description="Treina um A2C (com GAE) no udiCOIN")
    p.add_argument("--nivel", type=float, default=5)
    p.add_argument("--episodios", type=int, default=10_000)
    p.add_argument("--avaliar-a-cada", type=int, default=500)
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-passos", type=int, default=32)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--entropia", type=float, default=0.01)
    p.add_argument("--dispositivo", default="cpu", help="cpu ou cuda")
    a = p.parse_args()
    base = ConfigMercado()
    cfg = ConfigMercado(mu=tuple(x * a.nivel for x in base.mu))
    et = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="treino", mercado=cfg))
    ev = UdiCoinEnv.do_csv(ConfigAmbiente(divisao="validacao", mercado=cfg))
    treinar_a2c(et, ev, nivel=a.nivel, episodios=a.episodios, avaliar_a_cada=a.avaliar_a_cada, semente=a.semente,
                n_envs=a.n_envs, n_passos=a.n_passos, lam=a.lam, lr=a.lr, coef_entropia=a.entropia,
                dispositivo=a.dispositivo)


if __name__ == "__main__":
    main()
