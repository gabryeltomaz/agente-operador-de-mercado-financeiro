"""Exporta os agentes treinados (DQN, A2C e PPO de 3 ações) para o site:

    python -m udicoin.agente.exportar_agentes

Gera web/data/agentes.js:  window.AGENTES = { dqn: {...}, a2c: {...}, ppo: {...} }
Cada agente leva os pesos, "vetores de teste" (entrada -> saídas calculadas aqui no PyTorch, para o JavaScript conferir
que faz a MESMA conta) e a curva de aprendizado. Agente sem arquivo de pesos é pulado (o site usa os que existirem).

Arquivos usados por padrão (semente 0, tendência 5×):
  DQN  pesos/dqn_5x_s0_final.pt
  A2C  resultados/comparacao/pesos/a2c_5x_s0_final.pt
  PPO  resultados/comparacao/pesos/ppo_disc_5x_s0_final_completo.pt     (a versão de 3 ações)
Mude com --dqn / --a2c / --ppo.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from udicoin.agente.dqn import RedeQ
from udicoin.env.features import NOMES, calcular_features
from udicoin.env.trading_env import ConfigAmbiente

RAIZ = Path(__file__).resolve().parents[3]
SAIDA = RAIZ / "web" / "data" / "agentes.js"

RECOMPENSA = "log do retorno diário do patrimônio, já descontando taxa e slippage"
COMUM = {"recompensa": RECOMPENSA, "periodo_treino": "2010–2019 (dólar real como âncora)", "dias_por_episodio": 252}
TREINO = {
    "dqn": {**COMUM, "algoritmo": "DQN (Deep Q-Network)", "gama": 0.99, "taxa_aprendizado": 0.001, "lote": 64,
            "memoria": 100_000, "rede_alvo_a_cada": 500, "epsilon_inicial": 1.0, "epsilon_final": 0.05},
    "a2c": {**COMUM, "algoritmo": "A2C (ator-crítico, com GAE λ=0,95)", "gama": 0.99, "taxa_aprendizado": 0.0007,
            "lote": "8 mercados em paralelo × 32 passos"},
    "ppo": {**COMUM, "algoritmo": "PPO, 3 ações (recorte 0,2; 4 épocas por lote)", "gama": 0.99, "taxa_aprendizado": 0.0003,
            "lote": "8 mercados em paralelo × 32 passos"},
}
PADROES = {
    "dqn": [RAIZ / "pesos" / "dqn_5x_s0_final.pt"],
    "a2c": [RAIZ / "resultados" / "comparacao" / "pesos" / "a2c_5x_s0_final.pt", RAIZ / "pesos" / "a2c_5x_s0_final.pt"],
    "ppo": [RAIZ / "resultados" / "comparacao" / "pesos" / "ppo_disc_5x_s0_final_completo.pt"],
}


def _arredonda(x, casas=6):
    return np.round(np.asarray(x, dtype=float), casas).tolist()


def carregar_rede(arquivo: Path) -> RedeQ:
    """Aceita o state_dict puro (DQN, A2C) ou o dicionário {'ator': ..., 'critico': ...} (PPO)."""
    ck = torch.load(arquivo, map_location="cpu")
    rede = RedeQ(7, 3)
    rede.load_state_dict(ck["ator"] if isinstance(ck, dict) and "ator" in ck else ck)
    return rede


def ler_curva(arquivo: Path) -> list[dict]:
    """Procura <prefixo>_curva.csv ao lado dos pesos (…_final.pt ou …_final_completo.pt)."""
    nome = arquivo.name
    for sufixo in ("_final_completo.pt", "_final.pt", "_melhor.pt"):
        if nome.endswith(sufixo):
            csv_ = arquivo.with_name(nome[: -len(sufixo)] + "_curva.csv")
            if csv_.exists():
                with open(csv_, newline="", encoding="utf-8") as f:
                    return [{k: float(v) for k, v in linha.items()} for linha in csv.DictReader(f)]
    return []


def montar(rede: RedeQ, algo: str, nivel: float, curva: list[dict], n_testes: int = 12, semente: int = 0) -> dict:
    from torch import nn

    lineares = [m for m in rede.camadas if isinstance(m, nn.Linear)]
    camadas = [{"W": _arredonda(m.weight.detach().numpy()), "b": _arredonda(m.bias.detach().numpy())} for m in lineares]
    rng = np.random.default_rng(semente)
    testes = []
    for _ in range(n_testes):
        closes = np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.008, 21))), 4)
        expo, lucro = float(rng.choice([0.0, 0.5, 1.0])), float(rng.normal(0, 0.03))
        obs = calcular_features(closes, expo, lucro)
        with torch.no_grad():
            saidas = rede(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        testes.append({"closes": closes.tolist(), "exposicao": expo, "lucro": round(lucro, 6),
                       "features": _arredonda(obs), "notas": _arredonda(saidas)})
    return {
        "nivel": nivel,
        "niveis": list(ConfigAmbiente().niveis),
        "nomes_features": list(NOMES),
        "camadas": camadas,
        "testes": testes,
        "treino": {**TREINO[algo], "episodios": int(max((c["episodio"] for c in curva), default=0)) or None},
        "curva": curva,
    }


def exportar(arquivos: dict[str, Path | None], nivel: float = 5.0, saida: Path = SAIDA) -> tuple[Path, list[str]]:
    dados, pulados = {}, []
    for algo in ("dqn", "a2c", "ppo"):
        arq = arquivos.get(algo)
        if arq is None or not Path(arq).exists():
            pulados.append(algo)
            continue
        arq = Path(arq)
        dados[algo] = montar(carregar_rede(arq), algo, nivel, ler_curva(arq))
    saida = Path(saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text("// GERADO por udicoin.agente.exportar_agentes — não edite.\nwindow.AGENTES = "
                     + json.dumps(dados, separators=(",", ":")) + ";\n", encoding="utf-8")
    return saida, pulados


def _achar(candidatos: list[Path]) -> Path | None:
    return next((c for c in candidatos if c.exists()), None)


def main() -> None:
    p = argparse.ArgumentParser(description="Exporta DQN, A2C e PPO para o site")
    p.add_argument("--nivel", type=float, default=5.0)
    for k in ("dqn", "a2c", "ppo"):
        p.add_argument(f"--{k}", default=None, help=f"arquivo .pt do {k.upper()} (padrão: {PADROES[k][0]})")
    p.add_argument("--saida", default=str(SAIDA))
    a = p.parse_args()
    arquivos = {k: (Path(getattr(a, k)) if getattr(a, k) else _achar(PADROES[k])) for k in ("dqn", "a2c", "ppo")}
    saida, pulados = exportar(arquivos, a.nivel, Path(a.saida))
    print("gerado:", saida)
    for k, v in arquivos.items():
        print(f"  {k.upper():3s} {'->' if k not in pulados else 'NÃO ENCONTRADO:'} {v if v else PADROES[k][0]}")
    if pulados:
        print("Agentes pulados (o site usa só os que existem):", ", ".join(x.upper() for x in pulados))


if __name__ == "__main__":
    main()
