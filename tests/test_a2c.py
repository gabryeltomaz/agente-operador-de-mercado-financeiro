import torch

from udicoin.agente.a2c import AgenteA2C, calcular_gae, treinar_a2c
from udicoin.env.trading_env import UdiCoinEnv


def _t(x):
    return torch.tensor(x, dtype=torch.float32)


def test_gae_lam1_gama1_e_soma_das_recompensas_menos_v():
    r = _t([[1.0], [2.0], [3.0]]); v = _t([[0.5], [0.5], [0.5]]); vf = _t([4.0]); fim = torch.zeros(3, 1)
    adv, ret = calcular_gae(r, v, vf, fim, 1.0, 1.0)
    assert torch.allclose(ret[:, 0], _t([10.0, 9.0, 7.0]))   # soma futura + V final


def test_gae_lam0_e_so_o_delta():
    r = _t([[1.0], [2.0]]); v = _t([[0.5], [1.0]]); vf = _t([3.0]); fim = torch.zeros(2, 1)
    adv, _ = calcular_gae(r, v, vf, fim, 0.9, 0.0)
    assert torch.allclose(adv[:, 0], _t([1.0 + 0.9 * 1.0 - 0.5, 2.0 + 0.9 * 3.0 - 1.0]))


def test_gae_corta_no_fim_do_episodio():
    r = _t([[1.0], [100.0]]); v = _t([[0.0], [0.0]]); vf = _t([50.0]); fim = _t([[1.0], [0.0]])
    adv, _ = calcular_gae(r, v, vf, fim, 1.0, 1.0)
    assert adv[0, 0].item() == 1.0                           # não enxerga o episódio seguinte


def test_agente_age_e_treino_pequeno_roda(periodos_sint, tmp_path):
    from udicoin.env.trading_env import ConfigAmbiente
    et = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="treino"))
    ev = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="validacao"))
    ag, linhas = treinar_a2c(et, ev, episodios=4, avaliar_a_cada=2, n_envs=2, n_passos=16, saida=tmp_path)
    assert ag.agir(et.reset(seed=1)[0]) in (0, 1, 2)
    assert (tmp_path / "a2c_5x_s0_final.pt").exists() and len(linhas) >= 1
