import pytest

from udicoin.agente.ppo import AgentePPO, AmbienteContinuo, treinar_ppo
from udicoin.env.trading_env import ConfigAmbiente, UdiCoinEnv


def test_step_continuo_equivale_ao_discreto(periodos_sint):
    a = UdiCoinEnv(periodos_sint); b = UdiCoinEnv(periodos_sint)
    a.reset(seed=3); b.reset(seed=3)
    for acao in (2, 1, 0, 2):
        ra = a.step(acao)[1]; rb = b.step_continuo(a.cfg.niveis[acao])[1]
        assert ra == pytest.approx(rb)


def test_step_continuo_rejeita_fora_de_0_1(periodos_sint):
    e = UdiCoinEnv(periodos_sint); e.reset(seed=1)
    with pytest.raises(ValueError):
        e.step_continuo(1.2)


def test_ppo_treino_pequeno_roda(periodos_sint, tmp_path):
    et = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="treino"))
    ev = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="validacao"))
    ag, linhas = treinar_ppo(et, ev, episodios=4, avaliar_a_cada=2, n_envs=2, n_passos=16, saida=tmp_path)
    assert 0.0 <= ag.agir(et.reset(seed=1)[0]) <= 1.0 and len(linhas) >= 1


@pytest.mark.parametrize("pol,atu", [("discreta", "a2c"), ("discreta", "ppo"), ("continua", "a2c")])
def test_variantes_do_2x2_rodam(periodos_sint, tmp_path, pol, atu):
    from udicoin.agente.ppo import treinar_pg
    et = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="treino"))
    ev = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="validacao"))
    ag, linhas = treinar_pg(et, ev, episodios=3, avaliar_a_cada=2, n_envs=2, n_passos=16, politica=pol,
                            atualizacao=atu, etiqueta_base="t", saida=tmp_path)
    assert len(linhas) >= 1 and (tmp_path / "t_5x_s0_final_completo.pt").exists()


def test_oraculo_usa_8_entradas(periodos_sint, tmp_path):
    from udicoin.agente.ppo import treinar_pg
    cfg = ConfigAmbiente(divisao="treino", trapaceiro=True)
    et = UdiCoinEnv(periodos_sint, cfg)
    ev = UdiCoinEnv(periodos_sint, ConfigAmbiente(divisao="validacao", trapaceiro=True))
    assert et.dim_obs == 8
    ag, linhas = treinar_pg(et, ev, episodios=3, avaliar_a_cada=2, n_envs=2, n_passos=16, politica="discreta",
                            atualizacao="a2c", etiqueta_base="o", saida=tmp_path)
    assert next(ag.rede.parameters()).shape[1] == 8


def test_oraculo_de_regime_tem_10_entradas_one_hot(periodos_sint):
    e = UdiCoinEnv(periodos_sint, ConfigAmbiente(oraculo_regime=True))
    obs, _ = e.reset(seed=2)
    assert e.dim_obs == 10 and obs[-3:].sum() == 1.0
    assert set(obs[-3:].tolist()) <= {0.0, 1.0}


def test_conjuntos_de_entradas_tem_o_tamanho_certo(periodos_sint):
    from udicoin.env.features import CONJUNTOS
    for nome, cols in CONJUNTOS.items():
        e = UdiCoinEnv(periodos_sint, ConfigAmbiente(conjunto=nome, aquecimento=60))
        obs, _ = e.reset(seed=1)
        assert e.dim_obs == len(cols) == len(obs), nome
        assert abs(obs).max() <= 3.0 + 1e-6


def test_conjunto_base_reproduz_as_7_de_sempre(periodos_sint):
    import numpy as np
    a = UdiCoinEnv(periodos_sint, ConfigAmbiente(conjunto="base", aquecimento=60))
    b = UdiCoinEnv(periodos_sint, ConfigAmbiente(conjunto="conta_ret20", aquecimento=60))
    oa, _ = a.reset(seed=4); ob, _ = b.reset(seed=4)
    assert len(oa) == 7 and np.allclose(ob, [oa[5], oa[6], oa[2]])
