import json

import torch

from udicoin.agente.dqn import RedeQ
from udicoin.agente.exportar_agentes import exportar


def _pesos(tmp_path, nome, como_dict=False):
    rede = RedeQ(7, 3)
    arq = tmp_path / nome
    torch.save({"ator": rede.state_dict(), "critico": {}} if como_dict else rede.state_dict(), arq)
    return arq


def test_exporta_os_tres_agentes_e_pula_o_que_falta(tmp_path):
    arqs = {"dqn": _pesos(tmp_path, "dqn_5x_s0_final.pt"), "a2c": _pesos(tmp_path, "a2c_5x_s0_final.pt"),
            "ppo": _pesos(tmp_path, "ppo_disc_5x_s0_final_completo.pt", como_dict=True)}
    saida, pulados = exportar(arqs, 5.0, tmp_path / "agentes.js")
    assert pulados == []
    d = json.loads(saida.read_text(encoding="utf-8").split("window.AGENTES = ")[1].rstrip(";\n"))
    assert set(d) == {"dqn", "a2c", "ppo"}
    for a in d.values():
        assert [len(c["b"]) for c in a["camadas"]] == [64, 64, 3] and len(a["testes"]) == 12
    arqs["a2c"] = tmp_path / "nao_existe.pt"
    _, pulados = exportar(arqs, 5.0, tmp_path / "agentes2.js")
    assert pulados == ["a2c"]
