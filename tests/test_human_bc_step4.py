"""Paso 4 del BC (protocolo §4.33): piKL con los puntajes del nivel 4."""
from types import SimpleNamespace

import numpy as np
import pytest

from showdown.human_bc import foe as F
from showdown.human_bc import step4_select as S
from showdown.rl.action_space import encode_slot_action


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ('HUMAN_BC_HABIT_BAND', 'HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P',
              'HUMAN_BC_PIKL_LAMBDA'):
        monkeypatch.delenv(k, raising=False)


def test_lambda_por_variable(monkeypatch):
    assert F.pikl_lambda() is None
    monkeypatch.setenv('HUMAN_BC_PIKL_LAMBDA', '10')
    assert F.pikl_lambda() == 10.0
    monkeypatch.setenv('HUMAN_BC_PIKL_LAMBDA', '0')
    with pytest.raises(ValueError):
        F.pikl_lambda()


def test_pesos_pikl():
    p = np.array([0.5, 0.3, 0.2])
    pi, ok = F.pikl_weights(p, [0.0, None, 30.0], 5.0)
    assert ok and abs(pi.sum() - 1) < 1e-9 and pi[2] > 0.9            # λ chico: casi el mejor puntaje
    pi, _ = F.pikl_weights(p, [0.0, None, 30.0], 1e6)
    assert np.allclose(pi, p, atol=1e-4)                               # λ → ∞: el BC
    neutral = (0.5 * 0 + 0.2 * 30) / 0.7                               # sin puntaje: media ponderada por p_BC
    pi, _ = F.pikl_weights(p, [0.0, None, 30.0], 10.0)
    w = p * np.exp((np.array([0.0, neutral, 30.0]) - 30.0) / 10.0)
    assert np.allclose(pi, w / w.sum())
    pi, ok = F.pikl_weights(p, [None, None, None], 5.0)
    assert not ok and np.allclose(pi, p)


def test_nucleo_conjunto():
    assert F.joint_nucleus([0.6, 0.3, 0.07, 0.03], 0.95) == {0, 1, 2}
    assert F.joint_nucleus([0.6, 0.3, 0.07, 0.03], 0.9) == {0, 1}
    assert F.joint_nucleus([1.0], 0.95) == {0}


def _battle():
    mv = lambda i: SimpleNamespace(id=i)  # noqa: E731
    return SimpleNamespace(available_moves=[[mv('tailwind'), mv('moonblast')], [mv('trickroom'), mv('protect')]],
                           active_pokemon=[object(), object()],
                           get_possible_showdown_targets=lambda move, mon: [0])


def _mv(i):
    return encode_slot_action(kind='move', move_index=i, target=0)


def test_q_por_par_y_por_hueco():
    b = _battle()
    at = lambda s: SimpleNamespace(move_slot=s, target=0)  # noqa: E731
    sw = encode_slot_action(kind='switch', switch_index=0)
    pairs = [(_mv(0), _mv(0)), (_mv(1), _mv(1)), (sw, _mv(0)),
             (encode_slot_action(kind='mega', move_index=0, target=0), _mv(0))]
    q = F.pikl_q(b, pairs, [(12.0, at(1), at(1)), (3.0, at(2), at(2)), (5.0, at(1), at(2))])
    assert q == [12.0, 3.0, None, 12.0]                                # el cambio no tiene puntaje; la mega no entra
    q = F.pikl_q(b, pairs, [(7.0, at(2), None)])                       # solo el hueco izquierdo tiene puntajes
    assert q == [None, 7.0, None, None]
    assert F.pikl_q(b, pairs, []) == [None] * 4


def _row(n=540, cov=0.95, banda=0.0, wr=70.0, plan=50.0):
    return {'n': n, 'cobertura': cov, 'banda': banda, 'wr_clave': wr, 'plan_media': plan}


def test_eleccion_de_lambda():
    rows = {'l5': _row(cov=0.80, wr=50), 'l10': _row(wr=65), 'l25': _row(wr=65.5, plan=60), 'l50': _row(wr=75)}
    assert S.choose(rows)[0] == 'l25'                                  # l5 sin cobertura; l10 y l25 empatan: más plan
    rows['l25']['banda'] = rows['l10']['banda'] = 2.0
    assert S.choose(rows)[0] == 'l50'
    rows['l50']['banda'] = 1.0
    k, why = S.choose(rows)
    assert k == 'l50' and 'cercano' in why
    for r in rows.values():
        r['cobertura'] = 0.5
    rows['l10']['cobertura'] = 0.7
    assert S.choose(rows)[0] == 'l10'
    assert S.choose({'l5': {'n': 0}})[0] is None


def test_resumen_de_contadores():
    from showdown.human_bc.phase_b_report import pikl_summary
    s = pikl_summary({'decisiones': 10, 'con_puntajes': 8, 'en_nucleo': 6})
    assert s['cobertura'] == 0.75
    assert pikl_summary({})['cobertura'] is None
