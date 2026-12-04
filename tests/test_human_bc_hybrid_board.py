"""Baseline 5 híbrido (protocolo §4.34): chequeos alineados con el tablero y elección."""
import pytest

from showdown.human_bc import hybrid_board_select as H


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch, tmp_path):
    import json
    for k in ('HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P', 'HUMAN_BC_PIKL_LAMBDA'):
        monkeypatch.delenv(k, raising=False)
    band = tmp_path / 'banda.json'
    band.write_text(json.dumps({'protect': [11.31, 16.69], 'cambios': [10.17, 16.49], 'fuente': 'prueba'}))
    monkeypatch.setenv('HUMAN_BC_HABIT_BAND', str(band))


REF = {'n': 540, 'wr_clave': 70.0, 'wr_tailwind': 80.0, 'protect': 10.7, 'cambios': 3.4,
       'plan_clima': 100.0, 'plan_trick_room': 55.0, 'plan_tailwind': 40.0, 'plan_media': 65.0}


def _r(**kw):
    base = {'n': 540, 'wr_clave': 72.0, 'wr_tailwind': 82.0, 'protect': 14.0, 'cambios': 11.0,
            'plan_clima': 100.0, 'plan_trick_room': 60.0, 'plan_tailwind': 45.0}
    base.update(kw)
    base['plan_media'] = (base['plan_clima'] + base['plan_trick_room'] + base['plan_tailwind']) / 3
    return base


def test_chequeos():
    c = H.checks(_r(), REF)
    assert len(c) == 6 and c['banda'] and all(c[f'plan {k}'] for k in ('clima', 'trick_room', 'tailwind'))
    assert not c['PPO v4 < nivel 4 (clima + TR)'] and not c['PPO v4 < nivel 4 (tailwind)']
    c = H.checks(_r(cambios=9.5, plan_tailwind=37.0, wr_clave=65.0, wr_tailwind=79.0), REF)
    assert not c['banda'] and not c['plan tailwind'] and c['PPO v4 < nivel 4 (clima + TR)'] and c['PPO v4 < nivel 4 (tailwind)']


def test_eleccion_por_chequeos_y_desempates():
    rows = {'a': _r(wr_clave=65.0),                       # 5 de 6
            'b': _r(wr_clave=60.0, cambios=9.0),          # 4 de 6, menor victoria: no basta
            'c': _r(wr_clave=65.5, plan_tailwind=60.0),   # 5 de 6, empata con a a ≤ 1 pt y tiene más plan
            'd': {'n': 0}}
    assert H.choose(rows, REF) == 'c'
    rows['c']['wr_clave'] = 66.5
    assert H.choose(rows, REF) == 'a'
    assert H.choose({'d': {'n': 0}}, REF) is None


def test_candidatos_preregistrados():
    names = [c[0] for c in H.CANDIDATES]
    assert names == ['k_tr_bc', 'k_tr_arq', 'k_plan_bc', 'k_plan_arq', 'htr_arq']
    assert all(c[1] == 'm3' and c[3] == '0.95' for c in H.CANDIDATES[:4])
    assert H.CANDIDATES[4][1:] == ('m0', '0', '1', 'tr', 'arq')
