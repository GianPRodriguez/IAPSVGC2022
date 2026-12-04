"""Calibración del BC en trick room y formas de elegir (protocolo §4.31, paso 1)."""
import os

import numpy as np
import pytest

from showdown.human_bc import tr_calib as T
from showdown.rl.constants import MEGA_BASE, SLOT_ACTION_N, SWITCH_BASE


@pytest.fixture(scope='module', autouse=True)
def _obs_memoria():
    mp = pytest.MonkeyPatch()
    mp.setenv('RL_OBS_SERIES_MEMORY', os.environ.get('RL_OBS_SERIES_MEMORY', '1'))
    yield
    mp.undo()


def test_formas_de_elegir():
    p = np.array([[0.5, 0.3, 0.15, 0.05, 0.0]])
    assert np.allclose(T.decode(p, 1.0, 1.0), p)
    assert np.allclose(T.decode(p, 0.0, 1.0), [[1, 0, 0, 0, 0]])
    q = T.decode(p, 0.5, 1.0)  # τ = 0,5: p² renormalizado
    assert np.allclose(q, p ** 2 / (p ** 2).sum()) and q[0, 4] == 0
    # top-p 0,8: 0,5 + 0,3 cubren 0,8 → solo las dos primeras
    assert np.allclose(T.decode(p, 1.0, 0.8), [[0.625, 0.375, 0, 0, 0]])
    # top-p 0,5: solo la primera (ya cubre 0,5)
    assert np.allclose(T.decode(p, 1.0, 0.5), [[1, 0, 0, 0, 0]])
    assert np.allclose(T.decode(np.array([[0.2, 0.5, 0.3]]), 1.0, 0.6), [[0, 0.625, 0.375]])


def test_gancho_del_conversor_y_movimientos():
    from test_human_bc_convert import REC

    from showdown.human_bc import convert as V
    from showdown.rl.context_diag import PROTECT_MOVES
    seen = []

    def hook(battle, s):
        seen.append((s.turn, T.move_ids(battle, 0, {'tailwind'}), T.move_ids(battle, 0, PROTECT_MOVES),
                     T.tr_active(battle)))
    res = V.convert_perspective(REC, 'p1', memory_records=[], on_turn=hook)
    assert len(seen) == sum(1 for s in res['samples'] if s.kind == 'turno') and seen[0][0] == 1
    t1, tw, pr, tr_on = seen[0]
    # Turno 1: Salamence (Protect, Tailwind, ...) en el hueco 0.
    assert list(np.flatnonzero(tw)) == [4, 5, 6, 7, MEGA_BASE + 4, MEGA_BASE + 5, MEGA_BASE + 6, MEGA_BASE + 7]
    assert list(np.flatnonzero(pr))[:4] == [0, 1, 2, 3] and not tr_on


def _row(cls='trick_room', split=2, turn=1, human_tr=True, tr_on=False):
    tr = np.zeros(SLOT_ACTION_N, dtype=bool)
    tr[0] = True
    m = np.zeros(SLOT_ACTION_N, dtype=bool)
    m[[0, 4, SWITCH_BASE]] = True
    y = np.zeros(SLOT_ACTION_N, dtype=bool)
    y[0 if human_tr else 4] = True
    pr = np.zeros(SLOT_ACTION_N, dtype=bool)
    pr[4] = True
    return {'m0': m, 'm1': m, 'y0': y, 'y1': np.zeros(SLOT_ACTION_N, dtype=bool), 'split': split, 'clase': cls,
            'turno': turn, 'tr0': tr, 'tr1': np.zeros(SLOT_ACTION_N, dtype=bool), 'pr0': pr,
            'pr1': np.zeros(SLOT_ACTION_N, dtype=bool), 'tr_on': tr_on}


def test_analisis():
    rows = [_row(human_tr=True), _row(human_tr=False, turn=3), _row(tr_on=True), _row(cls='clima')]
    p = np.zeros((4, SLOT_ACTION_N))
    p[:, 0], p[:, 4], p[:, SWITCH_BASE] = 0.2, 0.7, 0.1   # el BC: Trick Room 20 %, Protect 70 %, cambio 10 %
    res = T.analyze(rows, p, p.copy())
    tr = res['tr']['todas']
    assert tr['n'] == 2 and tr['humanos'] == 50.0          # TR activo y clima no cuentan
    assert abs(tr['τ = 1'] - 20.0) < 1e-9 and tr['τ = 0 (determinista)'] == 0.0
    assert abs(tr['top-p 0,7'] - 0.0) < 1e-9 and abs(tr['top-p 0,9'] - 100 * 0.2 / 0.9) < 1e-6
    assert res['tr']['turno 1']['n'] == 1 and abs(tr['p_bc_cuando_humano_tr'] - 20.0) < 1e-9
    h = res['habitos']
    assert h['n'] == 4 and abs(h['humanos']['protect'] - 25.0) < 1e-9   # 1 de 4 etiquetas es Protect (hueco 0)
    assert abs(h['τ = 1']['protect'] - 70.0) < 1e-9 and abs(h['τ = 1']['cambios'] - 10.0) < 1e-9
    assert h['τ = 0 (determinista)']['protect'] == 100.0
    # Cobertura: τ = 1 cubre todo; τ = 0 solo cuando el humano eligió la más probable (Protect: 1 de 4).
    assert h['τ = 1']['cobertura'] == 100.0 and h['τ = 0 (determinista)']['cobertura'] == 25.0
    assert h['top-p 0,9']['cobertura'] == 100.0 and h['top-p 0,7']['cobertura'] == 25.0
    assert 'Hábitos esperados' in T.report(res)
