"""Criterio de cambio claramente mejor y lectura de repeticiones del ladder (análisis de §5.61)."""
import sys
from pathlib import Path

import numpy as np

from showdown.human_bc import switch_value as V

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'online'))
import ladder_switches as L  # noqa: E402
import ladder_switches_report as R  # noqa: E402


def _obs(n=1):
    o = np.zeros((n, 6401), np.float32)
    for b in (0, 1, 2, 3, 4, 5):
        o[:, b * V.MON + V.DYN] = 1
    return o


def _set(o, i, foe, kind, v):
    o[:, V.PAIRS + kind * 24 + i * 6 + foe] = v if kind == 2 else v / 2


def _masks(bench=(0, 1)):
    m = np.zeros((1, 40))
    m[:, [V.SWITCH + b for b in bench]] = 1
    return m


def test_posiciones_de_la_observacion():
    from showdown.rl import constants as C
    from showdown.rl.observation import _UIDX, obs_layout
    lay = obs_layout(True)
    assert (V.PAIRS, V.FIELD, V.MOVES) == (lay['pairs'][0], lay['field'][0], lay['our_moves'][0])
    assert (V.MON, V.DYN, V.SWITCH, V.N_SWITCH) == (lay['our_1'][0], C.OTS_MON_DIM, C.SWITCH_BASE, C.N_SWITCH_SLOTS)
    assert V.MOVE_DIM == C.MOVE_SLOT_DIM and 24 + _UIDX['protect'] == 24 and C.MEGA_BASE == 16


def test_cambio_claro():
    o = _obs()
    _set(o, 0, 1, 1, 1.2)            # el rival b debilita a nuestro a
    _set(o, 2, 1, 1, 0.3)            # la banca 0 aguanta
    _set(o, 2, 0, 0, 0.5)            # y pega
    a, b = V.options(o, _masks(), _masks())
    assert a['peligro'][0] and a['claro'][0] and a['amplio'][0] and not b['peligro'][0]
    assert not V.options(o, _masks((1,)), _masks())[0]['claro'][0]         # ese Pokémon no puede entrar
    assert not V.options(o, _masks(()), _masks())[0]['puede'][0]
    p = o.copy()
    _set(p, 0, 1, 0, 1.0)
    _set(p, 0, 1, 2, 1.0)                                                  # lo debilita antes: no hay peligro
    assert not V.options(p, _masks(), _masks())[0]['peligro'][0]
    p = o.copy()
    p[:, 2 * V.MON + V.DYN + 2] = 1                                        # la banca 0 está debilitada
    assert not V.options(p, _masks(), _masks())[0]['claro'][0]
    q = _obs()
    _set(q, 0, 0, 1, 0.6)
    _set(q, 0, 1, 1, 0.6)
    r = V.options(q, _masks(), _masks())[0]
    assert r['doble'][0] and not r['peligro'][0]


def test_accion():
    y = np.zeros((4, 40))
    y[0, 33] = y[1, 4] = y[2, 0] = 1
    o = np.zeros((4, 6401), np.float32)
    o[:, V.MOVES + 1 * V.MOVE_DIM + 24] = 1                                # el movimiento 1 del hueco a es Protect
    assert list(V.action(y, o, 0, 24)) == [1, 2, 0, 3]


def test_hoja_del_rival_se_completa():
    from collections import Counter
    log = ['|poke|p2|Floette-Eternal, L50, F|', '|switch|p2a: Flor|Floette-Eternal, L50, F|100/100', '|move|p2a: Flor|Moonblast|p1a: X',
           '|move|p2a: Flor|Copiado|p1a: X|[from]move: Otro', '|-heal|p2a: Flor|100/100|[from] item: Leftovers']
    d = L.shown([{'log': log, 'op': 'p2'}])['Floette-Eternal']
    assert d['moves'] == ['Moonblast'] and d['item'] == 'Leftovers' and d['nick'] == 'Flor'
    lib = {'floetteeternal': [{'item': 'X', 'ability': 'A', 'nature': 'Timid', 'moves': ['Psychic', 'Protect'], 'n': 9},
                              {'item': 'Leftovers', 'ability': 'B', 'nature': 'Calm', 'moves': ['Moonblast', 'Protect', 'Calm Mind', 'Wish'], 'n': 1}]}
    s = L.fill('Floette-Eternal', d, lib, Counter())
    assert s['ability'] == 'B' and s['moves'] == ['Moonblast', 'Protect', 'Calm Mind', 'Wish']
    assert L.packed('p2', [s]).startswith('|showteam|p2|Flor|Floette-Eternal|leftovers|b|moonblast,protect,calmmind,wish|Calm|')


def test_proporcion_por_grupo():
    t = R.boot(np.array([1, 0, 1, 1.]), np.ones(4), np.array([1, 1, 2, 3]))
    assert t[0] == 75 and t[1] <= 75 <= t[2]
