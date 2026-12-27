"""Examen del ladder y aperturas: clases de acción, tasas e intervalos, parejas repetidas y concentración de la vista previa."""
import sys
from pathlib import Path

import numpy as np

from showdown.human_bc import switch_value as V

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'online'))
import ladder_exam as E  # noqa: E402
import ladder_openings as O  # noqa: E402
import ladder_switches as LS  # noqa: E402


def _obs():
    o = np.zeros((1, 6401), np.float32)
    for b in range(6):
        o[:, b * V.MON + V.DYN] = 1
    m = o[:, V.MOVES:V.MOVES + 8 * V.MOVE_DIM].reshape(1, 2, 4, V.MOVE_DIM)
    m[0, 0, 0, 52] = 1               # ataque de un objetivo: al rival a no le hace nada
    m[0, 0, 0, 66] = 1
    m[0, 0, 1, E.U['protect']] = 1
    m[0, 0, 2, 52] = 1               # ataque en área con efecto en los dos
    m[0, 0, 2, 57 + E._spread()[0]] = 1
    m[0, 0, 2, 65:67] = 1
    o[:, V.MOVES:V.MOVES + 8 * V.MOVE_DIM] = m.reshape(1, -1)
    return o


def test_clases_de_accion():
    k = E.actions(_obs())
    assert k['ataca_a'][0, 0, 0] and k['nulo'][0, 0, 0] and k['ataca_b'][0, 0, 1] and not k['nulo'][0, 0, 1]
    assert k['ataca_a'][0, 0, 16] and k['protect'][0, 0, 4:8].all() and not k['protect'][0, 0, :4].any()
    assert k['area'][0, 0, 8] and not k['ataca_a'][0, 0, 8] and not k['nulo'][0, 0, 8]
    assert k['cambio'][0, 0, V.SWITCH] and not k['cambio'][0, 0, 36]


def test_tasas_e_intervalo():
    y = np.zeros((1, 2, 40))
    y[0, 0, [32, 33]] = 1
    q = E.one_hot(y)
    assert q[0, 0, 32] == .5 and q[0, 1].sum() == 0
    m, lo, hi, n = E.ci(np.array([1., 0, 1, 0]), np.ones(4), np.array([0, 0, 1, 1]))
    assert (m, lo, hi, n) == (50, 50, 50, 4)
    assert E.ci(np.zeros(2), np.zeros(2), np.arange(2))[3] == 0


def _game(n, gana, mine, foe):
    log = [f'|switch|p1{h}: x|{s}, L50|100/100' for h, s in zip('ab', mine)] + [f'|switch|p2{h}: x|{s}, L50|100/100' for h, s in zip('ab', foe)]
    return {'nserie': 0, 'partida': n, 'gana': gana, 'yo': 'p1', 'op': 'p2', 'log': log + ['|turn|1', '|move|p2b: x|Protect|p2b: x']}


def test_repite_pareja():
    g = [_game(1, False, ('Pikachu', 'Eevee'), ('Snorlax', 'Gengar')), _game(2, True, ('Eevee', 'Pikachu'), ('Snorlax', 'Eevee')),
         _game(3, True, ('Pikachu', 'Gengar'), ('Snorlax', 'Eevee'))]
    r = O.repeats(g)
    assert r['yo'] == {'perder': 1, 'perder_repite': 1, 'ganar': 1, 'ganar_repite': 0}
    assert r['op'] == {'ganar': 1, 'ganar_repite': 0, 'perder': 1, 'perder_repite': 1}
    assert E.events(g[:1])[(0, 1, 1)] == {'yo': set(), 'op': {1}}


def test_concentracion_vista_previa():
    d = O.spread_of(np.array([.5, .5, 0]), [(0, 1, 2, 3), (1, 0, 4, 5), (2, 3, 4, 5)], [4])
    assert d['pareja más probable'] == 1 and abs(d['formaciones efectivas'] - 2) < 1e-9
    assert d['P(lleva al que pone TR)'] == .5 and d['P(abre con él)'] == 0


def test_reparto_propio():
    assert LS.spread('32 HP / 2 Def / 32 Spe') == {'hp': 32, 'atk': 0, 'def': 2, 'spa': 0, 'spd': 0, 'spe': 32}
