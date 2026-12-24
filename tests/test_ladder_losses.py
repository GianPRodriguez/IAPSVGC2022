"""Lector de repeticiones del ladder: cambios voluntarios, Protect, daño y primer KO."""
import importlib.util
from pathlib import Path

import pytest

_s = importlib.util.spec_from_file_location('ladder_losses', Path(__file__).parents[1] / 'scripts' / 'online' / 'ladder_losses.py')
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)

LOG = """|player|p1|Rival Uno|1|
|player|p2|Mi Cuenta|2|
|switch|p1a: A|A, L50|100/100
|switch|p1b: B|B, L50|100/100
|switch|p2a: X|X, L50|200/200
|switch|p2b: Y|Y, L50|100/100
|turn|1
|switch|p1a: C|C, L50|100/100
|move|p1b: B|Protect|p1b: B
|-singleturn|p1b: B|Protect
|move|p2a: X|Tackle|p1b: B
|-activate|p1b: B|move: Protect
|move|p2b: Y|Parting Shot|p1a: C
|switch|p2b: Z|Z, L50|100/100
|upkeep
|turn|2
|move|p1a: C|Quake|p2a: X
|-supereffective|p2a: X|1
|-damage|p2a: X|0 fnt
|faint|p2a: X
|upkeep
|switch|p2a: W|W, L50|100/100
|turn|3
|win|Rival Uno"""


def test_lectura():
    g = R.parse(LOG, 'micuenta')
    assert g['gano'] is False and g['ko1'] == 'propio' and g['turnos'] == 3
    assert g['rival']['cambios'] == 1 and 'cambios' not in g['yo']      # ni el pivote ni el relevo cuentan
    assert g['yo']['en_protect'] == 1 and g['rival']['protect'] == 1
    assert g['rival']['dano'] == pytest.approx(1.0) and g['rival']['superef'] == 1 and g['yo']['caidos'] == 1
    assert g['vida_t3'] == (3, 4)


def test_cuenta_ajena():
    assert R.parse(LOG, 'otra') is None
