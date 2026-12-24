"""Informe del ladder (§4.58 B): denominadores, exclusiones y sin identidades."""
import importlib.util
import json
from pathlib import Path

import pytest

_s = importlib.util.spec_from_file_location('ladder_report', Path(__file__).parents[1] / 'scripts' / 'online' / 'ladder_report.py')
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)


def _row(res, wins, rival='hash_x', **kw):
    return {'resultado': res, 'partidas': [{'turnos': 5, 'ganó': w} for w in wins], 'victorias': wins.count(True),
            'derrotas': wins.count(False), 'rival': rival, 'clase_propia': 'clima', 'clase_rival': 'tailwind', **kw}


def test_wilson():
    p, lo, hi = R.wilson(45, 188)
    assert (p, lo, hi) == pytest.approx((23.9, 18.4, 30.5), abs=0.06) and R.wilson(0, 0) == (0, 0, 0)


def test_informe(tmp_path):
    for a in R.AGENTS:
        (tmp_path / a).mkdir()
        s = [_row('ganada', [False, True, True]), _row('perdida', [False, False]), _row('incompleta', [True]),
             _row('ganada', [True, True], contra_propia=True)]
        (tmp_path / a / 'series.jsonl').write_text('\n'.join(json.dumps(r) for r in s), encoding='utf-8')
    t = R.report(tmp_path)
    assert "| F' | 1/2 = 50.0 %" in t and '| Total | 4/8 = 50.0 %' in t   # sin incompletas ni contra cuentas propias
    assert '2-1: 4' in t and '0-2: 4' in t and 'hash_x' not in t
