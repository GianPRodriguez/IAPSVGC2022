"""§4.40 (BC8): informe con datos sintéticos."""
import json

import pytest

from showdown.human_bc import bc8_report as R
from showdown.human_bc.bc7_report import CLASSES, SEEDS, UNSEEN
from tests.test_bc6_ab import SUN


def _diag(p, games):
    p.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def test_bc8_report(tmp_path, monkeypatch):
    monkeypatch.setattr(R.AB, 'sheet_setters', lambda team, cls: {'torkoal'})
    diag, rep = tmp_path / 'diag', tmp_path / 'replays'
    diag.mkdir()
    rep.mkdir()
    for s in SEEDS:
        for c in CLASSES:
            base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in UNSEEN for g in range(60)]
            better = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base]  # 3 de 4
            for arm, gs in (('C5', base), ('BC5', base), ('BC6T', better), ('BC6Tpv7', better)):
                _diag(diag / f'n2a_ppo_{arm}_s{s}_{c}.json', gs)
            ser = [{'rival': f, 'serie': i, 'g': 3 * i + k, 'res': 'win' if (i + k) % 2 else 'loss'}
                   for f in UNSEEN for i in range(20) for k in range(3)]
            ser_t = [dict(x, res='win') for x in ser]
            _diag(diag / f'n2c_ppo_C5_s{s}_{c}.json', ser)
            _diag(diag / f'n2c_ppo_BC6T_s{s}_{c}.json', ser_t)
            rec = {'rival': 'mcts_h', 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': SUN}
            for arm in ('C5', 'BC5', 'BC6T'):
                (rep / f'replays_ppo_{arm}_s{s}_{c}.jsonl').write_text(
                    '\n'.join(json.dumps(dict(rec, g=g)) for g in range(10)), encoding='utf-8')
        ni = [{'rival': 'greedy_solo', 'g': g, 'res': 'win'} for g in range(200)]
        for arm in ('C5', 'BC5', 'BC6T', 'BC6Tpv7'):
            _diag(diag / f'n2b_ppo_{arm}_s{s}.json', ni)
    txt, res = R.build(tmp_path)
    assert res['Q2']['cumple'] and res['Q2b']['cumple']
    assert res['Q2']['efecto']['diff'] == pytest.approx(25.0)
    assert not res['Q1']['cumple'] and res['Q1']['efecto']['diff'] == pytest.approx(0.0)
    assert res['Q3']['cumple'] and res['Q3']['N2c']['pares'] == len(SEEDS) * len(CLASSES) * 40
    assert res['Q2']['B3']['n'] > 0
    assert 'Q3: series BO3' in txt
