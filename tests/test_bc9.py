"""§4.41 (BC9): informe con datos sintéticos (corridas viejas s0–s2 y nuevas s10–s12)."""
import json

import pytest

from showdown.human_bc import bc9_report as R
from showdown.human_bc.bc7_report import CLASSES, UNSEEN
from tests.test_bc6_ab import SUN


def _diag(p, games):
    p.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def _fill(root, seeds, n_games, bc6t_better):
    (root / 'diag').mkdir(parents=True)
    (root / 'replays').mkdir()
    for s in seeds:
        for c in CLASSES:
            base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in UNSEEN for g in range(n_games)]
            t = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base] if bc6t_better else base
            _diag(root / 'diag' / f'n2a_ppo_C5_s{s}_{c}.json', base)
            _diag(root / 'diag' / f'n2a_ppo_BC6T_s{s}_{c}.json', t)
            ser = [{'rival': f, 'serie': i, 'g': 3 * i + k, 'res': 'win' if (i + k) % 2 else 'loss'}
                   for f in UNSEEN for i in range(20) for k in range(3)]
            _diag(root / 'diag' / f'n2c_ppo_C5_s{s}_{c}.json', ser)
            _diag(root / 'diag' / f'n2c_ppo_BC6T_s{s}_{c}.json', ser)
            rec = {'rival': 'mcts_h', 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': SUN}
            for arm in ('C5', 'BC6T'):
                (root / 'replays' / f'replays_ppo_{arm}_s{s}_{c}.jsonl').write_text(
                    '\n'.join(json.dumps(dict(rec, g=g)) for g in range(10)), encoding='utf-8')
        ni = [{'rival': 'greedy_solo', 'g': g, 'res': 'win'} for g in range(200)]
        for arm in ('C5', 'BC6T'):
            _diag(root / 'diag' / f'n2b_ppo_{arm}_s{s}.json', ni)


def test_bc9_report(tmp_path, monkeypatch):
    monkeypatch.setattr(R.AB, 'sheet_setters', lambda team, cls: {'torkoal'})
    old, new = tmp_path / 'bc8', tmp_path / 'bc9'
    _fill(old, R.OLD, 60, bc6t_better=False)
    _fill(new, R.NEW, 120, bc6t_better=True)
    txt, res = R.build(new, old)
    assert res['principal']['cumple'] and res['principal']['N2a']['pares'] == 3 * 3 * 2 * 120
    assert res['principal']['efecto']['diff'] == pytest.approx(25.0)
    assert res['agrupada']['N2a']['pares'] == 3 * 3 * 2 * 60 + 3 * 3 * 2 * 120
    assert res['N2c']['cumple'] and res['corridas_a_favor'] == 3
    assert res['por_corrida'][0]['diff'] == pytest.approx(0.0)
    assert 'Regla principal: se cumple' in txt
