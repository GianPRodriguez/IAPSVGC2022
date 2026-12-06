"""§4.45 (BC13): Primarina contra sol; exclusión en la vista previa, filtro de clima e informe."""
import json

import numpy as np
import pytest

from showdown.human_bc import bc13_report as R
from showdown.human_bc.bc7_report import UNSEEN
from showdown.rl import frozen_preview as FP
from showdown.rl.team_preview_action import decode_preview_action

OUR = ['Raichu', 'Rillaboom', 'Gholdengo', 'Arcanine-Hisui', 'Staraptor', 'Primarina']


def test_exclude_mask(monkeypatch):
    mask = np.ones(360, dtype=np.float32)
    monkeypatch.delenv('PREVIEW_EXCLUDE', raising=False)
    assert FP.exclude_mask(mask, OUR) is mask
    monkeypatch.setenv('PREVIEW_EXCLUDE', 'primarina')
    out = FP.exclude_mask(mask, OUR)
    assert out.sum() > 0 and all(5 not in decode_preview_action(a) for a in range(360) if out[a] > 0)
    assert all(out[a] == 0 for a in range(360) if 5 in decode_preview_action(a))


def test_team_weathers():
    from types import SimpleNamespace as N

    from showdown.rl.ddqn.policy_diag import team_weathers
    zard = N(species='Charizard', item='Charizardite Y', ability='Blaze')
    peli = N(species='Pelipper', item='Damp Rock', ability='Drizzle')
    assert team_weathers(N(mons=[zard, peli])) == {'sun', 'rain'}
    assert team_weathers(N(mons=[N(species='Charizard', item='Heavy-Duty Boots', ability='Blaze')])) == set()


def test_bc13_report(tmp_path):
    diag, rep = tmp_path / 'diag', tmp_path / 'replays'
    diag.mkdir()
    rep.mkdir()
    log = [['', 'switch', 'p1a: Arc', 'Arcanine-Hisui, L50', '100/100'],
           ['', 'switch', 'p2a: Zard', 'Charizard, L50', '100/100'],
           ['', 'turn', '1'], ['', '-weather', 'SunnyDay', '[from] ability: Drought', '[of] p2a: Zard']]
    for s in R.SEEDS:
        base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in UNSEEN for g in range(120)]
        (diag / f'sol_ppo_{R.A}_s{s}.json').write_text(json.dumps({'partidas': base}), encoding='utf-8')
        up = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base]
        (diag / f'sol_ppo_{R.B}_s{s}.json').write_text(json.dumps({'partidas': up}), encoding='utf-8')
        for arm in (R.A, R.B):
            (rep / f'replays_ppo_{arm}_s{s}_sol.jsonl').write_text(
                json.dumps({'rival': 'human_bc', 'res': 'win', 'rol': 'p1', 'msgs': log}), encoding='utf-8')
    txt, res = R.build(tmp_path)
    assert res['R_P1']['cumple'] and res['R_P1']['efecto']['diff'] == pytest.approx(25.0)
    assert res['R_P1']['p_bilateral'] < 0.05
    m = res['mecanismo'][R.B]
    assert m['n'] == len(R.SEEDS) and m['sol_puesto'] == 100.0 and m['traidos']['arcaninehisui'] == 100.0
    assert 'R-P1: se cumple' in txt
