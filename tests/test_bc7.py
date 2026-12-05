"""§4.39 (BC7): rotación de rivales del preview e informe con datos sintéticos."""
import json

import pytest

from showdown.human_bc import bc7_report as R
from tests.test_bc6_ab import SUN


def test_preview_foe_rotation(monkeypatch):
    from showdown.rl import preview_live as L
    monkeypatch.setenv('PREVIEW_FOE_PILOT', 'greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian')
    assert [L.foe_pilot_for('ppo', w) for w in range(5)] == [
        'greedy_joint', 'greedy_joint_arq3', 'greedy_joint_arq4', 'expectimax_bayesian', 'greedy_joint']
    assert L.ARQ_PILOT_LEVEL['greedy_joint_arq3'] == 3
    assert L.foe_pilot_for('greedy_joint', 3) == 'greedy_joint'  # pilotos heurísticos: el mismo de los dos lados
    monkeypatch.setenv('PREVIEW_FOE_PILOT', 'greedy_joint,ppo')
    with pytest.raises(ValueError):
        L.foe_pilots('ppo')


def _diag(p, games):
    p.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def test_bc7_report(tmp_path, monkeypatch):
    monkeypatch.setattr(R.AB, 'sheet_setters', lambda team, cls: {'torkoal'})
    diag, rep = tmp_path / 'diag', tmp_path / 'replays'
    diag.mkdir()
    rep.mkdir()
    for s in R.SEEDS:
        for c in R.CLASSES:
            base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in R.UNSEEN for g in range(60)]
            better = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base]  # gana 3 de 4
            _diag(diag / f'n2a_ppo_BC5_s{s}_{c}.json', base)
            _diag(diag / f'n2a_ppo_BC5pv7_s{s}_{c}.json', better)
            _diag(diag / f'n2a_ppo_BC6T_s{s}_{c}.json', [dict(x, res='loss') for x in base])
            _diag(diag / f'n2a_ppo_BC6P_s{s}_{c}.json', base)
            l4 = [{'rival': R.L4, 'g': g, 'res': 'win' if g % 2 else 'loss'} for g in range(30)]
            _diag(diag / f'desc_ppo_BC5_s{s}_{c}.json', l4)
            _diag(diag / f'desc_ppo_BC5pv7_s{s}_{c}.json', l4)
            rec = {'rival': 'mcts_h', 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': SUN}
            for arm in ('BC5', 'BC6T', 'BC6P'):
                (rep / f'replays_ppo_{arm}_s{s}_{c}.jsonl').write_text(
                    '\n'.join(json.dumps(dict(rec, g=g)) for g in range(10)), encoding='utf-8')
        ni = [{'rival': 'greedy_solo', 'g': g, 'res': 'win'} for g in range(200)]
        for arm in ('BC5', 'BC5pv7', 'BC6T', 'BC6P'):
            _diag(diag / f'n2b_ppo_{arm}_s{s}.json', ni)
    txt, res = R.build(tmp_path)
    assert res['P']['mejora'] and res['P']['N2a']['p'] < 0.05
    assert res['P']['nivel_4']['diff'] == pytest.approx(0.0)
    assert res['O']['BC6T']['resta'] and not res['O']['BC6T']['mejora']
    assert not res['O']['BC6P']['resta'] and not res['O']['BC6P']['espera_con_protect']
    assert 'Parte O' in txt
