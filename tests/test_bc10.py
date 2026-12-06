"""§4.42 (BC10, opción D): informe con datos sintéticos."""
import json

import pytest

from showdown.human_bc import bc10_report as R
from showdown.human_bc.bc7_report import CLASSES, UNSEEN
from tests.test_tr_phase import LOG


def _diag(p, games):
    p.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def test_bc10_report(tmp_path, monkeypatch):
    monkeypatch.setattr(R.TP.AB, 'sheet_setters', lambda team, cls: {'porygon2'})
    diag, rep = tmp_path / 'diag', tmp_path / 'replays'
    diag.mkdir()
    rep.mkdir()
    for s in R.SEEDS:
        for c in CLASSES:
            base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in UNSEEN for g in range(120)]
            tr = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base] if c == 'trick_room' else base
            _diag(diag / f'n2a_ppo_BC6T_s{s}_{c}.json', base)
            _diag(diag / f'n2a_ppo_C5_s{s}_{c}.json', base)
            _diag(diag / f'n2a_ppo_BC6TR_s{s}_{c}.json', tr)
            ser = [{'rival': f, 'serie': i, 'g': 3 * i + k, 'res': 'win' if (i + k) % 2 else 'loss'}
                   for f in UNSEEN for i in range(20) for k in range(3)]
            _diag(diag / f'n2c_ppo_BC6T_s{s}_{c}.json', ser)
            _diag(diag / f'n2c_ppo_C5_s{s}_{c}.json', ser)
            _diag(diag / f'n2c_ppo_BC6TR_s{s}_{c}.json', ser)
        for arm in ('C5', 'BC6T', 'BC6TR'):
            _diag(diag / f'n2b_ppo_{arm}_s{s}.json', [{'rival': 'greedy_solo', 'g': g, 'res': 'win'} for g in range(200)])
            rec = {'rival': 'human_bc', 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': LOG}
            (rep / f'replays_ppo_{arm}_s{s}_trick_room.jsonl').write_text(
                '\n'.join(json.dumps(dict(rec, g=g)) for g in range(5)), encoding='utf-8')
    txt, res = R.build(tmp_path)
    assert res['R_D1']['cumple'] and res['R_D1']['pares'] == len(R.SEEDS) * 2 * 120
    assert res['por_clase']['trick_room']['diff'] == pytest.approx(25.0)
    assert res['por_clase']['clima']['diff'] == pytest.approx(0.0)
    assert res['R_D2']['cumple'] and res['mejora']
    assert res['mecanismo']['BC6TR']['n'] == len(R.SEEDS) * 5
    assert 'BC6TR mejora (R-D1 y R-D2): sí' in txt
    assert res['R_D3']['efecto']['diff'] == pytest.approx(25.0 / 3) and res['R_D3']['cumple']
    assert 'R-D3: se cumple' in txt
