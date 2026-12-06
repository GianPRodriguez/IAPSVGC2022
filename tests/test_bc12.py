"""§4.44 (BC12): informe con datos sintéticos."""
import json

import pytest

from showdown.human_bc import bc12_report as R
from showdown.human_bc.bc7_report import CLASSES, UNSEEN
from tests.test_tr_phase import BLOCK, LOG


def _diag(p, games):
    p.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def test_bc12_report(tmp_path, monkeypatch):
    monkeypatch.setattr(R.TP.AB, 'sheet_setters', lambda team, cls: {'porygon2', 'farigiraf'})
    monkeypatch.setattr(R.TP, 'sheet_abilities', lambda team: {'farigiraf': 'armortail'})
    diag, rep = tmp_path / 'diag', tmp_path / 'replays'
    diag.mkdir()
    rep.mkdir()
    better = (R.PVT, R.SUP)
    for s in R.SEEDS:
        for c in CLASSES:
            base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in UNSEEN for g in range(120)]
            up = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base] if c == 'trick_room' else base
            ser = [{'rival': f, 'serie': i, 'g': 3 * i + k, 'res': 'win' if (i + k) % 2 else 'loss'}
                   for f in UNSEEN for i in range(20) for k in range(3)]
            for arm in (R.REF, R.PVC, R.PVT, R.SUP, R.C5):
                _diag(diag / f'n2a_ppo_{arm}_s{s}_{c}.json', up if arm in better else base)
                _diag(diag / f'n2c_ppo_{arm}_s{s}_{c}.json', ser)
        for arm in (R.REF, R.PVC, R.PVT, R.SUP, R.C5):
            _diag(diag / f'n2b_ppo_{arm}_s{s}.json', [{'rival': 'greedy_solo', 'g': g, 'res': 'win'} for g in range(200)])
            recs = [{'rival': 'human_bc', 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': LOG if g % 2 else BLOCK, 'g': g}
                    for g in range(4)]
            (rep / f'replays_ppo_{arm}_s{s}_trick_room.jsonl').write_text('\n'.join(json.dumps(r) for r in recs),
                                                                          encoding='utf-8')
    txt, res = R.build(tmp_path)
    assert res['T']['R_T1']['cumple'] and res['T']['R_T2']['cumple'] and res['T']['mejora']
    assert res['T']['R_T1']['efecto']['diff'] == pytest.approx(25.0) and res['T']['R_T3']['cumple']
    assert res['S']['mejora'] and res['S']['R_S3']['cumple']
    assert res['S']['R_S3']['tres']['efecto']['diff'] == pytest.approx(25.0 / 3)
    m = res['mecanismo'][R.PVT]
    assert m['n'] == len(R.SEEDS) * 4 and m['bloqueo_con']['n'] == len(R.SEEDS) * 2
    assert 'Vista previa ante TR mejora (R-T1 y R-T2): sí' in txt and 'R-S3: se cumple' in txt
