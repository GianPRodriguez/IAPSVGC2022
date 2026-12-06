"""§4.43 (BC11, regla de plan de tailwind): informe con datos sintéticos."""
import json

import pytest

from showdown.human_bc import bc11_report as R
from showdown.human_bc.bc7_report import CLASSES, UNSEEN
from tests.test_plan_phase import TW


def _diag(p, games, extra=None):
    p.write_text(json.dumps(dict({'partidas': games}, **(extra or {}))), encoding='utf-8')


def test_holm():
    assert R.holm({'a': 0.01, 'b': 0.04}) == {'a': True, 'b': True}
    assert R.holm({'a': 0.03, 'b': 0.04}) == {'a': False, 'b': False}
    assert R.holm({'a': 0.2, 'b': 0.001}) == {'b': True, 'a': False}
    assert R.holm({'a': float('nan'), 'b': 0.01}) == {'b': True, 'a': False}


def test_bc11_report(tmp_path):
    diag, rep = tmp_path / 'diag', tmp_path / 'replays'
    diag.mkdir()
    rep.mkdir()
    plan = {'rival_decisiones': {'human_bc': {'plan': {'forzado': 7, 'no_legal': 1}}}}
    for s in R.SEEDS:
        for c in CLASSES:
            base = [{'rival': f, 'g': g, 'res': 'win' if g % 2 else 'loss'} for f in UNSEEN for g in range(120)]
            better = [dict(x, res='win' if x['g'] % 4 else 'loss') for x in base] if c == 'tailwind' else base
            for arm, games in (('C5', base), ('BC6T', base), ('BC6TW', better)):
                _diag(diag / f'n2a_ppo_{arm}_s{s}_{c}.json', games)
                ser = [{'rival': f, 'serie': i, 'g': 3 * i + k, 'res': 'win' if (i + k) % 2 else 'loss'}
                       for f in UNSEEN for i in range(20) for k in range(3)]
                _diag(diag / f'n2c_ppo_{arm}_s{s}_{c}.json', ser)
        tw = [{'rival': 'human_bc', 'g': g, 'res': 'win' if g % 2 else 'loss'} for g in range(120)]
        for arm, games in (('C5', tw), ('BC6T', tw), ('BC6TW', [dict(x, res='win') for x in tw])):
            _diag(diag / f'n2tw_ppo_{arm}_s{s}_tailwind.json', games, plan)
            _diag(diag / f'n2b_ppo_{arm}_s{s}.json', [{'rival': 'greedy_solo', 'g': g, 'res': 'win'} for g in range(200)])
            rec = {'rival': 'human_bc', 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': TW}
            for pref in ('replays', 'replays_tw'):
                (rep / f'{pref}_ppo_{arm}_s{s}_tailwind.jsonl').write_text(
                    '\n'.join(json.dumps(dict(rec, g=g)) for g in range(5)), encoding='utf-8')
    txt, res = R.build(tmp_path)
    assert res['R_W1']['a']['pares'] == len(R.SEEDS) * 2 * 120 and res['R_W1']['b']['pares'] == len(R.SEEDS) * 120
    assert res['R_W1']['holm'] == {'R_W1a': True, 'R_W1b': True} and res['R_W1']['cumple']
    assert res['R_W1']['b']['efecto']['diff'] == pytest.approx(50.0)
    assert res['por_clase']['clima']['diff'] == pytest.approx(0.0)
    assert res['R_W2']['cumple'] and res['mejora']
    assert res['R_W3']['cumple'] and res['R_W3']['efecto']['diff'] == pytest.approx(25.0 / 3)
    assert res['regla']['forzadas']['BC6TW'] == {'forzado': 7 * len(R.SEEDS), 'intentos': 8 * len(R.SEEDS)}
    assert res['mecanismo']['BC6TW|htw_arq']['n'] == len(R.SEEDS) * 5 and res['regla']['cumple']
    assert 'BC6TW mejora (R-W1 y R-W2): sí' in txt and 'R-W3: se cumple' in txt
