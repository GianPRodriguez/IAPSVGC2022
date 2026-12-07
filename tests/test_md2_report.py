"""Línea M-D v2 (§4.47): el informe reutiliza el de BC11 con los brazos M-D y suma las secundarias de v2."""
import json

import numpy as np


def _write(diag, name, wins):
    games = []
    for i, w in enumerate(wins):
        games.append({'rival': 'mcts_h' if i % 2 == 0 else 'human_bc', 'g': i, 'res': 'win' if w else 'loss'})
    (diag / f'{name}.json').write_text(json.dumps({'partidas': games}))


def test_md2_report_builds(tmp_path):
    from showdown.human_bc import bc11_report as R
    from showdown.human_bc import md2_report as M
    diag = tmp_path / 'diag'
    diag.mkdir()
    rng = np.random.default_rng(0)
    p = {'C5MD': 0.6, 'BCMD': 0.65, 'BCMDW': 0.72}
    for s in (0, 1, 2, 10, 11, 12):
        for arm, q in p.items():
            for c in ('clima', 'trick_room', 'tailwind'):
                _write(diag, f'n2a_ppo_{arm}_s{s}_{c}', rng.random(120) < q)
            tw = [{'rival': 'human_bc', 'g': i, 'res': 'win' if rng.random() < q else 'loss'} for i in range(120)]
            (diag / f'n2tw_ppo_{arm}_s{s}_tailwind.json').write_text(json.dumps({'partidas': tw}))
            _write(diag, f'n2md_ppo_{arm}_s{s}_md', rng.random(120) < q)
            nb = [{'rival': 'greedy_joint', 'g': i, 'res': 'win' if rng.random() < 0.85 else 'loss'} for i in range(200)]
            (diag / f'n2b_ppo_{arm}_s{s}.json').write_text(json.dumps({'partidas': nb}))
    txt, res = M.build(tmp_path)
    assert (R.C, R.A, R.B) == ('C5', 'BC6T', 'BC6TW')  # el módulo de BC11 queda como estaba
    assert 'BCMDW mejora (R-MW1 y R-MW2)' in txt and 'BC6T' not in txt and 'htw_md' in txt
    assert res['R_W3']['N2a']['pares'] == 6 * 3 * 120
    assert res['S_N2md']['pares'] == 6 * 120 and 'cumple' in res['S_TR_sin_retroceso']
