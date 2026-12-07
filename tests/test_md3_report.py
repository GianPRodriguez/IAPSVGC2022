"""Línea M-D v3 (§4.48): informe del intercambio de vista previa BCMDc → BCMDF (R-F1 clima, R-F2 sin retroceso)."""
import json

import numpy as np


def _write(diag, name, wins, foes=('mcts_h', 'human_bc')):
    games = [{'rival': foes[i % len(foes)], 'g': i, 'res': 'win' if w else 'loss'} for i, w in enumerate(wins)]
    (diag / f'{name}.json').write_text(json.dumps({'partidas': games}))


def test_md3_report_builds(tmp_path):
    from showdown.human_bc import md3_report as M
    diag = tmp_path / 'diag'
    diag.mkdir()
    rng = np.random.default_rng(0)
    q = {'BCMDc': {'clima': 0.55, 'trick_room': 0.7, 'tailwind': 0.7},
         'BCMDF': {'clima': 0.68, 'trick_room': 0.7, 'tailwind': 0.7}}
    for s in (0, 1, 2, 10, 11, 12):
        base = {c: rng.random(120) for c in ('clima', 'trick_room', 'tailwind', 'sol', 'md')}
        nb = rng.random(200)
        for arm, p in q.items():
            for c in ('clima', 'trick_room', 'tailwind'):
                _write(diag, f'n2a_ppo_{arm}_s{s}_{c}', base[c] < p[c])
            _write(diag, f'n2sol_ppo_{arm}_s{s}_sol', base['sol'] < p['clima'])
            _write(diag, f'n2md_ppo_{arm}_s{s}_md', base['md'] < 0.6)
            _write(diag, f'n2b_ppo_{arm}_s{s}', nb < 0.85, foes=('greedy_joint',))
    txt, res = M.build(tmp_path)
    assert res['R_F1']['pares'] == 6 * 120 and res['R_F1']['cumple']
    assert res['R_F2']['cumple'] and res['mejora']
    assert res['S_F2']['pares'] == 6 * 120 and res['S_F1']['pares'] == 6 * 3 * 120
    assert 'BCMDF mejora' in txt and 'Mecanismo' in txt
