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
         'BCMDF': {'clima': 0.68, 'trick_room': 0.7, 'tailwind': 0.7},
         'BCMDv21': {'clima': 0.66, 'trick_room': 0.72, 'tailwind': 0.7}}
    rep = tmp_path / 'replays'
    rep.mkdir()
    prim = {'BCMDc': 0.8, 'BCMDF': 0.75, 'BCMDv21': 0.8}
    for s in (0, 1, 2, 10, 11, 12):
        base = {c: rng.random(120) for c in ('clima', 'trick_room', 'tailwind', 'sol', 'md')}
        nb = rng.random(200)
        for arm, p in q.items():
            for c in ('clima', 'trick_room', 'tailwind'):
                _write(diag, f'n2a_ppo_{arm}_s{s}_{c}', base[c] < p[c])
            _write(diag, f'n2sol_ppo_{arm}_s{s}_sol', base['sol'] < p['clima'])
            with open(rep / f'replays_ppo_{arm}_s{s}_sol.jsonl', 'w') as f:
                for g in range(40):
                    sp = 'Primarina' if g < 40 * prim[arm] else 'Gholdengo'
                    f.write(json.dumps({'rival': 'human_bc', 'g': g, 'res': 'win', 'rol': 'p1', 'formacion': sp,
                                        'msgs': [['', 'switch', 'p1a: ' + sp, sp + ', L50'], ['', 'turn', '1']]}) + '\n')
            _write(diag, f'n2md_ppo_{arm}_s{s}_md', base['md'] < 0.6)
            _write(diag, f'n2b_ppo_{arm}_s{s}', nb < 0.85, foes=('greedy_joint',))
    txt, res = M.build(tmp_path)
    assert res['R_F1']['pares'] == 6 * 120 and res['R_F1']['cumple']
    assert res['R_F2']['cumple'] and res['R_F2']['N2sol']['pares'] == 6 * 120
    assert res['R_F3']['BCMDF'] == 75.0 and res['R_F3']['cumple'] and res['mejora']
    assert 'BCMDv21->BCMDF|N2sol' in res['S_F5'] and 'referencia v2.1b' in txt
    assert res['S_F2']['pares'] == 6 * 120 and res['S_F1']['pares'] == 6 * 3 * 120
    assert 'BCMDF mejora' in txt and 'Mecanismo' in txt
