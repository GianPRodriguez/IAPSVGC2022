"""Pruebas de §4.57 (equipos nuevos): regla de elección, Holm y análisis por condición."""
import json
from types import SimpleNamespace as NS

from showdown.inference_sim.conclusion_eval import novel5 as N


def team(*sp):
    return NS(mons=[NS(species=s) for s in sp])


def sig(t):
    return '|'.join(sorted(N.species(t)))


CLS = {}


def cls_of(t):
    return CLS[sig(t)]


def _reg(t, c):
    CLS[sig(t)] = c
    return t


def test_select_one_per_class_by_species_frequency_and_overlap():
    CLS.clear()
    pool5 = [_reg(team('a', 'b', 'c', 'd', 'e', 'f'), 'clima')]
    common = _reg(team('x1', 'x2', 'x3', 'x4', 'x5', 'x6'), 'clima')
    rare = _reg(team('y1', 'y2', 'y3', 'y4', 'y5', 'y6'), 'clima')
    clash = _reg(team('a', 'b', 'c', 'd', 'x1', 'x2'), 'clima')   # 4 especies con el pool de 5: fuera
    freq = [(common, 'clima'), (_reg(team('x1', 'x2', 'z1', 'z2', 'z3', 'z4'), 'clima'), 'clima'), (rare, 'clima'),
            (clash, 'clima')]
    cands = [(common, 'clima', 'k1'), (rare, 'clima', 'k2'), (clash, 'clima', 'k3')]
    others = []
    for c in N.CLASSES[1:]:
        t = _reg(team(*(f'{c}{i}' for i in range(6))), c)
        others.append((t, c, 'k' + c))
    chosen, info = N.select_novel5(cands + others, freq, pool5, cls_of=cls_of, sig=sig)
    assert chosen['clima'] is common
    assert info['completo'] and info['por_clase']['clima']['origen'] == 'eval_md'


def test_select_skips_pool5_sheet_and_detector_mismatch_and_uses_reserve():
    CLS.clear()
    p = _reg(team('a', 'b', 'c', 'd', 'e', 'f'), 'clima')
    wrong_detector = _reg(team('q1', 'q2', 'q3', 'q4', 'q5', 'q6'), 'tailwind')   # la columna dice clima
    res = _reg(team('r1', 'r2', 'r3', 'r4', 'r5', 'r6'), 'clima')
    cands = [(p, 'clima', 'kp'), (wrong_detector, 'clima', 'kw')]
    chosen, info = N.select_novel5(cands, [], [p], [(res, 'clima', 'kr')], cls_of=cls_of, sig=sig)
    assert chosen['clima'] is res
    assert info['por_clase']['clima']['origen'] == 'reserva'
    assert not info['completo']


def test_select_new_teams_share_at_most_three_species():
    CLS.clear()
    t1 = _reg(team('s1', 's2', 's3', 's4', 'u1', 'u2'), 'clima')
    t2 = _reg(team('s1', 's2', 's3', 's4', 'v1', 'v2'), 'sin plan')     # 4 con t1: fuera
    t3 = _reg(team('s1', 's2', 's3', 'w1', 'w2', 'w3'), 'sin plan')
    chosen, _ = N.select_novel5([(t1, 'clima', 'a'), (t2, 'sin plan', 'b'), (t3, 'sin plan', 'c')],
                                [(t2, 'sin plan'), (t2, 'sin plan')], [], cls_of=cls_of, sig=sig)
    assert chosen['sin plan'] is t3


def test_holm():
    out = N.holm({'a': 0.01, 'b': 0.04})
    assert abs(out['a'] - 0.02) < 1e-12 and abs(out['b'] - 0.04) < 1e-12


def _write(out, rows):
    (out / 'series').mkdir(parents=True)
    with (out / 'series' / 'w0.jsonl').open('w') as f:
        for k, r in enumerate(rows):
            f.write(json.dumps({'key': f'stage1|{k}', 'stage': 'stage1', 'status': 'ok', 'sec': 10.0, **r}) + '\n')


def _series(win_f_vs_g, n=200):
    rows = []
    for k in range(n):
        a, b, r = k % 5, (k // 5) % 5, k // 25
        rows.append({'id_i': 'F', 'id_j': 'G', 'class_i': N.CLASSES[a], 'class_j': N.CLASSES[b], 'a': a, 'b': b, 'r': r,
                     'winner': 'F' if k % 100 < win_f_vs_g else 'G'})
        rows.append({'id_i': 'G', 'id_j': 'I', 'class_i': N.CLASSES[a], 'class_j': N.CLASSES[b], 'a': a, 'b': b, 'r': r,
                     'winner': 'I' if k % 2 else 'G'})
    return rows


def test_analyze_detects_home_advantage(tmp_path):
    _write(tmp_path / 'p5', _series(70))
    _write(tmp_path / 'n5', _series(50))
    res = N.analyze(tmp_path / 'p5', tmp_path / 'n5')
    assert res['celdas']['p5|F>G']['win'] == 70.0 and res['celdas']['n5|F>G']['win'] == 50.0
    t = res['pruebas']['R-NV1']
    assert abs(t['ventaja_propia_pts'] - 20.0) < 1e-9 and t['confirmada']
    assert not res['pruebas']['R-NV2']['confirmada']          # I gana 50 % en las dos condiciones
    assert res['series'] == {'p5': 400, 'n5': 400}
    assert 'R-NV1' in N.report_md(res)
