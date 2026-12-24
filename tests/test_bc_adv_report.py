"""Informe de §4.62."""
import json

import numpy as np
import pytest

from showdown.human_bc import bc_adv_report as A


def _nll(d1, d2):
    row = lambda d: {'n': 100, 'jugadores': 30, 'nll_viejo': 1.5, 'nll_nuevo': 1.5 + d, 'dif': d, 'lo': d - .01, 'hi': d + .01,  # noqa: E731
                     'p': 0.001 if d < 0 else 0.9, 'por_semilla': [d] * 3}
    p = lambda d, c, x: {'val': {}, 'semilla': {c: 0, x: 2}, 'total': row(d), 'con_historia': row(d), 'clase': {'clima': row(d)}}  # noqa: E731
    pz = {'combate': p(d1, 'cont', 'tmem'), 'vista previa': p(d2, 'pv_cont', 'pv_ctx')}
    h = A.holm({'R-AV1': pz['combate']['total']['p'], 'R-AV2': pz['vista previa']['total']['p']})
    return {'piezas': pz, 'holm': h, 'R-AV1': A.improves(pz['combate']['total'], h['R-AV1']),
            'R-AV2': A.improves(pz['vista previa']['total'], h['R-AV2'])}


def _diag(root, arm, rate, seed=0):
    root.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    for c in A.CLASSES:
        ps = []
        for s in range(60):
            win = rng.random() < rate
            ps += [{'serie': s, 'partida': k + 1, 'res': 'win' if win else 'loss'} for k in range(2)]
        ps.append({'serie': 99, 'partida': 1, 'res': 'win'})        # serie cortada: no cuenta
        (root / f'fuerza_{arm}_{c.replace(" ", "_")}.json').write_text(json.dumps({'partidas': ps}), encoding='utf-8')


def test_decision(tmp_path):
    d = tmp_path / 'diag'
    for a, r in (('cont', .7), ('tmem', .65), ('ctx', .3)):
        _diag(d, a, r)
    w = A.series_wins(d, ('cont', 'tmem'))
    assert len(w['cont']) == 300
    n = _nll(-.05, -.05)
    c = A.pick_combat(n, w)
    assert c['combate'] == 'tmem' and c['semilla_combate'] == 2
    r = A.decide(n, c, A.series_wins(d, ('tmem', 'ctx')))
    assert r['R-AV3'] and r['modo_vista_previa'] == 'bc' and r['vista_previa'] == 'pv_ctx'
    assert 'R-AV3 (vista previa desplegada): ✅' in A.markdown(n, r)
    # Mejor NLL pero claramente más débil: se queda el control. Sin mejora de NLL: idem y sigue la regla arq.
    _diag(d, 'tmem', .95)
    assert A.pick_combat(n, A.series_wins(d, ('cont', 'tmem')))['combate'] == 'cont'
    n0 = _nll(.01, .01)
    c0 = A.pick_combat(n0, w)
    r0 = A.decide(n0, c0, A.series_wins(d, ('cont', 'ctx')))
    assert c0['combate'] == 'cont' and r0['modo_vista_previa'] == 'arq' and r0['vista_previa'] == 'pv_cont'
    with pytest.raises(ValueError):
        A.pick_combat(n, {'cont': [], 'tmem': []})


def test_comparacion_separa_filas_con_historia():
    rng = np.random.default_rng(0)
    n = 1200
    d = {'reg': np.ones(n, int), 'split': np.where(np.arange(n) % 40 < 5, 1, 2), 'jugador': np.array([f'j{i % 40}' for i in range(n)]),
         'clase': np.array(['clima'] * n), 'turno': rng.integers(1, 8, n)}

    def fn(p, d, ix, dev):
        base = np.full(len(ix), 1.5) + rng.normal(0, .01, len(ix))
        if 'tmem' in str(p):
            base = base - .1 * (d['turno'][ix] >= 2)
        return base, np.ones(len(ix))
    r = A.compare('combate', d, fn, lambda a, s: f'{a}{s}', ('cont', 'tmem'), 'cpu')
    assert r['con_historia']['dif'] < r['total']['dif'] < -.05 and r['con_historia']['n'] < r['total']['n']
