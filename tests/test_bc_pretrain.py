"""§4.60 (BC con M-C y ajuste M-D) y §4.61 (F con más BC): pesos, reglas e informes."""
import json

import numpy as np
import pytest

from showdown.human_bc import bc_pretrain_report as P
from showdown.human_bc import train_bc as T


def _d(gano):
    n = len(gano)
    return {'rating': np.full(n, 1400), 'clase': np.array(['clima'] * n), 'jugador': np.array([f'p{i}' for i in range(n)]),
            'reg': np.ones(n, dtype=np.int8), 'gano': np.array(gano, dtype=np.int8)}


def test_loss_weight(monkeypatch):
    d, ix = _d([1, 0, -1] * 40), np.arange(120)
    monkeypatch.delenv('HUMAN_BC_LOSS_WEIGHT', raising=False)
    w = T.sample_weights(d, ix)
    assert np.allclose(w, w[0])
    monkeypatch.setenv('HUMAN_BC_LOSS_WEIGHT', '0.5')
    w = T.sample_weights(d, ix)
    assert np.isclose(w[1] / w[0], 0.5) and np.isclose(w[2], w[0])   # sin resultado = como ganada
    with pytest.raises(ValueError):
        T.sample_weights(_d([-1] * 10), np.arange(10))               # conjunto viejo sin la columna
    monkeypatch.setenv('HUMAN_BC_LOSS_WEIGHT', '0')
    with pytest.raises(ValueError):
        T.sample_weights(d, ix)


def test_boot_holm_and_direction():
    rng = np.random.default_rng(0)
    pl = np.repeat(np.arange(40), 20)
    old = rng.normal(1.5, 0.2, 800)
    r = P.boot(old, old - 0.05 + rng.normal(0, 0.02, 800), np.ones(800), pl)
    assert r['dif'] < 0 and r['hi'] < 0 and r['p'] < 0.01
    assert P.boot(old, old + 0.05, np.ones(800), pl)['p'] > 0.99
    h = P.holm({'a': 0.03, 'b': 0.04})
    assert h['a']['p_holm'] == pytest.approx(0.06) and not h['a']['pasa'] and not h['b']['pasa']


def _nll(p1, p2, dif=-0.02, seeds=(-0.02, -0.03, 0.01), win_up=0.0):
    def row(p):
        return {'n': 500, 'jugadores': 30, 'nll_viejo': 1.4, 'nll_nuevo': 1.4 + dif, 'dif': dif, 'lo': -0.03,
                'hi': -0.01, 'lim_sup_95': win_up, 'p': p, 'por_semilla': list(seeds)}
    sem = {'md': 0, 'pre': 1, 'gana': 2}
    return {'combate': {'semilla': sem, 'pre_md': row(p1), 'gana_pre': row(.5), 'gana_pre_ganadas': row(.5),
                        'pre_md_clase': {'clima': row(.5)}},
            'vista previa': {'semilla': sem, 'pre_md': row(p2), 'pre_md_clase': {}}}


def test_decision_rules():
    even = {'md': [1, 0] * 100, 'pre': [1, 0] * 100, 'gana': [1, 0] * 100}
    strong = {**even, 'gana': [0] * 200}
    r = P.decide(_nll(.001, .2), even)
    assert (r['combate'], r['vista_previa'], r['semilla_combate']) == ('pre', 'md', 1)
    assert P.decide(_nll(.001, .001), strong)['combate'] == 'gana'
    assert P.decide(_nll(.001, .001, win_up=0.05), strong)['combate'] == 'pre'   # imita peor las ganadas
    assert P.decide(_nll(.2, .2), strong)['combate'] == 'md'                      # sin R-BC1 no hay R-BC3
    assert P.decide(_nll(.001, .2, seeds=(-.1, .01, .01)), even)['combate'] == 'md'
    assert 'R-BC1' in P.markdown(_nll(.001, .2), r)


def test_strength_pairs_by_game(tmp_path):
    for a in P.ARMS:
        for c in P.CLASSES:
            g = [{'g': i, 'res': 'win' if i % 2 else 'loss'} for i in range(4)]
            if a == 'pre':
                g = g[::-1]
            if a == 'gana':
                g[0]['res'] = 'draw'
            (tmp_path / f'fuerza_{a}_{c.replace(" ", "_")}.json').write_text(json.dumps({'partidas': g}))
    w = P.strength(tmp_path)
    assert w['md'] == w['pre'] and len(w['md']) == 15


def test_human_mosaic_has_no_self_play():
    from showdown.rl.qd_ppo.mosaic import MOSAICS
    foes, probs = MOSAICS['humano']
    assert abs(sum(probs) - 1) < 1e-9 and dict(zip(foes, probs))['human_bc'] == 0.5 and 'ppo_v1' not in foes
    assert set(foes) == set(MOSAICS['bcmd'][0])


def _f_diag(root, better):
    from showdown.rl.qd_ppo import ijk_corte_report as R
    for s in range(3):
        d = root / f's{s}' / 'diag'
        d.mkdir(parents=True)
        for arm in ('ctl', 'bch'):
            def w(name, foes, arm=arm, d=d):
                p = [{'rival': f, 'g': i, 'res': 'win' if i % 2 or (arm == 'bch' and i % 8 < better) else 'loss'}
                     for f in foes for i in range(80)]
                (d / f'{name}.json').write_text(json.dumps({'partidas': p}))
            for c in R.CLASSES:
                w(f'n2amd_{arm}_{R.slug(c)}', R.UNSEEN)
                w(f'n2a_{arm}_{R.slug(c)}', R.UNSEEN)
            w(f'n2b_{arm}', R.NI_FOES)


def test_f_report(tmp_path):
    from showdown.rl import f_bc_report as F
    _f_diag(tmp_path / 'a', 2)
    _f_diag(tmp_path / 'b', 0)
    assert F.build(tmp_path / 'a')[1]['adopta'] is True
    assert F.build(tmp_path / 'b')[1]['adopta'] is False
    c = F.build(tmp_path / 'a')[1]['celdas']
    assert c['n2amd|solo H']['n'] * 2 == c['n2amd']['n']
    with pytest.raises(FileNotFoundError):
        F.build(tmp_path / 'c')


def test_data_fraction_nested_by_series(monkeypatch):
    from showdown.human_bc.build_dataset import series_u
    d = {'serie_u': np.array([series_u(f's{i // 5}') for i in range(2000)])}
    ix = np.arange(2000)
    monkeypatch.delenv('HUMAN_BC_DATA_FRAC', raising=False)
    assert len(T.keep_frac(d, ix)) == 2000
    monkeypatch.setenv('HUMAN_BC_DATA_FRAC', '0.25')
    a = T.keep_frac(d, ix)
    monkeypatch.setenv('HUMAN_BC_DATA_FRAC', '0.5')
    b = T.keep_frac(d, ix)
    assert set(a) < set(b) and 0.17 < len(a) / 2000 < 0.33 and 0.42 < len(b) / 2000 < 0.58
    assert all((b // 5 == s).sum() == 5 for s in set(b // 5))      # series completas
    with pytest.raises(ValueError):
        T.keep_frac({'serie_u': np.full(2000, -1.0)}, ix)


def test_curve_reads_missing_data():
    rng = np.random.default_rng(1)
    n, pl = np.ones(800), np.repeat(np.arange(40), 20)
    base = rng.normal(1.5, 0.2, 800)
    mk = lambda g50, g100: {(p, s): base + d + rng.normal(0, .01, 800) for p, d in ((25, .1), (50, g50), (100, g100))  # noqa: E731
                            for s in range(3)}
    r = P.curve({'combate': mk(.05, 0), 'vista previa': mk(.05, .06)}, {'combate': n, 'vista previa': n},
                {'combate': pl, 'vista previa': pl})
    assert r['combate']['faltan_datos'] and not r['vista previa']['faltan_datos']
    assert 'faltan datos' in P.curve_md(r)


def test_reward_report_two_arms_holm(tmp_path):
    from showdown.rl import f_bc_report as F
    _f_diag(tmp_path, 1)
    for s in range(3):
        d = tmp_path / f's{s}' / 'diag'
        for f in list(d.glob('*_bch*.json')):
            (d / f.name.replace('_bch', '_fin')).write_text(f.read_text())
            (d / f.name.replace('_bch', '_g99')).write_text((d / f.name.replace('_bch', '_ctl')).read_text())
        (tmp_path / f's{s}' / 'fin').mkdir()
        (tmp_path / f's{s}' / 'fin' / 'summary.json').write_text(json.dumps({'reeval': [{'score': s == 2}]}))
    F.main([str(tmp_path), 'g99,fin'])
    d = json.loads((tmp_path / 'f_bc.json').read_text(encoding='utf-8'))
    assert d['adopta'] and d['brazo'] == 'fin' and d['R-FB1'] == {'g99': False, 'fin': True}
    assert d['brazos']['fin']['p_holm'] == pytest.approx(2 * d['brazos']['fin']['mejora']['p'])
    assert 'R-RG1 ❌' in (tmp_path / 'f_bc.md').read_text(encoding='utf-8')
    env = F.next_env(tmp_path, 'g99,fin', 'viejo.pt', 'bcmd')
    assert 's2/fin/final.pt' in env and "F_RW='--dense-until 0.000001'" in env and 'MOS=bcmd' in env
    (tmp_path / 'f_bc.json').write_text(json.dumps({'adopta': False, 'brazo': None}))
    assert F.next_env(tmp_path, 'g99,fin', 'viejo.pt', 'bcmd') == 'F_CK=viejo.pt\nMOS=bcmd\n'
