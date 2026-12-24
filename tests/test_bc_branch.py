"""§4.67: base fija, solo se entrena la rama nueva; elección de tasa y decisión."""
import gzip
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.human_bc import bc_branch_report as R  # noqa: E402
from showdown.human_bc import train_bc as T  # noqa: E402
from tests.test_bc_advanced import _args, _series_rows, _shards  # noqa: E402


def _w(p):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    a = PPOAgent(PPOConfig(device='cpu'))
    a.load(p)
    return a.net.state_dict()


def _same_base(a, b, branch):
    return all(torch.equal(v, b[k]) for k, v in a.items()) and any(k.startswith(branch) for k in b)


def test_combate_solo_cambia_la_rama_y_aprende_historia(tmp_path):
    from showdown.human_bc.bc_compare import combat_nll
    _shards(tmp_path, games=240)                       # con 48 partidas el resultado es ruido
    T.train(_args(tmp_path, tmp_path / 'base', epochs=3))
    init = str(tmp_path / 'base' / 'bc.pt')
    r = {k: T.train(_args(tmp_path, tmp_path / f'k{k}', init=init, epochs=10, patience=10, lr=1e-3, turn_memory=k, freeze_base=True))
         for k in (1, 4)}
    assert r[4]['base_congelada'] and r[4]['mejor_epoca'] > 0
    assert _same_base(_w(init), _w(tmp_path / 'k4' / 'bc.pt'), 'tmem.')
    d = T.load_dataset(tmp_path)
    te = np.flatnonzero((d['split'] == 2) & (d['turno'] > 0))
    nll = {}
    for n in ('base', 'k1', 'k4'):
        s, c = combat_nll(tmp_path / n / 'bc.pt', d, te, 'cpu')
        nll[n] = s.sum() / c.sum()
    assert nll['k4'] < min(nll['base'], nll['k1']) - 0.2, nll


def test_sin_mejora_queda_la_red_de_origen(tmp_path):
    _shards(tmp_path)
    T.train(_args(tmp_path, tmp_path / 'base', epochs=2))
    r = T.train(_args(tmp_path, tmp_path / 'x', init=str(tmp_path / 'base' / 'bc.pt'), epochs=2, lr=0.0, turn_memory=4, freeze_base=True))
    assert r['mejor_epoca'] == 0
    b = json.loads((tmp_path / 'base' / 'bc_result.json').read_text(encoding='utf-8'))
    assert r['test']['nll'] == pytest.approx(b['test']['nll'], abs=1e-4)
    with pytest.raises(ValueError):
        T.train(_args(tmp_path, tmp_path / 'y', freeze_base=True))


def test_vista_previa_solo_cambia_la_rama(tmp_path):
    from showdown.human_bc import preview_bc as P
    rows = [{**r, 'id': f'{k}-{r["id"]}', 'serie_u': k / 10, 'jugador': f'{r["jugador"]}{k}', 'split': [0, 0, 1, 2][k % 4]}
            for k in range(12) for r in _series_rows()]
    with gzip.open(tmp_path / 'preview.jsonl.gz', 'wt', encoding='utf-8') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    a = dict(batch=16, limit=None, epochs=4)
    P.train(_args(tmp_path, tmp_path / 'base', **a))
    init = tmp_path / 'base' / 'preview_bc.pt'
    r = P.train(_args(tmp_path, tmp_path / 'ctx', init=str(init), ctx=True, freeze_base=True, **{**a, 'lr': 1e-2}))
    A, B = (P.build_agent(str(p), 'cpu')[0].net.state_dict() for p in (init, tmp_path / 'ctx' / 'preview_bc.pt'))
    assert r['mejor_epoca'] > 0 and _same_base(A, B, 'ctx.') and B['ctx.2.weight'].abs().max() > 0
    with pytest.raises(ValueError):
        P.train(_args(tmp_path, tmp_path / 'z', init=str(init), freeze_base=True, **a))


def test_tasa_y_decision(tmp_path):
    for arm, f in R.ARMS.items():
        for lr, v in (('3e-4', 1.2), ('1e-3', 1.1)):
            for s in R.SEEDS:
                p = tmp_path / f'{arm}_lr{lr}_s{s}'
                p.mkdir()
                (p / f).write_text(json.dumps({'val': {'nll': v + s / 100}, 'mejor_epoca': s}), encoding='utf-8')
    lr = R.pick_lr(tmp_path)
    assert {a: x['lr'] for a, x in lr.items()} == dict.fromkeys(R.ARMS, '1e-3')
    y = {'n': 9, 'jugadores': 12, 'nll_viejo': 1.0, 'nll_nuevo': 0.9, 'dif': -0.1, 'lo': -0.2, 'hi': -0.05, 'por_semilla': [-0.1] * 3}
    pz = {'total': y, 'con_historia': y, 'clase': {'clima': y}}
    h = {'p_holm': 0.01, 'pasa': True}
    n = {'piezas': {k: pz for k in ('combate', 'historia', 'vista previa')}, 'holm': {'R-RC1': h, 'R-RC2': h}, 'lr': lr,
         'R-RC1': True, 'R-RC2': True, 'R-RC3': True, 'medir': []}
    w = lambda: (tmp_path / 'nll.json').write_text(json.dumps(n), encoding='utf-8')  # noqa: E731
    w()
    assert R.decide(tmp_path)['cambia'] is False
    (tmp_path / 'diag').mkdir()
    for a, lost in (('base', 0), ('tm8', 40), ('ctx', 0)):
        for c in ('clima', 'sin_plan', 'tailwind', 'terreno', 'trick_room'):
            g = [{'serie': k, 'res': 'loss' if k < lost else 'win'} for k in range(60) for _ in range(2)]
            (tmp_path / 'diag' / f'fuerza_{a}_{c}.json').write_text(json.dumps({'partidas': g}), encoding='utf-8')
    n['medir'] = ['tm8', 'ctx']
    w()
    r = R.decide(tmp_path)
    assert (r['combate'], r['vista_previa'], r['cambia']) == ('tm8', 'pv_base', True)
    assert 'R-RC3' in (tmp_path / 'rama.md').read_text(encoding='utf-8')
