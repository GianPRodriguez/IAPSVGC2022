"""BC avanzado (protocolo §4.62): memoria por turnos y contexto de la serie en la vista previa."""
import gzip
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.human_bc import build_dataset as B  # noqa: E402
from showdown.human_bc import train_bc as T  # noqa: E402
from showdown.rl.constants import SLOT_ACTION_N, obs_dim_for  # noqa: E402
from tests.test_human_bc_foe import SHEET  # noqa: E402

DIM = obs_dim_for(True)


def _args(tmp, out, **kw):
    return T.argparse.Namespace(**{**dict(data=str(tmp), out=str(out), name='p', init=None, compare=None, min_rating=0,
                                          min_rating_q=None, epochs=1, patience=5, batch=64, lr=1e-3, weight_decay=0.0,
                                          device='cpu', seed=0), **kw})


def _shards(tmp, games=48, turns=4, seed=0):
    """La acción de cada turno es la primera feature de la obs del turno ANTERIOR: sin historia no se puede acertar."""
    rng = np.random.default_rng(seed)
    n = games * turns
    m = np.zeros((n, SLOT_ACTION_N), dtype=bool)
    m[:, :4] = True
    a = rng.integers(0, 4, size=n)
    obs = np.zeros((n, DIM), dtype=np.float16)
    obs[np.arange(n), a] = 5.0
    lab = np.where(np.arange(n) % turns == 0, 0, np.roll(a, 1))
    y = np.zeros((n, SLOT_ACTION_N), dtype=np.uint8)
    y[np.arange(n), lab] = 1
    meta = [(f'anon_{i // turns}', 1500, [0, 0, 0, 1, 2, 0][(i // turns) % 6], 0, i % turns, f'g{i // turns // 2}', 'tailwind', 1, 0,
             1, 1, 0.5) for i in range(n)]
    cut = n // 2 + 1                                  # un corte de fragmento en mitad de una partida
    for k, sl in enumerate((slice(0, cut), slice(cut, n))):
        B.write_shard(tmp, k, {'obs': list(obs[sl]), 'm0': list(m[sl]), 'm1': list(m[sl]), 'y0': list(y[sl]),
                               'y1': list(y[sl]), 'meta': meta[sl]})


def test_indice_de_historia(tmp_path):
    _shards(tmp_path)
    d = T.load_dataset(tmp_path)
    h = T.history_index(d, 3)
    assert h[0].tolist() == [-1, -1, 0] and h[3].tolist() == [1, 2, 3]
    assert h[4].tolist() == [-1, -1, 4]                # otro jugador de la misma partida: historia nueva
    cut = len(h) // 2 + 1
    assert cut % 4 and h[cut].tolist()[1] == cut - 1   # la historia cruza el corte entre fragmentos
    x = T.gather_obs(d['obs'], np.array([4, 5]), h)
    assert x.shape == (2, 3 * DIM) and not x[0, :2 * DIM].any() and np.array_equal(x[1, 2 * DIM:], d['obs'][5].astype(np.float32))


def test_memoria_de_turnos_no_cambia_la_salida_inicial_y_se_guarda(tmp_path):
    ag, _ = T.build_agent(None, 'cpu')
    x = torch.randn(5, DIM)
    a1 = torch.arange(5)
    ag.net.eval()
    before = ag.net(x, a1=a1)
    ag.add_turn_memory(8)
    ag.net.eval()
    seq = torch.cat([torch.randn(5, 7 * DIM), x], dim=1)
    seq[2, :5 * DIM] = 0                                # relleno
    for z in (ag.net(x, a1=a1), ag.net(seq, a1=a1)):
        assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(before, z))
    torch.nn.init.normal_(ag.net.tmem.out.weight, std=0.1)
    assert not torch.allclose(ag.net(seq)[0], ag.net(x)[0])
    pad = seq.clone()
    pad[2, :5 * DIM] = 0.0
    short = torch.cat([seq[2:3, 5 * DIM:]], dim=1)
    assert torch.allclose(ag.net(pad)[0][2:3], ag.net(short)[0], atol=1e-4)   # el relleno no influye
    ag.save(tmp_path / 'm.pt')
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    b = PPOAgent(PPOConfig(device='cpu'))
    b.load(tmp_path / 'm.pt')
    b.net.eval()
    assert b.cfg.turn_memory == 8 and torch.allclose(b.net(seq)[0], ag.net(seq)[0])
    with pytest.raises(ValueError):
        b.use_vec_buffer(2)
    old, _ = T.build_agent(None, 'cpu')
    old.save(tmp_path / 'o.pt')
    b.load(tmp_path / 'o.pt')
    assert b.net.tmem is None


def test_entrenar_con_memoria_aprende_lo_que_depende_del_turno_anterior(tmp_path):
    from showdown.human_bc.bc_compare import combat_nll
    _shards(tmp_path)
    res = {}
    for name, k in (('sin', 0), ('con', 4)):
        T.train(_args(tmp_path, tmp_path / name, epochs=25, patience=25, turn_memory=k, lr=2e-3))
        d = T.load_dataset(tmp_path)
        te = np.flatnonzero((d['split'] == 2) & (d['turno'] > 0))
        s, n = combat_nll(tmp_path / name / 'bc.pt', d, te, 'cpu')
        res[name] = s.sum() / n.sum()
    assert res['con'] < res['sin'] - 0.4, res


def test_historia_en_vivo_no_duplica_la_misma_decision():
    from showdown.human_bc.foe import TurnHistory
    h = TurnHistory()
    b = lambda tag, rq: types.SimpleNamespace(battle_tag=tag, last_request={'rqid': rq}, turn=1)  # noqa: E731
    h.stack(b('x', 1), np.array([1.0, 1.0]), 3)
    h.stack(b('x', 2), np.array([2.0, 2.0]), 3)
    assert h.stack(b('x', 2), np.array([3.0, 3.0]), 3).tolist() == [0, 0, 1, 1, 3, 3]
    assert h.stack(b('y', 3), np.array([4.0, 4.0]), 3).tolist() == [0, 0, 0, 0, 4, 4]


def _series_rows():
    names = [m['name'] for m in SHEET]
    pick = lambda ix: [names[i] for i in ix]  # noqa: E731
    rows = []
    for g, (own, foe, won) in enumerate((([0, 2, 4, 1], [5, 3, 0, 1], 1), ([1, 3, 0, 2], [5, 4, 2, 1], 0),
                                         ([2, 0, 1, 3], [0, 1, 2, 3], 1)), start=1):
        base = {'rating': 1500, 'clase': 'tailwind', 'partida': g, 'id': f's-g{g}', 'serie_u': 0.25, 'reg': 1}
        rows.append({**base, 'propios': SHEET, 'rival': SHEET[::-1], 'abre': pick(own)[:2], 'llevados': pick(own),
                     'jugador': 'yo', 'gano': won, 'split': 0})
        rows.append({**base, 'propios': SHEET[::-1], 'rival': SHEET, 'abre': pick(foe)[:2], 'llevados': pick(foe),
                     'jugador': 'otro', 'gano': 1 - won, 'split': 1})
    return rows


def test_contexto_de_datos_y_en_vivo_coinciden():
    from showdown.human_bc import preview_ctx as C
    from showdown.human_bc.foe import foe_record_from_agent_battle
    from showdown.human_bc.teams import monset_from_sheet
    from showdown.rl.frozen_preview import _pad6
    from showdown.rl.team_preview_obs import mon_feat_from_monset
    rows = _series_rows()
    ix = C.series_index(rows)
    own = _pad6([mon_feat_from_monset(monset_from_sheet(m), public_only=False) for m in SHEET])
    foe = _pad6([mon_feat_from_monset(monset_from_sheet(m), public_only=True) for m in SHEET[::-1]])
    first = C.ctx_vector(own, foe, C.dataset_past(rows[0], *ix), 1)
    assert first[:3].tolist() == [1, 0, 0] and not first[3:44].any()       # partida 1: nada del futuro
    third = C.ctx_vector(own, foe, C.dataset_past(rows[4], *ix), 3)
    assert third[:8].tolist() == [0, 0, 1, 0.5, 0.5, 0, 1, 1]
    assert third[8:26].reshape(6, 3)[0].tolist() == [1.0, 0.5, 1.0]        # Pokémon 0: traído 2/2, abrió 1/2, última sí
    # En vivo: el BC es p2 y el agente p1; los registros salen del protocolo.
    recs = []
    for r, q in ((rows[0], rows[1]), (rows[2], rows[3])):
        msgs = []
        for role, row in (('p2', r), ('p1', q)):
            for k, nm in enumerate(row['llevados']):
                sp = next(m for m in SHEET if m['name'] == nm)['species']
                msgs.append((k // 2, ['', 'switch', f'{role}{"ab"[k % 2]}: {nm}', f'{sp}, L50', '100/100']))
        log = [m for k, m in msgs if k == 0] + [['', 'turn', '1']] + [m for k, m in msgs if k == 1]
        recs.append(foe_record_from_agent_battle(types.SimpleNamespace(_replay_data=log, player_role='p1', won=not r['gano'])))
    assert np.allclose(C.live_ctx(own, foe, recs), third)


def test_vista_previa_con_contexto_entrena_y_carga(tmp_path):
    from showdown.human_bc import preview_bc as P
    from showdown.human_bc.bc_compare import preview_nll
    from showdown.human_bc.preview_ctx import CTX_DIM
    from showdown.rl.frozen_preview import FrozenPreviewPolicy, _pad6
    from showdown.rl.team_preview_obs import OBS_DIM, mon_feat_from_species
    rows = []
    for k in range(10):
        for r in _series_rows():
            rows.append({**r, 'id': f'{k}-{r["id"]}', 'serie_u': k / 10, 'jugador': f'{r["jugador"]}{k}', 'split': [0, 0, 1, 2][k % 4]})
    with gzip.open(tmp_path / 'preview.jsonl.gz', 'wt', encoding='utf-8') as f:
        f.writelines(json.dumps(r) + '\n' for r in rows)
    a = dict(epochs=2, batch=16, limit=None)
    P.train(_args(tmp_path, tmp_path / 'base', **a))
    res = P.train(_args(tmp_path, tmp_path / 'ctx', ctx=True, init=str(tmp_path / 'base' / 'preview_bc.pt'), **a))
    assert res['datos']['con_historia'] == 40
    d, _ = P.load_rows(tmp_path, ctx=True)
    assert d['obs'].shape[1] == OBS_DIM + CTX_DIM
    te = np.flatnonzero(d['split'] == 2)
    for n in ('base', 'ctx'):                                            # el mismo conjunto sirve para los dos
        assert np.isfinite(preview_nll(tmp_path / n / 'preview_bc.pt', d, te, 'cpu')[0]).all()
    old = FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint=str(tmp_path / 'base' / 'preview_bc.pt'))
    new = FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint=str(tmp_path / 'ctx' / 'preview_bc.pt'))
    assert old.available and new.available and (old.ctx_dim, new.ctx_dim) == (0, CTX_DIM)
    f6 = _pad6([mon_feat_from_species(m['species']) for m in SHEET])
    assert new.choose_from_feats(f6, f6)[1].startswith('/team')
    # Añadir la rama no cambia la salida de la red de origen.
    ag, _ = P.build_agent(str(tmp_path / 'base' / 'preview_bc.pt'), 'cpu')
    x = torch.as_tensor(d['obs'][:8])
    z = ag.net(x[:, :OBS_DIM])[0]
    ag.add_ctx(CTX_DIM)
    assert torch.allclose(ag.net(x)[0], z, atol=1e-5)
