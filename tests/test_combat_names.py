"""Nombres nuevos del combate (``combat_vocab='md2'``, protocolo §4.53, rl_env_spec v1.50)."""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from showdown.rl import combat_names as C
from showdown.rl import symmetry as SYM
from showdown.rl.constants import (
    MEM_DIM, N_OUR_MONS, NAMES_DIM, NAMES_PER_MON, OBS_DIM, OBS_DIM_MEMORY, PLAN_DIM, has_names, obs_dim_for,
)
from showdown.rl.observation import build_observation
from tests.test_bc6_obs import _snap, _turn_cols

ROOT = Path(__file__).resolve().parents[1]
ENVS = ('RL_COMBAT_VOCAB', 'RL_OBS_SERIES_MEMORY', 'RL_OBS_FIELD_TURNS', 'RL_OBS_FOE_PLAN', 'RL_SERIES_BO3',
        'RL_MASK_PROTECT_STREAK', 'PREVIEW_SERIES_CONDITION', 'RL_AUX_TARGETS')


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ENVS:
        monkeypatch.setenv(k, '')  # setenv (no delenv): apply_series_options escribe y hay que restaurarlas


def _names(rng, n):
    sp, it, ab = C.table_sizes()
    v = np.stack([rng.integers(0, s, (n, NAMES_DIM // NAMES_PER_MON)) for s in (sp, it, ab, ab)], axis=-1)
    return v.reshape(n, NAMES_DIM).astype(np.float32)


def test_sizes_identify_the_layout():
    dims = [obs_dim_for(m, p, n) for m, p, n in itertools.product((False, True), repeat=3)]
    assert len(set(dims)) == 8
    for m, p, n in itertools.product((False, True), repeat=3):
        assert has_names(obs_dim_for(m, p, n)) == n
    assert max(C.table_sizes()) < 2048  # el replay guarda float16: enteros exactos hasta 2048


def test_tables_cover_md2_exactly_and_in_order():
    d = ROOT / 'showdown' / 'rl' / 'data'
    mc, full = (json.loads((d / f).read_text(encoding='utf-8')) for f in ('preview_vocab.json', 'preview_vocab_md2.json'))
    new, known, sizes = C._tables()
    assert sizes == (201, 104, 140)  # cambiar el vocabulario invalida los checkpoints con combat_vocab=md2
    for k in C.KINDS:
        assert set(new[k]) | known[k] == set(full[k]) and not set(new[k]) & known[k]
        assert sorted(new[k].values()) == list(range(1, len(new[k]) + 1))


def test_default_off_and_block_goes_last(monkeypatch):
    snap = _snap()
    base = build_observation(snap)
    assert base.shape == (OBS_DIM,)
    full = build_observation(snap, memory=True, foe_plan=True, vocab='md2')
    assert full.shape == (OBS_DIM + MEM_DIM + PLAN_DIM + NAMES_DIM,)
    np.testing.assert_array_equal(full[:-NAMES_DIM], build_observation(snap, memory=True, foe_plan=True))
    monkeypatch.setenv('RL_COMBAT_VOCAB', 'md2')
    assert build_observation(snap).shape == (OBS_DIM + NAMES_DIM,)
    # Un rival M-C en un proceso que entrena con md2 pide su propia obs.
    np.testing.assert_array_equal(build_observation(snap, vocab='mc'), base)
    with pytest.raises(ValueError):
        C.check_vocab('md3')


_SUB = r'''
import dataclasses, json
from showdown.rl import combat_names as C
from showdown.rl import team_preview_obs as P
from showdown.rl.observation import build_observation
from tests.test_bc6_obs import _snap
new, _k, _s = C._tables()
out = {}
for s, i, a in (('Heatran', 'Leftovers', 'Flash Fire'), ('Incineroar', 'Sitrus Berry', 'Intimidate'), ('NoExiste', '', '')):
    out[s] = C.mon_names(s, i, a)
snap = _snap()
snap.foe.active[1] = dataclasses.replace(snap.foe.active[1], species='Heatran', ots_species='Heatran', ability='flashfire')
b = build_observation(snap, vocab='md2')[-40:].reshape(10, 4)
out['bloque'] = b[:, 0].tolist()
out['heatran'] = new['species']['heatran']
full = set(P._vocab_file('md2')['species'])
out['megas'] = [[it, list(C.mon_names(sp['name'], it, (sp.get('abilities') or {}).get('0', '')))]
                for it, e in P._dex()['items'].items() if e.get('megaStone')
                for b0 in list(e['megaStone'])[:1] for sp in [P._dex()['species'].get(P.to_id(b0))] if sp]
print(json.dumps(out))
'''


@pytest.mark.parametrize('vocab', ['mc', 'md', 'md2'])
def test_reg_md_names_independent_of_preview_vocab(vocab):
    env = dict(os.environ, CHAMPIONS_DEX='md', PREVIEW_VOCAB=vocab, PYTHONUTF8='1', PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, '-c', _SUB], cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8')
    assert r.returncode == 0, r.stderr[-2000:]
    o = json.loads(r.stdout.strip().splitlines()[-1])
    assert o['Heatran'][0] == o['heatran'] > 0
    assert o['Incineroar'] == [0, 0, 0, 0] and o['NoExiste'] == [0, 0, 0, 0]
    assert o['bloque'][N_OUR_MONS + 1] == o['heatran']  # segundo activo rival
    assert any(v[3] > 0 for _i, v in o['megas'])  # alguna Mega trae una habilidad que M-C no conocía


# --------------------------------------------------------------------------- red, arranque y simetría
def _ppo(seed=1, **kw):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    return PPOAgent(PPOConfig(seed=seed, **kw))


def test_ppo_warm_start_same_decision_and_learns_new_names(tmp_path):
    torch = pytest.importorskip('torch')
    from showdown.rl.series_options import apply_series_options
    src = _ppo(series_memory=True, aux_coef=0.1)
    path = src.save(tmp_path / 'a.pt')
    new = _ppo(seed=2)
    meta = apply_series_options(new, {'series_memory': 1, 'aux_coef': 0.1, 'combat_vocab': 'md2', 'init_from': str(path)})
    assert meta['combat_vocab'] == 'md2' and os.environ['RL_COMBAT_VOCAB'] == 'md2'
    assert new.obs_dim == OBS_DIM_MEMORY + NAMES_DIM
    assert meta['init_info']['ampliados'] == [] and len(meta['init_info']['nuevas']) == 3
    rng = np.random.default_rng(0)
    obs = rng.random((4, OBS_DIM_MEMORY)).astype(np.float32)
    full = torch.as_tensor(np.concatenate([obs, _names(rng, 4)], axis=1))
    with torch.no_grad():
        za, _, va = src.net(torch.as_tensor(obs))
        zb, _, vb = new.net(full)
    assert torch.equal(za, zb) and torch.equal(va, vb)
    # El gradiente llega a las filas usadas y nunca a la 0.
    new.net.zero_grad()
    new.net(full)[2].sum().backward()
    g = new.net.encoder.name_emb['especie'].grad
    used = {int(i) for i in full[:, -NAMES_DIM::NAMES_PER_MON].flatten().tolist()} - {0}
    assert float(g[0].abs().sum()) == 0.0 and any(float(g[i].abs().sum()) > 0 for i in used)
    unused = sorted(set(range(g.shape[0])) - used)
    assert float(g[unused].abs().sum()) == 0.0
    # Con la tabla movida, dos nombres que M-C confunde ya dan salidas distintas.
    with torch.no_grad():
        new.net.encoder.name_emb['especie'].normal_()
        a, b = full[:1].clone(), full[:1].clone()
        a[0, -NAMES_DIM], b[0, -NAMES_DIM] = 5, 6
        assert not torch.allclose(new.net(a)[0], new.net(b)[0])
    again = _ppo()
    again.load(new.save(tmp_path / 'b.pt'))
    assert again.cfg.combat_vocab == 'md2'
    with torch.no_grad():
        assert torch.equal(again.net(full)[0], new.net(full)[0])
    again.load(path)  # y de vuelta a un checkpoint anterior
    assert again.cfg.combat_vocab == 'mc' and again.obs_dim == OBS_DIM_MEMORY


def test_table_equals_one_hot_columns():
    """La suma de la tabla es lo mismo que una columna de entrada propia por nombre en la primera capa."""
    torch = pytest.importorskip('torch')
    from showdown.rl.constants import MON_BLOCK_DIM
    from showdown.rl.encoders import combat_encoder
    enc = combat_encoder(OBS_DIM + NAMES_DIM)
    rng = np.random.default_rng(3)
    for p in enc.name_emb.values():
        torch.nn.init.normal_(p)
    x = torch.as_tensor(np.concatenate([rng.random((1, OBS_DIM)), _names(rng, 1)], axis=1), dtype=torch.float32)
    lin, idx = enc.mlps['mon'][0], x[0, OBS_DIM:].reshape(-1, NAMES_PER_MON).long()
    sizes = C.table_sizes()
    W = torch.cat([lin.weight, *(p.T for p in (enc.name_emb[k] for k in ('especie', 'objeto', 'habilidad')))], dim=1)
    rows = []
    for i in range(idx.shape[0]):
        hot = [torch.zeros(n) for n in sizes]
        for t, j in ((0, idx[i, 0]), (1, idx[i, 1]), (2, idx[i, 2]), (2, idx[i, 3])):
            if j > 0:
                hot[t][j] += 1.0
        rows.append(torch.cat([x[0, i * MON_BLOCK_DIM:(i + 1) * MON_BLOCK_DIM], *hot]))
    want = enc.mlps['mon'][1:](torch.stack(rows) @ W.T + lin.bias).reshape(-1)
    torch.testing.assert_close(enc(x)[0, :want.shape[0]], want, rtol=1e-4, atol=1e-4)


def test_flat_encoder_and_plan_obs_are_rejected():
    pytest.importorskip('torch')
    from showdown.rl.encoders import combat_encoder
    with pytest.raises(ValueError):
        combat_encoder(OBS_DIM + NAMES_DIM, 'flat')
    with pytest.raises(ValueError):
        _ppo(combat_vocab='md2', plan_obs=True)


@pytest.mark.parametrize('src_turns', [False, True])
def test_warm_start_keeps_learned_field_turns(tmp_path, src_turns):
    """Partir de un modelo que ya aprendió con los contadores (BCMD) no los borra; partir de uno sin ellos, sí."""
    pytest.importorskip('torch')
    from showdown.rl.series_options import apply_series_options
    from showdown.rl.warm_start import field_turn_columns
    src = _ppo(series_memory=True, obs_field_turns=src_turns)
    path = src.save(tmp_path / 'a.pt')
    new = _ppo(seed=2)
    meta = apply_series_options(new, {'series_memory': 1, 'obs_field_turns': 1, 'combat_vocab': 'md2',
                                      'init_from': str(path)})
    w = new.net.fc1.weight[:, field_turn_columns(new.net.encoder)]
    if src_turns:
        assert 'turnos_en_cero' not in meta['init_info']
        assert w.equal(src.net.fc1.weight[:, field_turn_columns(src.net.encoder)])
    else:
        assert meta['init_info']['turnos_en_cero'] > 0 and float(w.abs().sum()) == 0.0
    assert field_turn_columns(new.net.encoder) == field_turn_columns(src.net.encoder)
    assert len(_turn_cols()) == 5


def test_symmetry_moves_names_with_their_pokemon():
    lo = OBS_DIM_MEMORY
    dim = lo + NAMES_DIM
    assert SYM.trainable_dim(dim) and SYM.trainable_dim(OBS_DIM + NAMES_DIM)
    assert not SYM.trainable_dim(OBS_DIM_MEMORY + PLAN_DIM)
    P = SYM.obs_perms(dim)
    blk = [list(range(lo + i * NAMES_PER_MON, lo + (i + 1) * NAMES_PER_MON)) for i in range(10)]
    for g in range(SYM.N_ELEMENTS):
        np.testing.assert_array_equal(P[g][:lo], SYM.obs_perms(lo)[g])
        np.testing.assert_array_equal(P[g][P[g]], np.arange(dim))
        order = list(range(10))
        for bit, i, j in ((SYM.BIT_OUR, 0, 1), (SYM.BIT_FOE, 4, 5), (SYM.BIT_BENCH, 2, 3)):
            if g & bit:
                order[i], order[j] = order[j], order[i]
        assert P[g][lo:].tolist() == [c for i in order for c in blk[i]]


def test_ppo_update_uses_symmetry_with_names():
    pytest.importorskip('torch')
    ag = _ppo(series_memory=True, combat_vocab='md2', rollout_steps=16, minibatch_size=8, epochs=1)
    rng = np.random.default_rng(0)
    m = np.ones(40, dtype=np.float32)
    for _ in range(16):
        o = np.concatenate([rng.random(OBS_DIM_MEMORY), _names(rng, 1)[0]]).astype(np.float32)
        a1, a2, lp, v = ag.act(o, m, lambda _a: m)
        ag.observe(obs=o, a1=a1, a2=a2, logp=lp, reward=0.1, value=v, terminated=False, m1=m, m2=m)
    out = ag.update()
    assert 'sym_pi_loss' in out and np.isfinite(out['loss'])
    assert float(ag.net.encoder.name_emb['especie'][0].abs().sum()) == 0.0
    assert float(ag.net.encoder.name_emb['especie'].abs().sum()) > 0.0


def test_ddqn_warm_start_learn_and_bench_dropout(tmp_path):
    torch = pytest.importorskip('torch')
    from showdown.rl.constants import JOINT_ACTION_N
    from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig
    from showdown.rl.ddqn.regularize import foe_bench_dropout, foe_bench_dropout_t
    from showdown.rl.series_options import apply_series_options
    kw = dict(replay_capacity=64, replay_device='cpu', dropout=0.0, batch_size=8)
    src = DDQNAgent(DDQNConfig(seed=1, **kw))
    path = src.save(tmp_path / 'a.pt')
    new = DDQNAgent(DDQNConfig(seed=2, **kw))
    apply_series_options(new, {'series_memory': 0, 'obs_field_turns': 1, 'combat_vocab': 'md2', 'init_from': str(path)})
    rng = np.random.default_rng(1)
    obs = rng.random((3, OBS_DIM)).astype(np.float32)
    obs[:, _turn_cols()] = 0.0
    full = np.concatenate([obs, _names(rng, 3)], axis=1)
    with torch.no_grad():
        src.online.eval()
        assert torch.equal(src.online(torch.as_tensor(obs)), new.online.eval()(torch.as_tensor(full)))
        assert torch.equal(new.online(torch.as_tensor(full)), new.target(torch.as_tensor(full)))
    mask = np.ones(JOINT_ACTION_N, dtype=np.float32)
    for i in range(16):
        o = np.concatenate([rng.random(OBS_DIM), _names(rng, 1)[0]]).astype(np.float32)
        new.replay.add(s=o, a=i, r=1.0, s_next=o, terminated=False, m_next=mask)
        np.testing.assert_array_equal(new.replay.sample(1, rng)[0][0][-NAMES_DIM:] % 1, 0)
    new.learn()
    assert float(new.online.encoder.name_emb['especie'].abs().sum()) > 0.0
    assert float(new.online.encoder.name_emb['especie'][0].abs().sum()) == 0.0
    full[:, -NAMES_DIM:] = 7
    d, _ = foe_bench_dropout(full, 1.0, np.random.default_rng(0))
    n = d[:, -NAMES_DIM:].reshape(3, 10, NAMES_PER_MON)
    assert (n[:, :6] == 7).all() and (n[:, 6:] == 0).all()
    dt, _ = foe_bench_dropout_t(torch.as_tensor(full), 1.0, np.random.default_rng(0))
    np.testing.assert_array_equal(dt.numpy(), d)
