"""Fase 3 (protocolo §4.24): tarea auxiliar de modelado del rival en PPO y DDQN."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from showdown.rl import aux_targets as AX
from showdown.rl.constants import JOINT_ACTION_N, MEM_DIM, OBS_DIM, OBS_DIM_MEMORY, SLOT_ACTION_N

from tests.test_series_memory_v3 import GAME, _msgs  # partida sintética: el rival (p1) abre Pelipper + Farigiraf


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ('RL_OBS_SERIES_MEMORY', 'RL_MASK_PROTECT_STREAK', 'RL_SERIES_BO3', 'PREVIEW_SERIES_CONDITION',
              'RL_AUX_TARGETS'):
        monkeypatch.setenv(k, '')
        monkeypatch.delenv(k)


def _battle():
    return SimpleNamespace(finished=True, won=False, player_role='p2', _replay_data=_msgs(GAME))


def test_labels_and_targets():
    lab = AX.labels_from_battle(_battle())
    assert lab['pelipper'] == (1, 1) and lab['farigiraf'] == (1, 1)
    assert lab['basculegion'] == (1, 0) and lab['archaludon'] == (1, 0)
    assert AX.labels_from_battle(SimpleNamespace(finished=False)) is None
    t, m = AX.targets_for(('pelipper', 'basculegion', 'kingambit', '', 'farigiraf', 'archaludon'), lab)
    assert list(t[:6]) == [1, 1, 0, 0, 1, 1] and list(t[6:]) == [1, 0, 0, 0, 1, 0]
    assert list(m[:6]) == [1, 1, 1, 0, 1, 1] and list(m[6:]) == list(m[:6])   # bloque vacío: sin objetivo


def test_ppo_buffer_backfills_episode_labels():
    from showdown.rl.ppo.buffer import RolloutBuffer
    b = RolloutBuffer(capacity=8, obs_dim=4)
    lab = AX.labels_from_battle(_battle())
    sp = ('pelipper', 'farigiraf', 'kingambit', '', '', '')
    kw = dict(obs=np.zeros(4), a1=0, a2=0, logp=0.0, reward=0.0, value=0.0,
              m1=np.ones(SLOT_ACTION_N), m2=np.ones(SLOT_ACTION_N))
    b.add(terminated=False, aux_species=sp, **kw)
    b.add(terminated=False, aux_species=None, **kw)               # sin especies: sin objetivo
    b.add(terminated=True, aux_species=sp, aux_labels=lab, **kw)
    b.add(terminated=False, aux_species=sp, **kw)                 # episodio siguiente, aún sin etiquetas
    d = b.get()
    assert d['aux_m'][0].sum() == 6 and d['aux_m'][1].sum() == 0 and d['aux_m'][2].sum() == 6
    assert d['aux_m'][3].sum() == 0
    assert list(d['aux_t'][0][:3]) == [1, 1, 0] and list(d['aux_t'][0][6:9]) == [1, 1, 0]


def test_ppo_aux_head_trains_and_warm_start_preserves_policy(tmp_path):
    torch = pytest.importorskip('torch')
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    base = PPOAgent(PPOConfig(seed=1))
    path = base.save(tmp_path / 'base.pt')
    agent = PPOAgent(PPOConfig(seed=2, series_memory=True, aux_coef=0.1, rollout_steps=8, minibatch_size=4,
                               epochs=1))
    info = agent.init_from_previous(path)
    assert agent.net.aux is not None and 'aux.weight' in info['nuevas']
    rng = np.random.default_rng(0)
    obs = rng.random((3, OBS_DIM)).astype(np.float32)
    mem = rng.random((3, MEM_DIM)).astype(np.float32)
    base.net.eval()
    agent.net.eval()
    with torch.no_grad():
        za, _, va = base.net(torch.as_tensor(obs))
        zb, _, vb = agent.net(torch.as_tensor(np.concatenate([obs, mem], axis=1)))
    np.testing.assert_allclose(za.numpy(), zb.numpy(), rtol=1e-5, atol=1e-5)   # la cabeza nueva no cambia la política
    np.testing.assert_allclose(va.numpy(), vb.numpy(), rtol=1e-5, atol=1e-5)
    lab = AX.labels_from_battle(_battle())
    sp = ('pelipper', 'farigiraf', 'kingambit', '', '', '')
    for t in range(8):
        agent.observe(obs=rng.random(OBS_DIM_MEMORY).astype(np.float32), a1=0, a2=0, logp=-1.0, reward=0.0,
                      value=0.0, terminated=(t % 4 == 3), m1=np.ones(SLOT_ACTION_N), m2=np.ones(SLOT_ACTION_N),
                      aux_species=sp, aux_labels=lab if t % 4 == 3 else None)
    out = agent.update()
    assert 'aux_loss' in out and 0.0 <= out['aux_acc'] <= 1.0
    p = agent.save(tmp_path / 'aux.pt')
    back = PPOAgent(PPOConfig())
    back.load(p)
    assert back.net.aux is not None and back.cfg.aux_coef == 0.1
    plain = PPOAgent(PPOConfig(aux_coef=0.1))
    plain.load(path)                                             # checkpoint sin cabeza auxiliar: se carga sin ella
    assert plain.net.aux is None and plain.cfg.aux_coef == 0.0


def test_ddqn_aux_head_backfills_replay_and_trains(tmp_path):
    pytest.importorskip('torch')
    from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig
    kw = dict(replay_capacity=64, replay_device='cpu', dropout=0.0, batch_size=4, warmup_steps=0, train_freq=1)
    v1 = DDQNAgent(DDQNConfig(seed=1, **kw))
    path = v1.save(tmp_path / 'v1.pt')
    agent = DDQNAgent(DDQNConfig(seed=2, series_memory=True, aux_coef=0.1, **kw))
    info = agent.init_from_previous(path)
    assert agent.online.aux is not None and 'aux.weight' in info['nuevas']
    lab = AX.labels_from_battle(_battle())
    sp = ('pelipper', 'farigiraf', 'kingambit', '', '', '')
    rng = np.random.default_rng(0)
    out = None
    for t in range(8):
        o = agent.observe(s=rng.random(OBS_DIM_MEMORY), a=0, r=0.0, s_next=rng.random(OBS_DIM_MEMORY),
                          terminated=(t % 4 == 3), m_next=np.ones(JOINT_ACTION_N), env_index=t % 2,
                          aux_species=sp, aux_labels=lab if t % 4 == 3 else None)
        out = o or out
    assert agent.replay._aux_m[:8].sum() > 0
    agent.replay._sample_idx(4, np.random.default_rng(1))
    at, am = agent.replay.aux_last()
    assert at.shape == (4, AX.AUX_DIM) and am.shape == (4, AX.AUX_DIM)
    m = agent.learn()
    assert 'aux_loss' in m
    p = agent.save(tmp_path / 'aux.pt')
    back = DDQNAgent(DDQNConfig(**kw))
    back.load(p)
    assert back.online.aux is not None


def test_series_options_aux(monkeypatch):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    from showdown.rl.series_options import apply_series_options
    agent = PPOAgent(PPOConfig())
    meta = apply_series_options(agent, {'series_memory': 1, 'aux_coef': 0.1})
    import os
    assert meta['aux_coef'] == 0.1 and agent.net.aux is not None and os.environ['RL_AUX_TARGETS'] == '1'
    assert agent.obs_dim == OBS_DIM_MEMORY


def test_series_options_aux_without_memory(monkeypatch):
    """§4.25, brazo A: tarea auxiliar sin memoria de serie, en series BO3."""
    import os
    from showdown.rl.observation import OBS_DIM
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    from showdown.rl.series_options import apply_series_options
    for k in ('RL_AUX_TARGETS', 'RL_SERIES_BO3', 'RL_OBS_SERIES_MEMORY', 'RL_MASK_PROTECT_STREAK',
              'PREVIEW_SERIES_CONDITION'):
        monkeypatch.setenv(k, '')      # registra el valor para restaurarlo al terminar
        monkeypatch.delenv(k)
    agent = PPOAgent(PPOConfig())
    meta = apply_series_options(agent, {'series_memory': 0, 'series_bo3': 1, 'aux_coef': 0.1})
    assert agent.net.aux is not None and agent.obs_dim == OBS_DIM and not meta['series_memory']
    assert os.environ['RL_AUX_TARGETS'] == '1' and os.environ['RL_SERIES_BO3'] == '1'
    assert os.environ['RL_OBS_SERIES_MEMORY'] == '0'


def test_series_options_reward_hp_self(monkeypatch):
    """§4.25, brazo R: --reward-hp-self fija RL_REWARD_HP_SELF y queda en train_meta; sin el flag no se toca."""
    import os
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    from showdown.rl.series_options import apply_series_options
    for k in ('RL_REWARD_HP_SELF', 'RL_AUX_TARGETS', 'RL_SERIES_BO3', 'RL_OBS_SERIES_MEMORY',
              'RL_MASK_PROTECT_STREAK', 'PREVIEW_SERIES_CONDITION'):
        monkeypatch.setenv(k, '')      # registra el valor para restaurarlo al terminar
        monkeypatch.delenv(k)
    meta = apply_series_options(PPOAgent(PPOConfig()), {})
    assert meta['reward_hp_self'] == 0.0 and 'RL_REWARD_HP_SELF' not in os.environ
    meta = apply_series_options(PPOAgent(PPOConfig()), {'reward_hp_self': 1.0})
    assert meta['reward_hp_self'] == 1.0 and os.environ['RL_REWARD_HP_SELF'] == '1.0'
