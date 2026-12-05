"""BC6 (protocolo §4.37): turnos del campo, bloque de plan del rival, simetría, arranque y vista previa por arquetipo."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from showdown.inference_sim.team_factory import active_teams
from showdown.rl import pe_adapter as PE
from showdown.rl import team_preview_obs as P
from showdown.rl.constants import OBS_DIM, OBS_DIM_MEMORY, PLAN_DIM
from showdown.rl.snapshot import BattleSnapshot, FieldSnapshot, MonSnapshot, SideSnapshot


class K:
    def __init__(self, name):
        self.name = name


def _mon(ms, *, own: bool, active: bool) -> MonSnapshot:
    stats = P.stats_from_sp(ms.species, ms.sp, ms.nature) if own else None
    return MonSnapshot(species=ms.species, ots_species=ms.species, hp_pct=100.0, types=(),
                       ability=P.to_id(ms.ability), item=P.to_id(ms.item), moves=tuple(P.to_id(m) for m in ms.moves),
                       move_pps=(16, 16, 16, 16), is_active=active, stats=stats, nature='' if own else ms.nature,
                       seen=True)


def _snap(foe_team=None, field: FieldSnapshot = None, turn: int = 3) -> BattleSnapshot:
    a = active_teams()[0]
    b = foe_team or active_teams()[1]
    our = [_mon(m, own=True, active=i < 2) for i, m in enumerate(a.mons[:4])]
    foe = [_mon(m, own=False, active=i < 2) for i, m in enumerate(b.mons)]
    return BattleSnapshot(turn=turn, our=SideSnapshot(active=our[:2], bench=our[2:4], reserve=our[2:4]),
                          foe=SideSnapshot(active=foe[:2], bench=foe[2:4], reserve=foe[2:]),
                          field=field or FieldSnapshot(), avail_moves=(our[0].moves, our[1].moves),
                          avail_switches=((our[2].species, our[3].species),) * 2)


def _team_of_class(cls):
    from showdown.rl.foe_pool import _plan_class
    for t in active_teams():
        if _plan_class(t) == cls:
            return t
    pytest.skip(f'sin equipos de clase {cls}')


# --------------------------------------------------------------------------- turnos del campo

def test_left_counts_down_and_clips():
    assert PE._left(4, 5, 5) == 4.0
    assert PE._left(1, 9, 5) == 0.0
    assert PE._left(None, 3, 5) == 0.0


def test_field_left_from_poke_env_state():
    b = SimpleNamespace(turn=6)
    out = PE._field_left(b, {K('RAINDANCE'): 4}, {K('TRICK_ROOM'): 5, K('PSYCHIC_TERRAIN'): 2},
                         {K('TAILWIND'): 6}, {K('TAILWIND'): 3})
    assert out == {'weather_left': 3.0, 'terrain_left': 1.0, 'trick_room_left': 4.0, 'our_tailwind_left': 4.0,
                   'opp_tailwind_left': 1.0}
    assert all(v == 0.0 for v in PE._field_left(b, {}, {}, {}, {}).values())


def test_foe_plan_events_incremental_and_reset():
    b = SimpleNamespace(player_role='p1', _replay_data=[
        ['', 'move', 'p2a: Hatterene', 'Trick Room', 'p1a: X'],
        ['', 'move', 'p1a: X', 'Tailwind'],
        ['', '-fieldstart', 'move: Trick Room', '[of] p2a: Hatterene'],
    ])
    ev = PE.foe_plan_events(b)
    assert 'move:trickroom' in ev and 'field:trickroom' in ev and 'move:tailwind' not in ev
    b._replay_data += [['', '-weather', 'RainDance'], ['', '-weather', 'RainDance', '[upkeep]'],
                       ['', '-sidestart', 'p2: rival', 'move: Tailwind'], ['', '-sidestart', 'p1: yo', 'move: Tailwind'],
                       ['', '-fieldstart', 'move: Grassy Terrain']]
    ev = set(PE.foe_plan_events(b))
    assert {'weather:raindance', 'tailwind', 'terrain:grassyterrain', 'move:trickroom'} <= ev
    b._replay_data = [['', 'move', 'p2a: Y', 'Protect']]  # otra partida en el mismo objeto
    assert set(PE.foe_plan_events(b)) == {'move:protect'}


def test_field_block_uses_left_only_when_on():
    from showdown.rl.observation import build_observation, obs_layout
    f0 = obs_layout()['field'][0]
    snap = _snap(field=FieldSnapshot(trick_room=True, trick_room_turns=0, trick_room_left=3.0,
                                     opp_tailwind=True, opp_tailwind_left=2.0))
    off = build_observation(snap, field_turns=False)
    on = build_observation(snap, field_turns=True)
    assert off[f0 + 13] == 0.0 and on[f0 + 13] == pytest.approx(3 / 5)
    assert on[f0 + 17] == pytest.approx(2 / 4)
    mask = np.ones(OBS_DIM, bool)
    mask[[f0 + k for k in (5, 11, 13, 15, 17)]] = False
    np.testing.assert_array_equal(off[mask], on[mask])


# --------------------------------------------------------------------------- bloque del plan rival

def test_foe_plan_block_appended_and_consistent():
    from showdown.rl.foe_plan_obs import CLASSES, TRIED_IDX
    from showdown.rl.observation import build_observation
    tr = _team_of_class('trick_room')
    snap = _snap(foe_team=tr, turn=1)
    base = build_observation(snap)
    full = build_observation(snap, foe_plan=True)
    assert full.shape == (OBS_DIM + PLAN_DIM,)
    np.testing.assert_array_equal(full[:OBS_DIM], base)
    blk = full[OBS_DIM:]
    assert blk[:len(CLASSES)].sum() == 1.0 and blk[CLASSES.index('trick_room')] == 1.0
    assert blk[9] == 1.0 and blk[10] == 0.0 and blk[TRIED_IDX] == 0.0
    tried = _snap(foe_team=tr, turn=4, field=FieldSnapshot(foe_plan_events=('move:trickroom',)))
    assert build_observation(tried, foe_plan=True)[OBS_DIM + TRIED_IDX] == 1.0
    on = _snap(foe_team=tr, field=FieldSnapshot(trick_room=True, trick_room_left=4.0))
    v = build_observation(on, foe_plan=True)[OBS_DIM:]
    assert v[5] == 1.0 and v[6] == 0.0 and v[7] == 0.0  # con el campo activo no marca huecos


def test_foe_plan_with_memory_goes_last():
    from showdown.rl.observation import build_observation
    full = build_observation(_snap(), memory=True, foe_plan=True)
    assert full.shape == (OBS_DIM_MEMORY + PLAN_DIM,)
    np.testing.assert_array_equal(full[:OBS_DIM_MEMORY], build_observation(_snap(), memory=True))


def test_obs_check_plan_class():
    from showdown.human_bc.obs_check import ObsCheck
    from showdown.rl.observation import build_observation
    tr = _team_of_class('trick_room')
    snap = _snap(foe_team=tr)
    obs = build_observation(snap, foe_plan=True)
    chk = ObsCheck(foe_class='trick_room', foe_plan=True)
    battle = SimpleNamespace(fields={}, weather={}, side_conditions={}, opponent_side_conditions={})
    chk.step(obs, snap, battle)
    assert chk.summary()['coincidencia']['plan_rival_clase'] == 1.0


# --------------------------------------------------------------------------- simetría

@pytest.mark.parametrize('dim', [OBS_DIM + PLAN_DIM, OBS_DIM_MEMORY + PLAN_DIM])
def test_symmetry_with_plan_block(dim):
    from showdown.rl import symmetry as SYM
    from showdown.rl.foe_plan_obs import SLOT_IDX
    Pm = SYM.obs_perms(dim)
    x = np.arange(dim)
    for g in range(8):
        np.testing.assert_array_equal(x[Pm[g]][Pm[g]], x)
    base = dim - PLAN_DIM
    foe = Pm[SYM.BIT_FOE]
    assert foe[base + SLOT_IDX[0]] == base + SLOT_IDX[1] and foe[base + SLOT_IDX[1]] == base + SLOT_IDX[0]
    np.testing.assert_array_equal(Pm[SYM.BIT_OUR][base:], np.arange(base, dim))


# --------------------------------------------------------------------------- arranque que no cambia la función

def _clear_env(monkeypatch):
    for k in ('RL_OBS_SERIES_MEMORY', 'RL_MASK_PROTECT_STREAK', 'RL_SERIES_BO3', 'PREVIEW_SERIES_CONDITION',
              'RL_AUX_TARGETS', 'RL_OBS_FIELD_TURNS', 'RL_OBS_FOE_PLAN'):
        monkeypatch.setenv(k, '')
        monkeypatch.delenv(k)


def _turn_cols():
    from showdown.rl.observation import obs_layout
    f0 = obs_layout()['field'][0]
    return [f0 + k for k in (5, 11, 13, 15, 17)]


def test_ppo_bc6_warm_start(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    _clear_env(monkeypatch)
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    from showdown.rl.series_options import apply_series_options
    src = PPOAgent(PPOConfig(seed=1, series_memory=True))
    path = src.save(tmp_path / 'v4.pt')
    new = PPOAgent(PPOConfig(seed=2))
    meta = apply_series_options(new, {'series_memory': 1, 'obs_field_turns': 1, 'obs_foe_plan': 1,
                                      'init_from': str(path)})
    assert new.obs_dim == OBS_DIM_MEMORY + PLAN_DIM and meta['init_info']['turnos_en_cero'] > 0
    rng = np.random.default_rng(0)
    obs = rng.random((4, OBS_DIM_MEMORY)).astype(np.float32)
    obs[:, _turn_cols()] = 0.0  # en el origen los turnos siempre valieron 0
    plan = rng.random((4, PLAN_DIM)).astype(np.float32)
    with torch.no_grad():
        za, _, va = src.net(torch.as_tensor(obs))
        zb, _, vb = new.net(torch.as_tensor(np.concatenate([obs, plan], axis=1)))
        obs2 = obs.copy()
        obs2[:, _turn_cols()] = 0.7  # ahora los turnos llegan llenos: al arrancar no cambian la decisión
        zc, _, _ = new.net(torch.as_tensor(np.concatenate([obs2, plan], axis=1)))
    np.testing.assert_allclose(za.numpy(), zb.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(va.numpy(), vb.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(zb.numpy(), zc.numpy(), rtol=1e-5, atol=1e-5)
    fresh = PPOAgent(PPOConfig())
    fresh.load(new.save(tmp_path / 'bc6.pt'))
    assert fresh.cfg.obs_field_turns and fresh.cfg.obs_foe_plan and fresh.obs_dim == OBS_DIM_MEMORY + PLAN_DIM


def test_ddqn_bc6_warm_start(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    _clear_env(monkeypatch)
    from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig
    from showdown.rl.series_options import apply_series_options
    kw = dict(replay_capacity=64, replay_device='cpu', dropout=0.0)
    src = DDQNAgent(DDQNConfig(seed=1, **kw))
    path = src.save(tmp_path / 'v3.pt')
    new = DDQNAgent(DDQNConfig(seed=2, **kw))
    meta = apply_series_options(new, {'series_memory': 0, 'obs_field_turns': 1, 'obs_foe_plan': 1,
                                      'init_from': str(path)})
    assert new.obs_dim == OBS_DIM + PLAN_DIM and new.replay.obs_dim == OBS_DIM + PLAN_DIM
    assert meta['init_info']['turnos_en_cero'] > 0
    rng = np.random.default_rng(1)
    obs = rng.random((3, OBS_DIM)).astype(np.float32)
    obs[:, _turn_cols()] = 0.0
    plan = rng.random((3, PLAN_DIM)).astype(np.float32)
    src.online.eval()
    new.online.eval()
    with torch.no_grad():
        qa = src.online(torch.as_tensor(obs)).numpy()
        x = torch.as_tensor(np.concatenate([obs, plan], axis=1))
        qb, qt = new.online(x).numpy(), new.target(x).numpy()
    np.testing.assert_allclose(qa, qb, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(qb, qt, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- vista previa contra arquetipos

def test_preview_foe_sampling_follows_arq4_weights(monkeypatch):
    from showdown.rl.foe_pool import _plan_class
    from showdown.rl.team_preview_env import TeamPreviewEnv
    monkeypatch.setenv('PS_TEAM_SPLIT', 'fit')
    env = TeamPreviewEnv(seed=0, backend='mock')

    by_name = {t.name: t for t in env._metavgc_teams()}

    def share():
        cls = [_plan_class(by_name[env._sample_metavgc_context()['foe_team']]) for _ in range(300)]
        return sum(c != 'sin plan' for c in cls) / len(cls)
    monkeypatch.delenv('PREVIEW_FOE_ARQ4_WEIGHTS', raising=False)
    base = share()
    monkeypatch.setenv('PREVIEW_FOE_ARQ4_WEIGHTS', '1')
    assert share() > base


def test_preview_live_accepts_arq4_pilot():
    from showdown.rl import preview_live as L
    assert 'greedy_joint_arq4' in L.PILOTS and L.ARQ_PILOT_LEVEL['greedy_joint_arq4'] == 4
