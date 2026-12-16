"""Forma actual + potencial Mega en paralelo (``obs_mega_live``, protocolo §4.56, rl_env_spec v1.52).

Caso de la partida online del 16-12-2026: el Raichu rival con Raichunite Y, aún sin megaevolucionar, se veía con
No Guard (la habilidad de la Mega) y no con Lightning Rod; el Thunderbolt del bot no contaba como atraído.
"""
from __future__ import annotations

import numpy as np
import pytest

from showdown.rl import mega_obs as M
from showdown.rl import symmetry as SYM
from showdown.rl import team_preview_obs as P
from showdown.rl.constants import (
    MEGA_DIM, MEGA_MOVE_DIM, MEGA_PER_MON, N_OUR_MONS, NAMES_DIM, OBS_DIM, OBS_DIM_MEMORY, has_mega, has_names,
    obs_dim_for,
)
from showdown.rl.observation import _profile, build_observation, obs_layout
from showdown.rl.snapshot import MonSnapshot
from tests.test_rl_obs_v2 import _snap

ENVS = ('RL_OBS_MEGA_LIVE', 'RL_COMBAT_VOCAB', 'RL_OBS_SERIES_MEMORY', 'RL_OBS_FIELD_TURNS', 'RL_OBS_FOE_PLAN',
        'RL_OBS_ABILITIES', 'RL_SERIES_BO3', 'RL_MASK_PROTECT_STREAK', 'PREVIEW_SERIES_CONDITION', 'RL_AUX_TARGETS')


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ENVS:
        monkeypatch.setenv(k, '')
    monkeypatch.setenv('RL_OBS_CALC', '0')  # sin la calculadora real (la aproximación basta para los tests)


def _raichu(mega: bool = False) -> MonSnapshot:
    return MonSnapshot(species='Raichu-Mega-Y' if mega else 'Raichu', ots_species='Raichu', hp_pct=100.0,
                       ability='lightningrod', item='raichunitey', moves=('thunderbolt', 'focusblast', 'protect'),
                       nature='Timid', is_active=True, mega_evolved=mega)


def _snap_raichu(mega: bool = False):
    s = _snap()
    s.foe.active[1] = _raichu(mega)
    s.foe.mega_used = mega
    # nuestro activo 0 con un ataque eléctrico de objetivo único
    s.our.active[0].moves = ('thunderbolt',) + tuple(s.our.active[0].moves[1:])
    s.avail_moves = (s.our.active[0].moves, s.avail_moves[1])
    return s


def _redirect_flag(obs):
    om = obs_layout()['our_moves'][0]
    return float(obs[om + 76])  # movimiento 0 del activo 0: atraído por Lightning Rod / Storm Drain


def test_profile_uses_current_form_only_with_flag(monkeypatch):
    feat = lambda mega: P.PreviewMonFeat(species='Raichu', item='raichunitey', ability='lightningrod',
                                          moves=('thunderbolt',), mega_now=mega)
    assert P.mon_profile(feat(False)).ability == 'noguard'  # comportamiento anterior (bandera apagada)
    monkeypatch.setenv('RL_OBS_MEGA_LIVE', '1')
    pb, pm = P.mon_profile(feat(False)), P.mon_profile(feat(True))
    assert pb.ability == 'lightningrod' and pb.types == ('Electric',)
    assert pm.ability == 'noguard' and pm.smax['spa'] > pb.smax['spa']
    # sin dato (vista previa): con la piedra se ve la Mega, como siempre
    assert P.mon_profile(feat(None)).ability == 'noguard'


def test_raichu_redirect_before_and_after_mega(monkeypatch):
    off = build_observation(_snap_raichu())
    assert off.shape == (OBS_DIM,) and _redirect_flag(off) == 0.0  # el error: no se ve el Lightning Rod
    on = build_observation(_snap_raichu(), mega_live=True)
    assert on.shape == (OBS_DIM + MEGA_DIM,)
    assert _redirect_flag(on) == 1.0
    mega = on[OBS_DIM:]
    foe1 = (N_OUR_MONS + 1) * MEGA_PER_MON
    assert mega[foe1] == 1.0  # potencial Mega del Raichu rival
    afl, _ = P._ability_flags('noguard')
    assert np.array_equal(mega[foe1 + 25:foe1 + 47], afl)  # habilidad de la Mega en paralelo
    mv0 = M.OFF_MOVES
    assert mega[mv0 + 6] == 0.0  # si megaevoluciona, No Guard ya no atrae el Thunderbolt
    assert mega[mv0 + 1] > 0.0  # daño contra la forma Mega del rival b
    # ya megaevolucionado: sin Lightning Rod y sin potencial (la Mega del lado está usada)
    after = build_observation(_snap_raichu(mega=True), mega_live=True)
    assert _redirect_flag(after) == 0.0 and after[OBS_DIM + foe1] == 0.0


def test_env_flag_equals_kwarg_and_memo_respects_flag(monkeypatch):
    s = _snap_raichu()
    a = build_observation(s, mega_live=True)
    b = build_observation(s)  # el memo no debe devolver la obs con el bloque
    assert b.shape == (OBS_DIM,)
    monkeypatch.setenv('RL_OBS_MEGA_LIVE', '1')
    assert np.array_equal(build_observation(_snap_raichu()), a)


def test_sizes_are_unique_and_identified():
    import itertools
    dims = [obs_dim_for(m, p, n, g) for m, p, n, g in itertools.product((False, True), repeat=4)]
    assert len(set(dims)) == 16
    for m, p, n, g in itertools.product((False, True), repeat=4):
        d = obs_dim_for(m, p, n, g)
        assert has_names(d) == n and has_mega(d) == g


@pytest.mark.parametrize('dim', [OBS_DIM + MEGA_DIM, OBS_DIM_MEMORY + MEGA_DIM + NAMES_DIM])
def test_symmetry_perms_are_involutions_with_mega(dim):
    P_ = SYM.obs_perms(dim)
    for g in range(SYM.N_ELEMENTS):
        assert sorted(P_[g].tolist()) == list(range(dim))
    for bit in (SYM.BIT_OUR, SYM.BIT_FOE, SYM.BIT_BENCH):
        p = P_[bit]
        assert np.array_equal(p[p], np.arange(dim))
    assert SYM.trainable_dim(dim)


def _mirror(s, g):
    if g & SYM.BIT_OUR:
        s.our.active = [s.our.active[1], s.our.active[0]]
        s.avail_moves = (s.avail_moves[1], s.avail_moves[0])
        s.force_switch = (s.force_switch[1], s.force_switch[0])
    if g & SYM.BIT_FOE:
        s.foe.active = [s.foe.active[1], s.foe.active[0]]
    if g & SYM.BIT_BENCH:
        s.our.reserve = [s.our.reserve[1], s.our.reserve[0]] + list(s.our.reserve[2:])
        s.our.bench = list(s.our.reserve[:2])
    return s


def _asym():
    s = _snap_raichu()
    s.our.active[0].hp_pct = 41.0
    s.our.active[1].boosts = {'spe': 1}
    s.foe.active[0].hp_pct = 63.0
    s.our.reserve[0].hp_pct = 77.0
    s.force_switch = (False, False)
    return s


@pytest.mark.parametrize('g', range(SYM.N_ELEMENTS))
def test_mega_block_permutation_matches_mirrored_battle(g):
    base = build_observation(_asym(), mega_live=True)
    mirrored = build_observation(_mirror(_asym(), g), mega_live=True)
    perm = SYM.augment_obs(base[None], np.array([g]))[0]
    bad = np.flatnonzero(~np.isclose(perm, mirrored, atol=1e-6))
    assert bad.size == 0, (g, bad[:10])


def test_our_mega_potential_and_encoder(monkeypatch):
    from showdown.rl.encoders import combat_encoder
    s = _snap_raichu()
    obs = build_observation(s, mega_live=True)
    our0 = obs[OBS_DIM:OBS_DIM + MEGA_PER_MON]
    assert our0[0] == (1.0 if M.has_potential(s.our.active[0], s.our) else 0.0)  # Golisopod con Golisopite
    assert our0[0] == 1.0
    enc = combat_encoder(OBS_DIM + MEGA_DIM, 'shared')
    assert enc.raw[-1][1] == OBS_DIM + MEGA_DIM  # el bloque va crudo al final de la salida del codificador


def test_config_round_trip_and_old_checkpoints(tmp_path):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    ag = PPOAgent(PPOConfig(device='cpu', obs_mega_live=True))
    assert ag.obs_dim == OBS_DIM + MEGA_DIM
    p = ag.save(tmp_path / 'm.pt')
    ag2 = PPOAgent(PPOConfig(device='cpu'))
    ag2.load(p)
    assert ag2.cfg.obs_mega_live and ag2.obs_dim == OBS_DIM + MEGA_DIM
    old = PPOAgent(PPOConfig(device='cpu'))
    q = old.save(tmp_path / 'o.pt')
    ag3 = PPOAgent(PPOConfig(device='cpu', obs_mega_live=True))
    ag3.load(q)
    assert not ag3.cfg.obs_mega_live and ag3.obs_dim == OBS_DIM


def test_warm_start_from_checkpoint_without_mega_block(tmp_path):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    src = PPOAgent(PPOConfig(device='cpu'))
    q = src.save(tmp_path / 'src.pt')
    dst = PPOAgent(PPOConfig(device='cpu', obs_mega_live=True))
    info = dst.init_from_previous(q)
    assert any('fc1.weight' in x for x in info['ampliados'])
    w = dst.net.fc1.weight.detach().numpy()
    assert np.all(w[:, -MEGA_DIM:] == 0.0)


def test_ddqn_obs_dim():
    from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig
    assert DDQNAgent(DDQNConfig(device='cpu', obs_mega_live=True)).obs_dim == OBS_DIM + MEGA_DIM


def test_move_slot_dim_constant():
    assert MEGA_MOVE_DIM == 11 and M.OFF_MOVES + 8 * MEGA_MOVE_DIM == MEGA_DIM


def test_control_arm_warm_starts_with_mega_block(tmp_path, monkeypatch):
    """§4.56: el control de train2 parte de un checkpoint sin el bloque y entrena con él (humo, sin Showdown)."""
    import torch
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    from showdown.rl.qd_ppo.train2 import run_training
    src = PPOAgent(PPOConfig(device='cpu'))
    q = src.save(tmp_path / 'base.pt')
    c = run_training(seed=0, smoke=True, control=True, checkpoint_dir=tmp_path / 'mega', init_checkpoint=str(q),
                     mega_live=True)
    assert c['obs_mega_live'] and c['mega_warm_start'] and c['global_steps'] > 0
    st = torch.load(tmp_path / 'mega' / 'final.pt', map_location='cpu', weights_only=False)
    assert st['config']['obs_mega_live'] is True
    r = run_training(seed=0, smoke=True, control=True, checkpoint_dir=tmp_path / 'ctl', init_checkpoint=str(q),
                     reset_optim=True)
    assert not r['obs_mega_live'] and r['reset_optim']


def test_mega_fix_report_rules(tmp_path):
    import json
    from showdown.rl import mega_fix_report as MR
    d = tmp_path / 'diag'
    d.mkdir()
    rng = np.random.default_rng(0)

    def write(prefix, arm, cls, foes, p):
        games = [{'rival': f, 'g': g, 'res': 'win' if rng.random() < p else 'loss'} for f in foes for g in range(200)]
        name = f'{prefix}_{arm}' + (f'_{cls}' if cls else '')
        (d / f'{name}.json').write_text(json.dumps({'partidas': games}), encoding='utf-8')

    for arm, p in (('ctl', 0.5), ('mega', 0.5)):
        for c in ('clima', 'trick_room', 'tailwind'):
            write('n2amd', arm, c, ('mcts_h', 'human_bc'), p)
            write('n2a', arm, c, ('mcts_h', 'human_bc'), p)
        write('n2b', arm, '', ('greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'greedy_joint_arq3'), p)
    for arm in ('ctl', 'mega'):
        for mode, p in (('mem', 0.7), ('blank', 0.4)):
            for c in MR.SER_CLASSES:
                games = []
                for f in ('mcts_h', 'human_bc'):
                    for g in range(40):
                        for k in (1, 2, 3):
                            games.append({'rival': f, 'serie': g, 'partida': k,
                                          'res': 'win' if rng.random() < p else 'loss'})
                (d / f'ser_{arm}_{mode}_{c}.json').write_text(json.dumps({'partidas': games}), encoding='utf-8')
    md, data = MR.build(tmp_path)
    assert 'R-MG1' in md and set(data) >= {'R-MG1', 'R-MG2', 'adopta', 'R-MG3'}
    assert data['memoria']['series'] == 480 and data['R-MG3']
    assert data['celdas']['n2amd']['n'] == 1200


def test_series_memory_blank_ablation(monkeypatch):
    from showdown.rl import observation as O
    from showdown.rl.constants import MEM_DIM
    from showdown.rl.series_memory import EMPTY
    s = _snap()
    foes = O._foe_slots(s.foe)

    class _Mem:
        def vector(self, names):
            return np.ones(MEM_DIM, dtype=np.float32)

    s.series_memory = _Mem()
    assert O.memory_block(s, foes).sum() == MEM_DIM
    monkeypatch.setenv('RL_SERIES_MEMORY_BLANK', '1')
    blank = O.memory_block(s, foes)
    assert np.array_equal(blank, EMPTY.vector([m.display_species() if m is not None else None for m in foes]))
