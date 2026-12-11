"""I, J, K y control en Reg M-D (protocolo §4.50, etapa 0): base con memoria y tarea auxiliar, enfrentamientos fijos
con series BO3, mosaico, elección por arquetipo y guardia de la regulación."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.rl.constants import OBS_DIM_MEMORY  # noqa: E402
from showdown.rl.ppo.agent import PPOAgent, PPOConfig  # noqa: E402
from showdown.rl.qd_ppo import md_line as ML  # noqa: E402
from showdown.rl.qd_ppo.matchups import MatchResults, make_matchups, play_matchups, play_matchups_multi  # noqa: E402
from showdown.rl.series_memory import GameRecord  # noqa: E402


@pytest.fixture(autouse=True)
def _restore_env():
    """Los entrenadores escriben opciones en ``os.environ`` (las heredan los workers): se deshace al salir."""
    prev = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(prev)


@pytest.fixture(scope='module')
def base_ckpt(tmp_path_factory):
    """Checkpoint con la forma de la base M-D: memoria de serie, turnos del campo, máscara de Protect y auxiliar."""
    a = PPOAgent(PPOConfig(series_memory=True, aux_coef=0.1, mask_protect_streak=True, obs_field_turns=True))
    return str(a.save(tmp_path_factory.mktemp('base') / 'base.pt'))


# --------------------------------------------------------------------------- base
def test_prepare_base_sets_checkpoint_options(base_ckpt):
    a = PPOAgent(PPOConfig())
    a.load(base_ckpt)
    meta = ML.prepare_base(a, tag='t')
    assert meta['obs_dim'] == OBS_DIM_MEMORY and meta['series_bo3'] and meta['aux_coef'] == 0.1
    for k in ('RL_OBS_ABILITIES', 'RL_OBS_SERIES_MEMORY', 'RL_SERIES_BO3', 'RL_AUX_TARGETS', 'RL_OBS_FIELD_TURNS',
              'RL_MASK_PROTECT_STREAK'):
        assert os.environ[k] == '1', k
    assert a.net.aux is not None


@pytest.mark.parametrize('num_envs', (1, 2))
@pytest.mark.parametrize('method', ('I', 'control', 'J', 'K'))
def test_trainers_run_from_md_base(method, num_envs, base_ckpt, tmp_path, monkeypatch):
    monkeypatch.setenv('RL_OBS_CALC', '0')
    if num_envs > 1:
        import showdown.rl.vec_env as VE
        orig = VE.make_vec_env
        monkeypatch.setattr(VE, 'make_vec_env', lambda spec, **k: orig(spec, **{**k, 'subprocess': False}))
    kw = dict(seed=0, smoke=True, init_checkpoint=base_ckpt, checkpoint_dir=tmp_path, num_envs=num_envs)
    if method in ('I', 'control'):
        from showdown.rl.qd_ppo.train2 import run_training
        s = run_training(control=method == 'control', **kw)
    elif method == 'J':
        from showdown.rl.qd_pga.train_j2 import run_training
        s = run_training(series_matches=True, **kw)
        assert s['replay'] > 0 and s['critic_steps'] >= 4
    else:
        from showdown.rl.qd_ppga.train_k2 import run_training
        s = run_training(**kw)
    assert s['base']['obs_dim'] == OBS_DIM_MEMORY and s['mosaic'] == 'bcmd' and s['regulation'] == 'md'
    out = PPOAgent(PPOConfig())
    out.load(tmp_path / ('final.pt' if method == 'control' else 'best_elite.pt'))
    assert out.obs_dim == OBS_DIM_MEMORY and out.net.aux is not None and out.cfg.obs_field_turns
    if method != 'control':
        assert json.loads((tmp_path / 'repertorio.json').read_text(encoding='utf-8'))['defecto']['archivo'] == 'best_elite.pt'


# --------------------------------------------------------------------------- tarea auxiliar
class _AuxVenv:
    """Partidas de 3 pasos con especies y etiquetas como las del worker."""

    num_envs = 2
    specs = [SimpleNamespace(opponent='greedy_solo')] * 2
    SP = ('a', 'b', '', '', '', '')

    def __init__(self, dim):
        self.dim, self.t, self.pend = dim, [0, 0], []

    def set_reward(self, _c):
        pass

    def set_opponents(self, _o):
        return np.zeros((2, self.dim), np.float32), np.ones((2, 40), np.float32)

    def mask2_subset(self, idx, _a):
        return np.ones((len(idx), 40), np.float32)

    def step_async(self, idx, _acts, _done):
        self.pend += list(idx)

    def step_wait_any(self):
        out = []
        for i in self.pend:
            self.t[i] += 1
            done = self.t[i] % 3 == 0
            r = {'reward': 0.1, 'terminated': done, 'truncated': False, 'obs': np.zeros(self.dim, np.float32),
                 'mask': np.ones(40, np.float32), 'aux_species': self.SP,
                 'info': {'skip_buffer': False, 'used_fallback': False, 'trunc_reason': None, 'bd_step': (0.5, 0.5)}}
            if done:
                r['aux_labels'] = {'a': (1, 1), 'b': (1, 0)}
            out.append((i, r))
        self.pend = []
        return out

    drain = step_wait_any


@pytest.mark.parametrize('method', ('I', 'K', 'K_sin_aux'))
def test_aux_labels_reach_the_update(method, monkeypatch):
    a = PPOAgent(PPOConfig(series_memory=True, aux_coef=0.1, rollout_steps=24, minibatch_size=12, epochs=1))
    seen = []
    orig = PPOAgent.observe
    monkeypatch.setattr(PPOAgent, 'observe', lambda self, **k: (seen.append((k.get('aux_species'), k.get('aux_labels'))),
                                                                orig(self, **k))[1])
    before = a.net.aux.weight.detach().clone()
    env, rng = _AuxVenv(a.obs_dim), np.random.default_rng(0)
    if method == 'I':
        from showdown.rl.qd_ppo.improve import ppo_improve
        ppo_improve(a, env, steps=24, rng=rng, global_steps=0, t_total=24, foe_sampler=lambda _r: 'greedy_solo')
    else:
        from showdown.rl.qd_ppga.ppga import objective_reward, ppo_iterations
        ppo_iterations(a, env, n_iters=1, rollout=24, rng=rng, sampler=lambda _r: 'greedy_solo',
                       reward_fn=objective_reward('f'), use_aux=method == 'K')
    moved = float((a.net.aux.weight.detach() - before).abs().sum())
    if method == 'K_sin_aux':
        assert all(s is None and lb is None for s, lb in seen) and moved == 0.0
    else:
        assert seen[0][0] is None and all(s == _AuxVenv.SP for s, _l in seen[2:])  # el primer paso no trae especies
        assert sum(lb is not None for _s, lb in seen) == 8 and moved > 0.0


def test_value_and_aux_heads_stay_out_of_variation():
    from showdown.rl.qd_pga.pgame import iso_line
    from showdown.rl.qd_ppga.ppga import actor_keys
    net = PPOAgent(PPOConfig(aux_coef=0.1)).net
    a = {k: v.clone() for k, v in net.state_dict().items()}
    b = {k: v + 1.0 for k, v in a.items()}
    c = iso_line(a, b, np.random.default_rng(0))
    heads = [k for k in a if k.startswith(('value.', 'aux.'))]
    assert heads and all(torch.equal(c[k], a[k]) for k in heads)
    assert not torch.equal(c['policy1.weight'], a['policy1.weight'])
    assert not set(actor_keys(a)) & set(heads)


# --------------------------------------------------------------------------- enfrentamientos fijos con series
def _live_runner(monkeypatch, opponent='random'):
    """_EnvRunner con el backend real; ``reset`` solo aplica la lógica de serie y sortea los equipos."""
    pytest.importorskip('poke_env')
    import showdown.rl.vec_env as VE
    from showdown.rl.pokeenv_backend import PokeEnvBattleBackend
    log = []

    def ensure(self, *, seed, force_new_foe=False):
        if self._series_teams is None:
            self._series_teams = (None, None, seed, self._opp_team_arg)
        self._agent = self._agent or SimpleNamespace()

    monkeypatch.setattr(PokeEnvBattleBackend, '_ensure_players', ensure)
    monkeypatch.setattr(PokeEnvBattleBackend, '_abort_open_battle', lambda self: setattr(self, '_battle', None))
    monkeypatch.setattr(PokeEnvBattleBackend, '_stop_player', lambda self, pl: None)
    be = PokeEnvBattleBackend(opponent=opponent, series=True)

    class _Env:
        backend = be

        def reset(self, seed=None):
            be._start_series_if_needed()
            be._abort_open_battle()
            be._ensure_players(seed=seed)
            be._battle = SimpleNamespace(finished=False)
            log.append((be.opponent, be._series_teams[2], be._team_split, be._series.game_index, be._series_teams[3]))

        def finish(self, won):
            be._battle.finished = True
            be._series.add(GameRecord(won=won))

    r = VE._EnvRunner.__new__(VE._EnvRunner)
    r.spec, r.seed, r.env, r._episodes = VE.EnvSpec(opponent=opponent), 0, _Env(), 0
    r._match = r._base_backend = None
    monkeypatch.setattr(VE, '_observe', lambda *_a: np.zeros(3, np.float32))
    monkeypatch.setattr(VE, '_mask', lambda *_a: np.ones(40, np.float32))
    return r, be, log


def test_fixed_matchups_start_a_fresh_series(monkeypatch):
    r, be, log = _live_runner(monkeypatch)
    r.start_match({'opponent': 'greedy_joint', 'seed': 5, 'split': 'val'})
    r.env.finish(True)   # 1-0: antes el siguiente enfrentamiento heredaba rival y equipos
    r.start_match({'opponent': 'greedy_solo', 'seed': 9, 'split': 'val'})
    assert [x[:4] for x in log] == [('greedy_joint', 5, 'val', 1), ('greedy_solo', 9, 'val', 1)]
    assert r.spec.opponent == 'greedy_solo'
    r.env.finish(False)
    r.set_opponent('expectimax_bayesian')   # de vuelta al entrenamiento: serie nueva y grupo propio
    assert log[-1][0] == 'expectimax_bayesian' and log[-1][2] is None and log[-1][3] == 1
    assert r.spec.opponent == 'expectimax_bayesian' and r._match is None


def test_foe_team_is_fixed_and_released(monkeypatch):
    import showdown.rl.vec_env as VE
    r, be, log = _live_runner(monkeypatch)
    monkeypatch.setitem(VE._TEAMS_BY_KEY, 'k1', 'EQUIPO')
    r.start_match({'opponent': 'greedy_joint', 'seed': 5, 'split': 'train', 'foe_team': 'k1'})
    assert log[-1][4] == 'EQUIPO'
    r.start_match({'opponent': 'greedy_joint', 'seed': 6, 'split': 'val'})
    assert log[-1][4] is None
    with pytest.raises(KeyError):
        VE.team_by_key('no existe')


def test_bo3_matchup_keeps_foe_and_teams_until_decided(monkeypatch):
    r, be, log = _live_runner(monkeypatch)
    monkeypatch.setattr(type(r), '_bd_counts', lambda self: (0, 0, 0, 0))
    wins = iter([True, False, True])

    def step(_a):
        w = next(wins)
        be._battle.finished = True
        be._series.add(GameRecord(won=w))
        return None, 1.0 if w else -1.0, True, False, {'engine': {'series': {'decidida': be._series.decided}},
                                                       'outcome': 1.0 if w else -1.0}
    r.env.step = step
    nxt = {'opponent': 'greedy_solo', 'seed': 9, 'split': None, 'bo3': True}
    r.start_match({'opponent': 'greedy_joint', 'seed': 5, 'split': None, 'bo3': True})
    outs = [r.step((0, 0), nxt) for _ in range(3)]
    assert [bool(o.get('match_continues')) for o in outs] == [True, True, False]
    assert [x[:2] + x[3:4] for x in log] == [('greedy_joint', 5, 1), ('greedy_joint', 5, 2), ('greedy_joint', 5, 3),
                                             ('greedy_solo', 9, 1)]


class _Bo3Venv:
    """Cada enfrentamiento es una serie de dos partidas ganadas (par) o perdidas (impar), de un paso cada una."""

    num_envs = 2

    def __init__(self):
        self.cur, self.g, self.pend, self.batches = {}, {}, [], []

    def set_reward(self, _c):
        pass

    def start_matches(self, idx, ms):
        for i, m in zip(idx, ms):
            self.cur[i], self.g[i] = m, 0

    def last_obs_mask(self, idx):
        return np.zeros((len(idx), 3)), np.ones((len(idx), 2))

    def mask2_subset(self, idx, _a):
        return np.ones((len(idx), 2))

    def step_async(self, idx, _a, on_done):
        self.batches.append(len(idx))
        self.pend += list(zip(idx, on_done))

    def step_wait_any(self):
        out = []
        for i, nxt in self.pend:
            self.g[i] += 1
            s = int(self.cur[i]['seed'])
            r = {'obs': np.zeros(3), 'final_obs': np.zeros(3), 'mask': np.ones(2), 'reward': 0.0, 'terminated': True,
                 'truncated': False, 'info': {'outcome': 1.0 if s % 2 == 0 else -1.0, 'archive_eligible': True,
                                              'bd_raw': (self.g[i] / 10.0, 0.0)}}
            if self.g[i] < 2:
                r['match_continues'] = True
            elif nxt is not None:
                self.cur[i], self.g[i] = nxt, 0
            out.append((i, r))
        self.pend = []
        return out

    drain = step_wait_any


def _agent(dim=2):
    return SimpleNamespace(act_batch=lambda o, m1, m2, greedy=True: (np.zeros(len(o), int), np.zeros(len(o), int),
                                                                    None, None, None))


def test_bo3_results_are_series_means(monkeypatch):
    import showdown.rl.vec_rollout as vr
    monkeypatch.setattr(vr, 'is_vec_env', lambda e: True)
    ms = make_matchups(np.random.default_rng(0), 5, lambda _r: 'x', bo3=True)
    assert all(m['bo3'] for m in ms)
    for k, m in enumerate(ms):
        m['seed'] = k
    seen = []
    for res in (play_matchups(_agent(), _Bo3Venv(), ms, on_transition=seen.append),
                play_matchups_multi([_agent()], _Bo3Venv(), [ms])[0]):
        assert res.returns == [1.0, -1.0, 1.0, -1.0, 1.0]
        assert all(b == (pytest.approx(0.15), 0.0) for b in res.bds)
    assert len(seen) == 10   # las dos partidas de cada serie van al replay


def test_multi_batches_one_policy_across_groups(monkeypatch):
    import showdown.rl.vec_rollout as vr
    monkeypatch.setattr(vr, 'is_vec_env', lambda e: True)
    v, a = _Bo3Venv(), _agent()
    play_matchups_multi([a, a], v, [[{'opponent': 'x', 'seed': 0}], [{'opponent': 'x', 'seed': 1}]])
    assert set(v.batches) == {2}


# --------------------------------------------------------------------------- mosaico y elección
def test_bcmd_mosaic_matches_the_training_recipe():
    from showdown.rl.ddqn.curriculum import omega_sampling_probs
    from showdown.rl.qd_ppo.mosaic import MOSAICS
    foes, probs = MOSAICS['bcmd']
    assert sum(probs) == pytest.approx(1.0) and dict(zip(foes, probs))['human_bc'] == 0.25
    last = omega_sampling_probs(foes, weights={'human_bc': 0.892})   # última fase de BCMD
    rest = 1.0 - last['human_bc']
    for f, p in zip(foes, probs):
        if f != 'human_bc':
            assert abs(p - 0.75 * last[f] / rest) < 0.01


def test_class_matchups_are_balanced_and_of_the_class():
    from collections import Counter
    from showdown.rl.foe_pool import _plan_class
    from showdown.rl.qd_ppo.matchups import class_matchups
    from showdown.rl.vec_env import team_by_key
    ms = class_matchups(np.random.default_rng(1), 60, ML.CLASS_FOES, 'trick_room', split='train')
    assert len(ms) == 60 and {_plan_class(team_by_key(m['foe_team'])) for m in ms} == {'trick_room'}
    per = Counter(m['foe_team'] for m in ms)
    assert max(per.values()) - min(per.values()) <= 1
    foes = Counter(m['opponent'] for m in ms)
    assert set(foes) == set(ML.CLASS_FOES) and abs(foes['human_bc'] - 30) <= 3
    with pytest.raises(ValueError):
        class_matchups(np.random.default_rng(1), 4, ('x',), 'no existe')


class _Elite:
    """Tasa de victorias fija por suite; ``round2`` la cambia en la segunda ronda."""

    def __init__(self, name, general, classes, round2=None):
        self.name, self.p, self.round2, self.saved = name, {'general': general, **classes}, round2 or {}, []

    def save(self, path):
        path.write_text(self.name)


def test_deploy_picks_best_and_confirms_specialists(tmp_path, monkeypatch):
    from showdown.rl.qd_ppo.archive import Archive
    cls = lambda tr, cl, tw: {'trick_room': tr, 'clima': cl, 'tailwind': tw}  # noqa: E731
    el = {'A': _Elite('A', 0.7, cls(0.5, 0.6, 0.6)),
          'B': _Elite('B', 0.5, cls(0.8, 0.3, 0.3)),                       # especialista real en trick room
          'C': _Elite('C', 0.5, cls(0.3, 0.9, 0.3), {'clima': 0.4})}       # suerte en la ronda 1
    ar = Archive()
    for k, n in enumerate(el):
        ar.try_insert(bd1=0.05 + 0.1 * k, bd2=0.05, fitness=0.1 * k, state_dict={'id': n})
    calls = []

    def fake(agents, _env, groups, **_k):
        calls.append(len(agents))
        second = len(calls) > 1
        out = []
        for a, g in zip(agents, groups):
            c = g[0].get('foe_class', 'general')
            p = a.round2.get(c, a.p[c]) if second else a.p[c]
            w = int(round(p * len(g)))
            out.append(MatchResults([1.0] * w + [-1.0] * (len(g) - w)))
        return out
    monkeypatch.setattr(ML, 'play_matchups_multi', fake)
    monkeypatch.setattr(ML, 'class_matchups', lambda rng, n, foes, c, split: [{'foe_class': c}] * n)
    dep = ML.deploy(ar, None, np.random.default_rng(0), lambda sd: el[sd['id']], tmp_path, top=10, games=20,
                    class_games=10, split='val', general=lambda _r: 'x', tag='t')
    rep = dep['repertorio']
    assert (tmp_path / 'best_elite.pt').read_text() == 'A'
    assert rep['trick_room']['especialista'] and (tmp_path / 'elite_trick_room.pt').read_text() == 'B'
    assert not rep['clima']['especialista'] and rep['clima']['archivo'] == 'best_elite.pt'
    assert not (tmp_path / 'elite_clima.pt').exists()
    rows = json.loads((tmp_path / 'reeval.json').read_text())
    assert dep['best_reeval']['score'] == pytest.approx(max(x['score'] for x in rows))


# --------------------------------------------------------------------------- guardia de la regulación
def test_regulation_guard(monkeypatch, tmp_path):
    import showdown.inference_sim.paths as P
    for k in ('CHAMPIONS_DEX', 'PREVIEW_VOCAB', 'PS_TEAM_POOL', 'PS_TEAM_MD_PROB', 'POKEMON_MODE'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('HUMAN_BC_CHECKPOINT', str(tmp_path / 'falta.pt'))
    monkeypatch.setattr(P, 'BATTLE_FORMAT', 'gen9championsvgc2026regmc')
    with pytest.raises(RuntimeError) as e:
        ML.check_regulation('md', mosaic='bcmd', preview_checkpoint=None)
    for k in ('CHAMPIONS_DEX', 'PREVIEW_VOCAB', 'PS_TEAM_POOL', 'PS_TEAM_MD_PROB', 'INFERENCE_SIM_FORMAT',
              'POKEMON_MODE', 'HUMAN_BC_CHECKPOINT', '--preview-checkpoint'):
        assert k in str(e.value)
    ML.check_regulation('mc', mosaic='ppo_v2', preview_checkpoint=None)   # recetas cerradas de M-C
    (tmp_path / 'bc.pt').write_text('x')
    for k, v in (('CHAMPIONS_DEX', 'md'), ('PREVIEW_VOCAB', 'md'), ('PS_TEAM_POOL', 'v2'), ('PS_TEAM_MD_PROB', '0.3'),
                 ('POKEMON_MODE', 'gen9championsvgc2026regmdbo3'), ('HUMAN_BC_CHECKPOINT', str(tmp_path / 'bc.pt'))):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(P, 'BATTLE_FORMAT', 'gen9championsvgc2026regmd')
    ML.check_regulation('md', mosaic='bcmd', preview_checkpoint='pv.pt')


def test_cli_defaults_follow_the_regulation():
    import argparse

    def opts(*argv):
        p = argparse.ArgumentParser()
        p.add_argument('--reeval-games', type=int, default=None)
        ML.add_md_cli_args(p)
        return ML.md_options(p.parse_args(list(argv)))
    assert opts() == {'regulation': 'md', 'mosaic': 'bcmd', 'reeval_games': 400, 'reeval_class_games': 200}
    assert opts('--regulation', 'mc') == {'regulation': 'mc', 'mosaic': 'ppo_v2', 'reeval_games': 300,
                                          'reeval_class_games': 0}
