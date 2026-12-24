"""G guiado por la red de F (protocolo §4.64)."""
import types

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.rl.mcts_puct import net_guide as N  # noqa: E402
from showdown.rl.mcts_puct.openloop import OpenLoopConfig, search_openloop  # noqa: E402
from showdown.rl.ppo.agent import PPOAgent, PPOConfig  # noqa: E402
from tests.test_mcts_puct_s3c import _base, _fixed, _j, _mv  # noqa: E402

JOINTS = [_j(_mv(a, t), _mv(b, u)) for a, t in ((0, 3), (1, 0), (3, 3)) for b, u in ((1, 0), (3, 3))]


def _guide(tmp_path, w=0.5, **kw):
    ag = PPOAgent(PPOConfig(device='cpu', series_memory=True, **kw))
    ag.save(tmp_path / 'f.pt')
    return N.NetGuide(str(tmp_path / 'f.pt'), w)


def test_probabilidades_suman_uno_y_son_las_de_la_politica(tmp_path):
    g = _guide(tmp_path)
    x = np.random.default_rng(0).normal(size=g.agent.obs_dim).astype(np.float32)
    p = g.joint_probs(x, JOINTS)
    assert set(p) == set(JOINTS) and abs(sum(p.values()) - 1) < 1e-5
    from showdown.rl.action_space import decode_joint_action
    m1 = np.zeros(40, dtype=np.float32)
    m1[[decode_joint_action(j)[0] for j in JOINTS]] = 1

    def m2(a):
        m = np.zeros(40, dtype=np.float32)
        m[[decode_joint_action(j)[1] for j in JOINTS if decode_joint_action(j)[0] == a]] = 1
        return m
    a1, a2, lp, _v = g.agent.act(x, m1, m2)
    assert np.exp(lp) == pytest.approx(p[_j(a1, a2)], rel=1e-4)


def test_mezcla_del_prior():
    pri = np.array([.5, .3, .2])
    assert np.allclose(N.mix_prior([1, 2, 3], pri, {1: 0, 2: 0, 3: 2.0}, .5), [.25, .15, .6])
    assert N.mix_prior([1, 2, 3], pri, {9: 1.0}, .5) is pri
    assert np.allclose(N.mix_prior([1, 2, 3], pri, {3: 1.0}, 0.0), pri)


def test_la_busqueda_sigue_a_la_red_y_sin_red_no_cambia():
    cfg = OpenLoopConfig(n_sims=60, model='s3c')
    kw = dict(root_joints=JOINTS, ranges_fn=_fixed(40))
    a0, r0, _ = search_openloop(_base(), cfg, **kw)
    a1, r1, _ = search_openloop(_base(), cfg, net_prior=None, **kw)
    a2, r2, _ = search_openloop(_base(), cfg, net_prior=({JOINTS[-1]: 1.0}, 0.0), **kw)
    n = lambda r: {j: e.N for j, e in r.edges.items()}  # noqa: E731
    assert a0 == a1 == a2 and n(r0) == n(r1) == n(r2)
    _a, r3, _ = search_openloop(_base(), cfg, net_prior=({JOINTS[-1]: 1.0}, 0.9), **kw)
    assert abs(sum(e.P for e in r3.edges.values()) - 1) < 1e-6
    assert r3.edges[JOINTS[-1]].N > r0.edges[JOINTS[-1]].N


def test_memoria_de_la_serie_y_validaciones(tmp_path, monkeypatch):
    g = _guide(tmp_path)
    log = [['', 'switch', 'p2a: Kingambit', 'Kingambit, L50', '100/100'], ['', 'turn', '1']]
    b = lambda tag, fin: types.SimpleNamespace(finished=fin, _replay_data=log, player_role='p1', won=True, battle_tag=tag)  # noqa: E731
    old, prev, now = b('0', True), b('1', True), b('2', False)
    pl = types.SimpleNamespace(battles={'0': old, '1': prev, '2': now}, series_games=['x'])
    assert g._memory(pl, now).game_index == 2 and g._memory(pl, now).foe_brought() == ['kingambit']
    pl.series_games = []
    assert g._memory(pl, now).records == []                    # partida 1: nada de la serie anterior
    with pytest.raises(FileNotFoundError):
        N.NetGuide(str(tmp_path / 'no.pt'))
    from showdown.human_bc.train_bc import build_agent
    build_agent(None, 'cpu', plan_obs=True)[0].save(tmp_path / 'bc.pt')
    with pytest.raises(ValueError):
        N.NetGuide(str(tmp_path / 'bc.pt'))
    monkeypatch.setenv('MCTS_NET_PRIOR_W', '1.5')
    with pytest.raises(ValueError):
        N.prior_weight()


def test_el_jugador_carga_la_red_solo_si_se_pide(tmp_path, monkeypatch):
    from poke_env.ps_client import AccountConfiguration

    from showdown.rl.mcts_puct.player import MCTSPuctPlayer
    _guide(tmp_path)
    kw = dict(battle_format='gen9championsvgc2026regmc', start_listening=False)
    monkeypatch.delenv('MCTS_NET', raising=False)
    assert MCTSPuctPlayer(account_configuration=AccountConfiguration('gsinred', None), **kw).net_guide is None
    monkeypatch.setenv('MCTS_NET', str(tmp_path / 'f.pt'))
    monkeypatch.setenv('MCTS_NET_PRIOR_W', '0.25')
    assert MCTSPuctPlayer(account_configuration=AccountConfiguration('gconred', None), **kw).net_guide.w == 0.25
