"""Ancla humana de F (protocolo §4.63) y F para lo que sigue."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.human_bc import obs_flags as O  # noqa: E402
from showdown.human_bc import train_bc as T  # noqa: E402
from showdown.rl.constants import SLOT_ACTION_N  # noqa: E402
from showdown.rl.ppo.agent import PPOAgent, PPOConfig  # noqa: E402


def _agent(seed=0, **kw):
    torch.manual_seed(seed)
    return PPOAgent(PPOConfig(device='cpu', seed=seed, rollout_steps=128, minibatch_size=64, epochs=2, lr=1e-3, sym_coef=0.0,
                              sym_value=False, ent_coef=0.0, vf_coef=0.0, **{'series_memory': True, **kw}))


def _fill(ag, n=128, seed=0):
    rng = np.random.default_rng(seed)
    m = np.zeros(SLOT_ACTION_N, dtype=np.float32)
    m[:6] = 1
    for _ in range(n):
        o = rng.normal(size=ag.obs_dim).astype(np.float32)
        a1, a2, lp, v = ag.act(o, m, lambda _a: m)
        ag.observe(obs=o, a1=a1, a2=a2, logp=lp, reward=0.0, value=v, terminated=True, m1=m, m2=m)


def test_ancla_acerca_la_politica_y_su_peso_baja(tmp_path):
    ref = _agent(1)
    with torch.no_grad():
        ref.net.policy1.bias[2] += 6.0                      # el humano casi siempre juega la acción 2
    ref.save(tmp_path / 'bc.pt')
    kls = {}
    for coef in (0.0, 1.0):
        ag = _agent(0)
        ag.set_anchor(tmp_path / 'bc.pt', coef, 0.0, 10_000)
        for k in range(6):
            _fill(ag, seed=k)
            out = ag.update()
        kls[coef] = out['ancla_kl']
        assert ag.anchor_coef() == pytest.approx(coef * (1 - 768 / 10_000))
    assert kls[1.0] < 0.5 * kls[0.0] and all(np.isfinite(v) for v in kls.values())
    assert not any(p.requires_grad for p in ag._anchor['net'].parameters())


def test_sin_ancla_el_entrenamiento_no_cambia_y_se_guarda_igual(tmp_path):
    a, b = _agent(0), _agent(0)
    b.save(tmp_path / 'x.pt')
    b.set_anchor(tmp_path / 'x.pt', 0.0, 0.0, 100)
    for ag in (a, b):
        torch.manual_seed(5)
        ag._rng = np.random.default_rng(5)
        _fill(ag)
        ag.update()
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a.net.parameters(), b.net.parameters()))
    b.save(tmp_path / 'y.pt')
    c = PPOAgent(PPOConfig(device='cpu'))
    c.load(tmp_path / 'y.pt')
    assert c._anchor is None


def test_ancla_con_otra_obs_falla(tmp_path):
    _agent(0).save(tmp_path / 'bc.pt')
    f = _agent(0, obs_field_turns=True, combat_vocab='md2', obs_mega_live=True)
    with pytest.raises(ValueError, match='otra obs'):
        f.set_anchor(tmp_path / 'bc.pt', 0.1, 0.0, 10)
    with pytest.raises(ValueError):
        f.set_anchor(tmp_path / 'bc.pt', 0.1, 0.2, 10)


def test_bc_con_la_obs_de_f(tmp_path, monkeypatch, capsys):
    f = _agent(0, obs_field_turns=True, combat_vocab='md2', obs_mega_live=True)
    f.save(tmp_path / 'F.pt')
    assert O.main(['--checkpoint', str(tmp_path / 'F.pt')]) == 0
    env = dict(line[7:].split('=') for line in capsys.readouterr().out.split('\n') if line)
    assert env['RL_OBS_MEGA_LIVE'] == '1' and env['RL_COMBAT_VOCAB'] == 'md2' and env['RL_OBS_PLAN'] == '0'
    ag, _ = T.build_agent(None, 'cpu', like=str(tmp_path / 'F.pt'))
    assert ag.obs_dim == f.obs_dim
    with pytest.raises(ValueError):
        O.check(tmp_path, ag.cfg)                             # conjunto de los de siempre: otra obs
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    O.write(tmp_path)
    O.check(tmp_path, ag.cfg)
    with pytest.raises(ValueError):
        O.check(tmp_path, T.build_agent(None, 'cpu')[0].cfg)
    ag.save(tmp_path / 'bc.pt')
    f.set_anchor(tmp_path / 'bc.pt', 0.05, 0.0, 10)


def test_entrenador_acepta_el_ancla(tmp_path):
    from showdown.rl.qd_ppo.train2 import run_training
    init = PPOAgent(PPOConfig(device='cpu'))
    init.save(tmp_path / 'f.pt')
    kw = dict(seed=0, device='cpu', init_checkpoint=str(tmp_path / 'f.pt'), t_extra=256, rollout=128, smoke=True, regulation='mc',
              mosaic='v1', bc_anchor=str(tmp_path / 'f.pt'), bc_anchor_coef=0.1)
    s = run_training(checkpoint_dir=str(tmp_path / 'o'), control=True, **kw)
    assert s['ancla']['coef'] == 0.1 and 'ancla_kl' in s['last_metrics']
    with pytest.raises(ValueError):
        run_training(checkpoint_dir=str(tmp_path / 'p'), control=False, **kw)


def test_f_para_lo_que_sigue(tmp_path):
    from showdown.rl import f_bc_report as F
    for s, v in zip((0, 1, 2), (.1, .3, .2)):
        d = tmp_path / f's{s}' / 'anc'
        d.mkdir(parents=True)
        (d / 'summary.json').write_text(json.dumps({'reeval': [{'score': v}]}))
    (tmp_path / 'f_bc.json').write_text(json.dumps({'adopta': True}))
    assert F.next_env(tmp_path, 'anc', '/f.pt', 'bcmd') == f'F_CK={tmp_path}/s1/anc/final.pt\nMOS=bcmd\n'
    (tmp_path / 'f_bc.json').write_text(json.dumps({'adopta': False}))
    assert F.next_env(tmp_path, 'anc', '/f.pt', 'bcmd') == 'F_CK=/f.pt\nMOS=bcmd\n'


def test_informe_con_el_brazo_del_ancla(tmp_path):
    from showdown.rl import f_bc_report as F
    from tests.test_bc_pretrain import _f_diag
    _f_diag(tmp_path, 2)
    for p in list(Path(tmp_path).rglob('*_bch*.json')):
        p.rename(p.with_name(p.name.replace('_bch', '_anc')))
    md, d = F.build(tmp_path, 'anc')
    assert d['adopta'] and 'R-FA1' in md and 'ancla' in md
