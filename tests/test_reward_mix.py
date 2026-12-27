"""§4.71: descuento y premios intermedios que bajan hasta dejar solo ganar o perder."""
import numpy as np
import pytest

from showdown.rl.reward import blend_reward, dense_share


def test_share_and_blend():
    assert [dense_share(p, 0.5) for p in (0, 0.25, 0.5, 0.9)] == [1.0, 0.5, 0.0, 0.0]
    assert dense_share(0.7, 0.0) == 1.0                                            # apagado
    assert blend_reward(0.2, share=1.0, terminated=False, outcome=None) == 0.2
    assert blend_reward(1.35, share=0.0, terminated=True, outcome=1.0) == 1.0
    assert blend_reward(-0.25, share=0.0, terminated=True, outcome=0.0) == 0.0     # empate
    assert blend_reward(0.2, share=0.0, terminated=False, outcome=None) == 0.0
    assert blend_reward(-1.2, share=0.5, terminated=True, outcome=-1.0) == pytest.approx(-1.1)
    assert blend_reward(0.3, share=0.0, terminated=False, outcome=1.0) == 0.0      # corte por turnos: no es un resultado


def _run(tmp_path, monkeypatch, name, num_envs=1, **kw):
    monkeypatch.setenv('RL_OBS_CALC', '0')
    from showdown.rl.ppo.agent import PPOAgent
    from showdown.rl.qd_ppo.train2 import run_training
    seen, real = [], PPOAgent.observe

    def spy(self, **k):
        seen.append((float(k['reward']), bool(k['terminated'])))
        return real(self, **k)
    monkeypatch.setattr(PPOAgent, 'observe', spy)
    s = run_training(seed=0, smoke=True, control=True, num_envs=num_envs, checkpoint_dir=tmp_path / name, **kw)
    monkeypatch.setattr(PPOAgent, 'observe', real)
    return s, seen


@pytest.mark.parametrize('num_envs', [1, 2])
def test_training_reward_fades(tmp_path, monkeypatch, num_envs):
    _s, base = _run(tmp_path, monkeypatch, 'ctl', num_envs)
    s, fin = _run(tmp_path, monkeypatch, 'fin', num_envs, dense_until=0.5)
    half = len(fin) // 2 + num_envs
    assert s['dense_until'] == 0.5 and s['gamma'] == 0.95 and len(fin) == len(base)
    assert {round(r, 6) for r, _t in fin[half:]} <= {-1.0, 0.0, 1.0}
    assert all(r == 0.0 for r, t in fin[half:] if not t)
    assert any(r not in (-1.0, 0.0, 1.0) for r, _t in base[half:])                 # el control conserva los premios
    assert any(r not in (-1.0, 0.0, 1.0) for r, _t in fin[:len(fin) // 4])


def test_gamma_is_used_and_saved(tmp_path, monkeypatch):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    s, _ = _run(tmp_path, monkeypatch, 'g', gamma=0.99)
    a = PPOAgent(PPOConfig())
    a.load(tmp_path / 'g' / 'final.pt')
    assert s['gamma'] == 0.99 and a.cfg.gamma == 0.99
    s, _ = _run(tmp_path, monkeypatch, 'g2', init_checkpoint=str(tmp_path / 'g' / 'final.pt'), reset_optim=True)
    assert s['gamma'] == 0.99                                                      # lo que venga después lo hereda
    with pytest.raises(ValueError):
        from showdown.rl.qd_ppo.train2 import run_training
        run_training(seed=0, smoke=True, gamma=0.99, checkpoint_dir=tmp_path / 'qd')
