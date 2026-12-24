"""§4.65: retornos de n pasos de E y registro de Q frente al retorno real."""
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.rl.constants import JOINT_ACTION_N, OBS_DIM
from showdown.rl.ddqn import q_diag as Q
from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig

G = 0.95


def _agent(**kw):
    ag = DDQNAgent(DDQNConfig(device='cpu', replay_device='cpu', replay_capacity=256, seed=1, batch_size=16, warmup_steps=10**6, **kw))
    ag._ensure_torch()
    return ag


def _s(i):
    x = np.zeros(OBS_DIM, np.float32)
    x[i] = 1
    return x


def _obs(ag, i, r, env=0, **kw):
    m = np.zeros(JOINT_ACTION_N, np.float32)
    m[:4] = 1
    ag.observe(s=_s(i), a=i % 4, r=r, s_next=_s(i + 1), m_next=m, env_index=env, **{'terminated': False, **kw})


def _rows(ag):
    b = ag.replay
    return [(int(np.argmax(np.asarray(b._s[i]))), round(float(b._r[i]), 5), int(np.argmax(np.asarray(b._s2[i]))), int(b._term[i]),
             int(b._k[i])) for i in range(len(b))]


def test_n1_guarda_lo_de_siempre():
    ag = _agent()
    for i in range(3):
        _obs(ag, i, float(i), terminated=i == 2)
    assert _rows(ag) == [(0, 0.0, 1, 0, 1), (1, 1.0, 2, 0, 1), (2, 2.0, 3, 1, 1)]


def test_n3_suma_y_cierra_al_terminar():
    ag = _agent(n_step=3)
    for i in range(4):
        _obs(ag, i, 1.0, terminated=i == 3)
        _obs(ag, 100 + i, 0.0, env=1)       # otro entorno intercalado: no se mezcla
    r3, r2 = round(1 + G + G * G, 5), round(1 + G, 5)
    a = [x for x in _rows(ag) if x[0] < 100]
    assert a == [(0, r3, 3, 0, 3), (1, r3, 4, 1, 3), (2, r2, 4, 1, 2), (3, 1.0, 4, 1, 1)]
    assert [x for x in _rows(ag) if x[0] >= 100] == [(100, 0.0, 103, 0, 3), (101, 0.0, 104, 0, 3)]


@pytest.mark.parametrize('cut', ('skip_buffer', 'truncated'))
def test_n3_transicion_descartada(cut):
    """La transición mala no entra y las pendientes se apoyan en el último estado bueno."""
    ag = _agent(n_step=3)
    _obs(ag, 0, 1.0)
    _obs(ag, 1, 1.0)
    _obs(ag, 2, 9.0, **{cut: True})
    assert _rows(ag) == [(0, round(1 + G, 5), 2, 0, 2), (1, 1.0, 2, 0, 1)]
    _obs(ag, 10, 0.5, terminated=True)
    assert _rows(ag)[-1] == (10, 0.5, 11, 1, 1)


def test_objetivo_descuenta_por_pasos():
    """Con transiciones de 1 paso, n_step=3 aprende igual que n_step=1; con más pasos descuenta más."""
    def loss(n, k):
        torch.manual_seed(0)
        ag = _agent(n_step=n, target_clip=0.0)
        m = np.zeros(JOINT_ACTION_N, np.float32)
        m[:4] = 1
        for i in range(32):
            ag.replay.add(s=_s(i), a=i % 4, r=0.3, s_next=_s(i + 1), terminated=False, m_next=m, steps=k)
        with torch.no_grad():
            for p in ag.target.parameters():
                p.add_(0.01)
        ag._rng = np.random.default_rng(0)
        return ag.learn()['loss']
    assert loss(1, 1) == pytest.approx(loss(3, 1), abs=1e-6)
    assert loss(3, 1) != pytest.approx(loss(3, 3), abs=1e-6)


def test_checkpoint_guarda_n_step(tmp_path):
    a = _agent(n_step=3)
    a.save(str(tmp_path / 'x.pt'))
    b = _agent()
    b.load(str(tmp_path / 'x.pt'))
    assert b.cfg.n_step == 3
    p = torch.load(tmp_path / 'x.pt', weights_only=False)
    del p['config']['n_step']
    torch.save(p, tmp_path / 'viejo.pt')
    b.load(str(tmp_path / 'viejo.pt'))
    assert b.cfg.n_step == 1


def test_qlog_retorno_real(tmp_path):
    f = tmp_path / 'q.jsonl'
    log = Q.QLog(str(f), gamma=0.5)
    q, m = np.array([0.1, 0.7, 0.4, 9.0]), np.array([1, 1, 1, 0])
    for t, r in ((1, 0.0), (2, 0.2), (3, 1.0)):
        log.step(q, m if t != 2 else np.array([0, 1, 0, 0]), 1, t)    # el turno 2 tiene una sola jugada: no cuenta
        log.reward(r)
    log.end(True, partida='a:0:0', rival='a', clase='clima', res='win')
    log.step(q, m, 1, 1)
    log.reward(1.0)
    log.end(False, partida='a:1:0', rival='a', clase='clima', res='tie')
    rows = [json.loads(x) for x in f.read_text(encoding='utf-8').splitlines()]
    assert [(r['turno'], r['ret'], r['q2']) for r in rows] == [(1, 0.35, 0.4), (3, 1.0, 0.4)]


def _filas(bias, noise, seed=0, n=300):
    rng = np.random.default_rng(seed)
    out = []
    for g in range(n):
        v = rng.normal()
        for t in (1, 2, 5):
            out.append({'partida': g, 'turno': t, 'clase': 'clima', 'rival': 'x', 'ret': v, 'q': v + bias + noise * rng.normal(), 'q2': v - 1})
    return out


def test_regla_eq(tmp_path):
    ok = Q.summarize(_filas(0, 0.3))
    assert not ok['R-EQ'] and ok['celdas']['turnos 1–3']['rho'] > 0.8
    assert Q.summarize(_filas(0.4, 0.3))['sesgado']
    assert Q.summarize(_filas(0, 30))['sin_orden']
    f = tmp_path / 'a.jsonl'
    f.write_text('\n'.join(json.dumps(r) for r in _filas(0.4, 0.3)), encoding='utf-8')
    assert Q.main([str(f), '--out', str(tmp_path / 'o')]) == 0
    assert 'R-EQ: se cumple (Q sesgado)' in (tmp_path / 'o' / 'q_diag.md').read_text(encoding='utf-8')
