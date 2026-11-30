"""Sonda auxiliar de la fase 3 (protocolo §4.24, H-M1): puntuación por partida y momento, y su informe."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from scripts.analysis import aux_probe_report as R
from showdown.rl import aux_probe as P


def _steps(p_hidden: float):
    """Primera decisión: bloques 0–1 abrieron (vistos); 2–5 ocultos (2 y 3 traídos, 4 y 5 no)."""
    info = [('a', True), ('b', True), ('c', False), ('d', False), ('e', False), ('f', False)]
    probs = np.array([0.9, 0.9, p_hidden, p_hidden, 1 - p_hidden, 1 - p_hidden,
                      0.9, 0.9, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    return [(probs, info, True), (probs, info, False)]


LABELS = {'a': (1, 1), 'b': (1, 1), 'c': (1, 0), 'd': (1, 0), 'e': (0, 0), 'f': (0, 0)}


def test_score_steps_buckets():
    t = P.Tally()
    P.score_steps(_steps(0.3), LABELS, '1', t)        # partida 1: no sabe qué trajo de los ocultos
    P.score_steps(_steps(0.8), LABELS, '2-3', t)      # partidas 2–3: acierta (memoria)
    s = t.summary()
    k1 = s['1']['primera']['traido_oculto']
    k23 = s['2-3']['primera']['traido_oculto']
    assert k1['n'] == 4 and k1['aciertos'] == 0 and k1['positivos'] == 2
    assert k23['aciertos'] == 4
    assert s['1']['todas']['traido_oculto']['n'] == 8    # dos decisiones
    assert s['2-3']['todas']['abrio']['aciertos'] == 12
    assert P.bucket_of(1) == '1' and P.bucket_of(3) == '2-3'


def test_aux_probs_ppo_and_none():
    from showdown.rl.ppo.network import ActorCritic
    net = ActorCritic(obs_dim=10, aux_dim=12)
    p = P.aux_probs(SimpleNamespace(net=net), 'ppo', np.zeros(10))
    assert p.shape == (12,) and np.all((p > 0) & (p < 1))
    assert P.aux_probs(SimpleNamespace(net=ActorCritic(obs_dim=10)), 'ppo', np.zeros(10)) is None
    assert P.AuxProbe.maybe(SimpleNamespace(net=ActorCritic(obs_dim=10)), 'ppo') is None


def _write(diag, fam, k, p1, p23):
    t = P.Tally()
    P.score_steps(_steps(p1), LABELS, '1', t)
    P.score_steps(_steps(p23), LABELS, '2-3', t)
    s = t.summary()
    (diag / f'aux_{fam}_M_s{k}.json').write_text(json.dumps(
        {'aux': {'total': s, 'por_rival': {'greedy_joint_arq4': s}}}))


def test_report(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for k in R.SEEDS:
        _write(diag, 'ppo', k, 0.3, 0.8)             # usa la memoria
        _write(diag, 'ddqn', k, 0.3, 0.3)            # no la usa
    txt = R.build(tmp_path)
    assert '## PPO' in txt and '## DDQN' in txt
    assert '| nivel 4 | 0.0 % (base 50.0 %, n=12) | 100.0 % (base 50.0 %, n=12) | +100.0 pts |' in txt
    assert '**PPO:**' in txt and 'H-M1 **se cumple**' in txt.split('**DDQN:**')[0]
    assert 'H-M1 no se cumple' in txt.split('**DDQN:**')[1]
    assert torch is not None


def test_report_sin_datos(tmp_path):
    (tmp_path / 'diag').mkdir()
    assert 'Sin datos.' in R.build(tmp_path)
