"""Informe de la fase 3 (protocolo §4.24): series pareadas (TM), partidas (NM) y partida 1 frente a 2–3."""
from __future__ import annotations

import json
import random

from scripts.analysis import mem_report as R


def _ser(diag, fam, arm, k, win_p, rng):
    part = []
    for foe in R.SER_FOES:
        for sidx in range(80):
            w1 = random.Random(k * 10000 + sidx).random() < 0.6     # partida 1 idéntica en los dos brazos
            w2 = rng.random() < (win_p if foe == R.L4 else 0.6)
            games = [(1, w1), (2, w2)] + ([(3, rng.random() < win_p)] if w1 != w2 else [])
            part += [{'rival': foe, 'serie': sidx, 'partida': i, 'res': 'win' if w else 'loss'} for i, w in games]
    (diag / f'ser_{fam}_{arm}_s{k}.json').write_text(json.dumps({'partidas': part}))


def _ev(diag, fam, arm, k, rng):
    part = [{'rival': f, 'res': 'win' if rng.random() < 0.8 else 'loss'} for f in R.NI_FOES for _ in range(200)]
    (diag / f'ev_{fam}_{arm}_s{k}.json').write_text(json.dumps({'partidas': part}))


def test_mem_report(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for fam in R.FAMS:
        for k in R.SEEDS:
            _ser(diag, fam, 'N', k, 0.5, random.Random(k))
            _ser(diag, fam, 'M', k, 0.95, random.Random(k))      # misma partida 1; mejor en las partidas 2–3
            _ev(diag, fam, 'N', k, random.Random(100 + k))
            _ev(diag, fam, 'M', k, random.Random(100 + k))       # idénticas: no inferior
    txt = R.build(tmp_path)
    assert txt.count('**se confirma**') == 4
    assert '| ppo | greedy_joint_arq4 |' in txt
    p1m, p23m = R.by_game_index(diag, 'ppo', 'M', R.L4)
    p1n, p23n = R.by_game_index(diag, 'ppo', 'N', R.L4)
    assert p1m == p1n and p23m > p23n


def test_mem_report_empty(tmp_path):
    (tmp_path / 'diag').mkdir()
    assert 'sin datos' in R.build(tmp_path)
