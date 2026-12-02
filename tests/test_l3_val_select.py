"""Elección de semilla de PPO v3 / DDQN v2 por val: criterio, desempate y datos faltantes."""
from __future__ import annotations

import json

from scripts.analysis import l3_val_select as V


def _w(d, fam, k, heur_wins, l3_wins):
    res = {f: {'win': heur_wins, 'loss': 200 - heur_wins} for f in V.HEUR}
    res[V.L3] = {'win': l3_wins, 'loss': 200 - l3_wins}
    res['random'] = {'win': 199, 'loss': 1}
    (d / f'ev_{fam}_s{k}.json').write_text(json.dumps({'resultados': res}), encoding='utf-8')


def test_picks_best_heuristics_then_level3(tmp_path):
    _w(tmp_path, 'ppo', 0, 170, 150)
    _w(tmp_path, 'ppo', 1, 180, 120)
    _w(tmp_path, 'ppo', 2, 180, 140)            # empata en heurísticas con s1, gana por el nivel 3
    _w(tmp_path, 'ddqn', 0, 130, 100)
    txt = V.build(tmp_path)
    assert 'Elegida ppo: s2' in txt
    assert 'Elegida ddqn: s0' in txt            # s1 y s2 sin datos
    assert txt.count('sin datos') >= 6
    assert '| ppo | s1 | 90.0 % | 60.0 % |' in txt


def test_no_data(tmp_path):
    assert 'Elegida ppo: sin datos' in V.build(tmp_path)


def test_v4_titulo_y_nivel_4_descriptivo(tmp_path):
    _w(tmp_path, 'ppo', 0, 170, 150)
    p = tmp_path / 'ev_ppo_s1.json'
    _w(tmp_path, 'ppo', 1, 160, 150)
    d = json.loads(p.read_text(encoding='utf-8'))
    d['resultados'][V.L4] = {'win': 200, 'loss': 0}          # el nivel 4 no entra en el criterio
    p.write_text(json.dumps(d), encoding='utf-8')
    txt = V.build(tmp_path, 'PPO v4 / DDQN v3')
    assert txt.startswith('# Elección de semilla de PPO v4 / DDQN v3') and 'nivel 4 |' in txt
    assert 'Elegida ppo: s0' in txt and '100.0 %' in txt
