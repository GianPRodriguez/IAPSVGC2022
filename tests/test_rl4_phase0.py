"""Fase 0 de PPO v4 / DDQN v3 (protocolo §4.23): equipo fijo en run_robust_e2e e informe."""
from __future__ import annotations

import json


def test_fixed_team_a(monkeypatch):
    from showdown.inference_sim.team_factory import disjoint_ab_pairings
    monkeypatch.delenv('ROBUST_TEAM_A_FILE', raising=False)
    base = disjoint_ab_pairings(8, seed=3)
    monkeypatch.setenv('ROBUST_TEAM_A_FILE', 'showdown/rl/data/ddqn_team.txt')
    fixed = disjoint_ab_pairings(8, seed=3)
    assert {a.name for a, _b in fixed} == {'ddqn_team'}
    assert [b.name for _a, b in fixed] == [b.name for _a, b in base]      # los rivales no cambian


def test_report_sections(tmp_path):
    from scripts.analysis import rl4_phase0_report as R
    acts = tmp_path / 'acts'
    acts.mkdir()
    games = [{'rival': 'greedy_joint_arq4', 'res': 'win',
              'eventos': {'nuestro': {'acciones': 10, 'protect': 2, 'cambio_voluntario': 1},
                          'rival': {'acciones': 10, 'protect': 1, 'cambio_voluntario': 1}}}]
    (acts / 'ev_ppo_s0.json').write_text(json.dumps({'partidas': games}), encoding='utf-8')
    sp = tmp_path / 'sp'
    sp.mkdir()
    for arm, res in (('v21b', 'loss'), ('search', 'win')):
        part = [{'rival': 'greedy_joint_arq3', 'res': res, 'serie': i, 'partida': j}
                for i in range(10) for j in (1, 2)]
        (sp / f'ev_ppo_{arm}_s0.json').write_text(json.dumps({'partidas': part}), encoding='utf-8')
    ser = tmp_path / 'team' / 'series'
    ser.mkdir(parents=True)
    rec = {'seed': 1, 'dir': 'fwd', 'team_a': 'ddqn_team', 'team_b': 'X', 'status': 'WIN', 'a_won': True,
           'error': False}
    (ser / 'GT3_s1.jsonl').write_text(json.dumps(rec) + '\n', encoding='utf-8')
    txt = R.build(str(tmp_path))
    assert '| PPO | greedy_joint_arq4 | 1 | 100.0 % | 20.0 % | 10.0 % |' in txt
    assert '| rival | greedy_joint_arq4 | 1 | — | 10.0 % | 10.0 % |' in txt
    assert '| greedy_joint_arq3 | 10 | +100.00 pts |' in txt and '| +100.00 pts |' in txt
    assert '## 3. D-team' in txt
