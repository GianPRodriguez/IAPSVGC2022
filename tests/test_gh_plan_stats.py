"""Estadística de H-P1 / H-P2 (protocolo §4.22) y registro por serie de run_robust_e2e."""
from __future__ import annotations

import json
import random

from scripts.server import gh_plan_stats as S

CLS = {'Lluvia': 'clima', 'TR': 'trick_room', 'Otro': 'tailwind'}


def _write(d, arm, seed, rows):
    with open(d / f'{arm}_s{seed}.jsonl', 'w', encoding='utf-8') as fh:
        for direction, ta, tb, won in rows:
            fh.write(json.dumps({'seed': seed, 'dir': direction, 'team_a': ta, 'team_b': tb, 'status': 'X',
                                 'a_won': won, 'error': False}) + '\n')


def _fake(tmp_path, p_gain=0.25, tr_gain=0.3):
    rng = random.Random(1)
    teams = [f'{c}{i}' for c in CLS for i in range(20)]
    cls = lambda t: CLS[t.rstrip('0123456789')]  # noqa: E731
    for seed in range(11201, 11221):
        rows = {a: [] for a in ('G3', 'GS3', 'GSP3', 'HAS3', 'HASP3', 'GS0', 'GSP0', 'HAS0', 'HASP0')}
        for i, ta in enumerate(teams):
            tb = teams[(i + 7) % len(teams)]
            base = rng.random() < 0.6
            for direction in ('fwd', 'rev'):
                rows['G3'].append((direction, ta, tb, base))
                gs = base or (cls(ta) == 'trick_room' and rng.random() < tr_gain) or rng.random() < 0.05
                rows['GS3'].append((direction, ta, tb, gs))
                rows['GSP3'].append((direction, ta, tb, gs or (cls(ta) == 'clima' and rng.random() < p_gain)))
                rows['HAS3'].append((direction, ta, tb, base))
                rows['HASP3'].append((direction, ta, tb, base or (cls(ta) == 'clima' and rng.random() < p_gain)))
                for a in ('GS0', 'GSP0', 'HAS0', 'HASP0'):
                    rows[a].append((direction, ta, tb, base))
        for a, r in rows.items():
            _write(tmp_path, a, seed, r)
    return cls


def test_detects_planned_effects(tmp_path):
    cls = _fake(tmp_path)
    txt = S.build(str(tmp_path), cls=cls)
    for k in ('P1_G', 'P1_H', 'NI_G', 'NI_H', 'P2_G'):
        line = next(x for x in txt.splitlines() if x.startswith(k + ':'))
        assert line.endswith('-> rechaza'), line
    assert 'G 8.1 = G 8 + P; H 2.4 = H 2.3 + P; H-P2 confirmada' in txt


def test_no_effect_no_decision(tmp_path):
    cls = _fake(tmp_path, p_gain=0.0, tr_gain=0.0)
    txt = S.build(str(tmp_path), cls=cls)
    assert 'G se queda en 8; H se queda en 2.3; H-P2 no confirmada' in txt


def test_series_record_written(tmp_path, monkeypatch):
    from showdown.inference_sim import run_robust_e2e as R
    p = tmp_path / 's.jsonl'
    monkeypatch.setenv('ROBUST_SERIES_JSONL', str(p))
    meta = type('T', (), {})
    ta, tb = meta(), meta()
    ta.name, tb.name = 'Equipo ｜A｜', 'Equipo B'
    R._append_series_record(11201, 'Equipo ｜A｜ vs Equipo B [A←B]', ta, tb, 'WIN', {'player_a_won': True})
    R._append_series_record(11201, 'x vs y [A→B]', tb, ta, 'LOSS', {'player_a_won': False, 'error': 'boom'})
    recs = [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()]
    assert recs[0] == {'seed': 11201, 'dir': 'rev', 'team_a': 'Equipo ｜A｜', 'team_b': 'Equipo B', 'status': 'WIN',
                       'a_won': True, 'error': False}
    assert recs[1]['dir'] == 'fwd' and recs[1]['error'] is True
    monkeypatch.delenv('ROBUST_SERIES_JSONL')
    R._append_series_record(1, 'a vs b', ta, tb, 'WIN', {})          # sin variable: no escribe
    assert len(p.read_text(encoding='utf-8').splitlines()) == 2
