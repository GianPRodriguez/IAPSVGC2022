"""Análisis de pilotaje por arquetipo: nombres truncados, orden A→B / A←B, clases y tablas."""
from __future__ import annotations

import json

from scripts.analysis import pilot_archetype as P


def _pool(tmp_path):
    teams = json.loads(P.POOL.read_text(encoding='utf-8'))
    rain = next(t for t in teams if any(m.get('ability') == 'Drizzle' for m in t['mons']))
    rain = {**rain, 'name': '#1st - Lluvia at Torneo ｜Bo3｜'}
    other = {**teams[1], 'name': '#2nd - Otro at Torneo'}
    third = {**teams[2], 'name': '#3rd - Tercero at Torneo'}
    p = tmp_path / 'pool.json'
    p.write_text(json.dumps([rain, other, third], ensure_ascii=False), encoding='utf-8')
    return p, rain, other


def _line(k, res, a, b):
    return f'[{k}/4] {res} g1:t3W c2=+1.55 | W=1 L=0 E=0 S=0 sync=OK inf=OK | {a} vs {b}'[:151]


def test_order_gives_pilot_and_classes(tmp_path):
    pool_path, rain, other = _pool(tmp_path)
    pool = P.load_pool(pool_path)
    assert pool[P.norm(rain['name'])][0] == 'clima'
    raw = tmp_path / 'raw'
    raw.mkdir()
    a = P.norm(rain['name'])
    lines = ['BATCH robust (multiproceso) seed=1',
             _line(1, 'WIN', a, '#2nd - Otro at Torneo'),       # el agente pilota la lluvia y gana
             _line(2, 'LOSS', a, '#2nd - Otro at Torneo')]      # joint pilota la lluvia y gana
    (raw / 'X0_s1.txt').write_text('\n'.join(lines), encoding='utf-8')
    d, bad = P.parse_file(str(raw / 'X0_s1.txt'), sorted(pool, key=len, reverse=True))
    assert bad == 0 and d == {a: (1.0, 0.0)}
    txt = P.build(str(raw), pool_path, arms=('X0',), ext_pairs=())
    assert '| X0 | clima | 1 | 1 | 100.0' in txt
    assert '| 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 0.0 [0.0, 0.0] |' in txt


def test_truncated_first_name_resolves_by_prefix():
    names = ['#1st - Alguien at Un Torneo Muy Largo', '#1st - Alguien at Otro']
    assert P.resolve_a('#1st - Alguien at Un Torneo Mu', names) == names[0]
    assert P.resolve_a('#1st - Alguien at Otro vs #2', names) == names[1]
    assert P.resolve_a('#1st - Alguien at', names) is None
