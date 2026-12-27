"""Pool v3, foto de repeticiones M-D, balance por arquetipo del BC y regla de adopción (protocolo §4.51)."""
import gzip
import json
from collections import Counter

import numpy as np
import pytest

from showdown.inference_sim import pool_v3 as P3
from showdown.inference_sim import team_split as TS
from showdown.inference_sim.team_factory import MonSet, TeamMeta


def _t(key, species, item='x'):
    return TeamMeta(name=key, source_url=key, mons=[MonSet(s, item, 'ab', 'Serious', ['a', 'b', 'c', 'd'], {}) for s in species])


def _sp(prefix, i):
    return [f'{prefix}{i}{c}' for c in 'abcdef']


CLS = {'cl': 'clima', 'tr': 'trick_room', 'tw': 'tailwind', 'te': 'terreno', 'sp': 'sin plan'}


def cls_of(t):
    return CLS[t.mons[0].species[:2]]


def test_class_quota():
    q = P3.class_quota({'a': 105, 'b': 49, 'c': 39, 'd': 30, 'e': 21})
    tot = sum(q.values())
    assert q['e'] == 21 and q['d'] == 30  # las clases chicas no se tocan
    assert all(P3.MIN_CLASS * tot <= v <= P3.MAX_CLASS * tot for v in q.values()) and tot > 160
    assert P3.class_quota({'a': 0, 'b': 0}) == {'a': 0, 'b': 0}


def test_select_and_split():
    v2 = [_t('v2e', _sp('tw', 0)), _t('v2t', _sp('tw', 1)), _t('v2v', _sp('tw', 2)), _t('v2x', _sp('cl', 99))]
    v2 += [_t(f'lleno{i}', _sp('te', 98), item=f'v{i}') for i in range(3)]  # grupo de v2 ya en el tope
    v2_split = {'train': ['v2t', 'v2v', 'v2x', 'lleno0', 'lleno1', 'lleno2'], 'eval': ['v2e'], 'val': ['v2v']}
    cands = [(_t('dup', _sp('tw', 1)), 'replay', 9), (_t('nuevo_lleno', _sp('te', 98), item='z'), 'replay', 9)]
    for g in (0, 1, 2):  # mismos grupos que v2: heredan su lado; como mucho 2 más por grupo
        cands += [(_t(f'h{g}_{i}', _sp('tw', g), item=f'i{i}'), 'replay', 5) for i in range(4)]
    for c, n in (('tw', 60), ('sp', 30), ('te', 25), ('tr', 20), ('cl', 20)):
        cands += [(_t(f'{c}{i}', _sp(c, 100 + i)), 'replay', 1 + i % 3) for i in range(n)]
    chosen, reserve, rep = P3.select(cands, v2, cls_of)
    assert rep['repetidos'] == 1 and rep['sobre_tope_de_clones'] == 7 and rep['cumple_cuotas']
    assert len(chosen) + len(reserve) == len(cands) - 8 and reserve and all(c == 'tailwind' for *_x, c in reserve)
    assert P3.select(cands[::-1], v2, cls_of)[0] == chosen or {t.name for t, *_ in P3.select(cands[::-1], v2, cls_of)[0]} \
        == {t.name for t, *_ in chosen}  # no depende del orden de entrada
    s = P3.make_split_v3(chosen, v2, v2_split)
    assert s['eval'] == ['v2e'] and set(v2_split['train']) <= set(s['train']) and set(v2_split['val']) <= set(s['val'])
    ev, tr, va = set(s['eval_md']), set(s['train']), set(s['val'])
    assert not ev & tr and va <= tr and not ev & set(s['eval'])
    team = {t.name: t for t in v2} | {t.name: t for t, *_ in chosen}
    side = {}
    for k, t in team.items():  # ningún grupo de clones cruza entre entrenamiento y evaluación
        side.setdefault(TS.clone_key(t), set()).add('ev' if k in ev or k == 'v2e' else 'tr')
    assert all(len(v) == 1 for v in side.values())
    assert all(k in ev for k in team if k.startswith('h0')) and all(k in va for k in team if k.startswith('h2'))
    n_all, n_ev = Counter(c for *_x, c in chosen), Counter(c for t, _s, c in chosen if t.name in ev)
    assert all(0.2 <= n_ev[c] / n_all[c] <= 0.35 for c in n_all)  # estratificado por clase


def test_pool_v3_env(monkeypatch, tmp_path):
    from showdown import meta_sp_prior as M
    from showdown.inference_sim import pool_v2 as P2
    from showdown.inference_sim import team_factory as TF
    monkeypatch.setenv('PS_TEAM_POOL', 'v3')
    monkeypatch.setenv('PS_POOL_V3_DIR', str(tmp_path))
    with pytest.raises(RuntimeError):
        TF._pool_regs()
    new = [_t('replay-md:1', ['Rillaboom', 'Sneasler', 'Salamence', 'Incineroar', 'Kingambit', 'Heatran']),
           _t('https://metavgc.com/teams/n', ['Rillaboom', 'Sneasler', 'Salamence', 'Incineroar', 'Kingambit', 'Latias'])]
    v2 = json.loads(P2.SPLIT_V2_PATH.read_text(encoding='utf-8'))
    regs = dict(json.loads(P2.POOL_PATH.read_text(encoding='utf-8'))['regulacion'])
    regs.update({t.source_url: 'md' for t in new})
    P3.teams_json().write_text(json.dumps([P3._team_row(new[0], 'replay', 'clima'), P3._team_row(new[1], 'metavgc', 'clima')]),
                               encoding='utf-8')
    P3.split_v3_path().write_text(json.dumps({**v2, 'train': v2['train'] + [new[1].source_url],
                                              'eval_md': [new[0].source_url]}), encoding='utf-8')
    P3.pool_path().write_text(json.dumps({'regulacion': regs}), encoding='utf-8')
    TS._load.cache_clear()
    teams = TF._pool_teams()
    assert len(teams) == 302 and TF.team_regulation(new[0]) == 'md'
    assert [t.source_url for t in TS.filter_teams(teams, 'eval_md')] == ['replay-md:1']
    assert len(TS.filter_teams(teams, 'eval')) == 100 and len(TS.filter_teams(teams, 'fit')) == 171
    monkeypatch.setenv('META_SP_PRIOR_POOL', '1')
    keys = {TS.team_key(r) for r in M._pool_rows()}
    assert new[1].source_url in keys and new[0].source_url not in keys  # los de repeticiones no alimentan el prior
    monkeypatch.setenv('PS_TEAM_POOL', 'v2')
    with pytest.raises(RuntimeError):
        TS.split_keys('eval_md')
    assert len(TF._pool_teams()) == 300


def _rec(rid, p1, p2, team):
    packed = ']'.join(f'{s}||item|ab|m1,m2,m3,m4|Serious||||50|' for s in team)
    return {'id': rid, 'rating': 1300, 'jugadores': {'p1': p1, 'p2': p2},
            'log': f'|showteam|p1|{packed}\n|showteam|p2|{packed}\n|start\n'}


def test_snapshot(tmp_path):
    from showdown.human_bc import md_snapshot as S
    for d, recs in (('live', [_rec('a', 'x', 'y', 'ABCDEF'), _rec('b', 'x', 'bot', 'ABCDEF')]),
                    ('bo3', [_rec('b', 'x', 'bot', 'ABCDEF'), _rec('c', 'bot', 'z', 'GHIJKL')])):
        (tmp_path / d).mkdir()
        with gzip.open(tmp_path / d / 'replays.jsonl.gz', 'wt', encoding='utf-8') as fh:
            fh.writelines(json.dumps(r) + '\n' for r in recs)
    (tmp_path / '1.json').write_text(json.dumps({'bot': {'es_bot': False, 'verificado': True, 'partidas': 1}}))
    (tmp_path / '2.json').write_text(json.dumps({'bot': {'es_bot': True, 'verificado': True, 'partidas': 2}}))
    info = S.snapshot(tmp_path / 'out', [tmp_path / 'live', tmp_path / 'bo3'], [tmp_path / '1.json', tmp_path / '2.json'])
    assert info['partidas'] == 3 and info['por_fuente'] == {'live': 2, 'bo3': 1, 'repetidas': 1} and info['bots'] == 1
    sheets = json.loads((tmp_path / 'out' / 'hojas.json').read_text(encoding='utf-8'))
    assert sorted(s['jugadores'] for s in sheets) == [1, 2] and 'bot' not in json.dumps(sheets)
    with pytest.raises(RuntimeError):
        S.snapshot(tmp_path / 'out', [], [])


def test_class_balance_per_regulation(monkeypatch):
    from showdown.human_bc.train_bc import class_targets, sample_weights, weight_shares
    tg = class_targets(np.array(['a'] * 900 + ['b'] * 80 + ['c'] * 20))
    assert min(tg.values()) >= 0.15 - 1e-9 and abs(sum(tg.values()) - 1) < 1e-9
    rng = np.random.default_rng(0)
    reg = np.r_[np.zeros(4000), np.ones(1000)].astype(np.int8)
    cls = np.r_[rng.choice(['clima', 'tailwind'], 4000, p=[0.5, 0.5]), rng.choice(['clima', 'tailwind', 'trick_room'], 1000,
                                                                                  p=[0.04, 0.9, 0.06])]
    d = {'rating': rng.integers(1200, 1600, 5000).astype(np.int16), 'clase': cls, 'reg': reg,
         'jugador': np.array([f'p{i}' for i in rng.integers(0, 400, 5000)])}
    monkeypatch.setenv('HUMAN_BC_MD_SHARE', '0.25')
    monkeypatch.delenv('HUMAN_BC_CLASS_BALANCE', raising=False)
    idx = np.arange(5000)
    before = weight_shares(sample_weights(d, idx), reg, cls)['md']['clima']
    monkeypatch.setenv('HUMAN_BC_CLASS_BALANCE', 'por_reg')
    sh = weight_shares(sample_weights(d, idx), reg, cls)
    assert sh['md']['clima'] > max(before, 0.14) and sh['md']['trick_room'] > 0.14
    assert abs(sh['md']['total'] - 0.25) < 0.02


def test_adoption_rule():
    from showdown.human_bc.bc_compare import decide, paired
    rng = np.random.default_rng(1)
    pl = np.repeat(np.arange(30), 40)
    old = rng.gamma(2.0, 0.7, len(pl))
    one = np.ones(len(pl))
    md = paired(old, old - 0.05 + rng.normal(0, 0.05, len(pl)), one, pl)
    mc = paired(old, old + 0.001, one, pl)
    assert md['lim_sup_95'] < 0 and decide(md, mc)[0]
    assert not decide(md, paired(old, old + 0.05, one, pl))[0]  # empeora en M-C
    assert not decide(paired(old, old, one, pl), mc)[0]  # sin mejora
    few = pl < 5
    assert not decide(paired(old[few], old[few] - 0.1, one[few], pl[few]), mc)[0]  # sin potencia


def test_val_groups(monkeypatch):
    from showdown.human_bc.train_bc import val_groups
    d = {'reg': np.r_[np.zeros(900), np.ones(100)].astype(np.int8)}
    va = np.arange(1000)
    monkeypatch.setenv('HUMAN_BC_MD_SHARE', '0.25')
    monkeypatch.delenv('HUMAN_BC_VAL', raising=False)
    assert val_groups(d, va, 50) is None
    monkeypatch.setenv('HUMAN_BC_VAL', 'cuota')
    g = val_groups(d, va, 50)
    assert g['md'][0] == 0.25 and len(g['md'][1]) == 100 and g['mc'][0] == 0.75 and len(g['mc'][1]) == 900
    assert val_groups(d, va, 200) is None  # muy pocas filas M-D: validación conjunta


def test_near_cap_and_diversity():
    core = ['a', 'b', 'c', 'd', 'e']
    rows = [((i,), _t(f'n{i}', core + [f'x{i}']), 'metavgc') for i in range(8)]   # 8 equipos con 5 de 6 iguales
    rows += [((8,), _t('clon', core + ['x0'], item='z'), 'replay'), ((9,), _t('otro', _sp('tw', 1)), 'replay')]
    keep, out = P3.near_filter(rows, [], 3)
    assert [r[1].name for r in keep] == ['n0', 'n1', 'n2', 'clon', 'otro'] and len(out) == 5   # clon: igual a n0, casi igual a 2
    assert len(P3.near_filter(rows, [_t('base', core + ['y'])], 3)[0]) == 4       # los de v2 también cuentan
    same = [((i,), _t(f'c{i}', core + ['x0'], item=str(i)), 'replay') for i in range(3)]
    assert len(P3.near_filter(same, [], 1)[0]) == 3                               # los clones exactos los limita CAP
    d = P3.diversity([r[1] for r in rows[:8]])
    assert d['casi_iguales'] == {'media': 7.0, 'p90': 7, 'max': 7} and d['especies'] == 13 and d['combinaciones'] == 8
    cands = [(_t(f'{c}{i}', _sp(c, 100 + i)), 'replay', 1) for c in CLS for i in range(10)] + [(r[1], r[2], 1) for r in rows[:8]]
    cls = lambda t: CLS.get(t.mons[0].species[:2], 'clima')  # noqa: E731
    chosen, reserve, rep = P3.select(cands, [], cls, 3)
    assert rep['sobre_tope_de_casi_iguales'] == 5 and len(chosen) + len(reserve) == len(cands) and rep['cumple_cuotas']
    assert P3.select(cands, [], cls)[2]['elegidos'] >= rep['elegidos']


def test_previous_pool_keeps_its_sides(tmp_path):
    teams = [_t(f'{c}{i}', _sp(c, i)) for c in CLS for i in range(20)]
    chosen = [(t, 'replay', cls_of(t)) for t in teams]
    v2 = {'train': [], 'eval': [], 'val': []}
    old = P3.make_split_v3(chosen, [], v2)
    (tmp_path / 'team_split_v3.json').write_text(json.dumps(old))
    (tmp_path / 'teams_md.json').write_text(json.dumps([P3._team_row(*c) for c in chosen]))
    more = chosen + [(t, 'metavgc', cls_of(t)) for t in (_t(f'{c}{i}', _sp(c, i)) for c in CLS for i in range(20, 60))]
    free, kept = P3.make_split_v3(more, [], v2), P3.make_split_v3(more, [], v2, P3.prev_sides(tmp_path))
    assert set(old['eval_md']) <= set(kept['eval_md']) and set(old['val']) <= set(kept['val'])
    assert not set(old['train']) & set(kept['eval_md'])
    assert set(old['train']) & set(free['eval_md'])   # sin heredar, equipos de entrenamiento pasaban a evaluación
