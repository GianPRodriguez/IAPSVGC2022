"""Informe de la etapa E / F (§4.53): reglas, cortes por arquetipo, curvas y elección de semilla con datos ficticios."""
import json

import numpy as np
import pytest

from showdown.human_bc import ef_report as E


def _diag(root, name, wins, foes, cls=None, serie=False):
    games = []
    for i, w in enumerate(wins):
        g = {'rival': foes[i % len(foes)], 'g': i, 'res': 'win' if w else 'loss', 'equipo': f'eq{i % 5}', 'turnos': 8,
             'clase_equipo': cls or E.ALL_CLASSES[i % 5], 'regulacion_equipo': 'md', 'formacion': '1234'}
        if serie:
            g.update(serie=i // 2, partida=i % 2 + 1)
        games.append(g)
    (root / 'diag').mkdir(exist_ok=True)
    (root / 'diag' / f'{name}.json').write_text(json.dumps({
        'partidas': games, 'total': {'decisiones': 100, 'protect': 10, 'cambio_voluntario': 5, 'ataque_rival': 60,
                                     'area_rivales': 20, 'mega': 4}}), encoding='utf-8')


def _fill(root, fam, gain, loss=0.0, seed=0):
    _t, a, b, seeds, _r = E.BLOCKS[fam]
    rng = np.random.default_rng(seed)
    (root / 'replays').mkdir(exist_ok=True)
    for s in seeds:
        for pre, classes in (('n2amd', E.CLASSES), ('n2a', E.CLASSES), ('descmd', E.EXTRA), ('n2c', E.CLASSES)):
            for c in classes:
                u = rng.random(240)
                for arm, q in ((a, 0.6), (b, 0.6 + (gain if pre == 'n2amd' else -loss))):
                    _diag(root, E._file(pre, fam, arm, s, c), u < q, E.UNSEEN, c, serie=pre == 'n2c')
                    if pre != 'n2c':
                        with open(E._replays(root, pre, fam, arm, s, c), 'w', encoding='utf-8') as fh:
                            for g in range(4):
                                fh.write(json.dumps({'rival': E.UNSEEN[g % 2], 'g': g, 'res': 'win', 'rol': 'p1', 'equipo': 'eq0',
                                                     'formacion': '1234', 'msgs': [
                                                         ['', 'switch', 'p1a: Raichu', 'Raichu, L50', '100/100'],
                                                         ['', 'switch', 'p2a: Indeedee', 'Indeedee, L50', '100/100'],
                                                         ['', 'turn', '1'], ['', 'win', 'x']]}) + '\n')
        u = rng.random(400)
        for arm, q in ((a, 0.85), (b, 0.85 - loss)):
            _diag(root, E._file('n2b', fam, arm, s), u < q, E.NI_FOES)


def test_rules_and_archetype_tables(tmp_path):
    _fill(tmp_path, 'ppo', gain=0.08)
    _fill(tmp_path, 'ddqn', gain=0.08, loss=0.06, seed=1)
    eps = tmp_path / 'episodios'
    eps.mkdir()
    with open(eps / 'ppo_Fmd_s0.11.jsonl', 'w', encoding='utf-8') as fh:
        for i in range(100):
            fh.write(json.dumps({'t': i, 'rival': 'greedy_joint_arq4', 'grupo': 'entrenamiento', 'clase_equipo': 'clima',
                                 'regulacion_equipo': 'md', 'resultado': 1.0 if i >= 50 else -1.0}) + '\n')
    for s in (0, 1, 2):  # combate anterior con el equipo nuevo, sin reentrenar
        for c in E.CLASSES:
            _diag(tmp_path, E._file('n2amd', 'ppo', 'BCMDeq', s, c), [False] * 120, E.UNSEEN, c)
    txt, res = E.build(tmp_path)
    assert res['reentrenar']['ppo']['total']['n'] == 3 * 3 * 120 and res['reentrenar']['ppo']['total']['antes'] == 0.0
    assert res['reentrenar']['ddqn']['total']['n'] == 0 and 'sin reentrenar' in txt
    f, e = res['reglas']['ppo'], res['reglas']['ddqn']
    assert f['r1']['pares'] == 3 * 3 * 240 and f['r1']['cumple'] and f['r2']['cumple'] and f['adoptar']
    assert e['r1']['cumple'] and not e['r2']['cumple'] and not e['adoptar']
    assert set(k for k in res['arquetipo']['ppo'] if k.startswith('descmd')) == {'descmd|sin plan', 'descmd|terreno'}
    assert {f'n2b|{c}' for c in E.ALL_CLASSES} <= set(res['arquetipo']['ppo'])
    assert res['mecanismo']['ppo'] and res['formaciones']['ppo']['n2amd|clima|Fmd']['trae']['raichu'] == 100.0
    c = res['aprendizaje']['ppo_Fmd_s0']['por_clase_fuertes']['clima']
    assert [n for n, _ in c] == [20] * 5 and c[0][1] == 0.0 and c[-1][1] == 100.0
    assert 'cumple las reglas' in txt and 'no cumple las reglas' in txt and 'Informe parcial' not in txt


def test_partial_report_uses_strict_holm(tmp_path, monkeypatch):
    _fill(tmp_path, 'ppo', gain=0.08)
    real = E._test
    monkeypatch.setattr(E, '_test', lambda pr: {**real(pr), 'p': 0.03})  # pasa 0,05 pero no 0,05 / 2
    txt, res = E.build(tmp_path)
    assert 'Informe parcial' in txt and not res['reglas']['ppo']['r1']['cumple']


def test_pick_by_val(tmp_path):
    def put(fam, pv, k, h, l3):
        res = {f: {'win': h, 'loss': 100 - h} for f in E.HEUR}
        res[E.L3] = {'win': l3, 'loss': 100 - l3}
        (tmp_path / f'ev_{fam}_{pv}_s{k}.json').write_text(json.dumps({'resultados': res}))
    for k, (h, l3) in enumerate(((60, 50), (70, 40), (70, 45))):
        put('ppo', 'pv1', k, h, l3)
        put('ppo', 'pv2', k, h - 5, 99)
    d = E.pick(tmp_path, 'ppo', ('pv1', 'pv2'))
    assert d['vista_previa'] == 'pv1' and d['semilla'] == 2  # empate en heurísticas: decide el nivel 3
    assert E.main([str(tmp_path), '--pick', str(tmp_path), 'ppo', 'pv1']) == 0
    with pytest.raises(SystemExit):
        E.pick(tmp_path, 'ddqn', ('pv1',))


def test_md_teams_parse_and_have_spreads():
    from pathlib import Path
    from showdown.inference_sim.team_factory import load_team_file
    d = Path(E.__file__).resolve().parents[1] / 'rl' / 'data'
    for f, lead in (('md_team_a.txt', 'Raichu'), ('md_team_b.txt', 'Whimsicott')):
        t = load_team_file(d / f)
        assert len(t.mons) == 6 and t.mons[0].species == lead and all(len(m.moves) == 4 for m in t.mons)
        for m in t.mons:
            sp = [int(v) for v in (m.sp.values() if isinstance(m.sp, dict) else vars(m.sp).values())]
            assert sum(sp) == 66 and max(sp) <= 32


def test_by_own_class_matrix(monkeypatch):
    """§4.54: matriz clase propia × clase rival con el brazo nuevo."""
    from showdown.human_bc import ef_report as R
    fake = {('n2amd', 'clima'): [({}, {'res': 'win', 'clase_propia': 'tailwind'}, 0, 'clima'),
                                 ({}, {'res': 'loss', 'clase_propia': 'tailwind'}, 0, 'clima')],
            ('descmd', 'terreno'): [({}, {'res': 'win', 'clase_propia': 'clima'}, 1, 'terreno'),
                                    ({}, {'res': 'win'}, 1, 'terreno')]}
    monkeypatch.setattr(R, 'rec_pairs', lambda diag, prefix, fam, classes=(), **k: sum(
        (fake.get((prefix, c), []) for c in classes), []))
    m = R.by_own_class(None, 'ppo')
    assert m['tailwind|clima'] == {'n': 2, 'victoria': 50.0} and m['tailwind|*']['n'] == 2
    assert m['clima|terreno']['n'] == 1 and 'None|terreno' not in m
