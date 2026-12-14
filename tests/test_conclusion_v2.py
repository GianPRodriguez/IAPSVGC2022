"""Conclusión 2.0 (docs/conclusion_eval_protocol.md): estadística, calendario, informe y memoria de serie en vivo."""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from showdown.inference_sim.conclusion_eval import v2_report as R
from showdown.inference_sim.conclusion_eval import v2_run as V
from showdown.inference_sim.conclusion_eval import v2_stats as S


# --------------------------------------------------------------------------- estadística

def _simulate(strengths, n_per_pair=200, seed=0):
    rng = random.Random(seed)
    out = []
    n = len(strengths)
    for i in range(n):
        for j in range(i + 1, n):
            p = 1.0 / (1.0 + pow(2.718281828, strengths[j] - strengths[i]))
            for _ in range(n_per_pair):
                out.append((i, j) if rng.random() < p else (j, i))
    return out


def test_bt_recovers_order_and_anchor():
    true = [0.0, 0.5, 1.0, 2.0]
    th = S.bradley_terry(4, _simulate(true))
    assert th[0] == 0.0
    assert S.ranks_of(th) == [4, 3, 2, 1]
    assert abs(th[3] - 2.0) < 0.3


def test_bt_prior_keeps_unbeaten_finite():
    th = S.bradley_terry(3, [(1, 0)] * 10 + [(2, 1)] * 10 + [(2, 0)] * 10)
    assert all(abs(x) < 50 for x in th)
    assert th[2] > th[1] > th[0]


def test_bootstrap_ci_contains_point():
    true = [0.0, 1.0, 1.5]
    series = _simulate(true, 100)
    th = S.bradley_terry(3, series)
    cl = {k: [s] for k, s in enumerate(series)}
    ci = S.bootstrap_bt(3, cl, reps=100)
    for k in range(3):
        assert ci['theta'][k][0] - 1e-9 <= th[k] <= ci['theta'][k][1] + 1e-9


def test_binom_holm_wilson():
    assert S.binom_one_sided_p(10, 10) == pytest.approx(0.5 ** 10)
    assert S.binom_one_sided_p(0, 10) == pytest.approx(1.0)
    assert S.holm([0.001, 0.04, 0.5]) == [True, False, False]
    assert S.holm([0.001, 0.02, 0.03]) == [True, True, True]
    lo, hi = S.wilson(50, 100)
    assert lo < 0.5 < hi
    assert S.contiguous_pairs([3, 1, 2]) == [(3, 1), (1, 2)]


# --------------------------------------------------------------------------- calendario

def test_blocks_cover_all_crosses_and_alternate_seats():
    b = V.blocks_for('stage1', 12, list(range(1, 8)))
    assert len(b) == 66 * 7
    assert len(set(b)) == len(b)
    assert V.p1_is_i(0) and not V.p1_is_i(1)
    # con la repetición 0 del piloto, 8 repeticiones dejan 4 series con cada asiento
    assert sum(V.p1_is_i(r) for r in range(8)) == 4


def test_choose_reps_rule():
    # piloto de 1 h; etapa 2 completa = 32 × 0,1 h
    now, unit = 0.0, 360.0
    assert V.choose_reps(3600, now=now, deadline=3600 * 7 + unit * 32, stage2_s_per_rep_unit=unit)['reps'] == 8
    assert V.choose_reps(3600, now=now, deadline=3600 * 5 + unit * 32, stage2_s_per_rep_unit=unit)['reps'] == 6
    r = V.choose_reps(3600, now=now, deadline=3600 * 3 + unit * 10, stage2_s_per_rep_unit=unit)
    assert r == {'reps': 4, 'stage2_reps': 10}
    assert V.choose_reps(3600, now=now, deadline=3600 * 3 + unit * 3, stage2_s_per_rep_unit=unit)['stage2_reps'] == 0


def test_merged_env_conflicts():
    assert V.merged_env([{'id': 'G', 'env': {'A': '1'}}, {'id': 'BC', 'env': {'B': '2'}}]) == {'A': '1', 'B': '2'}
    with pytest.raises(ValueError):
        V.merged_env([{'id': 'G', 'env': {'A': '1'}}, {'id': 'H', 'env': {'A': '2'}}])


def test_repertoire_file(tmp_path):
    (tmp_path / 'repertorio.json').write_text(json.dumps({
        'defecto': {'archivo': 'best_elite.pt'}, 'clima': {'archivo': 'elite_clima.pt'},
        'tailwind': {'archivo': 'best_elite.pt'}}), encoding='utf-8')
    spec = {'checkpoint': str(tmp_path / 'best_elite.pt'), 'repertorio': str(tmp_path / 'repertorio.json')}
    assert V.repertoire_file(spec, 'clima').endswith('elite_clima.pt')
    assert V.repertoire_file(spec, 'tailwind') == spec['checkpoint']
    assert V.repertoire_file(spec, 'terreno') == spec['checkpoint']
    assert V.repertoire_file({'checkpoint': 'x.pt'}, 'clima') == 'x.pt'


# --------------------------------------------------------------------------- informe

def _fake_run(tmp_path: Path, strengths, *, stage2=True):
    parts = [{'id': x, 'name': x, 'kind': 'random'} for x in ('A', 'B', 'C')]
    classes = list(R.CLASSES)
    rng = random.Random(1)
    (tmp_path / 'series').mkdir()
    lines = []

    def add(stage, i, j, a, b, r):
        p = 1.0 / (1.0 + pow(2.718281828, strengths[j] - strengths[i]))
        wi = rng.random() < p
        rec = {'key': V.series_key(stage, i, j, a, b, r), 'stage': stage, 'i': i, 'j': j, 'a': a, 'b': b, 'r': r,
               'id_i': parts[i]['id'], 'id_j': parts[j]['id'], 'class_i': classes[a], 'class_j': classes[b],
               'status': 'ok', 'sec': 10.0, 'winner': parts[i if wi else j]['id'],
               'games': [{'winner': parts[i if wi else j]['id'], 'turns': 7}] * 2}
        lines.append(json.dumps(rec))
    for i, j in V.crosses(3):
        for a, b in V.combos():
            for r in range(4):
                add('pilot' if r == 0 else 'stage1', i, j, a, b, r)
    if stage2:
        for i, j in [(1, 2), (0, 1)]:
            for a, b in V.combos():
                for r in range(8):
                    add('stage2', i, j, a, b, r)
        (tmp_path / 'stage2_pairs.json').write_text(json.dumps({'order': [2, 1, 0], 'pairs': [[1, 2], [0, 1]]}))
    (tmp_path / 'series' / 'w0.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return parts


def test_report_ranking_and_stage2(tmp_path):
    parts = _fake_run(tmp_path, [0.0, 1.0, 3.0])
    rk = R.stage1_ranking(tmp_path, parts)
    assert rk['order'] == [2, 1, 0]
    text, data = R.build(tmp_path, parts, boot=50)
    assert data['ranking'][0]['id'] == 'C'
    assert [r['confirmado'] for r in data['stage2']] == [True, True]
    assert [f['puesto'] for f in data['final']] == [1, 2, 3]
    assert 'Matriz por arquetipo' in text and 'Etapa 2' in text


def test_report_shares_place_when_not_confirmed(tmp_path):
    parts = _fake_run(tmp_path, [0.0, 2.0, 2.0])
    _text, data = R.build(tmp_path, parts, boot=20)
    top_pair = data['stage2'][0]
    if not top_pair['confirmado']:
        assert data['final'][0]['puesto'] == data['final'][1]['puesto'] == 1


def test_load_done_resume(tmp_path):
    _fake_run(tmp_path, [0.0, 1.0, 2.0], stage2=False)
    done = V.load_done(tmp_path)
    assert V.series_key('pilot', 0, 1, 0, 0, 0) in done
    assert len(done) == 3 * 25 * 4


# --------------------------------------------------------------------------- memoria de serie en vivo

class _FakePlayer:
    def __init__(self):
        self.seen = []

    def choose_move(self, battle):
        self.seen.append(len(battle._series_memory.records))
        return 'move'

    def teampreview(self, battle, foe_keep=None):
        self.seen.append(('tp', len(battle._series_memory.records), foe_keep))
        return '/team 1234'

    def _battle_finished_callback(self, battle):
        pass


def test_live_series_memory(monkeypatch):
    from showdown.rl import live_series
    from showdown.rl.series_memory import GameRecord
    monkeypatch.setattr(GameRecord, 'from_battle', classmethod(lambda cls, b: GameRecord.from_messages([], our_role='p1', won=b.won)))
    p = live_series.enable_live_series_memory(_FakePlayer())
    assert live_series.enable_live_series_memory(p) is p
    b1 = SimpleNamespace(battle_tag='g1', won=True)
    p.teampreview(b1)
    p.choose_move(b1)
    p._battle_finished_callback(b1)
    b2 = SimpleNamespace(battle_tag='g2', won=False)
    p.choose_move(b2)
    assert p.seen[:2] == [('tp', 0, None), 0]
    assert p.seen[2] == 1                    # la partida 2 ve la 1
    assert live_series.series_games_recorded(p) == 1
    p.series_reset()
    b3 = SimpleNamespace(battle_tag='g3', won=None)
    p.choose_move(b3)
    assert p.seen[-1] == 0                   # serie nueva: memoria vacía


def test_expectimax_cuenta_jugadas_por_defecto():
    """D no debe caer en la jugada por defecto en silencio: se cuentan errores y tiempos agotados."""
    import asyncio
    import types

    from showdown.battle_bots.expectimax_bayesian.pokeenv_player import ExpectimaxBayesianPlayer
    from showdown.inference_sim.conclusion_eval import v2_run

    p = object.__new__(ExpectimaxBayesianPlayer)
    p.expectimax_config = types.SimpleNamespace(deadline_ms=10)

    async def falla(battle):
        raise ValueError('roto')

    async def lento(battle):
        await asyncio.sleep(5)

    async def bien(battle):
        return 'orden'

    for f in (falla, bien):
        p._choose_move_async = f
        asyncio.run(p._choose_move_guarded(None))
    st = v2_run.player_stats(p, {'kind': 'expectimax_bayesian'})
    assert st['decisiones'] == 2 and st['excepciones'] == 1 and 'ValueError' in st['error']
    p.xm_stats['timeouts'] = 3
    assert v2_run.player_stats(p, {})['tiempos_agotados'] == 3
    _ = lento
