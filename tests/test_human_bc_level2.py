"""Nivel 2 del baseline 5 (protocolo §4.35): pares, McNemar, cotas y formato para el tablero."""
import json

from showdown.human_bc import closure_report as C
from showdown.human_bc import level2_report as R


def _w(p, partidas):
    p.write_text(json.dumps({'partidas': partidas}), encoding='utf-8')


def test_estadisticos():
    pr = [(0, 1)] * 30 + [(1, 0)] * 10 + [(1, 1)] * 60
    m = R.mcnemar_better(pr)
    assert m['b'] == 10 and m['c'] == 30 and m['p'] < 0.01
    lo = R.paired_lower(pr)
    assert abs(lo['diff'] - 20.0) < 1e-9 and lo['cota'] > 10
    assert R.paired_lower([(1, 1)] * 50)['cota'] == 0.0
    assert R.binom_upper_p(0, 0) == 1.0


def test_series_por_mayoria():
    d = {'partidas': [{'rival': 'mcts_h', 'serie': 0, 'res': 'win'}, {'rival': 'mcts_h', 'serie': 0, 'res': 'loss'},
                      {'rival': 'mcts_h', 'serie': 0, 'res': 'win'}, {'rival': 'mcts_h', 'serie': 1, 'res': 'loss'},
                      {'rival': 'mcts_h', 'serie': 1, 'res': 'loss'}]}
    assert R.series(d) == {('mcts_h', 0): 1, ('mcts_h', 1): 0}


def test_informe_y_tablero(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for fam in ('ppo', 'ddqn'):
        for arm, win in (('C5', 'loss'), ('BC5', 'win')):
            for s in R.SEEDS:
                for c in R.CLASSES:
                    _w(diag / f'n2a_{fam}_{arm}_s{s}_{c}.json',
                       [{'rival': f, 'g': g, 'res': win if g % 2 else 'win'} for f in R.UNSEEN for g in range(10)])
                    _w(diag / f'n2c_{fam}_{arm}_s{s}_{c}.json',
                       [{'rival': 'mcts_h', 'serie': g, 'res': 'win'} for g in range(4)])
                _w(diag / f'n2b_{fam}_{arm}_s{s}.json',
                   [{'rival': f, 'g': g, 'res': 'win'} for f in R.NI_FOES for g in range(20)])
    txt, res = R.build(tmp_path)
    assert res['familias']['ppo']['N2a']['ok'] and res['familias']['ppo']['N2b']['ok']
    assert res['familias']['ddqn']['N2c']['ok'] and len(res['indicadores']) == 6
    rows = C.level2(res)
    assert [r[4] for r in rows] == [True] * 6 + [None]          # N2d sin datos
    assert 'N2a, rivales no vistos' in txt
