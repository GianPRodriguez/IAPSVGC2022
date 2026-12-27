"""§4.70: reglas para adoptar el BC reajustado."""
import json

from showdown.human_bc import bc_refresh_report as R


def _row(hi, players=30, adopta=None):
    r = {'n': 500, 'jugadores': players, 'nll_viejo': 1.35, 'nll_nuevo': 1.34, 'dif': -0.01, 'lo': -0.03, 'hi': hi,
         'lim_sup_95': hi, 'p': 0.1, 'p_holm': 0.2, 'mejora': False, 'por_semilla': [-0.01] * 3}
    r['adopta'] = R.rule(r)
    return r


def test_rules(tmp_path):
    assert R.rule(_row(0.009)) and not R.rule(_row(0.011)) and not R.rule(_row(-0.01, players=9))
    even, weaker = [1, 0] * 200, [1, 1, 1, 0] * 100
    nll = {'combate': _row(0.0), 'vista previa': _row(0.05)}
    r = R.decide(nll, {'vigente': even, 'nuevo': even})
    assert r['combate_nuevo'] and not r['vista_previa_nueva'] and r['R-AC3']
    r = R.decide(nll, {'vigente': even, 'nuevo': weaker})   # F' le gana más: el nuevo juega peor
    assert not r['R-AC3'] and not r['combate_nuevo'] and not r['vista_previa_nueva']
    assert R.decide(nll, {'vigente': weaker, 'nuevo': even})['combate_nuevo']
    (tmp_path / 'diag').mkdir()
    for a in ('vigente', 'nuevo'):
        for c in R.CLASSES:
            g = [{'g': i, 'res': 'win' if i % 2 else 'loss'} for i in range(4)]
            if a == 'nuevo':
                g[0]['res'] = 'draw'
            (tmp_path / 'diag' / f'fuerza_{a}_{c.replace(" ", "_")}.json').write_text(json.dumps({'partidas': g}))
    (tmp_path / 'nll.json').write_text(json.dumps(nll))
    R.main(['decide', '--root', str(tmp_path)])
    d = json.loads((tmp_path / 'refresh.json').read_text(encoding='utf-8'))
    assert d['fuerza']['pares'] == 15 and 'combate nuevo; vista previa vigente' in (tmp_path / 'refresh.md').read_text(encoding='utf-8')
