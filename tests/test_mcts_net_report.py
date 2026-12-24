"""Informe de §4.64 (G con la red de F)."""
import json
import random

import pytest

from showdown.rl.mcts_puct import net_report as N


def _write(path, rows):
    path.parent.mkdir(exist_ok=True)
    path.write_text('\n'.join(json.dumps({'seed': 1, 'dir': 'fwd', 'team_a': f'c{i % 20}', 'team_b': f't{i}', 'a_won': bool(w)})
                              for i, w in enumerate(rows)), encoding='utf-8')


def _root(tmp_path, gain3, loss0):
    rng = random.Random(0)
    for lv, up, down in (('3', gain3, 0.02), ('0', 0.02, loss0)):
        base = [rng.random() < 0.6 for _ in range(3000)]
        new = [(b or rng.random() < up) and not rng.random() < down for b in base]
        _write(tmp_path / 'series' / f'GS{lv}_s1.jsonl', base)
        _write(tmp_path / 'series' / f'GN{lv}_s1.jsonl', new)
    return tmp_path


@pytest.mark.parametrize('gain3, loss0, want', ((0.2, 0.0, (True, True)), (0.03, 0.0, (False, True)), (0.2, 0.1, (True, False))))
def test_reglas(tmp_path, gain3, loss0, want):
    md, d = N.build(_root(tmp_path, gain3, loss0), cls=lambda t: 'clima')
    assert (d['R-GN1'], d['R-GN2']) == want and d['adopta'] == all(want)
    assert ('se adopta' in md) == all(want) and d['clase']['clima']['n'] == 3000


def test_faltan_series(tmp_path):
    with pytest.raises(ValueError):
        N.build(tmp_path, cls=lambda t: 'clima')


def test_peso_del_piloto(tmp_path, capsys):
    for w, k in (('0.25', 50), ('0.5', 60), ('0.75', 60)):
        _write(tmp_path / 'piloto' / f'W{w}_s1.jsonl', [i < k for i in range(100)])
    assert N.main(['peso', str(tmp_path), '0.75', '0.5', '0.25']) == 0
    assert capsys.readouterr().out.strip() == '0.5'
