"""§4.72: copias del BC por arquetipo."""
import json

import pytest

from showdown.human_bc import bc_class_report as R


def _row(dif, p, players=30, seeds=None):
    return {'n': 500, 'jugadores': players, 'train': 900, 'nll_viejo': 1.35, 'nll_nuevo': 1.35 + dif, 'dif': dif, 'lo': dif - .01,
            'hi': dif + .01, 'lim_sup_95': dif + .01, 'p': p, 'por_semilla': seeds or [dif] * 3, 'semilla': 1}


def _rows():
    return R.summarize({'clima': _row(-.03, .001), 'sin plan': _row(-.03, .03), 'tailwind': _row(-.03, .002, players=9),
                        'terreno': {'n': 0, 'jugadores': 0}, 'trick_room': _row(-.03, .002)})


def _diag(d, arm, c, wins, used):
    g = [{'g': i, 'res': 'win' if w else 'loss'} for i, w in enumerate(wins)]
    (d / f'fuerza_{arm}_{R.slug(c)}.json').write_text(json.dumps({'partidas': g, 'rival': {'human_bc': {'copias': used}}}))


def test_reglas_y_publicacion(tmp_path):
    rows = _rows()
    # sin plan no pasa Holm, tailwind tiene pocos jugadores, terreno no tiene datos
    assert [c for c in rows if rows[c]['R-CA1']] == ['clima', 'trick_room']
    for c in ('clima', 'trick_room'):
        (tmp_path / f'{c}_s1').mkdir()
        (tmp_path / f'{c}_s1' / 'bc.pt').write_text(c)
    d = tmp_path / 'diag'
    d.mkdir()
    for c, w in (('clima', [1, 1, 1, 0] * 50), ('trick_room', [1, 0, 0, 0] * 50)):
        _diag(d, 'global', c, [1, 0] * 100, {'general': 200})
        _diag(d, 'copia', c, w, {c: 200})
    (tmp_path / 'nll.json').write_text(json.dumps(rows))
    old = tmp_path / 'clases' / 'clima' / 'bc.pt'
    old.parent.mkdir(parents=True)
    old.write_text('resto de otro intento')
    R.main(['decide', '--root', str(tmp_path)])
    r = json.loads((tmp_path / 'clases.json').read_text(encoding='utf-8'))
    assert r['adoptadas'] == ['trick_room']   # clima imita mejor, pero juega peor
    assert r['clases']['trick_room']['mas_fuerte_demostrado'] and r['clases']['sin plan']['R-CA2'] is None
    assert not old.exists() and (tmp_path / 'clases' / 'trick_room' / 'bc.pt').read_text() == 'trick_room'
    assert 'Copias adoptadas: trick_room.' in (tmp_path / 'clases.md').read_text(encoding='utf-8')


def test_ninguna_copia(tmp_path):
    rows = R.summarize({c: _row(.02, .9) for c in R.CLASSES})
    (tmp_path / 'nll.json').write_text(json.dumps(rows))
    R.main(['decide', '--root', str(tmp_path)])
    assert json.loads((tmp_path / 'clases.json').read_text(encoding='utf-8'))['adoptadas'] == []
    assert not list((tmp_path / 'clases').glob('*/bc.pt'))


def test_la_copia_tiene_que_jugar():
    rep = lambda u: {'x': [{'copias': u}]}  # noqa: E731
    assert R.copies_used(rep({'sin plan': 4}), 'sin plan') == 4
    for bad in ({'general': 4}, {'general': 1, 'sin plan': 3}, {}):
        with pytest.raises(ValueError):
            R.copies_used(rep(bad), 'sin plan')
