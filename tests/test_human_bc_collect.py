"""Recolector de repeticiones humanas (docs/human_bc_spec.md §2): anonimización, OTS, series y abandonos."""
from showdown.human_bc import collect as C

SALT = b'\x01' * 32


def _log(p1='Ash Ketchum', p2='Rillaboom', bestof=True, ots=('p1', 'p2'), end='|win|{p1}'):
    L = ['|j|‽' + p1, '|j|☆' + p2,
         '|html|<table><tr><td>' + p1 + '</td><td>' + p2 + '</td></tr></table>']
    if bestof:
        L.append('|uhtml|bestof|<h2><strong>Game 2</strong> of <a href="/game-bestof3-'
                 'gen9championsvgc2026regmcbo3-2722723266">a best-of-3</a></h2>')
    L += ['|gametype|doubles', f'|player|p1|{p1}|red-masters4|1327', f'|player|p2|{p2}|266|1306',
          '|poke|p1|Rillaboom, L50, F|', '|poke|p2|Incineroar, L50, M|', '|teampreview|4']
    for s in ots:
        L.append(f'|showteam|{s}|Rillaboom||LifeOrb|GrassySurge|FakeOut,GrassyGlide|Adamant||F|||50|')
    L += ['|start', '|switch|p1a: Rillaboom|Rillaboom, L50, F|100/100', '|turn|1',
          '|move|p1a: Rillaboom|Fake Out|p2a: Incineroar', '|c|☆' + p2 + '|gg',
          f'|inactive|{p1} has 60 seconds left.', '|turn|2']
    if 'forfeit' in end:
        L.append(f'|-message|{p2} forfeited.')
        end = '|win|{p1}'
    L += [end.format(p1=p1, p2=p2), f"|raw|{p1}'s rating: 1327 &rarr; <strong>1345</strong>"]
    return '\n'.join(L)


def test_anonimiza_sin_tocar_especies():
    lines, ids, meta = C.anonymize(_log(), [], SALT)
    blob = '\n'.join(lines)
    assert 'Ash' not in blob and 'Ketchum' not in blob
    # El jugador "Rillaboom" desaparece de player/win, pero la especie Rillaboom queda intacta.
    assert '|switch|p1a: Rillaboom|Rillaboom, L50, F|100/100' in lines
    assert f'|player|p2|{ids["p2"]}||1306' in lines
    assert f'|win|{ids["p1"]}' in lines
    assert not any(C.line_type(x) in ('j', 'c', 'html', 'uhtml', 'raw', 'inactive') for x in lines)
    assert C.residual_names(lines, ['Ash Ketchum', 'Rillaboom']) == []
    assert meta['ganador'] == 'p1' and meta['turnos'] == 2 and meta['fin'] == 'normal'
    assert meta['ratings'] == {'p1': 1327, 'p2': 1306}


def test_id_estable_por_jugador_y_sal():
    a = C.anon_id('Ash Ketchum', SALT)
    assert a == C.anon_id('ashketchum', SALT) == C.anon_id(' ASH-KETCHUM ', SALT)
    assert a != C.anon_id('Ash Ketchum', b'\x02' * 32)
    assert a.startswith('anon_') and len(a) == 17


def test_serie_bo3_y_bo1():
    _l, _i, meta = C.anonymize(_log(), [], SALT)
    assert (meta['serie'], meta['partida'], meta['bestof']) == ('2722723266', 2, 3)
    _l, _i, meta = C.anonymize(_log(bestof=False), [], SALT)
    assert meta['serie'] is None and meta['partida'] is None


def test_ots_obligatorio():
    assert C.has_ots(_log().split('\n'))
    assert not C.has_ots(_log(ots=('p1',)).split('\n'))
    assert not C.has_ots(_log(ots=()).split('\n'))


def test_abandono_detectado_y_mensaje_borrado():
    lines, _ids, meta = C.anonymize(_log(end='forfeit'), [], SALT)
    assert meta['fin'] == 'abandono'
    assert not any('forfeited' in x for x in lines)


def test_residuo_detecta_fuga_fuera_de_batalla():
    lines = ['|player|p1|anon_x||1300', '|tie|Ash Ketchum', '|move|p1a: Protect|Protect|p2a: X']
    assert C.residual_names(lines, ['Ash Ketchum', 'Protect']) == ['Ash Ketchum']


def test_nombres_de_indice_como_respaldo():
    log = '\n'.join(['|player|p1|', '|win|Misty'])
    lines, ids, _meta = C.anonymize(log, ['Brock', 'Misty'], SALT)
    assert f'|win|{ids["p2"]}' in lines
