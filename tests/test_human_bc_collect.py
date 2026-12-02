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


def test_pareja_sin_orden_e_ids():
    assert C.pair_key(['Ash', 'Misty'], SALT) == C.pair_key(['misty', 'ASH'], SALT)
    assert C.pair_key(['Ash', 'Misty'], SALT) != C.pair_key(['Ash', 'Brock'], SALT)
    assert C.id_num('gen9championsvgc2026regmcbo3-2722723803') == 2722723803
    assert C.is_bestof('gen9championsvgc2026regmcbo3') and not C.is_bestof('gen9championsvgc2026regmc')


def test_partidas_previas_de_la_serie():
    par = C.pair_key(['Ash', 'Misty'], SALT)
    fmt = 'gen9championsvgc2026regmcbo3-'
    rows = [{'id': fmt + '1100', 'par': par}, {'id': fmt + '1050', 'par': par},
            {'id': fmt + '990', 'par': par},           # anterior a la serie
            {'id': fmt + '1060', 'par': 'otra'},        # otra pareja
            {'id': fmt + '1200', 'par': par}]           # posterior a la decisiva
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r['par'], []).append(r)
    prim = {'id': fmt + '1150', 'par': par}
    assert [r['id'] for r in C.sibling_rows(by_pair, prim, '1000')] == [fmt + '1050', fmt + '1100']
    assert C.sibling_rows(by_pair, prim, None) == []


def _bo3_log(game, sid='1000'):
    return _log().replace('Game 2', f'Game {game}').replace('2722723266', sid)


def test_descarga_bo3_baja_la_serie(tmp_path, monkeypatch):
    fmt = 'gen9championsvgc2026regmcbo3-'
    logs = {fmt + '1150': _bo3_log(3), fmt + '1050': _bo3_log(1), fmt + '1100': _bo3_log(2),
            fmt + '1120': _bo3_log(1, sid='1110')}  # misma pareja, otra serie (no debería pasar el rango)
    monkeypatch.setattr(C, 'fetch_json', lambda url: (
        {'log': logs[url.rsplit('/', 1)[1][:-5]], 'players': ['Ash Ketchum', 'Rillaboom'], 'formatid': 'x',
         'uploadtime': 1, 'rating': 1314} if url.rsplit('/', 1)[1][:-5] in logs else None))
    par = C.pair_key(['Ash Ketchum', 'Rillaboom'], SALT)
    rows = [{'id': fmt + '1150', 'rating': 1314, 'par': par}, {'id': fmt + '1100', 'rating': 0, 'par': par},
            {'id': fmt + '1050', 'rating': 0, 'par': par}, {'id': fmt + '900', 'rating': 0, 'par': par},
            {'id': fmt + '2000', 'rating': 1200, 'par': 'z'}]
    st = C.download(tmp_path, rows, SALT, pause=0, min_rating=1300)
    assert st['nuevas'] == 1 and st['previas_serie'] == 2
    import gzip, json
    recs = [json.loads(x) for x in gzip.open(tmp_path / 'replays.jsonl.gz', 'rt', encoding='utf-8')]
    assert sorted(r['partida'] for r in recs) == [1, 2, 3]
    assert {r['serie'] for r in recs} == {'1000'} and {r['rating_serie'] for r in recs} == {1314}
    assert all('Ash' not in r['log'] for r in recs)
    # Reanudar no repite nada.
    st2 = C.download(tmp_path, rows, SALT, pause=0, min_rating=1300)
    assert st2['nuevas'] == 0 and st2['previas_serie'] == 0


def test_descarga_bo3_otra_serie_se_descarta(tmp_path, monkeypatch):
    fmt = 'gen9championsvgc2026regmcbo3-'
    logs = {fmt + '1150': _bo3_log(2), fmt + '1100': _bo3_log(1, sid='1090')}
    monkeypatch.setattr(C, 'fetch_json', lambda url: {'log': logs[url.rsplit('/', 1)[1][:-5]], 'players': []})
    par = 'p'
    rows = [{'id': fmt + '1150', 'rating': 1400, 'par': par}, {'id': fmt + '1100', 'rating': 0, 'par': par}]
    st = C.download(tmp_path, rows, SALT, pause=0, min_rating=1300)
    assert st['nuevas'] == 1 and st['otra_serie'] == 1


def test_mitad_superior_por_rating(tmp_path, monkeypatch):
    got = []
    monkeypatch.setattr(C, 'fetch_record', lambda rid, salt, extra=None: (got.append(rid), (None, 'no_existe'))[1])
    fmt = 'gen9championsvgc2026regmc-'
    rows = [{'id': fmt + str(i), 'rating': r} for i, r in enumerate([1500, 1650, 1550, 1700, 1600, 1520, 1400])]
    st = C.download(tmp_path, rows, SALT, pause=0, min_rating=1500, top_frac=0.5)
    assert st['elegibles'] == 6 and st['corte_rating'] == 1600 and st['a_bajar'] == 3
    assert got == [fmt + '3', fmt + '1', fmt + '4']  # 1700, 1650, 1600: de mayor a menor
    got.clear()
    st = C.download(tmp_path, rows, SALT, pause=0, min_rating=1500, top_frac=0.5)  # reanudar: corte estable
    assert st['corte_rating'] == 1600 and got == []


def test_reparar_gzip_truncado(tmp_path):
    import gzip, json
    p = tmp_path / 'replays.jsonl.gz'
    with gzip.open(p, 'wt', encoding='utf-8') as fh:
        for i in range(3):
            fh.write(json.dumps({'id': f'r{i}', 'log': 'x' * 2000}) + '\n')
    raw = p.read_bytes()
    p.write_bytes(raw[:len(raw) - 30])  # corte a mitad del bloque
    (tmp_path / 'done_ids.txt').write_text('r0\nr1\nr2\nr3\n', encoding='utf-8')
    (tmp_path / 'skipped.jsonl').write_text(json.dumps({'id': 'r3', 'motivo': 'sin_ots'}) + '\n', encoding='utf-8')
    n = C.repair(tmp_path)
    assert 0 <= n < 3
    kept = [json.loads(x)['id'] for x in gzip.open(p, 'rt', encoding='utf-8')]
    assert len(kept) == n
    assert set(C.done_ids(tmp_path)) == set(kept) | {'r3'}
    # Ya reparado: agregar y leer funciona, y no hace falta reparar de nuevo.
    with gzip.open(p, 'at', encoding='utf-8') as fh:
        fh.write(json.dumps({'id': 'r9'}) + '\n')
    assert [json.loads(x)['id'] for x in gzip.open(p, 'rt', encoding='utf-8')][-1] == 'r9'
    assert C.repair(tmp_path) == -1
