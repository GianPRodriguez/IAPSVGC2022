"""Robot espectador M-D BO3 (spec §26): registro anonimizado, OTS desde el inicio, umbral, bots y tope de disco."""
import gzip
import json

from showdown.human_bc import live_spectator as L

SALT = b'\x01' * 32
ROOM = 'battle-gen9championsvgc2026regmdbo3-123'


def _lines(ots_before=True, rating=('1300', '1250'), win=True, p2='Rival Bot'):
    st = ['|showteam|p1|Primarina||||', '|showteam|p2|Incineroar||||']
    ln = ['|player|p1|Jugador Uno|1|' + rating[0], f'|player|p2|{p2}|2|' + rating[1], '|gametype|doubles',
          '|uhtml|bestof|<h2><strong>Game 2</strong> of <a href="/game-bestof3-gen9championsvgc2026regmdbo3-120">x</a></h2>',
          '|poke|p1|Primarina, L50|', '|poke|p2|Incineroar, L50|', '|c|Jugador Uno|hola', '|teampreview']
    ln += (st if ots_before else []) + ['|start', '|turn|1', '|move|p1a: Primarina|Moonblast|p2a: Incineroar',
                                         '|turn|2'] + ([] if ots_before else st)
    ln += ['|turn|3'] + ([f'|win|Jugador Uno'] if win else [])
    return ln


def test_record_ok_anonymized():
    rec, why, bots = L.build_record(ROOM, _lines(), SALT, {})
    assert why is None and rec['id'] == 'gen9championsvgc2026regmdbo3-123'
    txt = json.dumps(rec)
    assert 'Jugador' not in txt and 'Rival' not in txt and 'hola' not in txt
    assert rec['rating'] == 1250 and rec['serie'] == '120' and rec['partida'] == 2 and rec['bestof'] == 3
    assert rec['ganador'] == 'p1' and rec['fuente'] == 'espectador'
    assert sorted(bots.values()) == [False, True]  # «Rival Bot» se marca como bot


def test_filters():
    assert L.build_record(ROOM, _lines(ots_before=False), SALT, {})[1] == 'sin_ots_inicio'
    assert L.build_record(ROOM, _lines(win=False), SALT, {})[1] == 'sin_fin'
    assert L.build_record(ROOM, _lines(rating=('1300', '1100')), SALT, {})[1] == 'bajo_umbral'
    # sin rating en |player|: se usa el ranking (todos ≥ 1228)
    rec, why, _ = L.build_record(ROOM, _lines(rating=('', ''), p2='Otro'), SALT, {'jugadoruno': 1301.0, 'otro': 1240.0})
    assert why is None and rec['rating'] == 1240
    assert L.build_record(ROOM, _lines(rating=('', ''), p2='Otro'), SALT, {'jugadoruno': 1301.0})[1] == 'bajo_umbral'


def test_spectator_saves_and_caps(tmp_path):
    sp = L.Spectator(tmp_path, SALT, 60, 20, 2, 10.0, [])
    sp.rooms[ROOM] = {'t0': 0, 'lines': []}
    sp.on_message('>' + ROOM + '\n' + '\n'.join(_lines()))
    assert ROOM not in sp.rooms and sp.leave == [ROOM]
    with gzip.open(tmp_path / 'replays.jsonl.gz', 'rt', encoding='utf-8') as fh:
        recs = [json.loads(x) for x in fh]
    assert len(recs) == 1 and json.loads((tmp_path / 'stats.json').read_text())['guardadas'] == 1
    assert 'gen9championsvgc2026regmdbo3-123' in (tmp_path / 'done_ids.txt').read_text()
    assert sum(v['es_bot'] for v in json.loads((tmp_path / 'bots.json').read_text()).values()) == 1
    # la misma sala no se vuelve a pedir
    sp.on_message('|queryresponse|roomlist|' + json.dumps({'rooms': {ROOM: {'p1': 'a', 'p2': 'b', 'minElo': 1500}}}))
    assert sp.pending_join == []
    # tope de disco
    (tmp_path / 'b').mkdir()
    sp2 = L.Spectator(tmp_path / 'b', SALT, 60, 20, 2, 0.0, [])
    room2 = ROOM + '9'
    sp2.rooms[room2] = {'t0': 0, 'lines': []}
    sp2.on_message('>' + room2 + '\n' + '\n'.join(_lines()))
    assert sp2.stop and (tmp_path / 'b' / 'CAP_REACHED').exists()
