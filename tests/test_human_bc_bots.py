"""Marca anónima de bots (docs/human_bc_spec.md §2.1)."""
import gzip
import json

from showdown.human_bc import bots as B
from showdown.human_bc import collect as C

SALT = b'\x03' * 32


def test_nombre_de_bot():
    assert B.looks_bot('muy serio BOT') and B.looks_bot('vgcbot') and B.looks_bot('Bot Juan')
    assert not B.looks_bot('Abbott') and not B.looks_bot('Botanist') and not B.looks_bot('')


def test_marca_sin_guardar_nombres(tmp_path, monkeypatch):
    d = tmp_path / 'bo1'
    d.mkdir()
    a, b = C.anon_id('muy serio BOT', SALT), C.anon_id('Persona', SALT)
    with gzip.open(d / 'replays.jsonl.gz', 'wt', encoding='utf-8') as fh:
        for i in range(3):
            fh.write(json.dumps({'id': f'r{i}', 'jugadores': {'p1': a, 'p2': b}, 'log': ''}) + '\n')
    log = '|player|p1|muy serio BOT||1500\n|player|p2|Persona||1500'
    monkeypatch.setattr(C, 'fetch_json', lambda url: {'log': log, 'players': []})
    res = B.flag_players([d], SALT, pause=0)
    assert res[a] == {'es_bot': True, 'verificado': True, 'partidas': 3}
    assert res[b]['es_bot'] is False and res[b]['verificado'] is True
    assert 'BOT' not in json.dumps(res) and 'Persona' not in json.dumps(res)
