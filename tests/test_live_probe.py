"""Sonda del robot espectador M-D: lectura de la lista de salas sin guardar nombres y rating BO3 por el ranking."""
import json

from showdown.human_bc.live_probe import parse_roomlist, room_format, to_id


def test_roomlist_minelo_and_ladder():
    payload = json.dumps({'rooms': {
        'battle-gen9championsvgc2026regmd-1': {'p1': 'A', 'p2': 'B', 'minElo': 1450},
        'battle-gen9championsvgc2026regmdbo3-2': {'p1': 'Jugador Uno', 'p2': 'Dos'},
        'battle-gen9championsvgc2026regmdbo3-3': {'p1': 'Jugador Uno', 'p2': 'Fuera'}}})
    lad = {to_id('Jugador Uno'): 1300.0, 'dos': 1250.0}
    r = parse_roomlist(payload, lad)
    assert r['battle-gen9championsvgc2026regmd-1'] == 1450
    assert r['battle-gen9championsvgc2026regmdbo3-2'] == 1250
    assert r['battle-gen9championsvgc2026regmdbo3-3'] is None
    assert all('Jugador' not in k for k in r)
    assert room_format('battle-gen9championsvgc2026regmdbo3-2') == 'gen9championsvgc2026regmdbo3'
    assert room_format('battle-gen9championsvgc2026regmd-1') == 'gen9championsvgc2026regmd'
