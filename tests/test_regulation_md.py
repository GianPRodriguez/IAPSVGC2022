"""Capa Reg M-D (CHAMPIONS_DEX=md) sobre moves.json, Mega y poke-env; M-C no cambia."""
import copy
import json

from showdown import regulation as R


def _moves():
    return json.load(open('API/JSONs/moves.json', encoding='utf-8'))


def test_mc_untouched(monkeypatch):
    monkeypatch.delenv('CHAMPIONS_DEX', raising=False)
    m = _moves()
    before = copy.deepcopy(m)
    assert R.patch_moves_json(m) == before
    assert R.mega_ability('heatran-mega', 'flashfire') == 'flashfire'


def test_md_moves(monkeypatch):
    monkeypatch.setenv('CHAMPIONS_DEX', 'md')
    m = R.patch_moves_json(_moves())
    assert m['rockslide']['accuracy'] == 95 and m['rockslide']['secondary']['chance'] == 20
    for mid in ('frostbreath', 'metalsound', 'screech', 'steelwing'):
        assert m[mid]['accuracy'] == 100
    assert m['orderup']['basePower'] == 80 and m['doodle']['name'] == 'Doodle'
    assert m['tackle'] == _moves()['tackle']  # lo que no cambió queda igual
    delta = set(R.md_move_delta())
    assert {'rockslide', 'frostbreath', 'metalsound', 'screech', 'steelwing'} <= delta and 'tackle' not in delta


def test_md_mega(monkeypatch):
    monkeypatch.setenv('CHAMPIONS_DEX', 'md')
    assert R.mega_ability('heatran-mega', 'flashfire') == 'watercompaction'
    assert R.mega_ability('tatsugiri-curly-mega', 'commander') == 'specialorder'
    assert R.mega_ability('latias-mega', 'levitate') == 'levitate'


def test_md_pokeenv(monkeypatch):
    monkeypatch.setenv('CHAMPIONS_DEX', 'md')
    monkeypatch.setattr(R, '_PE_PATCHED', False)
    from poke_env.data import GenData
    moves = GenData.from_gen(9).moves
    saved = copy.deepcopy(moves['rockslide'])
    try:
        R.patch_pokeenv()
        assert moves['rockslide']['accuracy'] == 95 and moves['rockslide']['secondary']['chance'] == 20
    finally:
        moves['rockslide'] = saved
