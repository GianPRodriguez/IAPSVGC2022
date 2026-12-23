"""Pruebas del ladder de §4.58 (parte B) sin conexión: anonimato, sorteo, cierre de serie y repertorio."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

_P = Path(__file__).resolve().parents[1] / 'scripts' / 'online' / 'ladder_md_bo3.py'
_spec = importlib.util.spec_from_file_location('ladder_md_bo3', _P)
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def test_anon_is_stable_salted_and_hides_name():
    a = L.anon('Some Player', 'sal')
    assert a == L.anon('someplayer', 'sal') and len(a) == 12
    assert a != L.anon('Some Player', 'otra') and 'some' not in a


def test_team_draw_reproducible_and_covers_pool():
    draws = [L.pick_team_index(k, 5) for k in range(200)]
    assert draws == [L.pick_team_index(k, 5) for k in range(200)]
    assert set(draws) == set(range(5))


def test_series_decided():
    assert not L.series_decided([True, False])
    assert L.series_decided([True, None, True])
    assert L.series_decided([False, True, False])
    assert not L.series_decided([None])


def test_repertoire_for(tmp_path):
    rep = tmp_path / 'repertorio.json'
    (tmp_path / 'clima.pt').write_bytes(b'x')
    rep.write_text(json.dumps({'clima': {'archivo': 'clima.pt'}, 'tailwind': {'archivo': 'best_elite.pt'}}))
    assert L.repertoire_for(str(rep), 'base.pt', 'clima') == str(tmp_path / 'clima.pt')
    assert L.repertoire_for(str(rep), 'base.pt', 'tailwind') == 'base.pt'
    assert L.repertoire_for(str(rep), 'base.pt', 'trick_room') == 'base.pt'
    assert L.repertoire_for('', 'base.pt', 'clima') == 'base.pt'


def test_team_class_from_battle_reads_open_sheet():
    mons = {f'p2: {s}': NS(species=s, ability=a, item='', moves={m: None for m in mv}) for s, a, mv in (
        ('torkoal', 'drought', ['eruption', 'protect']), ('venusaur', 'chlorophyll', ['sleeppowder', 'protect']),
        ('incineroar', 'intimidate', ['fakeout', 'partingshot']), ('amoonguss', 'regenerator', ['spore', 'ragepowder']),
        ('garchomp', 'roughskin', ['earthquake', 'protect']), ('rillaboom', 'grassysurge', ['fakeout', 'grassyglide']))}
    c = L.team_class_from_battle(NS(opponent_team=mons))
    assert c in ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')
    assert L.team_class_from_battle(NS(opponent_team={})) == ''


def test_own_accounts_reads_all_ladder_usernames(monkeypatch):
    monkeypatch.delenv('PS_LADDER_Z_USERNAME', raising=False)
    env = {'PS_LADDER_F_USERNAME': 'Cuenta Uno', 'PS_LADDER_K_USERNAME': 'Cuenta-Dos9', 'PS_USERNAME': 'otro'}
    assert L.own_accounts(env) == {'cuentauno', 'cuentados9'}
