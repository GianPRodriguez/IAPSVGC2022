"""Conversor de repeticiones humanas → ejemplos de imitación (docs/human_bc_spec.md §3).

Partida sintética con cada tipo de decisión: Mega + movimiento de área, Fake Out con objetivo, cambio voluntario,
Sucker Punch sin objetivo visible, KO antes de actuar, cambio forzado tras KO y pivote (Parting Shot).
"""
import os

import numpy as np
import pytest

from showdown.rl.constants import MEGA_BASE, N_TARGETS, SWITCH_BASE



@pytest.fixture(scope='module', autouse=True)
def _obs_memoria():
    """Obs de PPO v4 (memoria de serie) solo en este módulo: se restaura al salir (no contamina otras pruebas)."""
    mp = pytest.MonkeyPatch()
    mp.setenv('RL_OBS_SERIES_MEMORY', os.environ.get('RL_OBS_SERIES_MEMORY', '1'))
    yield
    mp.undo()

P1 = ('|showteam|p1|Salamence||Salamencite|Intimidate|Protect,Tailwind,DracoMeteor,HyperVoice|Modest||M|||50|]'
      'Incineroar||SitrusBerry|Intimidate|FakeOut,PartingShot,FlareBlitz,Taunt|Careful||M|||50|]'
      'Rillaboom||LifeOrb|GrassySurge|FakeOut,GrassyGlide,WoodHammer,HighHorsepower|Adamant||F|||50|]'
      'Sneasler||WhiteHerb|Unburden|Protect,FakeOut,DireClaw,CloseCombat|Jolly||F|||50|')
P2 = ('|showteam|p2|Kingambit||LifeOrb|Defiant|KowtowCleave,SuckerPunch,LowKick,Protect|Adamant||M|||50|]'
      'Whimsicott||OccaBerry|Prankster|Moonblast,Tailwind,Encore,Protect|Timid||M|||50|]'
      'Garchomp||ChoiceScarf|RoughSkin|DragonClaw,StompingTantrum,Earthquake,RockSlide|Adamant||F|||50|]'
      'Glimmora||FocusSash|ToxicDebris|SludgeBomb,PowerGem,EarthPower,SpikyShield|Modest||F|||50|')

LOG = '\n'.join([
    '|player|p1|anon_a||1400', '|player|p2|anon_b||1390', '|gametype|doubles', '|gen|9',
    '|poke|p1|Salamence, L50, M|', '|poke|p1|Incineroar, L50, M|', '|poke|p1|Rillaboom, L50, F|',
    '|poke|p1|Sneasler, L50, F|', '|poke|p2|Kingambit, L50, M|', '|poke|p2|Whimsicott, L50, M|',
    '|poke|p2|Garchomp, L50, F|', '|poke|p2|Glimmora, L50, F|', '|teampreview|4', P1, P2,
    '|teamsize|p1|4', '|teamsize|p2|4', '|start',
    '|switch|p1a: Salamence|Salamence, L50, M|100/100', '|switch|p1b: Incineroar|Incineroar, L50, M|100/100',
    '|switch|p2a: Kingambit|Kingambit, L50, M|100/100', '|switch|p2b: Whimsicott|Whimsicott, L50, M|100/100',
    '|turn|1',
    '|detailschange|p1a: Salamence|Salamence-Mega, L50, M', '|-mega|p1a: Salamence|Salamence|Salamencite',
    '|move|p2b: Whimsicott|Tailwind|p2b: Whimsicott', '|-sidestart|p2: anon_b|move: Tailwind',
    '|move|p1b: Incineroar|Fake Out|p2a: Kingambit', '|-damage|p2a: Kingambit|80/100',
    '|cant|p2a: Kingambit|flinch',
    '|move|p1a: Salamence|Hyper Voice|p2a: Kingambit|[spread] p2a,p2b', '|-damage|p2a: Kingambit|60/100',
    '|-damage|p2b: Whimsicott|50/100', '|upkeep',
    '|turn|2',
    '|switch|p1b: Rillaboom|Rillaboom, L50, F|100/100', '|-fieldstart|move: Grassy Terrain|[from] ability: Grassy Surge',
    '|move|p2a: Kingambit|Sucker Punch||[still]', '|-fail|p2a: Kingambit',
    '|move|p1a: Salamence|Draco Meteor|p2b: Whimsicott', '|-damage|p2b: Whimsicott|0 fnt',
    '|faint|p2b: Whimsicott', '|upkeep', '|switch|p2b: Garchomp|Garchomp, L50, F|100/100',
    '|turn|3',
    '|move|p1b: Rillaboom|Wood Hammer|p2a: Kingambit', '|-damage|p2a: Kingambit|0 fnt', '|faint|p2a: Kingambit',
    '|move|p2b: Garchomp|Dragon Claw|p1a: Salamence', '|-damage|p1a: Salamence|0 fnt', '|faint|p1a: Salamence',
    '|upkeep', '|switch|p1a: Incineroar|Incineroar, L50, M|100/100', '|switch|p2a: Glimmora|Glimmora, L50, F|100/100',
    '|turn|4',
    '|move|p1a: Incineroar|Parting Shot|p2b: Garchomp', '|-unboost|p2b: Garchomp|atk|1',
    '|switch|p1a: Sneasler|Sneasler, L50, F|100/100',
    '|move|p2b: Garchomp|Dragon Claw|p1b: Rillaboom', '|-damage|p1b: Rillaboom|40/100', '|upkeep',
    '|turn|5', '|win|anon_a'])

REC = {'id': 'test-1', 'jugadores': {'p1': 'anon_a', 'p2': 'anon_b'}, 'log': LOG, 'turnos': 5, 'fin': 'normal',
       'ganador': 'p1', 'ratings': {'p1': 1400, 'p2': 1390}}


def _ids(y):
    return sorted(int(i) for i in np.nonzero(y)[0])


@pytest.fixture(scope='module')
def p1():
    from showdown.human_bc import convert as V
    return V.convert_perspective(REC, 'p1', memory_records=[])


def test_decisiones_y_etiquetas_p1(p1):
    s = p1['samples']
    got = [(x.kind, x.turn, _ids(x.y0), _ids(x.y1)) for x in s]
    assert got[0] == ('turno', 1, [MEGA_BASE + 3 * N_TARGETS + 3], [0])         # Mega + Hyper Voice / Fake Out a
    assert got[1] == ('turno', 2, [2 * N_TARGETS + 1], [SWITCH_BASE + 0])       # Draco a b / cambio a Rillaboom
    assert got[2] == ('turno', 3, [], [2 * N_TARGETS + 0])                      # Salamence cae antes de actuar
    assert got[3] == ('forzado', 3, [SWITCH_BASE + 0], [])                      # entra Incineroar
    assert got[4] == ('turno', 4, [1 * N_TARGETS + 1], [])                      # Parting Shot a b
    assert got[5] == ('forzado', 4, [SWITCH_BASE + 0], [])                      # pivote: entra Sneasler
    assert all(x.legal0 and x.legal1 for x in s)
    assert p1['preview']['abre'] == ['Salamence', 'Incineroar']
    assert p1['preview']['llevados'] == ['Salamence', 'Incineroar', 'Rillaboom', 'Sneasler']


def test_obs_y_mascaras(p1):
    from showdown.rl.constants import SLOT_ACTION_N
    s = p1['samples']
    assert all(x.obs.shape == s[0].obs.shape and np.isfinite(x.obs).all() for x in s)
    assert all(x.mask0.shape == (SLOT_ACTION_N,) for x in s)
    # En el cambio forzado solo se puede cambiar (o pasar).
    forced = s[3]
    assert forced.mask0[:SWITCH_BASE].sum() == 0


def test_sucker_punch_sin_objetivo_es_conjunto():
    from showdown.human_bc import convert as V
    s = V.convert_perspective(REC, 'p2', memory_records=[])['samples']
    t2 = next(x for x in s if x.kind == 'turno' and x.turn == 2)
    assert _ids(t2.y0) == [1 * N_TARGETS + 0, 1 * N_TARGETS + 1]               # Sucker Punch a a o a b
    t1 = next(x for x in s if x.kind == 'turno' and x.turn == 1)
    assert _ids(t1.y0) == [] and _ids(t1.y1) == [1 * N_TARGETS + 3]           # Kingambit no actuó; Tailwind


def test_bot_excluido_y_ultimo_turno_en_abandono():
    from showdown.human_bc import convert as V
    assert V.perspectives(REC, {'anon_b': {'es_bot': True}}) == ['p1']
    full = V.convert_perspective(REC, 'p1', memory_records=[])['samples']
    cut = V.convert_perspective(REC, 'p1', memory_records=[], drop_last_turn=True)['samples']
    assert [x.turn for x in full if x.kind == 'turno'][-1] == 5
    assert [x.turn for x in cut if x.kind == 'turno'][-1] == 4


def test_reparto_estandar_y_stats():
    from showdown.human_bc import convert as V
    sp = V.default_sp('Salamence', 'Modest')
    assert sum(sp.values()) <= 66 and all(0 <= v <= 32 for v in sp.values())
    st = V.set_stats('Salamence', 'Modest')
    assert st and st['hp'] > 100


def test_unidades_y_division():
    from showdown.human_bc import build_dataset as B
    recs = [{'id': 'a', 'serie': 's1', 'partida': 2}, {'id': 'b', 'serie': 's1', 'partida': 1}, {'id': 'c'}]
    units = B.group_units(recs)
    assert [[r['id'] for r in u] for u in units] == [['c'], ['b', 'a']]
    assert B.split_of('anon_x') == B.split_of('anon_x') and B.split_of('anon_x') in (0, 1, 2)
    fr = np.bincount([B.split_of(f'anon_{i}') for i in range(5000)], minlength=3) / 5000
    assert 0.75 < fr[0] < 0.85 and 0.07 < fr[1] < 0.13 and 0.07 < fr[2] < 0.13


def test_nombre_en_batalla_de_formas():
    from showdown.human_bc.convert import battle_name
    assert battle_name({'name': 'Indeedee-F', 'species': 'Indeedee-F'}) == 'Indeedee'
    assert battle_name({'name': '', 'species': 'Floette-Eternal'}) == 'Floette'
    assert battle_name({'name': 'Arcanine-Hisui', 'species': 'Arcanine-Hisui'}) == 'Arcanine'
    assert battle_name({'name': 'Pepito', 'species': 'Basculegion-F'}) == 'Pepito'
    assert battle_name({'name': 'Salamence', 'species': 'Salamence'}) == 'Salamence'


def test_bloque_de_plan_en_el_conversor(monkeypatch):
    """§4.32: con RL_OBS_PLAN=1 la obs lleva el bloque de plan (clase del equipo propio, turno, rating 0)."""
    from showdown.human_bc import convert as V
    from showdown.human_bc import plan_obs as PO
    from showdown.rl.constants import PLAN_DIM
    base = V.convert_perspective(REC, 'p1', memory_records=[])['samples']
    monkeypatch.setenv('RL_OBS_PLAN', '1')
    s = V.convert_perspective(REC, 'p1', memory_records=[])['samples']
    assert len(s) == len(base) and s[0].obs.shape[0] == base[0].obs.shape[0] + PLAN_DIM
    blk = np.stack([x.obs[-PLAN_DIM:] for x in s])
    assert np.allclose(blk[:, :5].sum(1), 1.0)                      # una clase de plan exacta
    assert (blk[:, PO.RATING_IDX] == 0).all()                       # el rating lo rellena train_bc
    assert blk[0, PO.TURN_IDX[0]] == 1.0
    assert np.allclose(np.stack([x.obs[:-PLAN_DIM] for x in s]), np.stack([x.obs for x in base]))
