"""Rival ``human_bc`` y cabeza de vista previa del BC (docs/human_bc_spec.md §4, protocolo §4.26)."""
import gzip
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip('torch')


@pytest.fixture(autouse=True)
def _sin_variables_del_bc(monkeypatch):
    """Las colas exportan la variante del BC (HUMAN_BC_TEMPERATURE, ...): las pruebas parten de los valores por defecto."""
    for k in ('HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P', 'HUMAN_BC_PIKL_LAMBDA', 'HUMAN_BC_PREVIEW', 'HUMAN_BC_CLASS_DIR',
              'HUMAN_BC_HUMAN_TEAMS', 'HUMAN_BC_TEAMS', 'HUMAN_BC_CHECKPOINT'):
        monkeypatch.delenv(k, raising=False)

SHEET = [
    {'name': 'Salamence', 'species': 'Salamence', 'item': 'Salamencite', 'ability': 'Intimidate',
     'moves': ['Protect', 'Tailwind', 'DracoMeteor', 'HyperVoice'], 'nature': 'Modest', 'gender': 'M'},
    {'name': 'Incineroar', 'species': 'Incineroar', 'item': 'SitrusBerry', 'ability': 'Intimidate',
     'moves': ['FakeOut', 'PartingShot', 'FlareBlitz', 'Taunt'], 'nature': 'Careful', 'gender': 'M'},
    {'name': 'Rillaboom', 'species': 'Rillaboom', 'item': 'LifeOrb', 'ability': 'GrassySurge',
     'moves': ['FakeOut', 'GrassyGlide', 'WoodHammer', 'HighHorsepower'], 'nature': 'Adamant', 'gender': 'F'},
    {'name': 'Sneasler', 'species': 'Sneasler', 'item': 'WhiteHerb', 'ability': 'Unburden',
     'moves': ['Protect', 'FakeOut', 'DireClaw', 'CloseCombat'], 'nature': 'Jolly', 'gender': 'F'},
    {'name': 'Kingambit', 'species': 'Kingambit', 'item': 'BlackGlasses', 'ability': 'Defiant',
     'moves': ['KowtowCleave', 'SuckerPunch', 'LowKick', 'Protect'], 'nature': 'Adamant', 'gender': 'M'},
    {'name': 'Whimsicott', 'species': 'Whimsicott', 'item': 'FocusSash', 'ability': 'Prankster',
     'moves': ['Moonblast', 'Tailwind', 'Encore', 'Protect'], 'nature': 'Timid', 'gender': 'M'},
]


def test_hoja_a_teammeta_con_nombres_del_dex():
    from showdown.human_bc.teams import team_from_sheet
    t = team_from_sheet(SHEET)
    m = t.mons[1]
    assert m.item == 'Sitrus Berry' and 'Parting Shot' in m.moves and 'Fake Out' in m.moves
    assert t.mons[2].ability == 'Grassy Surge'
    assert sum(t.mons[0].sp.values()) > 0


def test_equipos_humanos_desde_json(tmp_path, monkeypatch):
    from showdown.human_bc import teams as H
    f = tmp_path / 'human_teams.json'
    f.write_text(json.dumps([{'clase': 'tailwind', 'mons': SHEET}, {'clase': 'clima', 'mons': SHEET[:4]}]))
    monkeypatch.setenv('HUMAN_BC_TEAMS', str(f))
    assert len(H.human_teams()) == 2 and len(H.human_teams(clase='clima')) == 1
    assert H.class_counts() == {'tailwind': 1, 'clima': 1}


def test_equipo_del_rival_solo_en_entrenamiento(tmp_path, monkeypatch):
    from showdown.human_bc import foe as F
    f = tmp_path / 'human_teams.json'
    f.write_text(json.dumps([{'clase': 'tailwind', 'mons': SHEET}]))
    monkeypatch.setenv('HUMAN_BC_TEAMS', str(f))
    pool = object()
    monkeypatch.setenv('HUMAN_BC_HUMAN_TEAMS', '1')
    assert F.pick_foe_team(np.random.default_rng(0), 'train', pool) is not pool
    assert F.pick_foe_team(np.random.default_rng(0), 'eval', pool) is pool        # evaluación: pool
    monkeypatch.setenv('HUMAN_BC_HUMAN_TEAMS', '0')
    assert F.pick_foe_team(np.random.default_rng(0), 'train', pool) is pool
    monkeypatch.setenv('HUMAN_BC_HUMAN_TEAMS', '0.5')
    picks = [F.pick_foe_team(np.random.default_rng(i), 'train', pool) is pool for i in range(400)]
    assert 0.4 < np.mean(picks) < 0.6


def test_registro_de_serie_desde_el_lado_del_rival():
    from showdown.human_bc.foe import foe_record_from_agent_battle
    msgs = [['', 'switch', 'p1a: Salamence', 'Salamence, L50', '100/100'],
            ['', 'switch', 'p2a: Kingambit', 'Kingambit, L50', '100/100'],
            ['', 'move', 'p1a: Salamence', 'Protect', 'p1a: Salamence'], ['', 'turn', '2']]
    b = types.SimpleNamespace(_replay_data=msgs, player_role='p1', won=True)
    rec = foe_record_from_agent_battle(b)
    assert rec.won is False and rec.foe_role == 'p1' and rec.brought() == ['salamence']
    assert foe_record_from_agent_battle(types.SimpleNamespace(_replay_data=msgs, player_role='p1',
                                                              won=None)).won is None


def _bc_checkpoint(tmp_path):
    from showdown.human_bc.train_bc import build_agent
    ag, _ = build_agent(None, 'cpu')
    p = tmp_path / 'bc.pt'
    ag.save(p)
    return p


def test_rival_muestrea_y_lleva_memoria_propia(tmp_path, monkeypatch):
    from poke_env.ps_client import AccountConfiguration

    from showdown.human_bc.foe import build_human_bc_foe
    from showdown.rl.series_memory import GameRecord
    monkeypatch.delenv('HUMAN_BC_PREVIEW', raising=False)
    foe = build_human_bc_foe(account_configuration=AccountConfiguration('BotBCTest', None),
                             battle_format='gen9championsvgc2026regmc', team=None, server_configuration=None,
                             log_level=40, checkpoint=str(_bc_checkpoint(tmp_path)), start_listening=False)
    assert foe.greedy is False and foe.temperature == 1.0
    assert foe.agent.cfg.series_memory and foe.agent.cfg.obs_abilities
    foe.series_add_record(GameRecord(foe_role='p1', won=True))
    b1 = types.SimpleNamespace(battle_tag='b-1')
    foe._attach_memory(b1)
    assert len(b1._series_memory.records) == 1
    foe.series_add_record(GameRecord(foe_role='p1', won=False))
    foe._attach_memory(b1)                                  # misma partida: no cambia la copia
    assert len(b1._series_memory.records) == 1
    b2 = types.SimpleNamespace(battle_tag='b-2')
    foe._attach_memory(b2)
    assert len(b2._series_memory.records) == 2
    foe.series_reset()
    b3 = types.SimpleNamespace(battle_tag='b-3')
    foe._attach_memory(b3)
    assert b3._series_memory.records == []


def test_rival_exige_checkpoint(tmp_path):
    from showdown.human_bc.foe import build_human_bc_foe
    with pytest.raises(FileNotFoundError):
        build_human_bc_foe(account_configuration=None, battle_format='x', team=None, server_configuration=None,
                           log_level=40, checkpoint=str(tmp_path / 'no.pt'))


def test_human_bc_registrado_como_rival():
    from showdown.rl.pokeenv_backend import LIVE_OPPONENTS, MIRROR_FOES
    from showdown.rl.ppo import train as PT
    assert 'human_bc' in LIVE_OPPONENTS and 'human_bc' not in MIRROR_FOES
    assert 'human_bc' in PT.LIVE_OPPONENTS


# ------------------------------------------------------------------ vista previa


def test_etiqueta_de_vista_previa_es_conjunto():
    from showdown.human_bc.preview_bc import _decoded, label_set
    y = label_set(SHEET, ['Salamence', 'Rillaboom'], ['Salamence', 'Rillaboom', 'Kingambit', 'Incineroar'])
    acts = [_decoded()[a] for a in np.nonzero(y)[0]]
    assert len(acts) == 4 and all({a[0], a[1]} == {0, 2} and {a[2], a[3]} == {4, 1} for a in acts)
    # Solo 3 vistos: la reserva queda abierta (Kingambit + cualquiera de los otros 3).
    y3 = label_set(SHEET, ['Salamence', 'Rillaboom'], ['Salamence', 'Rillaboom', 'Kingambit'])
    assert y3.sum() == 4 * 3
    assert label_set(SHEET, ['Mewtwo', 'Rillaboom'], []) is None


def _preview_rows(tmp_path, n=60):
    rng = np.random.default_rng(0)
    names = [m['name'] for m in SHEET]
    with gzip.open(tmp_path / 'preview.jsonl.gz', 'wt', encoding='utf-8') as f:
        for i in range(n):
            order = list(rng.permutation(6)) if i % 2 else [0, 1, 2, 3, 4, 5]
            br = [names[j] for j in order[:4]]
            f.write(json.dumps({'propios': SHEET, 'rival': SHEET[::-1], 'abre': br[:2], 'llevados': br,
                                'jugador': f'anon_{i % 12}', 'rating': 1400 + i,
                                'split': [0, 0, 0, 1, 2][i % 5], 'clase': 'tailwind', 'partida': 1,
                                'id': f'g{i}'}) + '\n')


def test_entrenamiento_de_vista_previa_y_carga_congelada(tmp_path):
    from showdown.human_bc import preview_bc as P
    _preview_rows(tmp_path)
    out = tmp_path / 'run'
    args = P.argparse.Namespace(data=str(tmp_path), out=str(out), name='prueba', init=None, compare=None,
                                epochs=3, patience=5, batch=16, lr=1e-3, weight_decay=0.0, device='cpu', seed=0,
                                limit=None)
    res = P.train(args)
    assert res['n']['train'] > 0 and 0.0 <= res['test']['top1'] <= 1.0 and res['test']['nll'] > 0
    assert res['test']['azar'] < 0.05
    from showdown.rl.frozen_preview import FrozenPreviewPolicy
    pol = FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint=str(out / 'preview_bc.pt'), greedy=False)
    assert pol.available and pol.obs_abilities
    txt = P.report(tmp_path, ['run'])
    assert '**Elegida: run.**' in txt and (tmp_path / 'elegido' / 'preview_bc.pt').exists()


# ------------------------------------------------------------------ copias por arquetipo (criterio 3)


def test_rival_usa_la_copia_de_su_clase(tmp_path, monkeypatch):
    from poke_env.ps_client import AccountConfiguration

    from showdown.human_bc.foe import build_human_bc_foe, team_class
    from showdown.human_bc.teams import team_from_sheet
    team = team_from_sheet(SHEET)
    cls = team_class(team)
    ck = _bc_checkpoint(tmp_path)
    (tmp_path / 'clases' / cls.replace(' ', '_')).mkdir(parents=True)
    (tmp_path / 'clases' / cls.replace(' ', '_') / 'bc.pt').write_bytes(ck.read_bytes())
    monkeypatch.delenv('HUMAN_BC_CLASS_DIR', raising=False)
    foe = build_human_bc_foe(account_configuration=AccountConfiguration('BotBCCls', None),
                             battle_format='gen9championsvgc2026regmc', team=None, server_configuration=None,
                             log_level=40, checkpoint=str(ck), start_listening=False)
    assert set(foe.class_agents) == {cls}
    foe.set_team_meta(team)
    assert foe.agent is foe.class_agents[cls]
    foe.set_team_meta(None)                                 # sin equipo conocido: BC general
    assert foe.agent is foe._base_agent
    assert foe.class_counts == {cls: 1, 'general': 1}
    import showdown.human_bc.foe as F
    foe.class_agents = {'trick_room': object(), 'sin_plan': object()}   # nombres de carpeta
    for c, k in (('trick_room', 'trick_room'), ('sin plan', 'sin_plan')):
        monkeypatch.setattr(F, 'team_class', lambda _m, c=c: c)
        foe.set_team_meta(team)
        assert foe.agent is foe.class_agents[k]
