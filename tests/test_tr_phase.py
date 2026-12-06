"""Fases del TR desde el log (análisis previo a la opción D)."""
from showdown.human_bc import tr_phase as T

LOG = [
    ['', 'switch', 'p2a: P2', 'Porygon2, L50', '100/100'],
    ['', 'switch', 'p2b: Ursa', 'Ursaluna, L50', '100/100'],
    ['', 'switch', 'p1a: Rilla', 'Rillaboom, L50', '180/180'],
    ['', 'turn', '1'],
    ['', 'move', 'p1a: Rilla', 'Fake Out', 'p2b: Ursa'],
    ['', '-damage', 'p2b: Ursa', '95/100'],
    ['', 'move', 'p2a: P2', 'Trick Room', 'p2a: P2'],
    ['', '-fieldstart', 'move: Trick Room', '[of] p2a: P2'],
    ['', 'turn', '2'],
    ['', 'move', 'p1a: Rilla', 'Wood Hammer', 'p2a: P2'],
    ['', '-damage', 'p2a: P2', '60/100'],
    ['', 'turn', '3'],
    ['', 'move', 'p1a: Rilla', 'Grassy Glide', 'p2b: Ursa'],
    ['', '-damage', 'p2b: Ursa', '55/100'],
    ['', 'turn', '4'],
    ['', 'move', 'p1a: Rilla', 'Protect', 'p1a: Rilla'],
    ['', 'turn', '5'],
    ['', 'move', 'p1a: Rilla', 'Wood Hammer', 'p2a: P2'],
    ['', '-damage', 'p2a: P2', '20/100'],
    ['', '-fieldend', 'move: Trick Room'],
    ['', 'turn', '6'],
    ['', 'move', 'p1a: Rilla', 'Wood Hammer', 'p2b: Ursa'],
    ['', '-damage', 'p2b: Ursa', '0 fnt'],
]


def test_phases_and_turn1():
    g = T.game({'msgs': LOG, 'rol': 'p1', 'res': 'win'}, {'porygon2'})
    assert g['tr_activado'] == 1 and g['tr_turno1'] == 1 and g['setter_de_entrada'] == 1
    assert g['fakeout_t1'] == 1 and g['fakeout_t1_al_que_pone'] == 0
    assert g['acciones_antes'] == 1 and g['acciones_durante'] == 3 and g['acciones_final'] == 1
    assert g['acciones_despues'] == 1
    assert g['ataques_al_que_pone_durante'] == 1 and g['ataques_durante'] == 2
    assert g['prioridad_durante'] == 1 and g['protect_durante'] == 1
    assert g['dano_al_que_pone_final'] == 40 and g['dano_a_los_demas_despues'] == 55
    s = T.summarize([dict(g, rival='human_bc')])
    assert s['fakeout_t1_al_que_pone_si_entra'] == 0 and s['durante']['pct_ataques_al_que_pone'] == 50


BLOCK = [
    ['', 'switch', 'p2a: Fari', 'Farigiraf, L50', '100/100'],
    ['', 'switch', 'p2b: Ursa', 'Ursaluna, L50', '100/100'],
    ['', 'switch', 'p1a: Rai', 'Raichu, L50', '100/100'],
    ['', 'switch', 'p1b: Arc', 'Arcanine-Hisui, L50', '100/100'],
    ['', 'turn', '1'],
    ['', 'move', 'p1a: Rai', 'Focus Blast', 'p2a: Fari'],
    ['', '-damage', 'p2a: Fari', '40/100'],
    ['', 'move', 'p1b: Arc', 'Head Smash', 'p2a: Fari'],
    ['', '-damage', 'p2a: Fari', '0 fnt'],
    ['', 'faint', 'p2a: Fari'],
    ['', 'turn', '2'],
    ['', 'switch', 'p1b: Gho', 'Gholdengo, L50', '100/100'],
    ['', 'move', 'p1a: Rai', 'Protect', 'p1a: Rai'],
]


def test_v2_blocker_double_target_and_switch():
    g = T.game({'msgs': BLOCK, 'rol': 'p1', 'res': 'win'}, {'farigiraf'}, {'farigiraf': 'armortail'})
    assert g['bloqueo_t1'] == 1 and g['ataques_t1_al_que_pone'] == 2 and g['doble_al_que_pone_t1'] == 1
    assert g['pone_ko_t1'] == 1 and g['pone_ko_antes_tr'] == 1 and g['tr_activado'] == 0
    assert g['cambios_antes'] == 1  # cambio voluntario (Arcanine no cayó)
    g2 = T.game({'msgs': LOG, 'rol': 'p1', 'res': 'loss'}, {'porygon2'}, {'porygon2': 'download'})
    assert g2['bloqueo_t1'] == 0 and g2['pone_ko_antes_tr'] == 0
    s = T.summarize([dict(g, rival='human_bc'), dict(g2, rival='human_bc')])
    assert s['bloqueo_con']['n'] == 1 and s['bloqueo_con']['doble_al_que_pone_t1'] == 100
    assert s['bloqueo_sin']['fakeout_t1_si_puede'] == 100 and s['bloqueo_t1'] == 50
    psy = [['', 'switch', 'p2a: Ind', 'Indeedee-F, L50', '100/100'],
           ['', '-fieldstart', 'move: Psychic Terrain', '[from] ability: Psychic Surge', '[of] p2a: Ind'],
           ['', 'switch', 'p1a: Rai', 'Raichu, L50', '100/100'], ['', 'turn', '1']]
    assert T.game({'msgs': psy, 'rol': 'p1', 'res': 'win'}, {'indeedeef'})['bloqueo_t1'] == 1
