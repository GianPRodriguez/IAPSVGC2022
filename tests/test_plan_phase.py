"""Fases del plan rival en tailwind y clima desde el log."""
from showdown.human_bc import plan_phase as P

TW = [
    ['', 'switch', 'p2a: Tor', 'Tornadus, L50', '100/100'],
    ['', 'switch', 'p2b: Chien', 'Chien-Pao, L50', '100/100'],
    ['', 'switch', 'p1a: Rai', 'Raichu, L50', '100/100'],
    ['', 'switch', 'p1b: Star', 'Staraptor, L50', '100/100'],
    ['', 'turn', '1'],
    ['', 'move', 'p1a: Rai', 'Fake Out', 'p2a: Tor'],
    ['', '-damage', 'p2a: Tor', '95/100'],
    ['', 'cant', 'p2a: Tor', 'flinch'],
    ['', 'turn', '2'],
    ['', 'move', 'p2a: Tor', 'Tailwind', 'p2a: Tor'],
    ['', '-sidestart', 'p2: Rival', 'move: Tailwind'],
    ['', 'move', 'p1b: Star', 'Tailwind', 'p1b: Star'],
    ['', '-sidestart', 'p1: Agente', 'move: Tailwind'],
    ['', 'turn', '3'],
    ['', 'move', 'p1a: Rai', 'Zap Cannon', 'p2b: Chien'],
    ['', '-damage', 'p2b: Chien', '50/100'],
    ['', '-status', 'p2b: Chien', 'par'],
    ['', 'turn', '4'],
    ['', 'move', 'p1a: Rai', 'Protect', 'p1a: Rai'],
    ['', 'turn', '5'],
    ['', 'move', 'p1a: Rai', 'Zap Cannon', 'p2a: Tor'],
    ['', '-damage', 'p2a: Tor', '0 fnt'],
    ['', 'faint', 'p2a: Tor'],
    ['', '-sideend', 'p2: Rival', 'move: Tailwind'],
    ['', 'turn', '6'],
    ['', 'move', 'p1b: Star', 'Brave Bird', 'p2b: Chien'],
    ['', '-damage', 'p2b: Chien', '10/100'],
]

RAIN = [
    ['', 'switch', 'p2a: Pel', 'Pelipper, L50', '100/100'],
    ['', '-weather', 'RainDance', '[from] ability: Drizzle', '[of] p2a: Pel'],
    ['', 'switch', 'p1a: Arc', 'Arcanine-Hisui, L50', '100/100'],
    ['', 'turn', '1'],
    ['', 'move', 'p1a: Arc', 'Flare Blitz', 'p2a: Pel'],
    ['', '-damage', 'p2a: Pel', '80/100'],
    ['', '-weather', 'RainDance', '[upkeep]'],
    ['', 'turn', '2'],
    ['', 'move', 'p1a: Arc', 'Head Smash', 'p2a: Pel'],
    ['', '-damage', 'p2a: Pel', '30/100'],
    ['', '-weather', 'none'],
    ['', 'turn', '3'],
    ['', 'move', 'p1a: Arc', 'Flare Blitz', 'p2a: Pel'],
]


def test_tailwind_phases():
    g = P.game({'msgs': TW, 'rol': 'p1', 'res': 'win'}, 'tailwind', {'tornadus'}, {'chienpao'})
    assert g['plan_activado'] == 1 and g['fakeout_t1_al_que_pone'] == 1 and g['pone_de_entrada'] == 1
    assert g['acciones_antes'] == 2 and g['tailwind_propio_uso_antes'] == 1  # turno 2: aún no activo
    assert g['mi_tw'] == 1 and g['mi_tw_contra'] == 1
    assert g['ataques_aprovecha_durante'] == 1 and g['protect_durante'] == 1 and g['paralisis_durante'] == 1
    assert g['ataques_pone_final'] == 1 and g['ko_dado_final'] == 1 and g['pone_ko'] == 1
    assert g['ataques_despues'] == 1 and g['tw_igualado_turnos'] >= 2


def test_rain_phases_and_weakened():
    g = P.game({'msgs': RAIN, 'rol': 'p1', 'res': 'loss'}, 'clima', {'pelipper'}, set())
    assert g['plan_activado'] == 1 and g['plan_turno_0_1'] == 1 and g['clima_lluvia'] == 1
    assert g['acciones_durante'] == 1 and g['acciones_final'] == 1 and g['acciones_despues'] == 1
    assert g['debilitado_por_clima'] == 1 and g['ataques_con_clima'] == 2  # Flare Blitz con lluvia
    assert g['dano_pone_durante'] == 20 and g['dano_pone_final'] == 50
