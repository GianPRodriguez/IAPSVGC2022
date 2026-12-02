"""Oportunidades de Trick Room desde el protocolo crudo (context_diag.tr_opportunities, protocolo §4.28)."""
from showdown.rl.context_diag import tr_opportunities

SHEET = ('|showteam|p2|Dusk]Dusclops||EvioliteItem|Frisk|TrickRoom,NightShade,Protect,Trick|||||||'
         ']Torkoal||Charcoal|Drought|Eruption,Protect,HeatWave,EarthPower|||||||'
         ']Hatt]Hatterene||LifeOrb|MagicBounce|DazzlingGleam,Psychic,Protect,TrickRoom|||||||')


def _msgs(lines):
    return [ln.split('|') for ln in lines.strip().split('\n')]


def test_oportunidad_intento_y_campo():
    log = SHEET + '''
|switch|p2a: Dusk|Dusclops, L50|100/100
|switch|p2b: Torkoal|Torkoal, L50|100/100
|switch|p1a: Foo|Foo, L50|100/100
|turn|1
|cant|p2a: Dusk|flinch
|turn|2
|move|p2a: Dusk|Trick Room|p2a
|-fieldstart|move: Trick Room|[of] p2a: Dusk
|turn|3
|move|p2b: Torkoal|Eruption|p1a
|faint|p2a: Dusk
|replace|p2a: Hatt|Hatterene, L50, F|100/100
|turn|4
|-fieldend|move: Trick Room
|turn|5
|move|p2a: Hatt|Psychic|p1a
|turn|6
|move|p2a: Hatt|Trick Room|p2a
|move|p1a: Foo|Trick Room|p1a'''
    r = tr_opportunities(_msgs(log), 'p2')
    # T1 (Dusk no actúa: retroceso) y T2 (intento) cuentan; T3 y T4 empiezan con TR activo. El fieldend llega
    # dentro del turno 4: T5 y T6 son oportunidades de Hatterene (T6 con intento).
    assert r['oportunidades'] == 4 and r['intentos'] == 2
    assert r['oportunidades_t1'] == 1 and r['intentos_t1'] == 0 and r['no_pudo'] == 1
    assert r['partidas_con_oportunidad'] == 1 and r['partidas_con_intento'] == 1
    # El otro lado no tiene hoja en el registro.
    assert tr_opportunities(_msgs(log), 'p1') == {'sin_hoja': 1}


def test_sin_quien_lo_ponga_en_el_campo():
    log = SHEET + '''
|switch|p2a: Torkoal|Torkoal, L50|100/100
|turn|1
|move|p2a: Torkoal|Eruption|p1a
|turn|2'''
    r = tr_opportunities(_msgs(log), 'p2')
    assert r.get('oportunidades', 0) == 0 and 'partidas_con_oportunidad' not in r


def test_informe_tr_diag(tmp_path):
    import json
    from collections import Counter

    from showdown.human_bc import tr_diag as T
    for name, intent in (('ref_l4', 1), ('t0_bc', 0)):
        d = tmp_path / 'runs' / name
        d.mkdir(parents=True)
        games = [{'clase': 'trick_room', 'tr_oportunidades': {'rival': {
            'oportunidades': 2, 'intentos': intent, 'oportunidades_t1': 1, 'intentos_t1': intent,
            'partidas_con_oportunidad': 1, 'partidas_con_intento': intent}}},
            {'clase': 'clima', 'tr_oportunidades': {'rival': {'oportunidades': 5}}}]
        (d / 'cls_ppo_s0_trick_room.json').write_text(json.dumps({'partidas': games}), encoding='utf-8')
    h = {'trick_room': Counter(partidas=10, partidas_con_oportunidad=8, partidas_con_intento=6, oportunidades=20,
                               intentos=7, no_pudo=2, oportunidades_t1=8, intentos_t1=4)}
    txt, rows = T.build(h, T.live(tmp_path / 'runs'))
    hum = rows['humanos (escalera), equipos trick room']
    assert hum['llega_al_campo'] == 80.0 and hum['intenta_en_partida'] == 75.0 and hum['turno_1'] == 50.0
    assert abs(hum['por_turno'] - 100 * 7 / 18) < 1e-9
    assert rows['nivel 4 (referencia)']['partidas'] == 1 and rows['nivel 4 (referencia)']['por_turno'] == 50.0
    assert rows['BC t0_bc']['intenta_en_partida'] == 0.0
    assert txt.index('nivel 4') < txt.index('BC t0_bc')


def test_hoja_desde_meta_si_falta_showteam():
    from types import SimpleNamespace

    from showdown.rl.context_diag import meta_setters
    meta = SimpleNamespace(mons=[SimpleNamespace(species='Dusclops', moves=('Trick Room', 'Night Shade')),
                                 SimpleNamespace(species='Torkoal', moves=('Eruption',))])
    assert meta_setters(meta) == {'dusclops'} and meta_setters(None) is None
    log = '''|switch|p2a: Dusclops|Dusclops, L50|100/100
|turn|1
|move|p2a: Dusclops|Trick Room|p2a'''
    r = tr_opportunities(_msgs(log), 'p2', meta_setters(meta))
    assert r['oportunidades'] == 1 and r['intentos'] == 1 and 'sin_hoja' not in r
