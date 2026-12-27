"""§4.73: techo de la vista previa y variar la formación entre partidas."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from showdown.rl import preview_ceiling as C
from showdown.rl import preview_punish as P
from showdown.rl import preview_vary as V
from showdown.rl import preview_vary_report as R
from showdown.rl.team_preview_action import decode_preview_action, encode_preview_action

A1, A2, A3 = (encode_preview_action(x) for x in ((0, 1, 2, 3), (0, 1, 4, 5), (2, 3, 0, 1)))


def _p():
    p = np.zeros(360)
    p[[A1, A2, A3]] = .7, .25, .05
    return p


def test_cambia_solo_despues_de_perder():
    rng = np.random.default_rng(0)
    f = lambda past: V.pick(_p(), 'cambia', past, rng)  # noqa: E731
    assert f([]) == A1
    assert f([((1, 2, 3, 4), True)]) == A1
    assert f([((2, 1, 3, 4), False)]) == A3               # misma pareja en otro orden: también cuenta
    assert f([((1, 2, 3, 4), False), ((3, 4, 1, 2), True)]) == A3   # repite la que ganó, no la que perdió antes
    assert f([((1, 2, 3, 4), False), ((3, 4, 1, 2), False)]) == A1  # sin otra pareja: la más probable


def test_sorteo_descarta_las_malas():
    rng = np.random.default_rng(0)
    got = {V.pick(_p(), 'sorteo', [], rng) for _ in range(300)}
    assert got == {A1, A2}                                # 0,05 < 10 % de 0,70


def test_modo(monkeypatch):
    monkeypatch.delenv('PREVIEW_VARY', raising=False)
    assert V.mode() == 'fija'
    monkeypatch.setenv('PREVIEW_VARY', 'otra')
    with pytest.raises(ValueError):
        V.mode()


def test_forzar_solo_en_un_jugador(monkeypatch):
    from showdown.rl.frozen_preview import FrozenPreviewPolicy
    monkeypatch.delenv('PREVIEW_FORCE_ORDER', raising=False)
    a, b = (FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint='no_existe') for _ in range(2))
    a.force_order = (3, 5, 1, 2)
    battle = NS(teampreview_team=[])
    assert a.teampreview(battle) == '/team 3512' and a.last_order == (3, 5, 1, 2)
    assert b.teampreview(battle) == '/team 1234'
    monkeypatch.setattr(V, 'distribution', lambda *_: _p())
    monkeypatch.setenv('PREVIEW_VARY', 'cambia')
    assert V.teampreview(b, battle, [((1, 2, 3, 4), False)]) == '/team 3412'
    assert b.force_order is None and b.last_greedy_order == (1, 2, 3, 4) and b.last_order == (3, 4, 1, 2)


def test_partidas_propias_de_la_serie(monkeypatch):
    from showdown.rl.pokeenv_backend import PokeEnvBattleBackend
    from showdown.rl.series_memory import SeriesMemory
    b = object.__new__(PokeEnvBattleBackend)
    b._battle, b._series_on, b._series_recorded = NS(finished=True, won=False), True, False
    b._series, b._foe, b._own_past = SeriesMemory(), None, []
    b._preview_policy = NS(last_order=(1, 2, 3, 4))
    monkeypatch.setattr(SeriesMemory, 'add_battle', lambda self, x: None)
    b._record_series_game()
    b._record_series_game()
    assert b._own_past == [((1, 2, 3, 4), False)]


def _world(best='3412', actual='2134', p_best=.9, p_other=.4):
    rng = np.random.default_rng(1)

    def play(foe, form, seed):
        f = form or actual
        return int(rng.random() < (p_best if C.same(f) == best else p_other)), f
    return play


def test_busqueda_encuentra_la_mejor_y_se_reanuda():
    base = {'duelo': 7, 'propio': 0, 'clase_propia': 'clima', 'clase_rival': 'terreno', 'tr': []}
    done, saved = {}, []
    r = C.search_matchup(_world(), done, saved.append, base)
    assert r == {'mejor': '3412', 'actual': '2134'}
    n = sum(a * b for a, b in C.ROUNDS) + 2 * sum(g for _, g in C.CONFIRM)
    assert len(saved) == n and len(done) == n
    assert {x['semilla'] for x in saved if x['fase'] == 'busca'}.isdisjoint({x['semilla'] for x in saved if x['fase'] == 'confirma'})

    def boom(*_):
        raise AssertionError('no debe repetir partidas')
    assert C.search_matchup(boom, done, saved.append, base) == r and len(saved) == n


def test_si_la_actual_es_la_mejor_no_hay_diferencia():
    base = {'duelo': 1, 'propio': 0, 'clase_propia': 'clima', 'clase_rival': 'terreno', 'tr': []}
    saved = []
    C.search_matchup(_world(best='1234'), {}, saved.append, base)
    d = C.duels(saved)[0]
    assert d['igual'] and d['human_bc']['dif'] == 0 and d['mcts_h']['dif'] == 0


def _rows(gain_bc, gain_h):
    out = []
    for n in range(75):
        base = {'duelo': n, 'propio': n // 15, 'clase_propia': C.CLASSES[n // 15], 'clase_rival': 'clima', 'tr': [2]}
        for foe, g, gain in (('human_bc', 100, gain_bc), ('mcts_h', 40, gain_h)):
            for i in range(g):
                out.append({**base, 'fase': 'confirma', 'rival': foe, 'pide': 'red', 'formacion': '1234', 'semilla': i, 'gano': int(i < g * .5)})
                out.append({**base, 'fase': 'confirma', 'rival': foe, 'pide': '3412', 'formacion': '3412', 'semilla': i, 'gano': int(i < g * (.5 + gain))})
        out += [{**base, 'fase': 'busca', 'rival': 'human_bc', 'pide': f, 'formacion': f, 'semilla': C.SEARCH_SEED + 1000 * n, 'gano': w}
                for f, w in (('1234', 1), ('1324', 0), ('1345', 0))]
    return out


@pytest.mark.parametrize('bc,h,t1,t2', [(.2, .1, True, True), (.04, .1, False, True), (.2, 0, True, False)])
def test_informe_del_techo(tmp_path, bc, h, t1, t2):
    rows = _rows(bc, h)
    (tmp_path / 'own0.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n{"cortada": ', encoding='utf-8')
    r = C.report(tmp_path)
    assert (r['R-T1'], r['R-T2']) == (t1, t2) and abs(r['human_bc']['dif'] - 100 * bc) < 1e-6
    assert r['trick_room'] == {'abre': (100.0, 15), 'en la reserva': (0.0, 15), 'no va': (0.0, 15)}
    assert ('reentrenamiento' in r['decision']) == (t1 and t2)
    with pytest.raises(ValueError):
        C.report(tmp_path, expect=76)


def _vary(root, wins):
    (root / 'series').mkdir()
    for (foe, arm), w in wins.items():
        for own in range(5):
            L = []
            for d in range(15):
                for s in range(40):
                    r = 'win' if s < 40 * w else 'loss'
                    f2 = '1234' if arm == 'fija' else '3412'
                    L.append({'duelo': 100 * own + d, 'propio': own, 'clase': 'clima', 'serie': s,
                              'partidas': [{'partida': k, 'res': r, 'formacion': f} for k, f in ((1, '1234'), (2, f2))]})
                L.append({'duelo': 100 * own + d, 'propio': own, 'clase': 'clima', 'serie': 900,        # serie cortada: no cuenta
                          'partidas': [{'partida': 1, 'res': 'win', 'formacion': '1234'}]})
            (root / 'series' / f'{foe}_{arm}_own{own}.jsonl').write_text('\n'.join(json.dumps(x) for x in L) + '\n{"cortada": ')


def test_reglas_de_variar(tmp_path):
    w = {('castiga', 'fija'): .5, ('humano', 'fija'): .5, ('quieto', 'fija'): .6}
    w.update({('castiga', 'sorteo'): .6, ('humano', 'sorteo'): .6, ('quieto', 'sorteo'): .5,      # gana, pero retrocede
              ('castiga', 'cambia'): .55, ('humano', 'cambia'): .5, ('quieto', 'cambia'): .6})
    _vary(tmp_path, w)
    r = R.build(tmp_path)
    assert r['brazos']['sorteo']['R-V1'] and not r['brazos']['sorteo']['R-V2']
    assert r['brazos']['cambia']['R-V1'] and r['brazos']['cambia']['R-V2'] and r['adopta'] == 'cambia'
    assert r['brazos']['cambia']['castiga']['series'] == 3000 and r['brazos']['cambia']['castiga']['duelos'] == 75
    assert r['habitos']['castiga|fija']['repite_tras_perder'] == 100 and r['habitos']['castiga|cambia']['repite_tras_perder'] == 0
    assert r['R-V0'] and 'Se adopta: cambia.' in R.markdown(r)


def test_sin_rival_que_castigue_no_se_adopta(tmp_path):
    w = {(f, a): .5 if a == 'fija' else .6 for f in R.FOES for a in ('fija',) + R.ARMS}
    _vary(tmp_path, w)
    r = R.build(tmp_path)
    assert not r['R-V0'] and r['brazos']['cambia']['R-V1'] and r['adopta'] == 'fija'


def test_parejas_que_se_castigan():
    p = _p()
    p[encode_preview_action((0, 5, 1, 2))] = .01
    assert P.shown_leads(p) == ['1234', '3412', '1623']         # una por pareja; las tres primeras aunque sean poco probables
    q = np.zeros(360)
    q[[encode_preview_action(x) for x in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (0, 4, 1, 2), (0, 5, 1, 2))]] = .2
    assert len(P.shown_leads(q)) == P.MAX_LEADS


def test_busca_la_respuesta_que_mas_nos_gana_y_se_reanuda():
    rng, done, saved = np.random.default_rng(0), {}, []
    play = lambda resp, g: int(rng.random() < (.1 if resp == '2536' else .7))  # noqa: E731
    assert P.search_response(play, done, lambda *x: saved.append(x)) == '2536'
    assert len(saved) == sum(a * b for a, b in P.ROUNDS)

    def boom(*_):
        raise AssertionError('no debe repetir partidas')
    assert P.search_response(boom, done, boom) == '2536'


def test_el_rival_usa_la_tabla(tmp_path, monkeypatch):
    from showdown.human_bc import foe as F
    mon = lambda n: NS(species=n)  # noqa: E731
    own, ours = ['Snorlax', 'Gengar', 'Eevee'], ['Pikachu', 'Raichu', 'Ditto']
    f = tmp_path / 't.json'
    f.write_text(json.dumps({F.punish_key(ours, own, ['Raichu', 'Pikachu']): '3412'}))
    monkeypatch.setenv('HUMAN_BC_PREVIEW_PUNISH', str(f))
    b = NS(teampreview_team=[mon(x) for x in own], teampreview_opponent_team=[mon(x) for x in reversed(ours)])
    assert F.punish_order(b, ['pikachu', 'raichu']) == (3, 4, 1, 2)
    assert F.punish_order(b, ['pikachu', 'ditto']) is None


def test_tabla_completa(tmp_path):
    for k in range(5):
        (tmp_path / f'busca_own{k}.jsonl.ok').write_text(json.dumps({'tabla': {f'k{k}': '1234'}}))
    assert len(P.make_table(tmp_path)) == 5
    (tmp_path / 'busca_own4.jsonl.ok').write_text(json.dumps({'tabla': {'k0': '1234'}}))
    with pytest.raises(ValueError):
        P.make_table(tmp_path)


def test_rival_que_se_adapta_responde_a_la_pareja_anterior():
    from showdown.human_bc.foe import counter_order
    of, fo, sp = np.zeros((6, 6)), np.full((6, 6), .5), np.zeros((6, 6))
    of[4, 0] = of[5, 1] = 1.0            # 5 y 6 castigan a la pareja (0, 1)
    of[2, 2] = of[3, 3] = 1.0            # 3 y 4, a la pareja (2, 3)
    assert set(counter_order((1, 2, 3, 4), False, (0, 1), range(6), of, fo, sp)[:2]) == {5, 6}
    assert set(counter_order((1, 2, 3, 4), False, (2, 3), range(6), of, fo, sp)[:2]) == {3, 4}
    assert 1 in counter_order((1, 2, 3, 4), True, (0, 1), range(6), of, fo, sp)[:2]     # con plan, quien lo pone abre


def test_formaciones():
    assert len(C.FORMS) == 90 and all(C.same(f) == f for f in C.FORMS) and C.same('2143') == '1234'
    assert decode_preview_action(A3) == (2, 3, 0, 1)
