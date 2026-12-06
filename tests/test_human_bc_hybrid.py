"""Híbrido BC + plan (protocolo §4.29): qué movimiento falta, qué acción se fuerza y la variable de entorno."""
from types import SimpleNamespace

import numpy as np
import pytest

from showdown.battle_bots.greedy_joint import archetypes as A
from showdown.human_bc import foe as F


@pytest.fixture(autouse=True)
def _sin_env(monkeypatch):
    for k in ('HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P', 'HUMAN_BC_PIKL_LAMBDA', 'HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_HABIT_BAND'):
        monkeypatch.delenv(k, raising=False)


def _battle(fields=(), side=(), weather=None, moves=((), ())):
    from poke_env.battle import Field, SideCondition, Weather
    return SimpleNamespace(fields={Field[f]: 1 for f in fields}, side_conditions={SideCondition[s]: 1 for s in side},
                           weather={Weather[weather]: 1} if weather else {},
                           available_moves=[[SimpleNamespace(id=m) for m in ms] for ms in moves])


def _fit(name):
    return SimpleNamespace(plan=A.PLANS[name])


def test_variable_de_entorno(monkeypatch):
    assert F.plan_mode() == ''
    monkeypatch.setenv('HUMAN_BC_PLAN', 'tr')
    assert F.plan_mode() == 'tr'
    monkeypatch.setenv('HUMAN_BC_PLAN', 'off')
    assert F.plan_mode() == ''
    monkeypatch.setenv('HUMAN_BC_PLAN', 'todo')
    with pytest.raises(ValueError):
        F.plan_mode()


def test_movimiento_que_falta():
    tr, tw, rain = _fit('trick_room'), _fit('tailwind'), _fit('lluvia')
    assert F.plan_move_needed(_battle(), tr, 'tr') == {'trickroom'}
    assert F.plan_move_needed(_battle(fields=['TRICK_ROOM']), tr, 'tr') == set()
    # 'tr' solo actúa con el plan trick room; 'plan' también con Tailwind y clima.
    assert F.plan_move_needed(_battle(), tw, 'tr') == set()
    assert F.plan_move_needed(_battle(), tw, 'plan') == {'tailwind'}
    assert F.plan_move_needed(_battle(side=['TAILWIND']), tw, 'plan') == set()
    assert F.plan_move_needed(_battle(), rain, 'plan') == {'raindance'}
    assert F.plan_move_needed(_battle(weather='RAINDANCE'), rain, 'plan') == set()
    assert F.plan_move_needed(_battle(), None, 'plan') == set()
    assert F.plan_move_needed(_battle(), tr, '') == set()
    # 'trtw' (§4.43): Trick Room y Tailwind sí; clima/campo no.
    assert F.plan_move_needed(_battle(), tr, 'trtw') == {'trickroom'}
    assert F.plan_move_needed(_battle(), tw, 'trtw') == {'tailwind'}
    assert F.plan_move_needed(_battle(side=['TAILWIND']), tw, 'trtw') == set()
    assert F.plan_move_needed(_battle(), rain, 'trtw') == set()


def test_accion_forzada():
    b = _battle(moves=(('nightshade', 'trickroom'), ('protect', 'trickroom')))
    m0 = np.zeros(40, dtype=np.float32)
    m0[0:8] = 1.0
    m0[4] = 0.0  # el primer objetivo de Trick Room no es legal: se toma el siguiente
    assert F.plan_action(b, m0, {'trickroom'}) == (0, 5)
    # En el hueco 0 no es legal: pasa al hueco 1.
    assert F.plan_action(b, np.zeros(40, dtype=np.float32), {'trickroom'}) == (1, 4)
    assert F.plan_action(_battle(moves=(('tackle',), ())), m0, {'trickroom'}) is None
    assert F.plan_action(b, m0, set()) is None


def test_eleccion_del_hibrido(tmp_path):
    import json

    from showdown.human_bc import hybrid_select as H
    from showdown.human_bc.variant_select import CLASSES, PLAN_EVENT, SEEDS

    def write(name, foe, res, plan):
        d = tmp_path / name
        d.mkdir()
        for s in SEEDS:
            for c in CLASSES:
                games = [{'rival': foe, 'res': r, 'eventos': {'rival': {'acciones': 10, 'protect': 1,
                                                                        PLAN_EVENT[c]: plan}}} for r in res]
                (d / f'cls_ppo_s{s}_{c}.json').write_text(json.dumps({'partidas': games}), encoding='utf-8')
    write('h0_bc', 'human_bc', ['loss', 'loss', 'loss'], 0)   # la referencia no es elegible aunque sea la más difícil
    write('htr_bc', 'human_bc', ['win', 'win', 'loss'], 0)
    write('htr_arq', 'human_bc', ['win', 'win', 'loss'], 1)  # empata con htr_bc: gana por plan
    write('hplan_bc', 'human_bc', ['win', 'win', 'win'], 1)
    write('ref_l4', 'greedy_joint_arq4', ['win', 'loss', 'loss'], 1)
    txt, res = H.build(tmp_path)
    assert [v[0] for v in H.variants()] == ['h0_bc', 'htr_bc', 'htr_arq', 'hplan_bc', 'hplan_arq']
    assert res['elegida'] == 'htr_arq' and res['plan'] == 'tr' and res['vista_previa'] == 'arq' and res['tau'] == '0'
    assert 'h0_bc (referencia)' in txt and 'sin datos' in txt and 'nivel 4 (referencia)' in txt
