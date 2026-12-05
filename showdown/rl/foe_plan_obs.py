"""Bloque de plan del RIVAL en la obs de PPO / DDQN (protocolo §4.37, BC6).

Once rasgos (``PLAN_DIM``) al final de la obs, desde la hoja abierta del rival (``snap.foe``) y los eventos de la
partida (``FieldSnapshot.foe_plan_events``):

| Índice | Rasgo |
|---|---|
| 0–4 | clase de plan del equipo rival (sin plan, clima, trick room, tailwind, terreno), con ``foe_pool._plan_class`` |
| 5 | el campo de su plan está activo (trick room, tailwind rival, clima o terreno del plan) |
| 6–7 | por hueco rival: el activo lleva en su hoja el movimiento que pone el plan y el campo no está activo |
| 8 | ya lo intentó en esta partida (usó el movimiento que lo pone o su campo estuvo activo) |
| 9–10 | turno = 1, turno = 2 |
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np

from showdown.rl.constants import PLAN_DIM

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
ACTIVE_IDX = 5
SLOT_IDX = (6, 7)
TRIED_IDX = 8
TURN_IDX = (9, 10)
_CACHE: dict = {}


def _foe_mons(snap):
    side = getattr(snap, 'foe', None)
    mons = list(getattr(side, 'active', ()) or ()) + list(getattr(side, 'reserve', ()) or ())
    return [m for m in mons if m is not None]


def _species(m) -> str:
    return str(getattr(m, 'ots_species', '') or getattr(m, 'species', '') or '')


def foe_class_and_fit(snap) -> Tuple[str, Optional[object]]:
    """(clase, PlanFit) del equipo rival según su hoja abierta (memo por especies, objeto, habilidad y movimientos)."""
    mons = _foe_mons(snap)
    key = tuple(sorted((_species(m), str(m.ability or ''), str(m.item or ''), tuple(sorted(m.moves or ())))
                       for m in mons))
    if key in _CACHE:
        return _CACHE[key]
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.rl.foe_pool import _plan_class
    meta = SimpleNamespace(mons=[SimpleNamespace(species=_species(m), ability=str(m.ability or ''),
                                                 item=str(m.item or ''), moves=tuple(m.moves or ())) for m in mons])
    try:
        cls = _plan_class(meta) if mons else 'sin plan'
    except Exception:  # noqa: BLE001 - especie fuera del dex
        cls = 'sin plan'
    try:
        infos = [A.mon_info(i + 1, _species(m), str(m.ability or ''), str(m.item or ''), tuple(m.moves or ()))
                 for i, m in enumerate(mons)]
        fit = A.choose_plan(infos, []) if infos else None
    except Exception:  # noqa: BLE001
        fit = None
    if len(_CACHE) > 4096:
        _CACHE.clear()
    _CACHE[key] = (cls, fit)
    return cls, fit


def plan_active(fit, field) -> bool:
    if fit is None:
        return False
    from showdown.battle_bots.greedy_joint import archetypes as A
    if fit.plan.name == 'trick_room':
        return bool(field.trick_room)
    if fit.plan.name == 'tailwind':
        return bool(field.opp_tailwind)
    return A.plan_field_active(fit, field.weather, field.terrain)


def tried(fit, field) -> bool:
    if fit is None:
        return False
    ev = set(getattr(field, 'foe_plan_events', ()) or ())
    if any(f'move:{m}' in ev for m in fit.plan.setter_moves):
        return True
    name = fit.plan.name
    if name == 'trick_room':
        return 'field:trickroom' in ev
    if name == 'tailwind':
        return 'tailwind' in ev
    prefix = 'weather:' if fit.plan.kind == 'weather' else 'terrain:'
    return any(f'{prefix}{f}' in ev for f in fit.plan.fields)


def foe_plan_block(snap) -> np.ndarray:
    from showdown.battle_bots.greedy_joint import archetypes as A
    v = np.zeros(PLAN_DIM, dtype=np.float32)
    cls, fit = foe_class_and_fit(snap)
    if cls in CLASSES:
        v[CLASSES.index(cls)] = 1.0
    field = snap.field
    on = plan_active(fit, field)
    v[ACTIVE_IDX] = 1.0 if on else 0.0
    if fit is not None and not on:
        setters = {A._id(m) for m in fit.plan.setter_moves}
        active = list(getattr(snap.foe, 'active', ()) or ())[:2]
        for s, mon in enumerate(active):
            if mon is None or getattr(mon, 'fainted', False):
                continue
            if setters & {A._id(m) for m in (mon.moves or ())}:
                v[SLOT_IDX[s]] = 1.0
    v[TRIED_IDX] = 1.0 if tried(fit, field) else 0.0
    t = int(getattr(snap, 'turn', 0) or 0)
    v[TURN_IDX[0]] = 1.0 if t == 1 else 0.0
    v[TURN_IDX[1]] = 1.0 if t == 2 else 0.0
    return v
