"""Bloque de plan de la observación del BC (protocolo §4.32, paso 3; docs/human_bc_spec.md §9).

Once rasgos al final de la observación, solo para checkpoints del BC con ``plan_obs`` (PPO y DDQN no cambian):

| Índice | Rasgo |
|---|---|
| 0–4 | clase de plan del equipo propio (sin plan, clima, trick room, tailwind, terreno), con ``foe_pool._plan_class`` |
| 5 | el campo de su plan está activo (trick room, tailwind propio, clima o terreno del plan) |
| 6–7 | por hueco: el activo puede usar ahora el movimiento que pone su plan |
| 8–9 | turno = 1, turno = 2 |
| 10 | rating normalizado (0 si el modelo no se condiciona; lo rellena ``train_bc`` / el rival al jugar) |

El plan concreto (qué clima, qué movimiento lo pone) sale de ``archetypes.choose_plan`` sobre el equipo propio. Se
calcula desde la batalla de poke-env, igual en el conversor de repeticiones y en el rival en vivo.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional

import numpy as np

from showdown.rl.constants import PLAN_DIM

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
ACTIVE_IDX = 5
SLOT_IDX = (6, 7)
TURN_IDX = (8, 9)
RATING_IDX = 10
ENV = 'RL_OBS_PLAN'


def plan_obs_on() -> bool:
    return os.environ.get(ENV, '').strip().lower() in ('1', 'true', 'yes', 'on')


def _own_mons(battle) -> list:
    return [m for m in (getattr(battle, 'team', None) or {}).values() if m is not None]


def team_class_and_fit(battle):
    """(clase de ``_plan_class``, PlanFit de ``choose_plan``) del equipo propio; se guarda en la batalla."""
    cached = getattr(battle, '_bc_plan_cache', None)
    mons = _own_mons(battle)
    key = tuple(sorted(str(getattr(m, 'species', '')) for m in mons))
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.battle_bots.greedy_joint.pokeenv_player import _infos_from_mons, _species_name
    from showdown.rl.foe_pool import _plan_class
    meta = SimpleNamespace(mons=[SimpleNamespace(species=_species_name(m), ability=str(getattr(m, 'ability', '') or ''),
                                                 item=str(getattr(m, 'item', '') or ''),
                                                 moves=tuple((getattr(m, 'moves', None) or {}).keys()))
                                 for m in mons])
    try:
        cls = _plan_class(meta)
    except Exception:  # noqa: BLE001 - especie fuera del dex
        cls = 'sin plan'
    try:
        fit = A.choose_plan(_infos_from_mons(mons), []) if mons else None
    except Exception:  # noqa: BLE001
        fit = None
    try:
        battle._bc_plan_cache = (key, cls, fit)
    except Exception:  # noqa: BLE001 - objetos sin atributos libres (pruebas)
        pass
    return cls, fit


def plan_block(battle, rating: float = 0.0) -> np.ndarray:
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.human_bc.foe import plan_move_needed
    v = np.zeros(PLAN_DIM, dtype=np.float32)
    cls, fit = team_class_and_fit(battle)
    if cls in CLASSES:
        v[CLASSES.index(cls)] = 1.0
    if fit is not None:
        v[ACTIVE_IDX] = 0.0 if plan_move_needed(battle, fit, 'plan') else 1.0
        setters = set(fit.plan.setter_moves)
        moves = list(getattr(battle, 'available_moves', None) or [])
        for slot, idx in enumerate(SLOT_IDX):
            mv = list(moves[slot]) if slot < len(moves) else []
            v[idx] = 1.0 if any(A._id(getattr(m, 'id', m)) in setters for m in mv) else 0.0
    turn = int(getattr(battle, 'turn', 0) or 0)
    v[TURN_IDX[0]] = 1.0 if turn == 1 else 0.0
    v[TURN_IDX[1]] = 1.0 if turn == 2 else 0.0
    v[RATING_IDX] = float(rating)
    return v


def normalize_rating(r: float, rmin: float, rmax: float) -> float:
    return float(np.clip((float(r) - rmin) / max(1e-9, rmax - rmin), 0.0, 1.0))


def rating_column(base_dim: int) -> int:
    """Columna del rating en la obs completa (``base_dim`` = obs sin el bloque)."""
    return base_dim + RATING_IDX


def rating_play(cfg) -> float:
    """Rating normalizado con el que juega un checkpoint (0 si no se condiciona)."""
    return float(getattr(cfg, 'rating_play', 0.0) or 0.0) if getattr(cfg, 'rating_cond', False) else 0.0


def with_plan(obs: np.ndarray, battle, cfg) -> np.ndarray:
    """Obs del BC: añade el bloque si el checkpoint lo usa (``cfg.plan_obs``)."""
    if not getattr(cfg, 'plan_obs', False):
        return obs
    return np.concatenate([np.asarray(obs, dtype=np.float32), plan_block(battle, rating_play(cfg))])


def base_dim(cfg) -> Optional[int]:
    from showdown.rl.constants import obs_dim_for
    return obs_dim_for(bool(getattr(cfg, 'series_memory', False)))
