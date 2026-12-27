"""Variar la formación entre las partidas de una serie, sin entrenar (protocolo §4.73, paso 2).

La vista previa congelada juega siempre su formación más probable: en el ladder repitió la pareja inicial el 98 % de las veces
después de perder (``docs/ladder_examen_y_vista_previa.md``). ``PREVIEW_VARY`` elige qué hacer:

- ``fija`` (o vacío): sin cambio.
- ``sorteo``: en cada partida se sortea, con la probabilidad que da la red, entre las formaciones que tienen al menos
  ``MIN_RATIO`` veces la probabilidad de la mejor.
- ``cambia``: la más probable; después de perder una partida de la serie, la más probable entre las que no abren con una pareja
  que ya perdió en esa serie. Después de ganar repite la formación que ganó.

No oculta a la red los Pokémon rivales que no aparecieron: eso ya se midió y pierde 7–8 puntos (§5.16, S1).
"""
from __future__ import annotations

import os
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from showdown.rl.team_preview_action import N_ACTIONS, decode_preview_action, encode_preview_action

MODES = ('fija', 'sorteo', 'cambia')
MIN_RATIO = 0.10
_RNG: List[Optional[np.random.Generator]] = [None]

Past = Sequence[Tuple[Sequence[int], bool]]   # (formación 1-based, ganó) por partida anterior


def mode() -> str:
    m = os.environ.get('PREVIEW_VARY', '').strip().lower() or 'fija'
    if m not in MODES:
        raise ValueError(f'PREVIEW_VARY inválido: {m!r} ({", ".join(MODES)})')
    return m


def _rng() -> np.random.Generator:
    if _RNG[0] is None:
        _RNG[0] = np.random.default_rng(int(os.environ.get('PREVIEW_VARY_SEED', '0') or 0))
    return _RNG[0]


def pick(p: np.ndarray, how: str, past: Past, rng: np.random.Generator) -> int:
    """Acción (0–359) según las probabilidades ``p`` de la red y las partidas anteriores de la serie."""
    p = np.asarray(p, dtype=np.float64)
    if how == 'sorteo':
        q = np.where(p >= MIN_RATIO * p.max(), p, 0.0)
        return int(rng.choice(len(q), p=q / q.sum()))
    if how == 'cambia' and past and past[-1][1]:
        return encode_preview_action([i - 1 for i in past[-1][0]])
    if how == 'cambia' and past:
        lost = {frozenset(o[:2]) for o, won in past if not won and len(o) >= 2}
        q = np.array([0.0 if frozenset(i + 1 for i in decode_preview_action(a)[:2]) in lost else p[a] for a in range(N_ACTIONS)])
        if q.max() > 0:
            return int(q.argmax())
    return int(p.argmax())


def distribution(policy: Any, battle: Any) -> np.ndarray:
    """Probabilidades de la red para las 90 formaciones distintas, con la hoja abierta de la batalla."""
    from showdown.rl.frozen_preview import exclude_mask, obs_bundle_from_pokeenv_battle
    from showdown.rl.team_preview_obs import preview_obs_scope
    policy._ensure()
    with preview_obs_scope(policy.obs_abilities, policy.obs_field):
        b = obs_bundle_from_pokeenv_battle(battle)
    p = policy.distribution_from_feats(b.our, b.foe, temperature=1.0)
    if p is None:
        raise RuntimeError('PREVIEW_VARY necesita una vista previa team_preview_ppo cargada')
    return p * exclude_mask(np.ones(N_ACTIONS, dtype=np.float32), [m.species for m in b.our])


def teampreview(policy: Any, battle: Any, past: Past) -> str:
    """Orden ``/team`` de esta partida. Deja en ``last_greedy_order`` lo que habría jugado sin variar."""
    p = policy.last_distribution = distribution(policy, battle)
    best = tuple(i + 1 for i in decode_preview_action(int(p.argmax())))
    a = pick(p, mode(), past, _rng())
    prev, policy.force_order = policy.force_order, tuple(i + 1 for i in decode_preview_action(a))
    try:
        cmd = policy.teampreview(battle)
    finally:
        policy.force_order = prev
    policy.last_greedy_order = best
    return cmd
