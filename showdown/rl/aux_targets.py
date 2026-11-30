"""Tarea auxiliar de modelado del rival (fase 3 de PPO v4 / DDQN v3, protocolo §4.24).

La memoria de serie (brazo V, §4.16) no se confirmó: con 1M pasos la red no aprendió a usar el bloque. Esta tarea
le da una señal directa: desde la observación (con la memoria), predecir para cada uno de los 6 bloques rivales
si el rival **trajo** ese Pokémon en esta partida y si **abrió** con él. En la partida 1 la respuesta solo sale de la
hoja abierta; en las partidas 2–3 la memoria la vuelve predecible (las personas y el nivel 4 repiten o se adaptan).

- ``AUX_DIM = 12``: [traído × 6 bloques, abrió × 6 bloques], en el orden de ``observation._foe_slots`` del paso.
- El orden de los bloques cambia durante la partida (los activos van primero), así que cada paso guarda las
  especies de sus bloques (``slot_species``) y las etiquetas se completan al terminar la partida
  (``targets_for``), con las especies clave de ``series_memory.species_key``.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

AUX_DIM = 12
N_SLOTS = 6


def slot_species(env) -> Tuple[str, ...]:
    """Especies (clave normalizada, '' si el bloque está vacío) de los 6 bloques rivales de la obs actual."""
    from showdown.rl.observation import _foe_slots
    from showdown.rl.series_memory import species_key
    snap = getattr(env, '_snap', None)
    if snap is None:
        return tuple([''] * N_SLOTS)
    try:
        foes = _foe_slots(snap.foe)
    except Exception:
        return tuple([''] * N_SLOTS)
    return tuple(species_key(m.display_species()) if m is not None else '' for m in foes)


def labels_from_battle(battle) -> Optional[Dict[str, Tuple[int, int]]]:
    """{especie: (trajo, abrió)} de la partida terminada, o None si no se puede leer."""
    if battle is None or not getattr(battle, 'finished', False):
        return None
    try:
        from showdown.rl.series_memory import GameRecord
        rec = GameRecord.from_battle(battle)
    except Exception:
        return None
    return {k: (int(bool(m.brought)), int(bool(m.lead))) for k, m in rec.mons.items()}


def targets_for(species: Sequence[str], labels: Dict[str, Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """(objetivo float32[12], máscara float32[12]) de un paso con esas especies por bloque."""
    t = np.zeros(AUX_DIM, dtype=np.float32)
    m = np.zeros(AUX_DIM, dtype=np.float32)
    for j, sp in enumerate(list(species)[:N_SLOTS]):
        if not sp:
            continue
        b, l = labels.get(sp, (0, 0))
        t[j], t[N_SLOTS + j] = float(b), float(l)
        m[j] = m[N_SLOTS + j] = 1.0
    return t, m
