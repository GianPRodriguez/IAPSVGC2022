"""¿Había un cambio claramente mejor? Criterio sobre la observación de combate (análisis del ladder, protocolo §5.61).

Solo usa lo que la red ya ve: las matrices nuestros(4) × rival(6) de daño y velocidad (bloque ``pairs``) y la máscara de
acciones. Por cada activo propio con un cambio legal:

- **peligro**: algún rival activo lo debilitaría con el daño esperado de este turno, y él no puede debilitarlo antes.
- **claro**: hay peligro y un Pokémon de la banca que recibe como máximo la mitad de su vida actual de cualquiera de los dos
  rivales activos y que les hace al menos un cuarto de la suya a uno de ellos.
- **doble**: ningún rival activo lo debilita solo, pero los dos juntos sí.
- **amplio**: un Pokémon de la banca recibe al menos 0,4 menos (fracción de vida actual) y pega al menos igual.

Es un criterio de un turno: no ve Protect, las lecturas del rival, la condición de victoria ni a quién apuntará.
Solo depende de numpy.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

PAIRS, FIELD, MON = 6212, 6284, 522   # observation.obs_layout(); la prueba comprueba que siguen vigentes
DYN = 464                             # inicio del estado dentro del bloque de un Pokémon
SWITCH, N_SWITCH = 32, 4
MOVES, MOVE_DIM = 5220, 81

SAFE, USEFUL, GAIN = 0.5, 0.25, 0.4


def matrices(obs: np.ndarray):
    """(daño nuestro → rival, daño rival → nuestro, velocidad), cada una [N, 4, 6], en fracción de la vida actual."""
    p = np.asarray(obs[:, PAIRS:PAIRS + 72], dtype=np.float32).reshape(-1, 3, 4, 6)
    return 2 * p[:, 0], 2 * p[:, 1], p[:, 2]


def alive(obs: np.ndarray, block: int) -> np.ndarray:
    o = block * MON + DYN
    return (obs[:, o] > 0) & (obs[:, o + 2] == 0)


def options(obs: np.ndarray, mask0: np.ndarray, mask1: np.ndarray) -> List[Dict[str, np.ndarray]]:
    """Por hueco: puede cambiar, peligro, claro, amplio y las amenazas (activo y mejor de la banca)."""
    out, inn, spd = matrices(obs)
    foe = np.stack([alive(obs, 4), alive(obs, 5)], 1)
    res = []
    for s, m in enumerate((mask0, mask1)):
        legal = np.asarray(m[:, SWITCH:SWITCH + N_SWITCH]) > 0.5
        can = legal.any(1) & alive(obs, s) & foe.any(1)
        ko = (inn[:, s, :2] >= 1) & foe
        first = (spd[:, s, :2] > 0) & (out[:, s, :2] >= 1)
        danger = can & (ko & ~first).any(1)
        ta = np.where(foe, inn[:, s, :2], 0).max(1)
        oa = np.where(foe, out[:, s, :2], 0).max(1)
        clear, wide, tb_best = np.zeros(len(obs), bool), np.zeros(len(obs), bool), np.full(len(obs), np.inf)
        for b in (2, 3):
            ok = can & alive(obs, b) & legal[:, b - 2]
            tb = np.where(foe, inn[:, b, :2], 0).max(1)
            ob = np.where(foe, out[:, b, :2], 0).max(1)
            clear |= ok & danger & (tb <= SAFE) & (ob >= USEFUL)
            wide |= ok & (ta - tb >= GAIN) & (ob >= oa)
            tb_best = np.where(ok, np.minimum(tb_best, tb), tb_best)
        res.append({'puede': can, 'peligro': danger, 'claro': clear, 'amplio': wide, 'doble': can & ~danger & (np.where(foe, inn[:, s, :2], 0).sum(1) >= 1),
                    'amenaza': ta, 'amenaza_banca': tb_best})
    return res


def action(y: np.ndarray, obs: np.ndarray, slot: int, protect_col: int) -> np.ndarray:
    """0 = otra cosa, 1 = cambio, 2 = Protect, 3 = no se vio (cayó o perdió el turno antes de actuar)."""
    y = np.asarray(y) > 0
    seen = y.any(1)
    sw = y[:, SWITCH:SWITCH + N_SWITCH].any(1)
    out = np.where(seen, 0, 3)
    first = y.argmax(1)
    mi = np.where(first < 16, first // 4, np.where((first >= 16) & (first < 32), (first - 16) // 4, -1))
    col = MOVES + (slot * 4 + np.clip(mi, 0, 3)) * MOVE_DIM + protect_col
    prot = (mi >= 0) & (obs[np.arange(len(obs)), col] > 0)
    out = np.where(seen & prot, 2, out)
    return np.where(sw, 1, out)
