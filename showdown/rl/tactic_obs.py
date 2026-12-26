"""Bloque táctico de la observación de combate (protocolo §4.69; rl_env_spec v1.53). Solo con ``obs_tactic``.

Da hechas cuatro cuentas que la red tendría que armar sola con lo que ya ve (las tres primeras) o que hoy no recibe
(la última). Sale del análisis del ladder (docs/ladder_analisis_cambios.md): F casi nunca cambia de Pokémon.

Layout (``constants.TACTIC_DIM`` = 132)::

  36  cambio     por reserva (2 × 5): puede entrar, daño máximo y daño sumado que recibiría de los rivales activos, su mejor
                 daño, parte de los rivales activos a los que gana en velocidad
                 por activo × reserva (2 × 2 × 5): cuánto daño menos recibe (máximo y sumado), cuánto más pega, y los
                 criterios «claro» y «amplio» de ``human_bc/switch_value.py``
                 por activo (2 × 3): en peligro de caer antes de actuar, daño máximo y sumado que recibe
  56  velocidad  2 matrices nuestros(4) × rival(6), como la de ``pairs``, si nuestro Tailwind / el del rival cambiara de estado
                 (se activa o se acaba), y 8 resúmenes: parte de los duelos en que actuamos antes (activos; todos los vivos)
                 ahora, si Trick Room cambiara, y si cambiara cada Tailwind
  16  daño       por rival activo y por activo propio (4 × 4): daño sumado de los dos atacantes, KO solo entre los dos, KO
                 con uno, y si los dos atacantes actúan antes
  24  hábitos    del rival en esta partida: turnos jugados, decisiones vistas, y tasas de Protect, ataques de área, dos
                 ataques al mismo objetivo y cambios voluntarios; por Pokémon rival (6 × 3): decisiones, Protect, salidas

El daño es el esperado de la forma actual en fracción de la vida actual (0 a 2, dividido entre 2). Las celdas sin un Pokémon
vivo valen 0. El efecto de Trick Room en cada duelo no lleva matriz: es la misma de ``pairs`` con el signo cambiado.

``RL_TACTIC_BLANK=cambio,habitos`` pone en 0 esas partes, solo para medir en evaluación cuál usa la red.
"""
from __future__ import annotations

import dataclasses
import os
from typing import List, Optional, Sequence

import numpy as np

from showdown.rl.constants import N_FOE_MONS, N_OUR_MONS, TACTIC_DIM
from showdown.rl.snapshot import BattleSnapshot, MonSnapshot

N_CELL = N_OUR_MONS * N_FOE_MONS
BENCH_DIM, SWAP_DIM, SLOT_DIM = 5, 5, 3
OFF_BENCH = 0
OFF_SWAP = OFF_BENCH + 2 * BENCH_DIM        # [activo][reserva]
OFF_SLOT = OFF_SWAP + 4 * SWAP_DIM
OFF_SPEED = OFF_SLOT + 2 * SLOT_DIM         # 2 matrices
OFF_FIRST = OFF_SPEED + 2 * N_CELL          # 8 resúmenes
OFF_DMG_FOE = OFF_FIRST + 8                 # por rival activo (nosotros atacamos)
DMG_DIM = 4
OFF_DMG_OUR = OFF_DMG_FOE + 2 * DMG_DIM     # por activo propio (el rival ataca)
OFF_HAB = OFF_DMG_OUR + 2 * DMG_DIM
HAB_GLOBAL, HAB_MON = 6, 3
OFF_HAB_MON = OFF_HAB + HAB_GLOBAL
assert OFF_HAB_MON + N_FOE_MONS * HAB_MON == TACTIC_DIM

PARTS = {'cambio': (0, OFF_SPEED), 'velocidad': (OFF_SPEED, OFF_DMG_FOE), 'dano': (OFF_DMG_FOE, OFF_HAB),
         'habitos': (OFF_HAB, TACTIC_DIM)}
BLANK_ENV = 'RL_TACTIC_BLANK'
SAFE, USEFUL, GAIN = 0.5, 0.25, 0.4         # umbrales de switch_value.py (la prueba comprueba que coinciden)


def _alive(m: Optional[MonSnapshot]) -> bool:
    return m is not None and not m.fainted and float(m.hp_pct) > 0.0


def _half(x: float) -> float:
    return min(2.0, float(x)) / 2.0


def _rate(n: float, d: float) -> float:
    return min(1.0, float(n) / float(d)) if d > 0 else 0.0


def blanked() -> List[str]:
    out = [p.strip() for p in os.environ.get(BLANK_ENV, '').split(',') if p.strip()]
    bad = [p for p in out if p not in PARTS]
    if bad:
        raise ValueError(f'{BLANK_ENV}: partes desconocidas {bad}; usa {sorted(PARTS)}')
    return out


def tactic_block(battle: BattleSnapshot, ours: Sequence[Optional[MonSnapshot]], foes: Sequence[Optional[MonSnapshot]],
                 pairs: np.ndarray) -> np.ndarray:
    """float32[TACTIC_DIM]. ``pairs`` = las 3 matrices 4 × 6 del bloque ``pairs`` de la misma observación."""
    out = np.zeros(TACTIC_DIM, dtype=np.float32)
    mats = np.asarray(pairs, dtype=np.float64).reshape(3, N_OUR_MONS, N_FOE_MONS)
    off, inn, spd = 2 * mats[0], 2 * mats[1], mats[2]   # daño nuestro → rival, rival → nuestro, velocidad
    oa = [_alive(m) for m in ours]
    fa = [j for j in range(2) if _alive(foes[j])]
    if fa:
        _switch_part(out, oa, fa, off, inn, spd)
    _speed_part(out, battle, ours, foes, oa, spd)
    _damage_part(out, oa, fa, off, inn, spd)
    _habit_part(out, battle, foes)
    for p in blanked():
        a, b = PARTS[p]
        out[a:b] = 0.0
    return out


def _switch_part(out, oa, fa, off, inn, spd) -> None:
    thr = [max(inn[i, j] for j in fa) for i in range(N_OUR_MONS)]
    tot = [sum(inn[i, j] for j in fa) for i in range(N_OUR_MONS)]
    hit = [max(off[i, j] for j in fa) for i in range(N_OUR_MONS)]
    danger = [False, False]
    for s in range(2):
        if not oa[s]:
            continue
        danger[s] = any(inn[s, j] >= 1 and not (spd[s, j] > 0 and off[s, j] >= 1) for j in fa)
        o = OFF_SLOT + s * SLOT_DIM
        out[o:o + SLOT_DIM] = (float(danger[s]), _half(thr[s]), _half(tot[s]))
    for k in range(2):
        b = 2 + k
        if not oa[b]:
            continue
        o = OFF_BENCH + k * BENCH_DIM
        out[o:o + BENCH_DIM] = (1.0, _half(thr[b]), _half(tot[b]), _half(hit[b]),
                                sum(spd[b, j] > 0 for j in fa) / len(fa))
        for s in range(2):
            if not oa[s]:
                continue
            o = OFF_SWAP + (2 * s + k) * SWAP_DIM
            clear = danger[s] and thr[b] <= SAFE and hit[b] >= USEFUL
            wide = thr[s] - thr[b] >= GAIN and hit[b] >= hit[s]
            out[o:o + SWAP_DIM] = (_half(thr[s]) - _half(thr[b]), _half(tot[s]) - _half(tot[b]),
                                   _half(hit[b]) - _half(hit[s]), float(clear), float(wide))


def _speed_part(out, battle, ours, foes, oa, spd) -> None:
    from showdown.rl import observation as O
    f = battle.field
    cells = [(i, j) for i in range(N_OUR_MONS) if oa[i] for j in range(N_FOE_MONS) if _alive(foes[j])]
    if not cells:
        return
    po = [O._profile(m) for m in ours]
    pf = [O._profile(m) for m in foes]
    cells = [(i, j) for i, j in cells if po[i] is not None and pf[j] is not None]
    alt = [dataclasses.replace(f, our_tailwind=not f.our_tailwind), dataclasses.replace(f, opp_tailwind=not f.opp_tailwind)]
    tw = np.zeros((2, N_OUR_MONS, N_FOE_MONS))
    for k, fld in enumerate(alt):
        for i, j in cells:
            tw[k, i, j] = O.speed_relation(po[i], ours[i], pf[j], foes[j], fld)
    out[OFF_SPEED:OFF_FIRST] = tw.reshape(-1)
    act = [(i, j) for i, j in cells if i < 2 and j < 2]
    for k, m in enumerate((spd, -spd, tw[0], tw[1])):
        out[OFF_FIRST + k] = _rate(sum(m[i, j] > 0 for i, j in act), len(act))
        out[OFF_FIRST + 4 + k] = _rate(sum(m[i, j] > 0 for i, j in cells), len(cells))


def _damage_part(out, oa, fa, off, inn, spd) -> None:
    us = [i for i in range(2) if oa[i]]
    for j in fa:
        _pair_damage(out, OFF_DMG_FOE + j * DMG_DIM, [off[i, j] for i in us], [spd[i, j] > 0 for i in us])
    for i in us:
        _pair_damage(out, OFF_DMG_OUR + i * DMG_DIM, [inn[i, j] for j in fa], [spd[i, j] < 0 for j in fa])


def _pair_damage(out, o: int, dmg: List[float], first: List[bool]) -> None:
    if not dmg:
        return
    one = max(dmg) >= 1
    out[o:o + DMG_DIM] = (_half(sum(dmg)), float(len(dmg) == 2 and sum(dmg) >= 1 and not one), float(one), float(all(first)))


def _habit_part(out, battle, foes) -> None:
    h = battle.foe_habits or {}
    turns, acts = float(h.get('turns', 0)), float(h.get('actions', 0))
    if turns <= 0 and acts <= 0:
        return
    out[OFF_HAB:OFF_HAB + HAB_GLOBAL] = (
        min(1.0, turns / 10.0), min(1.0, acts / 20.0), _rate(h.get('protect', 0), acts), _rate(h.get('spread', 0), acts),
        _rate(h.get('focus', 0), h.get('focus_turns', 0)), _rate(h.get('switch', 0), max(1.0, turns)))
    for j, m in enumerate(foes):
        if m is None:
            continue
        o = OFF_HAB_MON + j * HAB_MON
        n = float(m.game_moves) + float(m.game_switch_outs)
        out[o:o + HAB_MON] = (min(1.0, n / 5.0), _rate(m.game_protects, n), min(1.0, m.game_switch_outs / 3.0))
