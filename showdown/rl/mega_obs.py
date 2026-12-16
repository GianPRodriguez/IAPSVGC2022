"""Potencial Mega en paralelo (protocolo §4.56; rl_env_spec v1.52). Solo con ``obs_mega_live``.

Hallazgo de la partida online del 16-12-2026: con su megapiedra, el perfil de la observación usaba la forma Mega
(habilidad, tipos, stats) ANTES de megaevolucionar. Raichu con Raichunite Y se veía con No Guard en vez de Lightning
Rod, y la red no veía que su Thunderbolt sería absorbido. Con la bandera:

- el perfil de cada Pokémon (bloques OTS, movimientos, matrices, daño de la calculadora) es el de su forma ACTUAL;
- este bloque describe en paralelo la forma Mega que todavía puede aparecer. La megaevolución ocurre al inicio del
  turno, antes de los ataques, así que el ataque de este turno puede golpear a cualquiera de las dos formas.

"Potencial" = lleva la piedra de su especie, aún no megaevolucionó, no está debilitado y su lado no ha usado la Mega.

Layout (``constants.MEGA_DIM`` = 882)::

  10 × 65   por Pokémon (nuestros 0..3, rival 0..5, alineado con los bloques our_* / foe_*): potencial, stats medios de
            la Mega (/250), tipos de la Mega, banderas de su habilidad (las del perfil) y tipo de esa habilidad
  6 × 24    matrices nuestros(4) × rival(6), como ``pairs``: daño nuestroMega→rival, rival→nuestroMega,
            nuestro→rivalMega, rivalMega→nuestro (/2, fracción del HP actual) y velocidad nuestroMega vs rival,
            nuestro vs rivalMega
  8 × 11    por movimiento propio (orden de la acción): daño, KO esperado y efectividad contra la Mega de los rivales
            a / b; atraído si el rival megaevoluciona (Lightning Rod / Storm Drain de la Mega); daño y efectividad de
            nuestra versión Mega contra los rivales a / b

Celdas sin potencial = 0.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence

import numpy as np

from showdown.rl.constants import MEGA_DIM, MEGA_MOVE_DIM, MEGA_PAIR_N, MEGA_PER_MON, N_FOE_MONS, N_OUR_MONS
from showdown.rl.snapshot import BattleSnapshot, MonSnapshot
from showdown.rl import team_preview_obs as P

N_CELL = N_OUR_MONS * N_FOE_MONS
OFF_PAIRS = (N_OUR_MONS + N_FOE_MONS) * MEGA_PER_MON
OFF_MOVES = OFF_PAIRS + MEGA_PAIR_N * N_CELL
# Pares de índices "rival a / rival b" dentro de cada movimiento (simetría σ_f).
MOVE_FOE_PAIRS = ((0, 1), (2, 3), (4, 5), (7, 8), (9, 10))
assert OFF_MOVES + 8 * MEGA_MOVE_DIM == MEGA_DIM


def has_potential(mon: Optional[MonSnapshot], side) -> bool:
    if mon is None or mon.fainted or mon.mega_evolved or getattr(side, 'mega_used', False):
        return False
    item = P.to_id(mon.item)
    if not item:
        return False
    ent = P.species_entry(mon.display_species() or mon.species)
    return bool(ent and P.mega_species_id(ent[0], item))


def mega_views(battle: BattleSnapshot, ours: Sequence[Optional[MonSnapshot]],
               foes: Sequence[Optional[MonSnapshot]]) -> Dict[int, MonSnapshot]:
    """id(Pokémon con potencial) → copia ya megaevolucionada (misma vida, estado y boosts)."""
    out: Dict[int, MonSnapshot] = {}
    for side, mons in ((battle.our, ours), (battle.foe, foes)):
        for m in mons:
            if has_potential(m, side) and id(m) not in out:
                out[id(m)] = dataclasses.replace(m, mega_evolved=True)
    return out


def _move_list(snap: BattleSnapshot, mon: MonSnapshot, s: int) -> List[str]:
    moves = list(snap.avail_moves[s]) if snap.avail_moves is not None else list(mon.moves)
    return [P.to_id(m) for m in moves[:4]]


def mega_block(battle: BattleSnapshot, ours: Sequence[Optional[MonSnapshot]], foes: Sequence[Optional[MonSnapshot]],
               views: Dict[int, MonSnapshot]) -> np.ndarray:
    from showdown.rl import observation as O
    out = np.zeros(MEGA_DIM, dtype=np.float32)
    field = battle.field
    prof = O._profile

    def view(m):
        return views.get(id(m)) if m is not None else None

    # --- por Pokémon ---------------------------------------------------------------
    for b, m in enumerate(list(ours) + list(foes)):
        v = view(m)
        pm = prof(v) if v is not None else None
        if pm is None:
            continue
        o = b * MEGA_PER_MON
        out[o] = 1.0
        out[o + 1:o + 7] = [P._mid(pm.smin, pm.smax, k) / 250.0 for k in P.STAT_KEYS]
        out[o + 7:o + 25] = P._type_onehot(pm.types)
        afl, atype = P._ability_flags(pm.ability)
        out[o + 25:o + 47] = afl
        out[o + 47:o + 65] = P._type_onehot([atype] if atype else [])

    # --- matrices ------------------------------------------------------------------
    mats = out[OFF_PAIRS:OFF_MOVES].reshape(MEGA_PAIR_N, N_OUR_MONS, N_FOE_MONS)
    for i, a in enumerate(ours):
        ap = prof(a)
        if a is None or ap is None or a.fainted:
            continue
        av = view(a)
        avp = prof(av) if av is not None else None
        for j, f in enumerate(foes):
            fp = prof(f)
            if f is None or fp is None or f.fainted:
                continue
            fv = view(f)
            fvp = prof(fv) if fv is not None else None
            if avp is not None:
                mats[0, i, j] = O.best_damage(avp, av, fp, f, field, defender_is_ours=False) / 2.0
                mats[1, i, j] = O.best_damage(fp, f, avp, av, field, defender_is_ours=True) / 2.0
                mats[4, i, j] = O.speed_relation(avp, av, fp, f, field)
            if fvp is not None:
                mats[2, i, j] = O.best_damage(ap, a, fvp, fv, field, defender_is_ours=False) / 2.0
                mats[3, i, j] = O.best_damage(fvp, fv, ap, a, field, defender_is_ours=True) / 2.0
                mats[5, i, j] = O.speed_relation(ap, a, fvp, fv, field)

    # --- movimientos propios -------------------------------------------------------
    table = P._dex()['moves']
    foe_cur = [prof(f) if (f is not None and not f.fainted) else None for f in foes[:2]]
    foe_meg = [prof(view(f)) if (f is not None and view(f) is not None) else foe_cur[k] for k, f in enumerate(foes[:2])]
    for s in range(2):
        mon = ours[s]
        mp = prof(mon)
        if mon is None or mp is None or mon.fainted:
            continue
        mv_ = view(mon)
        mvp = prof(mv_) if mv_ is not None else None
        for mi, mid in enumerate(_move_list(battle, mon, s)):
            m = table.get(mid)
            if not m:
                continue
            v = out[OFF_MOVES + (s * 4 + mi) * MEGA_MOVE_DIM:OFF_MOVES + (s * 4 + mi + 1) * MEGA_MOVE_DIM]
            dmg, _agg, _util = P._move_infos([mid], mp.ability, mp.types)
            tgt = str(m.get('target') or 'normal')
            if any(view(f) is not None for f in foes[:2] if f is not None):
                mtype = O.effective_move_type(mp, dmg[0]) if dmg else str(m.get('type') or '')
                v[6] = 1.0 if O._redirected(mtype, tgt, foe_meg) else 0.0
            if dmg:
                mv = dmg[0]
                for fi in range(2):
                    f = foes[fi]
                    fv = view(f)
                    if fv is None:
                        continue
                    fvp = prof(fv)
                    frac = O.move_damage_frac(mp, mon, fvp, fv, mv, field, defender_is_ours=False)
                    v[0 + fi] = min(2.0, frac) / 2.0
                    v[2 + fi] = 1.0 if (O._cur_frac(frac, fv) >= 1.0 and not O.sturdy_survives(fvp, fv, mv)) else 0.0
                    v[4 + fi] = O._eff_code(mv, fvp, mp)
            if mvp is not None:
                dmg_m, _a, _u = P._move_infos([mid], mvp.ability, mvp.types)
                if dmg_m:
                    for fi in range(2):
                        f, fp = foes[fi], foe_cur[fi]
                        if f is None or fp is None:
                            continue
                        frac = O.move_damage_frac(mvp, mv_, fp, f, dmg_m[0], field, defender_is_ours=False)
                        v[7 + fi] = min(2.0, frac) / 2.0
                        v[9 + fi] = O._eff_code(dmg_m[0], fp, mvp)
    return out


def calc_extra(battle: BattleSnapshot, ours, foes, views: Dict[int, MonSnapshot]) -> List[tuple]:
    """Pares (atacante, defensor, atacante_es_nuestro) que el bloque consulta a la calculadora (modo medio)."""
    out: List[tuple] = []

    def view(m):
        return views.get(id(m)) if m is not None else None

    for a in ours:
        if a is None or a.fainted:
            continue
        av = view(a)
        for f in foes:
            if f is None or f.fainted:
                continue
            fv = view(f)
            if av is not None:
                out += [(av, f, True), (f, av, False)]
            if fv is not None:
                out += [(a, fv, True), (fv, a, False)]
    return out
