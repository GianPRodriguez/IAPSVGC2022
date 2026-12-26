"""Comprobación en vivo de la observación (protocolo §4.36, D6).

En cada decisión compara el bloque de campo de la obs con el estado crudo de poke-env (trick room, clima, tailwind de
los dos lados), mira si los contadores de turnos se llenan cuando el efecto está activo, y si la bandera de utilidad del
rival (``trickroom`` / ``tailwind`` en el bloque de movimientos rivales) está encendida para el activo rival que lleva
ese movimiento en su hoja.

Se usa desde ``policy_diag --obs-check``.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict

import numpy as np

# Índices dentro del bloque de campo (observation._field_block).
F_WEATHER = {'': 0, 'rain': 1, 'sun': 2, 'sand': 3, 'snow': 4}
F_WEATHER_TURNS = 5
F_TERRAIN_TURNS = 11
F_TR, F_TR_TURNS = 12, 13
F_OUR_TW, F_OUR_TW_TURNS = 14, 15
F_OPP_TW, F_OPP_TW_TURNS = 16, 17
U_TAILWIND, U_TRICKROOM = 25 + 2, 25 + 3  # _FOE_UTIL = (fakeout, protect, tailwind, trickroom, ...)
MATCH_MIN = 0.99


def _key(k) -> str:
    return ''.join(ch for ch in str(getattr(k, 'name', k)).lower() if ch.isalnum())


def raw_weather(battle) -> str:
    w = getattr(battle, 'weather', None) or {}
    name = _key(next(iter(w.keys()))) if isinstance(w, dict) and w else _key(w or '')
    for tag, out in (('rain', 'rain'), ('sun', 'sun'), ('desolate', 'sun'), ('sand', 'sand'), ('snow', 'snow'),
                     ('hail', 'snow'), ('primordial', 'rain')):
        if tag in name:
            return out
    return ''


def raw_state(battle) -> Dict[str, object]:
    fields = {_key(k) for k in (getattr(battle, 'fields', None) or {})}
    our = {_key(k) for k in (getattr(battle, 'side_conditions', None) or {})}
    opp = {_key(k) for k in (getattr(battle, 'opponent_side_conditions', None) or {})}
    return {'trick_room': 'trickroom' in fields, 'weather': raw_weather(battle),
            'our_tailwind': any('tailwind' in k for k in our), 'opp_tailwind': any('tailwind' in k for k in opp),
            'terrain': any(k.endswith('terrain') for k in fields)}


class ObsCheck:
    def __init__(self, foe_class: str = '', foe_plan: bool = False):
        self.c: Counter = Counter()
        self.foe_class = str(foe_class or '')
        self.foe_plan = bool(foe_plan)
        from showdown.rl.observation import obs_layout
        lay = obs_layout()
        self.f0 = lay['field'][0]
        self.m0 = lay['foe_moves'][0]

    def step(self, obs, snap, battle) -> None:
        from showdown.rl import team_preview_obs as P
        from showdown.rl.constants import FOE_MOVE_DIM
        o = np.asarray(obs, dtype=np.float32)
        f = o[self.f0:]
        r = raw_state(battle)
        c = self.c
        c['decisiones'] += 1
        for name, idx, turns in (('trick_room', F_TR, F_TR_TURNS), ('our_tailwind', F_OUR_TW, F_OUR_TW_TURNS),
                                 ('opp_tailwind', F_OPP_TW, F_OPP_TW_TURNS)):
            on = bool(r[name])
            c[f'{name}_total'] += 1
            c[f'{name}_coincide'] += int(on == (f[idx] > 0.5))
            if on:
                c[f'{name}_activo'] += 1
                c[f'{name}_turnos_llenos'] += int(f[turns] > 0)
        w = str(r['weather'])
        c['clima_total'] += 1
        c['clima_coincide'] += int(f[F_WEATHER[w]] > 0.5)
        if w:
            c['clima_activo'] += 1
            c['clima_turnos_llenos'] += int(f[F_WEATHER_TURNS] > 0)
        if r['terrain']:
            c['terreno_activo'] += 1
            c['terreno_turnos_llenos'] += int(f[F_TERRAIN_TURNS] > 0)
        from showdown.rl.constants import NAMES_DIM, PLAN_DIM, has_names
        if self.foe_plan and self.foe_class:
            # §4.37: bloque de plan del rival (últimos PLAN_DIM) frente a la clase del equipo rival de la partida.
            from showdown.rl.foe_plan_obs import CLASSES
            from showdown.rl.constants import MEGA_DIM, TACTIC_DIM, has_mega, has_tactic
            o1 = o.shape[-1] - (NAMES_DIM if has_names(o.shape[-1]) else 0)  # los nombres van después del plan
            o1 -= MEGA_DIM if has_mega(o.shape[-1]) else 0  # §4.56: y el potencial Mega también
            o1 -= TACTIC_DIM if has_tactic(o.shape[-1]) else 0  # §4.69: y el bloque táctico
            blk = o[o1 - PLAN_DIM:o1]
            if self.foe_class in CLASSES and float(blk[:len(CLASSES)].sum()) > 0.5:
                c['plan_rival_total'] += 1
                c['plan_rival_coincide'] += int(int(np.argmax(blk[:len(CLASSES)])) == CLASSES.index(self.foe_class))
        table = P._dex()['moves']
        for s, mon in enumerate(list(getattr(snap.foe, 'active', ()) or ())[:2]):
            if mon is None or getattr(mon, 'fainted', False):
                continue
            moves = sorted({P.to_id(m) for m in (mon.moves or ()) if P.to_id(m) in table})[:4]
            for mi, mid in enumerate(moves):
                for tag, ui in (('trickroom', U_TRICKROOM), ('tailwind', U_TAILWIND)):
                    if mid == tag:
                        v = o[self.m0 + (s * 4 + mi) * FOE_MOVE_DIM:]
                        c[f'bandera_{tag}_total'] += 1
                        c[f'bandera_{tag}_encendida'] += int(v[ui] > 0.5)

    def summary(self) -> Dict[str, object]:
        return summarize(dict(self.c))


def summarize(c: Dict[str, int]) -> Dict[str, object]:
    rate = lambda a, b: (c.get(a, 0) / c[b]) if c.get(b) else None  # noqa: E731
    checks = {
        'trick_room': rate('trick_room_coincide', 'trick_room_total'),
        'tailwind_propio': rate('our_tailwind_coincide', 'our_tailwind_total'),
        'tailwind_rival': rate('opp_tailwind_coincide', 'opp_tailwind_total'),
        'clima': rate('clima_coincide', 'clima_total'),
        'bandera_trickroom': rate('bandera_trickroom_encendida', 'bandera_trickroom_total'),
        'bandera_tailwind': rate('bandera_tailwind_encendida', 'bandera_tailwind_total'),
    }
    if c.get('plan_rival_total'):
        checks['plan_rival_clase'] = rate('plan_rival_coincide', 'plan_rival_total')
    turns = {k: rate(f'{k}_turnos_llenos', f'{k}_activo')
             for k in ('trick_room', 'our_tailwind', 'opp_tailwind', 'clima', 'terreno')}
    ok = {k: (v is not None and v >= MATCH_MIN) for k, v in checks.items()}
    ok.update({f'turnos_{k}': (v is not None and v >= MATCH_MIN) for k, v in turns.items()})
    return {'conteos': c, 'coincidencia': checks, 'turnos_llenos_con_efecto': turns, 'cumple': ok}
