"""greedy_joint nivel 4 (protocolo §4.23, 30-11-2026): un rival que castiga los hábitos explotables.

Motivo: contra personas, PPO v3 / DDQN v2 no cambian nunca, usan Protect de forma previsible, hacen setup sin
castigo y no se adaptan dentro de la serie (docs/analisis_web_y_plan_rl_v4.md). Los jugadores experimentados
coinciden: buenos leads, pero falta predecir, cambiar y jugar contra arquetipos. El nivel 4 es el nivel 3 más:

- **C, no determinismo:** por partida, temperatura τ ∈ [0,1; 0,4] (v2; era [0,3; 1]) (× ``TEMP_SCALE`` puntos de utilidad) para un
  sorteo softmax sobre los pares de jugadas, más ε = ``EPS`` uniforme (en ``joint._level4_pick``).
- **B, lecturas:** frecuencia de Protect de cada Pokémon del rival, contada en la serie y la partida (memoria por
  usuario rival y especie). Descuenta el daño esperado contra un Protect probable (peso 1,5 en v2); si ese Pokémon
  hizo Protect el turno anterior, la probabilidad se divide por 3. v2: si el Protect de un rival es probable
  (≥ 0,35), el daño a su compañero vale +30 %. Más daño a quien se potenció (setup).
- **Protect como una persona (v2):** bono al Protect del activo muy amenazado por tipos, o en el turno 1 para
  sondear, salvo que venga de usar Protect (las personas usan Protect en ~10 % de sus acciones; v1, 2,8 %).
- **F, cambios defensivos:** si un activo propio está muy amenazado por tipos y hay en la banca uno que aguanta
  mucho mejor, cambia con probabilidad ``SWITCH_P`` (como mucho uno por turno).
- **D, turnos del campo:** Protect extra para gastar los últimos turnos del Trick Room o el Tailwind rival, y el
  clima propio por vencer cuenta como ausente para volver a ponerlo.
- **E, plan B:** si no queda vivo ningún setter del plan elegido, pasa al siguiente plan detectado con un setter
  vivo, o a jugar sin plan.
- **A, adaptación en la serie:** en la partida siguiente contra el mismo rival y el mismo equipo, el preview se
  calcula contra los 4 que el rival trajo antes.
- **G, equipos del meta:** el backend RL sobremuestrea los equipos de clima y Trick Room del pool para este rival
  (``RL_ARQ4_WEIGHTS``, en ``pokeenv_backend``).

**v3 (``L4_VERSION=3``, protocolo §4.25, 01-12-2026): más difícil para PPO.** El v2 ya tiene los hábitos de las
personas, pero PPO v3 rindió igual que contra el nivel 3 (+0,8, §5.21) y T4 de PPO no se confirmó (§5.22). Dos
palancas, separables para la revalidación:
- **C3, menos azar** (siempre en v3): τ ∈ [0,03; 0,15] y ε = 0,02. En v1 el sorteo le restaba más fuerza de lo que
  sumaban las demás capacidades, y en v2 todavía se aparta del mejor par en ~20 % de las decisiones.
- **B3, lecturas más rápidas y de la serie** (``L4_V3_READS=1``, por defecto en v3): la lectura fuerte se activa con 2
  turnos de evidencia y frecuencia ≥ 0,25 (v2: 3 y 0,3). Además, el Protect del rival en el **turno 1** se cuenta
  aparte, por usuario y especie: en las partidas 2–3, si ese Pokémon abre y su Protect de turno 1 es probable
  (≥ 0,5), se lee desde el turno 1. Ataca el hábito medido en PPO: Protect en el 17 % de las acciones y sin
  adaptación entre partidas.
El Protect humano (v2), F, D, E, A y G no cambian.
"""
from __future__ import annotations

import random
import zlib
from typing import Dict, List, Optional, Set, Tuple

TAU_RANGE = (0.1, 0.4)    # v2 (revalidación §4.23): con [0,3; 1] el azar le restaba más fuerza de lo que sumaban B/F
TEMP_SCALE = 25.0          # τ = 1 → softmax con temperatura de 25 puntos de utilidad (≈ 25 % de daño)
EPS = 0.05
SWITCH_THREAT = 90.0       # amenaza por tipos (joint._pairwise_type_threat) desde la que se considera cambiar
SWITCH_RATIO = 0.5         # el que entra debe recibir ≤ la mitad de esa amenaza
SWITCH_P = 0.5
PROTECT_PRIOR = (0.5, 2.0)  # (aciertos, intentos) de la frecuencia de Protect: p0 = 0,25
PROTECT_CAP = 0.6
# v2 (revalidación §4.23): los puntajes de greedy_joint llegan a cientos de puntos (bonos por KO), así que un bono fijo
# no controla la frecuencia; el Protect humano y las lecturas fuertes se eligen con probabilidad.
PROTECT_THREAT = 105.0     # amenaza por tipos (cerca del KO) desde la que un activo propio se protege
P_PROTECT_THREAT = 0.35    # probabilidad de Protect del hueco amenazado (no si viene de usar Protect)
P_PROTECT_SCOUT = 0.15     # probabilidad de Protect en el turno 1 (sondear)
P_PROTECT_STALL = 0.5      # probabilidad de Protect para gastar el Trick Room / Tailwind ajeno por vencer
READ_MIN_TURNS = 3         # lectura fuerte: al menos 3 turnos observados de ese Pokémon
READ_MIN_P = 0.3           # y frecuencia de Protect ≥ 0,3: con esa probabilidad, pegarle al compañero
# v3 (§4.25): menos azar y lecturas más rápidas / de la serie.
V3_TAU_RANGE = (0.03, 0.15)
V3_EPS = 0.02
V3_READ_MIN_TURNS = 2
V3_READ_MIN_P = 0.25
V3_LEAD_PRIOR = (0.5, 1.0)  # Protect de turno 1: (aciertos, intentos) a priori; con 1 de 1 → 0,75
V3_LEAD_MIN_P = 0.5
TR_TURNS, TAILWIND_TURNS, WEATHER_TURNS = 5, 4, 5

def version() -> int:
    """Versión del nivel 4 (``L4_VERSION``; 2 por defecto). Se lee en cada llamada: los entornos la heredan."""
    import os
    try:
        return int(os.environ.get('L4_VERSION', '2') or 2)
    except ValueError:
        return 2


def v3_reads() -> bool:
    import os
    return version() >= 3 and os.environ.get('L4_V3_READS', '1').strip() not in ('0', 'false', 'no')


def tau_range() -> Tuple[float, float]:
    return V3_TAU_RANGE if version() >= 3 else TAU_RANGE


def eps() -> float:
    return V3_EPS if version() >= 3 else EPS


def read_min() -> Tuple[int, float]:
    return (V3_READ_MIN_TURNS, V3_READ_MIN_P) if v3_reads() else (READ_MIN_TURNS, READ_MIN_P)


# Telemetría opcional (L4_STATS_FILE): cuántas veces actúa cada capacidad. No cambia decisiones.
from collections import Counter as _Counter
STATS: '_Counter[str]' = _Counter()


def note(kind: str, n: int = 1) -> None:
    import os
    if not os.environ.get('L4_STATS_FILE'):
        return
    STATS[kind] += n
    STATS['_llamadas'] += 1
    if STATS['_llamadas'] % 50 == 0:
        dump()


def dump() -> None:
    import json
    import os
    path = os.environ.get('L4_STATS_FILE')
    if path and STATS:
        with open(f'{path}.{os.getpid()}', 'w', encoding='utf-8') as fh:
            json.dump(dict(STATS), fh)


def _sp(mon) -> str:
    return ''.join(ch for ch in str(getattr(mon, 'species', '') or '').lower() if ch.isalnum())


class Level4State:
    """Memoria del rival de nivel 4 (una por instancia de jugador; persiste entre partidas de la serie)."""

    def __init__(self) -> None:
        self.protect: Dict[Tuple[str, str], List[float]] = {}   # (usuario, especie) -> [protects, turnos]
        self.counted: Set[Tuple[str, int, str]] = set()        # (batalla, turno, especie) ya contados
        self.brought: Dict[str, Set[str]] = {}                 # batalla -> especies del rival vistas
        self.last_brought: Dict[str, Tuple[str, List[str]]] = {}  # usuario -> (clave de equipo, especies)
        self.rngs: Dict[str, Tuple[random.Random, float]] = {}
        self.lead_protect: Dict[Tuple[str, str], List[float]] = {}  # v3: (usuario, especie) -> Protect en el turno 1

    # ---------------------------------------------------------------- C
    def battle_rng(self, tag: str, me: str) -> Tuple[random.Random, float]:
        if tag not in self.rngs:
            rng = random.Random(zlib.crc32(f'{tag}|{me}'.encode()))
            self.rngs[tag] = (rng, rng.uniform(*tau_range()) * TEMP_SCALE)
            if len(self.rngs) > 256:
                self.rngs.pop(next(iter(self.rngs)))
        return self.rngs[tag]

    # ---------------------------------------------------------------- B
    def observe(self, battle) -> None:
        """Cuenta, una vez por turno y Pokémon, si el rival viene de usar Protect (``protect_counter``)."""
        user = str(getattr(battle, 'opponent_username', '') or '')
        tag, turn = battle.battle_tag, int(getattr(battle, 'turn', 0) or 0)
        seen = self.brought.setdefault(tag, set())
        for mon in getattr(battle, 'opponent_active_pokemon', []) or []:
            if mon is None or getattr(mon, 'fainted', False):
                continue
            sp = _sp(mon)
            seen.add(sp)
            key = (tag, turn, sp)
            if turn < 2 or key in self.counted:
                continue
            self.counted.add(key)
            st = self.protect.setdefault((user, sp), [0.0, 0.0])
            st[1] += 1.0
            used = int(getattr(mon, 'protect_counter', 0) or 0) > 0
            if used:
                st[0] += 1.0
            if turn == 2:
                # En la decisión del turno 2, protect_counter dice si ese Pokémon hizo Protect en el turno 1 (v3, B3).
                lp = self.lead_protect.setdefault((user, sp), [0.0, 0.0])
                lp[1] += 1.0
                lp[0] += float(used)

    def read_prob(self, user: str, mon) -> float:
        """v2, lectura fuerte: probabilidad de Protect si hay evidencia (≥ READ_MIN_TURNS y ≥ READ_MIN_P), si no 0."""
        a, n = self.protect.get((user, _sp(mon)), [0.0, 0.0])
        min_turns, min_p = read_min()
        if n < min_turns or int(getattr(mon, 'protect_counter', 0) or 0) > 0:
            return 0.0
        p = self.protect_prob(user, mon)
        return p if p >= min_p else 0.0

    def lead_read_prob(self, user: str, mon) -> float:
        """v3 (B3): en el turno 1, probabilidad de que ese Pokémon haga Protect al abrir, desde las partidas
        anteriores de la serie; 0 sin evidencia o si es < ``V3_LEAD_MIN_P``."""
        if not v3_reads():
            return 0.0
        a, n = self.lead_protect.get((user, _sp(mon)), [0.0, 0.0])
        if n < 1:
            return 0.0
        p = (a + V3_LEAD_PRIOR[0]) / (n + V3_LEAD_PRIOR[1])
        return float(min(p, PROTECT_CAP)) if p >= V3_LEAD_MIN_P else 0.0

    def protect_prob(self, user: str, mon) -> float:
        a, n = self.protect.get((user, _sp(mon)), [0.0, 0.0])
        p = (a + PROTECT_PRIOR[0]) / (n + PROTECT_PRIOR[1])
        if int(getattr(mon, 'protect_counter', 0) or 0) > 0:
            p /= 3.0                                   # Protect consecutivo: 1/3 de éxito
        return float(min(p, PROTECT_CAP))

    # ---------------------------------------------------------------- A
    def finish(self, battle, team_key: str) -> None:
        user = str(getattr(battle, 'opponent_username', '') or '')
        seen = sorted(self.brought.pop(battle.battle_tag, set()))
        if user and len(seen) >= 2:
            self.last_brought[user] = (team_key, seen)
        self.rngs.pop(battle.battle_tag, None)

    def previous_brought(self, user: str, team_key: str) -> Optional[List[str]]:
        rec = self.last_brought.get(user)
        if rec and rec[0] == team_key:
            return rec[1]
        return None


def setup_targets(battle, tid_of) -> Set[int]:
    """B: posiciones rivales con boosts ofensivos (atk / spa / spe) positivos."""
    out = set()
    for idx, mon in enumerate(getattr(battle, 'opponent_active_pokemon', []) or []):
        if mon is None or getattr(mon, 'fainted', False):
            continue
        b = getattr(mon, 'boosts', {}) or {}
        if any(int(b.get(k, 0) or 0) > 0 for k in ('atk', 'spa', 'spe')):
            out.add(int(tid_of(idx)))
    return out


def _turns_left(started: Optional[int], turn: int, duration: int) -> Optional[int]:
    if started is None:
        return None
    return duration - (int(turn) - int(started))


def field_turns(battle) -> Dict[str, Optional[int]]:
    """D: turnos que le quedan al Trick Room, al Tailwind rival y al clima (None si no está)."""
    turn = int(getattr(battle, 'turn', 0) or 0)
    tr = None
    for k, v in (getattr(battle, 'fields', {}) or {}).items():
        if 'TRICK_ROOM' in str(getattr(k, 'name', k)).upper():
            tr = _turns_left(v, turn, TR_TURNS)
    otw = None
    for k, v in (getattr(battle, 'opponent_side_conditions', {}) or {}).items():
        if 'TAILWIND' in str(getattr(k, 'name', k)).upper():
            otw = _turns_left(v, turn, TAILWIND_TURNS)
    wt = None
    for _k, v in (getattr(battle, 'weather', {}) or {}).items():
        wt = _turns_left(v, turn, WEATHER_TURNS)
    return {'trick_room': tr, 'opp_tailwind': otw, 'weather': wt}


def stall_slots(battle, plan_name: Optional[str], base_spe) -> Set[int]:
    """D: huecos propios que ganan tiempo con Protect: el Trick Room ajeno vence (≤ 2 turnos) y somos rápidos,
    o el Tailwind rival vence (≤ 1 turno)."""
    ft = field_turns(battle)
    out: Set[int] = set()
    actives = list(getattr(battle, 'active_pokemon', []) or [])
    if ft['trick_room'] is not None and 0 < ft['trick_room'] <= 2 and plan_name != 'trick_room':
        for i, mon in enumerate(actives):
            if mon is not None and not getattr(mon, 'fainted', False) and base_spe(mon) >= 80:
                out.add(i)
    if ft['opp_tailwind'] is not None and 0 < ft['opp_tailwind'] <= 1:
        out.update(i for i, mon in enumerate(actives) if mon is not None and not getattr(mon, 'fainted', False))
    return out


def protect_slots(battle, threat_fn, calc_of) -> Dict[int, float]:
    """v2, Protect como una persona: {hueco: probabilidad} si el activo está muy amenazado (o turno 1, para
    sondear), salvo que venga de usar Protect (el consecutivo falla 2 de cada 3 veces)."""
    foes = [calc_of(m) for m in getattr(battle, 'opponent_active_pokemon', []) or []
            if m is not None and not getattr(m, 'fainted', False)]
    out: Dict[int, float] = {}
    if not foes:
        return out
    turn = int(getattr(battle, 'turn', 0) or 0)
    for slot, mon in enumerate(getattr(battle, 'active_pokemon', []) or []):
        if mon is None or getattr(mon, 'fainted', False) or int(getattr(mon, 'protect_counter', 0) or 0) > 0:
            continue
        threat = max(threat_fn(f, calc_of(mon)) for f in foes)
        if threat >= PROTECT_THREAT:
            out[slot] = P_PROTECT_THREAT
        elif turn <= 1:
            out[slot] = P_PROTECT_SCOUT
    return out


def defensive_switch(battle, rng: random.Random, threat_fn, calc_of) -> Optional[Tuple[int, object]]:
    """F: (hueco, Pokémon que entra) si conviene un cambio defensivo; como mucho uno por turno."""
    if rng.random() >= SWITCH_P:
        return None
    foes = [(i, calc_of(m)) for i, m in enumerate(getattr(battle, 'opponent_active_pokemon', []) or [])
            if m is not None and not getattr(m, 'fainted', False)]
    if not foes:
        return None
    best = None
    for slot, mon in enumerate(getattr(battle, 'active_pokemon', []) or []):
        if mon is None or getattr(mon, 'fainted', False):
            continue
        switches = (getattr(battle, 'available_switches', []) or [[], []])
        options = switches[slot] if slot < len(switches) else []
        if not options:
            continue
        cur = max(threat_fn(f, calc_of(mon)) for _i, f in foes)
        if cur < SWITCH_THREAT:
            continue
        for cand in options:
            t = max(threat_fn(f, calc_of(cand)) for _i, f in foes)
            if t <= SWITCH_RATIO * cur and (best is None or cur - t > best[0]):
                best = (cur - t, slot, cand)
    return (best[1], best[2]) if best else None


def plan_b(fit_list, alive_idx: Set[int]):
    """E: el primer plan (de mayor a menor puntaje) con algún setter vivo, o None."""
    for fit in fit_list:
        if any(i in alive_idx for i in fit.setters):
            return fit
    return None
