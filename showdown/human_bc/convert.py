"""Conversor de repeticiones humanas → ejemplos de imitación (docs/human_bc_spec.md §3).

Para cada partida y cada **perspectiva** (jugador) reconstruye la batalla en un ``DoubleBattle`` de poke-env con el
mismo flujo que usa nuestro entorno en vivo:
- las líneas del log entran por ``battle.parse_message`` (y ``|showteam|`` como lo hace ``Player``);
- en cada punto de decisión se arma un ``|request|`` **sintético** con lo que ese jugador sabía de su propio equipo
  (hoja abierta + reparto de stat points estándar, PS reales a partir del porcentaje, PP gastados, bloqueos por
  objeto elección / Mofa / Otra Vez / Anulación / Chaleco Asalto, Mega disponible) y se aplica con
  ``battle.parse_request``;
- la observación sale de ``snapshot_from_battle`` → ``build_observation`` y las máscaras de
  ``pe_autoregressive_masks``: exactamente lo que verá la red al jugar.

La **acción humana** se lee de los eventos del turno que sigue: cambio voluntario (antes del primer movimiento del
turno), movimiento con su objetivo (sin los ``[from]``: Danza, Instrucción, rebotes), Mega (``|-mega|``). Si el slot
no llegó a actuar (``|cant|``, cayó antes, lo sacaron) la etiqueta queda en -1 (se ignora en la pérdida). Los
cambios forzados (tras un KO, U-turn, Botón Escape…) son decisiones aparte con ``forceSwitch``.

Sin fuga de información: la observación se construye con los eventos **anteriores** a la decisión; la acción del
rival en ese turno nunca entra.
"""
from __future__ import annotations

import gzip
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from showdown.human_bc.audit import parse_showteam
from showdown.human_bc.collect import line_type, toid
from showdown.regulation import patch_pokeenv as _patch_pokeenv  # noqa: E402

_patch_pokeenv()  # Reg M-D (CHAMPIONS_DEX=md): precisiones y efectos del parche de diciembre en poke-env

LOG = logging.getLogger('human_bc.convert')
LOG.setLevel(logging.ERROR)

STAT_KEYS = ('hp', 'atk', 'def', 'spa', 'spd', 'spe')
CHOICE_ITEMS = {'choiceband', 'choicespecs', 'choicescarf'}
NO_REPEAT = {'gigatonhammer', 'bloodmoon'}
TARGETED = {'normal', 'any', 'adjacentFoe', 'adjacentAlly', 'adjacentAllyOrSelf'}
DEFENSIVE_NATURES = {'bold': 'def', 'impish': 'def', 'lax': 'def', 'relaxed': 'def',
                     'calm': 'spd', 'careful': 'spd', 'gentle': 'spd', 'sassy': 'spd'}
SPECIAL_NATURES = {'modest', 'mild', 'quiet', 'rash', 'timid', 'calm', 'bold', 'gentle'}


# --------------------------------------------------------------------------- stat points


def default_sp(species: str, nature: str, moves: Sequence[str] = ()) -> Dict[str, int]:
    """Reparto estándar (spec §2): el más común del compendio MetaVGC para (especie, naturaleza); si no hay, el de
    la especie con cualquier naturaleza; si tampoco, una heurística por naturaleza (32 / 32 / 2)."""
    try:
        from showdown import meta_sp_prior as M
        M.load_meta_sp_prior()
        sp_id, nat = M._norm(species), M._norm(nature)
        by_nat = M._spread_index.get(sp_id) or {}
        cnt = by_nat.get(nat)
        if not cnt and by_nat:
            cnt = Counter()
            for c in by_nat.values():
                cnt.update(c)
        if cnt:
            tup = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))[0]
            return {k: int(v) for k, v in zip(STAT_KEYS, tup)}
    except Exception:  # noqa: BLE001 - sin compendio: heurística
        pass
    n = toid(nature)
    if n in DEFENSIVE_NATURES:
        return {'hp': 32, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0, DEFENSIVE_NATURES[n]: 32,
                **({'spe': 2} if DEFENSIVE_NATURES[n] != 'spe' else {})}
    main = 'spa' if n in SPECIAL_NATURES else 'atk'
    return {'hp': 2, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 32, main: 32}


def set_stats(species: str, nature: str, moves: Sequence[str] = ()) -> Optional[Dict[str, int]]:
    from showdown.rl.team_preview_obs import stats_from_sp
    return stats_from_sp(species, default_sp(species, nature, moves), nature or None)


# --------------------------------------------------------------------------- dex


_DEX = None


def dex() -> dict:
    global _DEX
    if _DEX is None:
        from showdown.rl.team_preview_obs import _dex
        _DEX = _dex()
    return _DEX


def move_entry(mid: str) -> dict:
    return (dex().get('moves') or {}).get(toid(mid)) or {}


def max_pp(mid: str) -> int:
    pp = int(move_entry(mid).get('pp') or 5)
    return 1 if pp == 1 else pp * 8 // 5


def mega_species(species: str, item: str) -> Optional[str]:
    from showdown.rl.team_preview_obs import mega_species_id
    sid = mega_species_id(toid(species), toid(item))
    if not sid:
        return None
    rec = (dex().get('species') or {}).get(sid) or {}
    return rec.get('name') or sid


# --------------------------------------------------------------------------- estado propio


@dataclass
class OwnMon:
    nick: str
    species: str
    item: str
    ability: str
    moves: List[str]          # ids
    nature: str
    gender: str
    hp_pct: float = 100.0
    status: str = ''
    fainted: bool = False
    pp_used: Counter = field(default_factory=Counter)
    mega: bool = False
    item_gone: bool = False
    choice_lock: str = ''
    last_move: str = ''
    last_move_turn: int = -9
    taunt: bool = False
    encore: str = ''
    disabled: str = ''
    active_pos: str = ''      # 'a' / 'b' / ''

    def cur_species(self) -> str:
        if self.mega:
            return mega_species(self.species, self.item) or self.species
        return self.species

    def details(self) -> str:
        g = f', {self.gender}' if self.gender in ('M', 'F') else ''
        return f'{self.cur_species()}, L50{g}'

    def stats(self) -> Dict[str, int]:
        return set_stats(self.cur_species(), self.nature, self.moves) or {k: 100 for k in STAT_KEYS}

    def condition(self) -> str:
        if self.fainted:
            return '0 fnt'
        mx = self.stats()['hp']
        hp = max(1, int(round(self.hp_pct * mx / 100.0)))
        return f'{hp}/{mx}' + (f' {self.status}' if self.status else '')


def _hp_status(cond: str) -> Tuple[Optional[float], str, bool]:
    """'57/100 par' → (57.0, 'par', False); '0 fnt' → (0, '', True)."""
    cond = (cond or '').strip()
    if not cond:
        return None, '', False
    if cond.endswith('fnt'):
        return 0.0, '', True
    parts = cond.split()
    st = parts[1] if len(parts) > 1 else ''
    hp = parts[0]
    if '/' in hp:
        a, b = hp.split('/', 1)
        try:
            return 100.0 * float(a) / max(1.0, float(b)), st, False
        except ValueError:
            return None, st, False
    return None, st, False


def _pos(ident: str) -> str:
    """'p1a: Nick' → 'p1a'."""
    return (ident or '').split(':', 1)[0].strip()


def _nick(ident: str) -> str:
    return (ident or '').split(':', 1)[1].strip() if ':' in (ident or '') else ''


def battle_name(s: dict) -> str:
    """Nombre del Pokémon en el log (``p1a: <nombre>``). Sin apodo en la hoja, Showdown usa la **especie base**:
    «Indeedee» para Indeedee-F, «Floette» para Floette-Eternal, «Arcanine» para Arcanine-Hisui."""
    name = (s.get('name') or '').strip()
    species = (s.get('species') or '').strip()
    if name and toid(name) != toid(species):
        return name
    from showdown.rl.team_preview_obs import species_entry
    ent = species_entry(species)
    base = (ent[1].get('baseSpecies') if ent else None) or species
    return str(base)


class OwnTracker:
    """Lo que el jugador sabe de su propio equipo, para el ``|request|`` sintético."""

    def __init__(self, role: str, sets: List[dict]):
        self.role = role
        self.mons: Dict[str, OwnMon] = {}
        for s in sets:
            m = OwnMon(nick=battle_name(s), species=s['species'], item=toid(s['item']),
                       ability=toid(s['ability']), moves=[toid(x) for x in s['moves']], nature=s['nature'],
                       gender=s['gender'])
            self.mons[m.nick] = m
        self.order: List[str] = []          # orden del lado (activos primero), como el |request| de Showdown
        self.mega_used = False
        self.turn = 0

    def mon(self, ident: str) -> Optional[OwnMon]:
        return self.mons.get(_nick(ident))

    def at(self, pos_letter: str) -> Optional[OwnMon]:
        for m in self.mons.values():
            if m.active_pos == pos_letter and not m.fainted:
                return m
        return None

    def set_brought(self, nicks: Sequence[str]) -> None:
        self.order = [n for n in nicks if n in self.mons]

    # -- eventos del log (solo los del propio lado) --
    def on_line(self, parts: List[str]) -> None:
        t = parts[1] if len(parts) > 1 else ''
        if t == 'turn':
            self.turn = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else self.turn
            return
        if len(parts) < 3 or not parts[2].startswith(self.role):
            return
        m = self.mon(parts[2])
        if t in ('switch', 'drag', 'replace'):
            pos = _pos(parts[2])[-1:]
            old = self.slot(pos)  # incluye al debilitado que deja la posición
            if old is not None and old is not m:
                old.active_pos = ''
                old.choice_lock, old.taunt, old.encore, old.disabled = '', False, '', ''
                if m is not None and m.nick in self.order and old.nick in self.order:
                    i, j = self.order.index(old.nick), self.order.index(m.nick)
                    self.order[i], self.order[j] = self.order[j], self.order[i]
            if m is not None:
                m.active_pos = pos
                hp, st, fnt = _hp_status(parts[4] if len(parts) > 4 else '')
                if hp is not None:
                    m.hp_pct = hp
                m.status = st
                if m.nick not in self.order:
                    self.order.append(m.nick)
            return
        if m is None:
            return
        if t in ('-damage', '-heal', '-sethp'):
            hp, st, fnt = _hp_status(parts[3] if len(parts) > 3 else '')
            if hp is not None:
                m.hp_pct = hp
            if fnt:
                m.fainted = True
        elif t == 'faint':
            m.fainted, m.hp_pct = True, 0.0
        elif t == '-status':
            m.status = toid(parts[3]) if len(parts) > 3 else ''
        elif t == '-curestatus':
            m.status = ''
        elif t == '-mega':
            m.mega, self.mega_used = True, True
        elif t == '-enditem':
            if len(parts) > 3 and toid(parts[3]) == m.item and not any('[from]' in x and 'frisk' in x.lower()
                                                                        for x in parts[4:]):
                m.item_gone = True
        elif t == '-item':
            if len(parts) > 3:
                m.item, m.item_gone = toid(parts[3]), False
        elif t == 'move':
            mid = toid(parts[3]) if len(parts) > 3 else ''
            called = any(x.startswith('[from]') for x in parts[4:])
            if mid and not called:
                m.pp_used[mid] += 1
                if m.item in CHOICE_ITEMS and not m.item_gone:
                    m.choice_lock = m.choice_lock or mid
                m.last_move, m.last_move_turn = mid, self.turn
        elif t == '-start':
            eff = toid(parts[3]) if len(parts) > 3 else ''
            if eff in ('taunt', 'movetaunt'):
                m.taunt = True
            elif eff in ('encore', 'moveencore'):
                m.encore = m.last_move
            elif eff in ('disable', 'movedisable'):
                m.disabled = toid(parts[4]) if len(parts) > 4 else ''
        elif t == '-end':
            eff = toid(parts[3]) if len(parts) > 3 else ''
            if 'taunt' in eff:
                m.taunt = False
            elif 'encore' in eff:
                m.encore = ''
            elif 'disable' in eff:
                m.disabled = ''

    # -- request sintético --
    def _move_disabled(self, m: OwnMon, mid: str) -> bool:
        if m.pp_used[mid] >= max_pp(mid):
            return True
        cat = str(move_entry(mid).get('category') or '')
        if m.choice_lock and mid != m.choice_lock and m.item in CHOICE_ITEMS and not m.item_gone:
            return True
        if m.encore and mid != m.encore:
            return True
        if m.disabled and mid == m.disabled:
            return True
        if (m.taunt or (m.item == 'assaultvest' and not m.item_gone)) and cat == 'Status':
            return True
        if mid in NO_REPEAT and m.last_move == mid and m.last_move_turn == self.turn - 1:
            return True
        return False

    def slot(self, pos_letter: str) -> Optional[OwnMon]:
        """El Pokémon en esa posición, **aunque esté debilitado** (Showdown lo deja ahí hasta el reemplazo)."""
        for m in self.mons.values():
            if m.active_pos == pos_letter:
                return m
        return None

    def request(self, *, preview: bool = False, force: Tuple[bool, bool] = (False, False)) -> dict:
        """Como el |request| de Showdown: las posiciones a / b ocupan los índices 0 / 1 del lado (también si el
        Pokémon está debilitado), así poke-env asigna cada entrada de ``active`` al slot correcto."""
        nicks = list(self.mons) if preview else list(self.order)
        if not preview:
            first = [m.nick for m in (self.slot('a'), self.slot('b')) if m is not None]
            nicks = first + [n for n in nicks if n not in first]
        side = []
        for n in nicks:
            m = self.mons[n]
            st = m.stats()
            side.append({'ident': f'{self.role}: {m.nick}', 'details': m.details(), 'condition': m.condition(),
                         'active': (not preview) and m.active_pos in ('a', 'b'),
                         'stats': {k: st[k] for k in STAT_KEYS[1:]}, 'moves': list(m.moves),
                         'baseAbility': m.ability, 'item': '' if m.item_gone else m.item,
                         'pokeball': 'pokeball', 'ability': m.ability})
        req = {'side': {'name': self.role, 'id': self.role, 'pokemon': side}, 'rqid': 1}
        if preview:
            req['teamPreview'] = True
            req['maxChosenTeamSize'] = 4
            return req
        if any(force):
            req['forceSwitch'] = list(force)
            return req
        active = []
        for letter in ('a', 'b'):
            m = self.slot(letter)
            if m is None:
                continue  # posición nunca ocupada (no pasa en dobles normales)
            mv = [{'move': (move_entry(x).get('name') or x), 'id': x, 'pp': max(0, max_pp(x) - m.pp_used[x]),
                   'maxpp': max_pp(x), 'target': move_entry(x).get('target') or 'normal',
                   'disabled': self._move_disabled(m, x)} for x in m.moves]
            entry = {'moves': mv}
            if not self.mega_used and not m.mega and not m.item_gone and mega_species(m.species, m.item):
                entry['canMegaEvo'] = True
            active.append(entry)
        req['active'] = active
        return req


# --------------------------------------------------------------------------- etiquetas


def switch_index(battle, role: str, nick: str, slot: int) -> Optional[int]:
    """Índice del Pokémon ``nick`` en ``available_switches[slot]``, por identidad del objeto de poke-env (el nombre
    falla con formas como Indeedee-F o Basculegion-F)."""
    switches = list(battle.available_switches[slot]) if slot < len(battle.available_switches) else []
    target = (getattr(battle, 'team', None) or {}).get(f'{role}: {nick}')
    for i, mon in enumerate(switches):
        if target is not None and mon is target:
            return i
    for i, mon in enumerate(switches):
        if toid(getattr(mon, 'name', '') or '') == toid(nick):
            return i
    return None


def _first_move_index(lines: List[List[str]]) -> int:
    for i, p in enumerate(lines):
        if len(p) > 1 and p[1] == 'move':
            return i
    return len(lines)


def label_turn(lines: List[List[str]], role: str, own: OwnTracker, battle) -> Tuple[List[List[int]], List[str]]:
    """Etiquetas del turno a partir de sus eventos: por slot, el **conjunto** de acciones compatibles con lo que se
    vio (una sola en el caso normal; todas las variantes de objetivo si el log no lo muestra, p. ej. un Sucker Punch
    que falla); vacío = desconocida. También devuelve el motivo."""
    from showdown.rl.action_space import encode_slot_action
    from showdown.rl.constants import N_TARGETS
    first_move = _first_move_index(lines)
    out: List[List[int]] = [[], []]
    why = ['', '']
    for slot, letter in enumerate(('a', 'b')):
        pos = f'{role}{letter}'
        m0 = own.at(letter)
        if m0 is None:
            why[slot] = 'vacío'
            continue
        mega = any(len(p) > 2 and p[1] == '-mega' and _pos(p[2]) == pos for p in lines[:first_move + 50])
        # Cambio voluntario: antes del primer movimiento del turno.
        sw = next((p for p in lines[:first_move] if len(p) > 2 and p[1] == 'switch' and _pos(p[2]) == pos), None)
        if sw is not None:
            idx = switch_index(battle, role, _nick(sw[2]), slot)
            if idx is None:
                why[slot] = 'cambio_no_disponible'
            else:
                out[slot] = [encode_slot_action(kind='switch', switch_index=idx)]
                why[slot] = 'cambio'
            continue
        mv = None
        for p in lines:
            if len(p) > 2 and p[1] in ('switch', 'drag') and _pos(p[2]) == pos:
                break  # lo sacaron antes de actuar
            if len(p) > 2 and p[1] == 'cant' and _pos(p[2]) == pos:
                why[slot] = 'no_actuó'
                break
            if len(p) > 3 and p[1] == 'move' and _pos(p[2]) == pos and not any(x.startswith('[from]')
                                                                                 for x in p[4:]):
                mv = p
                break
        if mv is None:
            why[slot] = why[slot] or 'sin_movimiento'
            continue
        mid = toid(mv[3])
        moves = list(battle.available_moves[slot]) if slot < len(battle.available_moves) else []
        mi = next((i for i, x in enumerate(moves) if getattr(x, 'id', '') == mid), None)
        if mi is None:
            why[slot] = 'movimiento_no_disponible'
            continue
        tgt_kind = move_entry(mid).get('target') or 'normal'
        kind = 'mega' if mega else 'move'
        targets = [3]
        if tgt_kind in TARGETED:
            tp = _pos(mv[4]) if len(mv) > 4 and mv[4] else ''
            if tp.startswith(role):
                targets = [3 if tp == pos else 2]
            elif tp:
                targets = [0 if tp.endswith('a') else 1]
            else:
                targets = list(range(N_TARGETS))  # objetivo no visible: cualquiera (se filtra con la máscara)
        out[slot] = [encode_slot_action(kind=kind, move_index=mi, target=t) for t in targets]
        why[slot] = ('mega' if mega else 'movimiento') + ('_sin_objetivo' if len(targets) > 1 else '')
    return out, why


# --------------------------------------------------------------------------- reconstrucción


@dataclass
class Sample:
    obs: np.ndarray
    mask0: np.ndarray
    mask1: np.ndarray
    y0: np.ndarray     # uint8[SLOT_ACTION_N]: acciones compatibles con lo observado (todo 0 = desconocida)
    y1: np.ndarray
    kind: str          # 'turno' / 'forzado'
    turn: int
    legal0: int        # 1 si alguna acción etiquetada está en la máscara (o la etiqueta es desconocida)
    legal1: int
    why: Tuple[str, str]


def _label_vectors(sets: List[List[int]], m0: np.ndarray, m1: np.ndarray):
    """Conjuntos → vectores multi-hot dentro de la máscara; legalidad = la intersección no es vacía."""
    from showdown.rl.constants import SLOT_ACTION_N
    ys, legal = [], []
    for s, m in zip(sets, (m0, m1)):
        y = np.zeros(SLOT_ACTION_N, dtype=np.uint8)
        if s:
            for a in s:
                if m[a] > 0:
                    y[a] = 1
            legal.append(int(y.any()))
            if not y.any():
                y[:] = 0  # ilegal: se cuenta y se ignora en la pérdida
        else:
            legal.append(1)
        ys.append(y)
    return ys[0], ys[1], legal[0], legal[1]


def _cond_a0(sets: List[List[int]]) -> int:
    """Acción del slot 0 para condicionar la máscara del slot 1 (solo si es única)."""
    return sets[0][0] if len(sets[0]) == 1 else -1


def _new_battle(tag: str, username: str):
    from poke_env.battle.double_battle import DoubleBattle
    b = DoubleBattle(tag, username, LOG, gen=9)
    return b


def _apply_showteam(battle, parts: List[str]) -> None:
    """Como ``Player`` de poke-env con ``|showteam|``: completa los Pokémon de la vista previa con la hoja."""
    from poke_env.teambuilder.teambuilder import Teambuilder
    role = parts[2]
    team = Teambuilder.parse_packed_team('|'.join(parts[3:]))
    preview = battle.teampreview_team if role == battle.player_role else battle.teampreview_opponent_team
    for pm in preview:
        cands = [m for m in team if m.nickname is not None and pm.identifies_as(m.nickname)]
        if not cands:
            continue
        mon = battle.get_pokemon(f'{role}: {cands[0].nickname}', details=pm._last_details)
        mon._update_from_teambuilder(cands[0])


def _masks(battle, a0: int) -> Tuple[np.ndarray, np.ndarray]:
    from showdown.rl.pe_adapter import pe_autoregressive_masks
    m0, _ = pe_autoregressive_masks(battle)
    _, m1 = pe_autoregressive_masks(battle, slot1_action_id=a0 if a0 >= 0 else None)
    return np.asarray(m0, dtype=np.float32), np.asarray(m1, dtype=np.float32)


def _obs(battle, memory_records) -> np.ndarray:
    from showdown.rl.observation import build_observation
    from showdown.rl.pe_adapter import snapshot_from_battle
    from showdown.rl.series_memory import SeriesMemory
    battle._series_memory = SeriesMemory(records=list(memory_records)) if memory_records is not None else None
    obs = build_observation(snapshot_from_battle(battle))
    from showdown.human_bc.plan_obs import plan_block, plan_obs_on
    if plan_obs_on():  # paso 3 del BC (§4.32): bloque de plan; el rating lo rellena train_bc
        obs = np.concatenate([obs, plan_block(battle, 0.0)])
    return obs


def series_records(prev_logs: Sequence[Tuple[str, str, Optional[bool]]]):
    """[(log, rol del jugador en esa partida, ganó)] → GameRecords para la memoria de serie."""
    from showdown.rl.series_memory import GameRecord
    recs = []
    for log, role, won in prev_logs:
        msgs = [ln.split('|') for ln in log.split('\n') if ln.startswith('|')]
        recs.append(GameRecord.from_messages(msgs, our_role=role, won=won))
    return recs


def brought_of(log: str, role: str) -> List[str]:
    """Apodos propios que entraron, en orden de aparición (los dos primeros = abridores)."""
    out = []
    for ln in log.split('\n'):
        if line_type(ln) in ('switch', 'drag', 'replace'):
            p = ln.split('|')
            if p[2].startswith(role):
                n = _nick(p[2])
                if n not in out:
                    out.append(n)
    return out


def convert_perspective(rec: dict, role: str, memory_records=None, drop_last_turn: bool = False, on_turn=None) -> dict:
    """Reconstruye la partida desde ``role`` y devuelve muestras de turno, de cambio forzado y de vista previa.

    ``on_turn(battle, sample)``: gancho opcional tras cada muestra de turno (diagnósticos, p. ej. ``tr_calib``)."""
    log = rec['log']
    raw = [ln for ln in log.split('\n') if ln.startswith('|')]
    lines = [ln.split('|') for ln in raw]
    pid = (rec.get('jugadores') or {}).get(role, role)
    teams = {}
    for p in lines:
        if len(p) > 2 and p[1] == 'showteam':
            side, mons = parse_showteam('|'.join(p))
            teams[side] = mons
    if role not in teams:
        return {'samples': [], 'preview': None, 'error': 'sin_hoja'}
    own = OwnTracker(role, teams[role])
    brought = brought_of(log, role)
    battle = _new_battle(f'battle-{rec.get("id", "x")}-{role}', pid)
    samples: List[Sample] = []
    stats = Counter()
    i, n = 0, len(lines)
    started = False
    preview = None
    turn_idx = [k for k, p in enumerate(lines) if len(p) > 1 and p[1] == 'turn']
    last_turn_line = turn_idx[-1] if turn_idx else n

    def feed(p):
        t = p[1] if len(p) > 1 else ''
        if t == 'showteam':
            _apply_showteam(battle, p)
        elif t in ('win', 'tie'):
            return
        elif t in ('t:', 'gametype', 'gen', 'tier', 'rule', 'rated', 'clearpoke', 'teamsize', 'uhtml', 'html',
                   'upkeep', ''):
            if t in ('upkeep',):
                try:
                    battle.parse_message(p)
                except Exception:  # noqa: BLE001
                    pass
            return
        else:
            try:
                battle.parse_message(p)
            except Exception as e:  # noqa: BLE001 - un evento raro no debe tumbar la partida
                stats['evento_error:' + t] += 1
                LOG.debug('evento %s: %s', p, e)
        own.on_line(p)

    while i < n:
        p = lines[i]
        t = p[1] if len(p) > 1 else ''
        if t == 'teampreview':
            feed(p)
            battle.parse_request(own.request(preview=True))
            # La hoja abierta llega después de |teampreview| en el log: se aplica antes de decidir.
            j = i + 1
            while j < n and lines[j][1] == 'showteam':
                feed(lines[j])
                j += 1
            preview = {'propios': teams[role], 'rival': teams.get('p2' if role == 'p1' else 'p1'),
                       'abre': brought[:2], 'llevados': brought}
            own.set_brought(brought)
            i = j
            continue
        if t == 'start':
            started = True
            feed(p)
            i += 1
            continue
        if not started:
            feed(p)
            i += 1
            continue
        if t == 'turn':
            feed(p)
            # Eventos del turno (hasta el próximo |turn| o el fin).
            j = i + 1
            while j < n and lines[j][1] not in ('turn', 'win', 'tie'):
                j += 1
            turn_lines = lines[i + 1:j]
            if not (drop_last_turn and i == last_turn_line):
                try:
                    battle.parse_request(own.request())
                    obs = _obs(battle, memory_records)
                    sets, why = label_turn(turn_lines, role, own, battle)
                    m0, m1 = _masks(battle, _cond_a0(sets))
                    y0, y1, l0, l1 = _label_vectors(sets, m0, m1)
                    samples.append(Sample(obs, m0, m1, y0, y1, 'turno', own.turn, l0, l1, tuple(why)))
                    if on_turn is not None:
                        on_turn(battle, samples[-1])
                    for w in why:
                        stats['etiqueta:' + (w or '?')] += 1
                except Exception as e:  # noqa: BLE001
                    stats['error_turno'] += 1
                    LOG.debug('turno %s: %s', own.turn, e)
            # Avanza dentro del turno, deteniéndose en cambios forzados propios.
            k = i + 1
            first_move = i + 1 + _first_move_index(turn_lines)
            while k < j:
                q = lines[k]
                if (len(q) > 2 and q[1] == 'switch' and q[2].startswith(role) and k > first_move):
                    # Cambio forzado (tras KO, pivote, Botón Escape...): junta los consecutivos del propio lado.
                    group = [q]
                    kk = k + 1
                    while kk < j and len(lines[kk]) > 2 and lines[kk][1] == 'switch' and lines[kk][2].startswith(role):
                        group.append(lines[kk])
                        kk += 1
                    force = [any(_pos(g[2]).endswith(letter) for g in group) for letter in ('a', 'b')]
                    try:
                        # Los que salen ya no están activos: se marcan antes del request.
                        for letter, f in zip(('a', 'b'), force):
                            if f:
                                old = own.at(letter)
                                if old is not None and not old.fainted:
                                    pass  # pivote: sigue vivo, sale ahora
                        battle.parse_request(own.request(force=tuple(force)))
                        obs = _obs(battle, memory_records)
                        sets: List[List[int]] = [[], []]
                        for slot, letter in enumerate(('a', 'b')):
                            g = next((g for g in group if _pos(g[2]).endswith(letter)), None)
                            if g is None:
                                continue
                            idx = switch_index(battle, role, _nick(g[2]), slot)
                            if idx is not None:
                                from showdown.rl.action_space import encode_slot_action
                                sets[slot] = [encode_slot_action(kind='switch', switch_index=idx)]
                        m0, m1 = _masks(battle, _cond_a0(sets))
                        y0, y1, l0, l1 = _label_vectors(sets, m0, m1)
                        samples.append(Sample(obs, m0, m1, y0, y1, 'forzado', own.turn, l0, l1,
                                              ('forzado', 'forzado')))
                        stats['forzados'] += 1
                    except Exception as e:  # noqa: BLE001
                        stats['error_forzado'] += 1
                        LOG.debug('forzado: %s', e)
                    for g in group:
                        feed(g)
                    k = kk
                    continue
                feed(q)
                k += 1
            i = j
            continue
        feed(p)
        i += 1
    return {'samples': samples, 'preview': preview, 'stats': stats}


def perspectives(rec: dict, bots: Optional[dict] = None) -> List[str]:
    """Lados a convertir: los dos, salvo el de un jugador marcado como bot (spec §2.1)."""
    out = []
    for role, pid in sorted((rec.get('jugadores') or {}).items()):
        if bots and (bots.get(pid) or {}).get('es_bot'):
            continue
        out.append(role)
    return out
