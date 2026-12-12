"""
Prior suave de Stat Points a partir del compendio MetaVGC (OTS scrapeados).

Solo se usa para desempate / point-estimate entre candidatos YA compatibles
con las observaciones de combate. Nunca poda StatBelief.candidates.
"""
from __future__ import annotations

import json
import re
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from showdown.stat_inference import STAT_KEYS
from teams.team_converter import normalize_name

_JSON_PATH = (
    Path(__file__).resolve().parent / 'inference_sim' / 'metavgc_regmc_teams.json'
)

# species -> nature -> Counter de tuples SP (hp,atk,def,spa,spd,spe)
_SpreadIndex = Dict[str, Dict[str, Counter]]
# species -> nature -> stat -> Counter[sp]
_MarginalIndex = Dict[str, Dict[str, Dict[str, Counter]]]

_loaded_path: Optional[Path] = None
_spread_index: _SpreadIndex = {}
_marginal_index: _MarginalIndex = {}
_species_marginal: Dict[str, Dict[str, Counter]] = {}
_global_marginal: Dict[str, Counter] = {k: Counter() for k in STAT_KEYS}
_sample_count: int = 0
_loaded_split: Optional[str] = None


def _norm(s: Optional[str]) -> str:
    return normalize_name(s or '') or ''


_MEGA_SUFFIX = re.compile(r'-mega(?:-[xyz])?$', re.IGNORECASE)


def mega_base(species: Optional[str]) -> str:
    """Especie base normalizada de un nombre de Mega con guion (``Charizard-Mega-Y`` → ``charizard``); '' si no lo es.
    Sin guion no se recorta (``Yanmega`` no es una Mega)."""
    raw = str(species or '').strip()
    return _norm(_MEGA_SUFFIX.sub('', raw)) if _MEGA_SUFFIX.search(raw) else ''


def _sp_tuple(sp: dict) -> Tuple[int, int, int, int, int, int]:
    return tuple(int(sp.get(k, 0) or 0) for k in STAT_KEYS)  # type: ignore[return-value]


# --------------------------------------------------------------------------- reparto estándar (una sola fuente)
# Protocolo §4.49, enmienda A (12-12-2026). Los equipos de repeticiones (pool v3) se armaron con el reparto más común
# del compendio M-C **completo** y, si la especie no está, con una regla por naturaleza (``human_bc.convert``).
# ``standard_sp`` reproduce exactamente esa elección (2 046 / 2 046 Pokémon de repeticiones en el servidor) sin tocar
# el prior global de este módulo, y la usa el modo de información de SP ``standard`` de G y H.

DEFENSIVE_NATURES = {'bold': 'def', 'impish': 'def', 'lax': 'def', 'relaxed': 'def',
                     'calm': 'spd', 'careful': 'spd', 'gentle': 'spd', 'sassy': 'spd'}
SPECIAL_NATURES = {'modest', 'mild', 'quiet', 'rash', 'timid', 'calm', 'bold', 'gentle'}


def heuristic_sp(nature: Optional[str]) -> Dict[str, int]:
    """Regla por naturaleza para especies sin datos: defensiva → HP y su defensa a 32; si no, ataque principal y Spe a
    32 con HP a 2."""
    n = ''.join(ch for ch in str(nature or '').lower() if ch.isalnum())
    if n in DEFENSIVE_NATURES:
        return {'hp': 32, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0, DEFENSIVE_NATURES[n]: 32,
                **({'spe': 2} if DEFENSIVE_NATURES[n] != 'spe' else {})}
    main = 'spa' if n in SPECIAL_NATURES else 'atk'
    return {'hp': 2, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 32, main: 32}


_STANDARD: Optional[_SpreadIndex] = None


def _standard_index() -> _SpreadIndex:
    global _STANDARD
    if _STANDARD is None:
        idx: _SpreadIndex = defaultdict(lambda: defaultdict(Counter))
        try:
            rows = json.loads(_JSON_PATH.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            rows = []
        for team in rows if isinstance(rows, list) else []:
            for mon in team.get('mons') or []:
                s = _norm(mon.get('species'))
                if s:
                    idx[s][_norm(mon.get('nature')) or 'serious'][_sp_tuple(mon.get('sp') or {})] += 1
        _STANDARD = idx
    return _STANDARD


def _standard_key(species: Optional[str], idx: _SpreadIndex) -> str:
    """Clave del compendio: la especie; si no está, su base sin la Mega (``Charizard-Mega-Y`` o ``charizardmegay``)."""
    s = _norm(species)
    if s in idx:
        return s
    b = mega_base(species)
    if b in idx:
        return b
    b = re.sub(r'mega[xyz]?$', '', s)
    return b if b != s and b in idx else s


def standard_sp(species: Optional[str], nature: Optional[str]) -> Dict[str, int]:
    """Reparto estándar: el más común del compendio para (especie, naturaleza); si no hay, el de la especie con
    cualquier naturaleza; si tampoco, ``heuristic_sp``. Desempate por el tuple mayor, como ``convert.default_sp``."""
    idx = _standard_index()
    by_nat = idx.get(_standard_key(species, idx)) or {}
    cnt = by_nat.get(_norm(nature))
    if not cnt and by_nat:
        cnt = Counter()
        for c in by_nat.values():
            cnt.update(c)
    if cnt:
        tup = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return {k: int(v) for k, v in zip(STAT_KEYS, tup)}
    return heuristic_sp(nature)


def _reset_indexes() -> None:
    global _spread_index, _marginal_index, _species_marginal, _global_marginal
    global _sample_count, _loaded_path
    _spread_index = defaultdict(lambda: defaultdict(Counter))
    _marginal_index = defaultdict(lambda: defaultdict(lambda: {k: Counter() for k in STAT_KEYS}))
    _species_marginal = defaultdict(lambda: {k: Counter() for k in STAT_KEYS})
    _global_marginal = {k: Counter() for k in STAT_KEYS}
    _sample_count = 0
    _loaded_path = None


def pool_sources_on() -> bool:
    """``META_SP_PRIOR_POOL=1`` con ``PS_TEAM_POOL=v2``: el prior sale de los equipos del pool v2 (M-C, M-D y M-C
    extra). Apagado por defecto: sin la bandera solo cuenta el compendio M-C, como en md1–md3 (protocolo §4.46–4.48)."""
    if os.environ.get('META_SP_PRIOR_POOL', '').strip().lower() not in ('1', 'true', 'yes', 'on'):
        return False
    from showdown.inference_sim.team_split import team_pool
    return team_pool() in ('v2', 'v3')


def _pool_rows() -> List[dict]:
    """Filas JSON de los equipos del pool v2, sin repetir (mismo orden que ``team_factory._pool_teams``)."""
    from showdown.inference_sim.pool_v2 import MC_EXTRA_JSON, MC_JSON, MD_JSON, POOL_PATH
    from showdown.inference_sim.team_split import team_key
    keys = json.loads(POOL_PATH.read_text(encoding='utf-8'))['regulacion']
    out, seen = [], set()
    for src in (MC_JSON, MD_JSON, MC_EXTRA_JSON):
        for t in json.loads(src.read_text(encoding='utf-8')):
            k = team_key(t)
            if k in keys and k not in seen:
                seen.add(k)
                out.append(t)
    from showdown.inference_sim.team_split import team_pool
    if team_pool() == 'v3':  # solo MetaVGC: los SP de los equipos de repeticiones salen de este mismo prior
        from showdown.inference_sim.pool_v3 import teams_json
        out += [t for t in json.loads(teams_json().read_text(encoding='utf-8')) if t.get('origen') == 'metavgc']
    return out


def load_meta_sp_prior(path: Optional[Path] = None, *, force: bool = False) -> int:
    """Carga/recarga el JSON MetaVGC. Devuelve nº de mons indexados."""
    global _loaded_path, _sample_count, _loaded_split
    pooled = path is None and pool_sources_on()
    if pooled:
        from showdown.inference_sim.pool_v2 import POOL_PATH
        from showdown.inference_sim.team_split import team_pool
        p = POOL_PATH
        if team_pool() == 'v3':
            from showdown.inference_sim.pool_v3 import pool_path
            p = pool_path()
    else:
        p = Path(path) if path is not None else _JSON_PATH
    from showdown.inference_sim.team_split import prior_split, split_keys
    split = prior_split() if path is None else 'all'
    if (
        not force
        and _loaded_path is not None
        and _loaded_path == p
        and _loaded_split == split
        and _sample_count > 0
    ):
        return _sample_count
    _reset_indexes()
    _loaded_path = p
    _loaded_split = split
    # Con separación de equipos (PS_TEAM_SPLIT=train|eval) el prior es el "meta conocido":
    # solo los 200 equipos de entrenamiento. Con 'all', los 300 (+ leave-one-out).
    allowed = split_keys(split)
    if not p.is_file():
        return 0
    try:
        raw = _pool_rows() if pooled else json.loads(p.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return 0
    if not isinstance(raw, list):
        return 0

    from showdown.inference_sim.team_split import team_key
    n = 0
    for team in raw:
        if allowed is not None and team_key(team) not in allowed:
            continue
        for mon in (team.get('mons') or []):
            species = _norm(mon.get('species'))
            nature = _norm(mon.get('nature')) or 'serious'
            sp = mon.get('sp') or {}
            if not species:
                continue
            tup = _sp_tuple(sp)
            # §4.49: con el prior del pool, un conjunto guardado con el nombre de la Mega (``charizard-mega-y``) se
            # indexa también bajo la especie base, que es la que se busca antes de megaevolucionar.
            keys = [species] + ([b] if pooled and (b := mega_base(mon.get('species'))) and b != species else [])
            for sid in keys:
                _spread_index[sid][nature][tup] += 1
                for i, stat in enumerate(STAT_KEYS):
                    _marginal_index[sid][nature][stat][tup[i]] += 1
                    _species_marginal[sid][stat][tup[i]] += 1
            for i, stat in enumerate(STAT_KEYS):
                _global_marginal[stat][tup[i]] += 1
            n += 1
    _sample_count = n
    return n


def prior_sample_count() -> int:
    load_meta_sp_prior()
    return _sample_count


# Leave-one-out: (species_id, nature_id, sp_tuple) -> nº de copias a descontar.
# El harness de evaluación lo arma con el equipo rival (que también está en el
# compendio) para que el prior no "vea" el set verdadero. Ver docs/SERVER.md.
PriorExclusion = Counter


def exclusion_from_team(team) -> PriorExclusion:
    """Exclusión leave-one-out a partir de un TeamMeta (o cualquier obj con .mons)."""
    out: PriorExclusion = Counter()
    for mon in (getattr(team, 'mons', None) or []):
        sid = _norm(getattr(mon, 'species', None))
        if not sid:
            continue
        nid = _norm(getattr(mon, 'nature', None)) or 'serious'
        out[(sid, nid, _sp_tuple(getattr(mon, 'sp', None) or {}))] += 1
    return out


def _compatible_spreads(
    species: str,
    nature: str,
    candidates: Dict[str, Set[int]],
    exclude: Optional[PriorExclusion] = None,
) -> List[Tuple[Tuple[int, ...], int]]:
    """Spreads observados (species, nature) que caben en todos los sets candidatos."""
    load_meta_sp_prior()
    counter = _spread_index.get(species, {}).get(nature)
    if not counter:
        return []
    out: List[Tuple[Tuple[int, ...], int]] = []
    for tup, count in counter.items():
        if exclude:
            count -= int(exclude.get((species, nature, tup), 0))
            if count <= 0:
                continue
        ok = True
        for i, stat in enumerate(STAT_KEYS):
            allowed = candidates.get(stat)
            if allowed is not None and tup[i] not in allowed:
                ok = False
                break
        if ok:
            out.append((tup, count))
    out.sort(key=lambda x: (-x[1], x[0]))
    return out


def _mode_in_set(counter: Counter, allowed: Sequence[int]) -> Optional[int]:
    if not allowed:
        return None
    best_sp = None
    best_w = -1
    for sp in allowed:
        w = int(counter.get(sp, 0))
        if w > best_w or (w == best_w and (best_sp is None or sp < best_sp)):
            best_w = w
            best_sp = sp
    if best_sp is None or best_w <= 0:
        return None
    return best_sp


def _marginal_for(
    species: str, nature: str, stat: str, exclude: Optional[PriorExclusion] = None,
) -> Counter:
    load_meta_sp_prior()
    if exclude:
        return _marginal_excluding(species, nature, stat, exclude)
    by_nat = _marginal_index.get(species, {}).get(nature, {}).get(stat)
    if by_nat:
        return by_nat
    by_sp = _species_marginal.get(species, {}).get(stat)
    if by_sp:
        return by_sp
    return _global_marginal.get(stat) or Counter()


def _marginal_excluding(
    species: str, nature: str, stat: str, exclude: PriorExclusion,
) -> Counter:
    """Como _marginal_for pero descontando los sets excluidos en cada nivel de respaldo."""
    i = STAT_KEYS.index(stat)
    levels = (
        (_marginal_index.get(species, {}).get(nature, {}).get(stat),
         lambda s, n: s == species and n == nature),
        (_species_marginal.get(species, {}).get(stat), lambda s, n: s == species),
        (_global_marginal.get(stat), lambda s, n: True),
    )
    for base, match in levels:
        if not base:
            continue
        ctr = Counter(base)
        for (s, n, tup), k in exclude.items():
            if match(s, n):
                ctr[tup[i]] -= int(k)
        ctr = +ctr
        if ctr:
            return ctr
    return Counter()


def pick_sp_from_candidates(
    *,
    species: Optional[str],
    nature: Optional[str],
    candidates: Iterable[int],
    stat: str,
    all_candidates: Optional[Dict[str, Set[int]]] = None,
    exclude: Optional[PriorExclusion] = None,
) -> Optional[int]:
    """
    Elige un SP entre candidates según el prior meta.

    Si all_candidates cubre los 6 stats, intenta primero un spread conjunto
    observado compatible; si no hay, cae al modo marginal por stat.
    """
    allowed = sorted({int(x) for x in candidates})
    if not allowed:
        return None
    if len(allowed) == 1:
        return allowed[0]

    sid = _norm(species)
    nid = _norm(nature) or 'serious'
    load_meta_sp_prior()
    if _sample_count <= 0:
        return None

    if all_candidates is not None and sid:
        joint = _compatible_spreads(sid, nid, all_candidates, exclude)
        if joint:
            idx = STAT_KEYS.index(stat)
            return int(joint[0][0][idx])

    picked = _mode_in_set(_marginal_for(sid, nid, stat, exclude), allowed)
    return picked


def preferred_sp_map(
    *,
    species: Optional[str],
    nature: Optional[str],
    candidates: Dict[str, Set[int]],
    exclude: Optional[PriorExclusion] = None,
) -> Dict[str, int]:
    """SP preferidos por stat (joint si cabe; si no, marginal + mediana fallback).

    exclude: leave-one-out (sets del equipo rival que no deben contar en el prior).
    """
    sid = _norm(species)
    nid = _norm(nature) or 'serious'
    load_meta_sp_prior()
    out: Dict[str, int] = {}

    if sid and _sample_count > 0:
        joint = _compatible_spreads(sid, nid, candidates, exclude)
        if joint:
            tup = joint[0][0]
            return {stat: int(tup[i]) for i, stat in enumerate(STAT_KEYS)}

    for stat in STAT_KEYS:
        cands = sorted(candidates.get(stat) or [])
        if not cands:
            continue
        picked = pick_sp_from_candidates(
            species=sid,
            nature=nid,
            candidates=cands,
            stat=stat,
            all_candidates=None,
            exclude=exclude,
        )
        if picked is None:
            picked = cands[len(cands) // 2]
        out[stat] = int(picked)
    return out
