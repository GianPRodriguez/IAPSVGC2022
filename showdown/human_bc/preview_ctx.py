"""Contexto de la serie y de los planes para la vista previa del BC (docs/human_bc_spec.md §30, protocolo §4.62).

La vista previa solo ve las dos hojas: en la partida 2 o 3 no sabe qué trajo cada uno antes ni quién ganó, que es lo que
una persona mira primero. Este bloque (``CTX_DIM`` números) lo añade:

| Parte | Números |
|---|---|
| Partida de la serie (1, 2, 3) | 3 |
| Victorias y derrotas en la serie (÷ 2), ganó la anterior | 3 |
| ¿Se conoce la alineación anterior propia / rival? | 2 |
| Por Pokémon propio (orden de la hoja): veces traído, veces que abrió, traído en la última | 18 |
| Por Pokémon rival (orden canónico de la obs): lo mismo | 18 |
| Quién puede poner Trick Room, Tailwind, clima y campo en cada lado (cantidad ÷ 2, tope 1) | 8 |

El mismo código sirve para los datos (``dataset_ctx``) y en vivo (``live_ctx``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

N = 6
CTX_DIM = 3 + 3 + 2 + 3 * N + 3 * N + 8


@dataclass
class Past:
    """Una partida anterior de la serie: posiciones en cada hoja. ``None`` = alineación desconocida."""
    won: Optional[bool] = None
    own: Optional[Set[int]] = None
    own_lead: Set[int] = field(default_factory=set)
    foe: Optional[Set[int]] = None
    foe_lead: Set[int] = field(default_factory=set)


def foe_perm(foe: Sequence) -> List[int]:
    """Posición en la hoja rival de cada bloque de la obs (orden canónico)."""
    from showdown.rl.team_preview_obs import canonical_foe_order
    pos = {id(m): i for i, m in enumerate(foe)}
    return [pos[id(m)] for m in canonical_foe_order(foe)]


def plan_counts(feats: Sequence) -> np.ndarray:
    from showdown.battle_bots.greedy_joint import archetypes as A
    out = np.zeros(4, dtype=np.float32)
    for i, m in enumerate(feats, start=1):
        info = A.mon_info(i, m.species, m.ability or '', m.item or '', m.moves or ())
        kinds = {('tr' if p.name == 'trick_room' else 'tw' if p.name == 'tailwind' else p.kind)
                 for p in A.PLANS.values() if A.is_setter(info, p)}
        for k, name in enumerate(('tr', 'tw', 'weather', 'terrain')):
            out[k] += name in kinds
    return np.minimum(out / 2.0, 1.0)


def _slots(games: Sequence[Tuple[Optional[Set[int]], Set[int]]], order: Sequence[int]) -> np.ndarray:
    out = np.zeros((N, 3), dtype=np.float32)
    known = [(b, ld) for b, ld in games if b is not None]
    if not known:
        return out
    for j, i in enumerate(order[:N]):
        out[j] = (sum(i in b for b, _ in known) / len(known), sum(i in ld for _, ld in known) / len(known),
                  float(i in known[-1][0]))
    return out


def ctx_vector(our: Sequence, foe: Sequence, past: Sequence[Past], game: Optional[int] = None) -> np.ndarray:
    """``past`` en orden; ``game`` = número de partida (si falta alguna anterior en los datos, no coincide con ``past``)."""
    past = list(past)
    g = min(3, max(1, int(game or 0) or len(past) + 1))
    head = np.zeros(8, dtype=np.float32)
    head[g - 1] = 1.0
    head[3] = min(1.0, sum(p.won is True for p in past) / 2.0)
    head[4] = min(1.0, sum(p.won is False for p in past) / 2.0)
    head[5] = float(bool(past) and past[-1].won is True)
    head[6] = float(any(p.own is not None for p in past))
    head[7] = float(any(p.foe is not None for p in past))
    out = np.concatenate([head, _slots([(p.own, p.own_lead) for p in past], list(range(N))).ravel(),
                          _slots([(p.foe, p.foe_lead) for p in past], foe_perm(foe)).ravel(),
                          plan_counts(our), plan_counts(foe)])
    assert out.shape == (CTX_DIM,)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- datos


def _lineup(sheet, row: Optional[dict]) -> Tuple[Optional[Set[int]], Set[int]]:
    from showdown.human_bc.preview_bc import own_index
    if not row:
        return None, set()
    idx = [own_index(sheet, n) for n in list(row.get('llevados') or [])[:4]]
    lead = [own_index(sheet, n) for n in list(row.get('abre') or [])[:2]]
    if not idx or None in idx or None in lead:
        return None, set()
    return set(idx), set(lead)


def series_index(rows: Sequence[dict]) -> Tuple[Dict[tuple, List[dict]], Dict[str, List[dict]]]:
    """(filas de cada jugador en cada serie, filas de cada partida)."""
    by_series: Dict[tuple, List[dict]] = {}
    by_game: Dict[str, List[dict]] = {}
    for r in rows:
        by_game.setdefault(r['id'], []).append(r)
        if float(r.get('serie_u', -1.0)) >= 0 and int(r.get('partida') or 0) > 0:
            by_series.setdefault((r['serie_u'], r['jugador']), []).append(r)
    return by_series, by_game


def dataset_past(row: dict, by_series, by_game) -> List[Past]:
    """Partidas anteriores de la serie de ``row`` vistas por el mismo jugador; nada de la partida actual ni posteriores."""
    g = int(row.get('partida') or 0)
    prev = sorted((r for r in by_series.get((row.get('serie_u'), row['jugador']), ()) if 0 < int(r['partida']) < g),
                  key=lambda r: int(r['partida']))
    out = []
    for r in prev:
        rival = next((x for x in by_game.get(r['id'], ()) if x['jugador'] != row['jugador']), None)
        own, ol = _lineup(row['propios'], r)
        foe, fl = _lineup(row.get('rival') or [], rival)
        w = int(r.get('gano', -1))
        out.append(Past(None if w < 0 else bool(w), own, ol, foe, fl))
    return out


# --------------------------------------------------------------------------- en vivo


def _from_record(rec, feats: Sequence) -> Tuple[Optional[Set[int]], Set[int]]:
    """Posiciones en la hoja de lo que trajo ``rec`` (GameRecord). Desconocido si algo no se ubica."""
    from showdown.rl.series_memory import species_key
    if rec is None or not rec.brought():
        return None, set()
    pos: Dict[str, int] = {}
    for i, m in enumerate(feats):
        pos.setdefault(species_key(m.species), i)
    b, ld = [pos.get(k) for k in rec.brought()], [pos.get(k) for k in rec.leads()]
    if None in b or None in ld:
        return None, set()
    return set(b), set(ld)


def live_ctx(our: Sequence, foe: Sequence, records: Sequence) -> np.ndarray:
    """``records``: GameRecord de cada partida terminada de la serie, con ``own`` = lo que hizo el propio jugador."""
    past = []
    for r in records:
        own, ol = _from_record(getattr(r, 'own', None), our)
        fo, fl = _from_record(r, foe)
        past.append(Past(r.won, own, ol, fo, fl))
    return ctx_vector(our, foe, past)
