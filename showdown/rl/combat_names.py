"""Nombres nuevos del combate (rl_env_spec v1.50, protocolo §4.53): ``combat_vocab='md2'``. Apagado por defecto ('mc').

El bloque de cada Pokémon de la obs de batalla usa el vocabulario M-C: lo nuevo de Reg M-D (Heatran…) cae en el índice
"desconocido". Con ``md2`` la obs lleva al final ``NAMES_DIM`` enteros: por cada uno de los 10 Pokémon (mismo orden que
los bloques), los índices de especie, objeto, habilidad y habilidad de la Mega **que el vocabulario M-C no tiene**
(0 = ninguno o ya conocido por M-C). El codificador los busca en tablas que suman a la primera capa del sub-MLP de
Pokémon: equivale a darle una columna propia a cada nombre, sin agrandar la obs (40 números en vez de miles). Las tablas
arrancan en 0, así que la red ampliada decide igual que la de origen hasta que aprenda.

Los índices salen de ``preview_vocab_md2.json`` y no dependen de ``PREVIEW_VOCAB``.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from showdown.rl.constants import NAMES_DIM, NAMES_PER_MON

VOCABS = ('mc', 'md2')
KINDS = ('species', 'items', 'abilities')


def check_vocab(v: Optional[str]) -> str:
    s = str(v or 'mc').strip().lower()
    if s not in VOCABS:
        raise ValueError(f'combat_vocab={v!r}: usar uno de {VOCABS}')
    return s


@lru_cache(maxsize=1)
def _tables() -> Tuple[Dict[str, Dict[str, int]], Dict[str, frozenset], Tuple[int, int, int]]:
    """({tipo: {nombre nuevo: índice ≥ 1}}, {tipo: nombres M-C}, tamaños de las tablas con el índice 0)."""
    from showdown.rl.team_preview_obs import _vocab_file
    mc, full = _vocab_file('mc'), _vocab_file('md2')
    new: Dict[str, Dict[str, int]] = {}
    for k in KINDS:
        n = len(mc[k])
        if not n or list(full[k][:n]) != list(mc[k]):
            raise ValueError(f'preview_vocab_md2.json no extiende al vocabulario M-C en {k}')
        new[k] = {name: i + 1 for i, name in enumerate(full[k][n:])}
    return new, {k: frozenset(mc[k]) for k in KINDS}, tuple(len(new[k]) + 1 for k in KINDS)


def table_sizes() -> Tuple[int, int, int]:
    return _tables()[2]


def _species_idx(sid: str) -> int:
    """Formas solo estéticas: valen lo que su base, salvo que la forma esté en algún vocabulario."""
    from showdown.rl import team_preview_obs as P
    new, known, _ = _tables()
    if sid in new['species'] or sid in known['species']:
        return new['species'].get(sid, 0)
    base = P.to_id((P._dex()['species'].get(sid) or {}).get('baseSpecies'))
    return new['species'].get(base, 0)


@lru_cache(maxsize=8192)
def mon_names(species: str, item: str, ability: str) -> Tuple[int, int, int, int]:
    from showdown.rl import team_preview_obs as P
    ent = P.species_entry(species)
    if ent is None:
        return (0, 0, 0, 0)
    new, _known, _ = _tables()
    iid, aid = P.to_id(item), P.to_id(ability)
    mid = P.mega_species_id(ent[0], iid) if iid else None
    mega_ab = P.to_id((P._dex()['species'][mid].get('abilities') or {}).get('0')) if mid else ''
    return (_species_idx(ent[0]), new['items'].get(iid, 0), new['abilities'].get(aid, 0),
            new['abilities'].get(mega_ab, 0) if mega_ab != aid else 0)


def names_block(ours: List, foes: List) -> np.ndarray:
    """float32[NAMES_DIM], alineado con los bloques de Pokémon (``_our_slots`` + ``_foe_slots``)."""
    v = np.zeros(NAMES_DIM, dtype=np.float32)
    for i, m in enumerate(list(ours) + list(foes)):
        if m is not None:
            v[i * NAMES_PER_MON:(i + 1) * NAMES_PER_MON] = mon_names(
                m.display_species() or m.species, str(m.item or ''), str(m.ability or ''))
    return v
