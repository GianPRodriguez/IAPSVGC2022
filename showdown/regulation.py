"""Capa de regulación Reg M-D sobre los datos del proyecto (se activa con ``CHAMPIONS_DEX=md``; M-C no cambia).

Los datos que usan las heurísticas (``API/JSONs/moves.json``), la tabla de habilidades de las Mega
(``mega_abilities.py``) y los datos estáticos de poke-env son los de M-C. Con ``CHAMPIONS_DEX=md`` se corrigen con el
dex M-D (``champions_dex_snapshot_md.json``, PS ``7aa073fb2``):

- precisión y probabilidad de efecto secundario de los movimientos que cambió el parche de diciembre (Rock Slide 95 %
  y 20 % de retroceso, Frost Breath, Metal Sound, Screech y Steel Wing al 100 %);
- movimientos que faltan en ``moves.json`` (Order Up, Doodle): se agregan desde el dex;
- habilidad efectiva de las Mega nuevas: Heatran-Mega → Water Compaction, Tatsugiri-Mega (3 formas) → Special Order.

Los objetos nuevos ya están cubiertos por el código (Choice Band/Specs y Assault Vest en la observación y el
conversor) o los resuelve el simulador (Weakness Policy, orbes, Mirror Herb); el cálculo de daño usa damage-calc con
soporte M-D en la carpeta M-D del servidor.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

_ROOT = Path(__file__).resolve().parents[1]
MD_MEGA_ABILITIES = {
    'heatran-mega': 'watercompaction',
    'tatsugiri-curly-mega': 'specialorder',
    'tatsugiri-droopy-mega': 'specialorder',
    'tatsugiri-stretchy-mega': 'specialorder',
}


def is_md() -> bool:
    return os.environ.get('CHAMPIONS_DEX', 'mc').strip().lower() == 'md'


@lru_cache(maxsize=1)
def _md_moves() -> Dict[str, Dict[str, Any]]:
    path = _ROOT / 'API' / 'JSONs' / 'champions_dex_snapshot_md.json'
    return json.loads(path.read_text(encoding='utf-8'))['moves']


@lru_cache(maxsize=1)
def md_move_delta() -> Dict[str, Dict[str, Any]]:
    """Solo los movimientos cuya precisión o efecto secundario cambió de M-C a M-D (el resto no se toca)."""
    mc = json.loads((_ROOT / 'API' / 'JSONs' / 'champions_dex_snapshot.json').read_text(encoding='utf-8'))['moves']
    out = {}
    for mid, d in _md_moves().items():
        c = mc.get(mid) or {}
        if c.get('accuracy') != d.get('accuracy') or c.get('secondaries') != d.get('secondaries'):
            out[mid] = d
    return out


def _acc(v):
    return True if v in (True, 101) else v


def patch_moves_json(moves: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Corrige en sitio un diccionario con el formato de ``moves.json`` (solo con ``CHAMPIONS_DEX=md``)."""
    if not is_md() or not isinstance(moves, dict):
        return moves
    for mid, d in _md_moves().items():
        if mid not in moves and not d.get('isNonstandard'):
            pass
        elif mid not in md_move_delta():
            continue
        e = moves.get(mid)
        if e is None:
            moves[mid] = {'name': d['name'], 'type': d['type'], 'category': d['category'],
                          'basePower': d['basePower'], 'accuracy': _acc(d['accuracy']), 'priority': d['priority'],
                          'target': d['target'], 'flags': {f: 1 for f in d.get('flags') or []},
                          **({'secondary': {'chance': d['secondaries'][0]['chance'],
                                            **{k: v for k, v in d['secondaries'][0].items()
                                               if k != 'chance' and v is not None}}}
                             if d.get('secondaries') else {})}
            continue
        acc = _acc(d['accuracy'])
        if e.get('accuracy') not in (acc,) and isinstance(acc, (int, bool)):
            e['accuracy'] = acc
        sec = e.get('secondary')
        if isinstance(sec, dict) and d.get('secondaries'):
            ch = d['secondaries'][0].get('chance')
            if ch and sec.get('chance') != ch:
                sec['chance'] = ch
    return moves


def mega_ability(key: str, default: str) -> str:
    """Habilidad de una forma Mega con la corrección M-D (``key`` canónico, p. ej. ``heatran-mega``)."""
    if is_md() and key in MD_MEGA_ABILITIES:
        return MD_MEGA_ABILITIES[key]
    return default


_PE_PATCHED = False


def patch_pokeenv() -> int:
    """Corrige los datos estáticos de movimientos de poke-env (gen 9) en este proceso. Devuelve cuántos cambió."""
    global _PE_PATCHED
    if not is_md() or _PE_PATCHED:
        return 0
    from poke_env.data import GenData
    moves = GenData.from_gen(9).moves
    n = 0
    for mid, d in md_move_delta().items():
        e = moves.get(mid)
        if e is None:
            continue
        acc = _acc(d['accuracy'])
        if e.get('accuracy') != acc:
            e['accuracy'] = acc
            n += 1
        sec = e.get('secondary')
        if isinstance(sec, dict) and d.get('secondaries'):
            ch = d['secondaries'][0].get('chance')
            if ch and sec.get('chance') != ch:
                sec['chance'] = ch
                n += 1
    _PE_PATCHED = True
    return n
