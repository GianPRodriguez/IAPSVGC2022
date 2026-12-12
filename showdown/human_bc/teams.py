"""Equipos humanos legales (``human_teams.json`` de la auditoría) como ``TeamMeta`` (docs/human_bc_spec.md §4).

La hoja abierta viene en formato empaquetado de Showdown (``FakeOut``, ``SitrusBerry``): los nombres se pasan a los
del dex. Los stat points no vienen en la hoja: se usa el reparto estándar del conversor (``convert.default_sp``).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_TEAMS = '~/iapsvgc_data/human_replays/audit/human_teams.json'


def _toid(x) -> str:
    return ''.join(ch for ch in str(x or '').lower() if ch.isalnum())


def dex_name(kind: str, raw: str) -> str:
    """Nombre del dex (``moves`` / ``items`` / ``abilities``) para un nombre empaquetado; si no está, el original."""
    if not raw:
        return ''
    from showdown.rl.team_preview_obs import _dex
    row = (_dex().get(kind) or {}).get(_toid(raw))
    return str(row.get('name')) if row and row.get('name') else str(raw)


def monset_from_sheet(m: dict):
    from showdown.human_bc.convert import default_sp
    from showdown.inference_sim.team_factory import MonSet
    moves = [dex_name('moves', x) for x in (m.get('moves') or [])]
    nature = m.get('nature') or 'Serious'
    return MonSet(species=str(m.get('species') or m.get('name')), item=dex_name('items', m.get('item') or ''),
                  ability=dex_name('abilities', m.get('ability') or ''), nature=nature, moves=moves,
                  sp=default_sp(str(m.get('species') or m.get('name')), nature, moves),
                  gender=str(m.get('gender') or ''))


def team_from_sheet(mons: List[dict], name: str = 'humano'):
    from showdown.inference_sim.team_factory import TeamMeta
    return TeamMeta(name=name, source_url='showdown-replay-anon', mons=[monset_from_sheet(m) for m in mons])


def teams_path() -> Path:
    return Path(os.path.expanduser(os.environ.get('HUMAN_BC_TEAMS', '').strip() or DEFAULT_TEAMS))


@lru_cache(maxsize=4)
def _load(path: str):
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    out = []
    for i, r in enumerate(rows):
        try:
            out.append((r.get('clase') or '?', team_from_sheet(r['mons'], name=f'humano_{i:04d}')))
        except Exception:  # noqa: BLE001 - especie / movimiento fuera del dex: se omite
            continue
    return out


def human_teams(path: Optional[str] = None, clase: Optional[str] = None) -> List:
    """``TeamMeta`` de los equipos humanos legales (opcionalmente solo una clase de arquetipo)."""
    p = Path(os.path.expanduser(path)) if path else teams_path()
    if not p.is_file():
        return []
    out = [t for c, t in _load(str(p)) if clase is None or c == clase]
    ex = os.environ.get('PS_TEAM_EXCLUDE_DIR', '').strip()
    if ex:  # §4.54: los equipos propios del pool común tampoco salen como equipo humano del rival
        from showdown.inference_sim.team_factory import _excluded_sigs, _sheet_sig
        bad = _excluded_sigs(ex)
        out = [t for t in out if _sheet_sig(t) not in bad]
    return out


def class_counts(path: Optional[str] = None) -> Dict[str, int]:
    p = Path(os.path.expanduser(path)) if path else teams_path()
    out: Dict[str, int] = {}
    for c, _t in (_load(str(p)) if p.is_file() else []):
        out[c] = out.get(c, 0) + 1
    return out
