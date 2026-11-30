"""Preview por búsqueda de G para PPO / DDQN (diagnóstico D-search-preview, protocolo §4.23).

``RL_PREVIEW_SEARCH=1`` en el backend RL: en vez del preview congelado de la familia (v2.1b, casi colapsado), el
agente elige su formación con ``mcts_puct.search_preview.choose_formation``, el mismo de G 5.2 (S3 fase 3c,
decisión ``mean``). En las partidas 2–3 de una serie BO3, el rival queda limitado a los 4 que trajo antes (como GS,
§4.21). No cambia el combate.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

_MEMO: dict = {}


def search_preview_on() -> bool:
    return os.environ.get('RL_PREVIEW_SEARCH', '').strip().lower() in ('1', 'true', 'yes', 'on')


def order(battle, foe_brought: Optional[Sequence[str]] = None, seed: int = 0) -> str:
    """``/team abcd`` por búsqueda; si falla, ``/team 1234``."""
    from showdown.rl.mcts_puct.search_preview import SearchPreviewConfig, choose_formation
    from showdown.rl.pe_adapter import mon_from_pe
    try:
        our_src = list(getattr(battle, 'teampreview_team', None) or list(battle.team.values()))
        foe_ots = list((getattr(battle, 'opponent_team', None) or {}).values())
        foe_src = foe_ots or list(getattr(battle, 'teampreview_opponent_team', None) or [])
        ours = [mon_from_pe(m, is_active=False, own=True) for m in our_src]
        foes = [mon_from_pe(m, is_active=False, own=False) for m in foe_src]
        cfg = SearchPreviewConfig(decision='mean', phase='3c', seed=int(seed),
                                  deadline_sec=float(os.environ.get('MCTS_PREVIEW_DEADLINE', '90') or 90))
        brought = list(foe_brought) if foe_brought and len(foe_brought) == 4 else None
        key = (tuple(sorted(str(getattr(m, 'species', '')) for m in ours)),
               tuple(sorted(str(getattr(m, 'species', '')) for m in foes)), tuple(brought or ()))
        got = _MEMO.get(key)
        if got is None:
            extra = {'foe_brought': brought} if brought else {}
            got, _info = choose_formation(ours, foes, cfg, **extra)
            if len(_MEMO) > 4096:
                _MEMO.clear()
            _MEMO[key] = tuple(got)
        sel = set(got)
        for i, mon in enumerate(getattr(battle, 'teampreview_team', None) or [], start=1):
            try:
                mon._selected_in_teampreview = i in sel
            except Exception:
                pass
        return '/team ' + ''.join(str(int(i)) for i in got)
    except Exception:
        return '/team 1234'
