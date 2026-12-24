"""Recuento de equipos Reg M-D por grupo del pool activo (protocolo §4.59, pool v5 solo M-D).

Con ``PS_TEAM_MD_PROB=1`` los rivales de entrenamiento salen solo de los equipos M-D de ``train``/``fit``; este
informe dice cuántos hay por grupo y por arquetipo, para ver si alcanzan.

    PS_TEAM_POOL=v3 PS_POOL_V3_DIR=... python -m showdown.rl.md_only_pool
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from typing import Callable, Dict, Iterable

GROUPS = ('train', 'val', 'eval', 'eval_md')


def count_md(groups: Dict[str, Iterable], reg_of: Callable, cls_of: Callable) -> dict:
    """Por grupo: total, M-D y clases de los M-D."""
    out = {}
    for g, teams in groups.items():
        teams = list(teams)
        md = [t for t in teams if reg_of(t) == 'md']
        out[g] = {'total': len(teams), 'md': len(md), 'clases_md': dict(sorted(Counter(cls_of(t) for t in md).items()))}
    return out


def main(argv=None) -> int:
    from showdown.inference_sim.team_factory import active_teams, team_regulation
    from showdown.rl.foe_pool import _plan_class
    groups = {}
    for g in GROUPS:
        try:
            groups[g] = active_teams(g)
        except Exception as e:  # grupo que este pool no tiene
            print(f'[md_only_pool] grupo {g}: {e}', file=sys.stderr)
    print(json.dumps(count_md(groups, team_regulation, _plan_class), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
