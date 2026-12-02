"""Brecha por arquetipo (diagnóstico, 02-12-2026): ¿los agentes RL pierden contra clima / Trick Room también contra los
baselines, o solo contra personas?

Para cada archivo de ``policy_diag`` (``--context``) clasifica el equipo rival por su plan principal
(``foe_pool._plan_class``: sin plan, clima, trick_room, tailwind, terreno) y reporta, por agente, rival y clase:
- tasa de victorias del agente;
- **ejecución del plan por el rival**: % de partidas en que el rival activó el clima / Trick Room / Tailwind / terreno
  de su plan (desde los eventos ``rival`` de ``context_diag``).

Si contra los baselines el agente gana parejo en todas las clases y el rival casi no activa su plan, el problema es
que el agente nunca enfrentó un plan bien ejecutado (brecha simulación → personas), no el agente en sí.

    python scripts/analysis/archetype_gap.py <salida.md> <etiqueta>=<glob> [<etiqueta>=<glob> ...]
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
PLAN_EVENT = {'clima': 'clima_activado', 'trick_room': 'trick_room_activado', 'tailwind': 'tailwind_activado',
              'terreno': 'campo_activado'}
FOE_NAMES = {'random': 'random', 'greedy_solo': 'solo', 'greedy_joint': 'joint', 'expectimax_bayesian': 'expectimax',
             'greedy_joint_arq3': 'nivel 3', 'greedy_joint_arq4': 'nivel 4'}


def class_index() -> Dict[str, str]:
    from showdown.inference_sim.team_factory import active_teams
    from showdown.inference_sim.team_split import team_key
    from showdown.rl.foe_pool import _plan_class
    return {team_key(t): _plan_class(t) for t in active_teams('all')}


def collect(paths: List[str], cls_of: Dict[str, str]) -> Dict[Tuple[str, str], List[Tuple[int, int]]]:
    """{(rival, clase): [(ganó, el rival activó su plan)]}."""
    out: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for p in paths:
        try:
            d = json.loads(Path(p).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        for g in d.get('partidas') or []:
            c = cls_of.get(str(g.get('equipo') or ''), '?')
            ev = (g.get('eventos') or {}).get('rival') or {}
            act = int(ev.get(PLAN_EVENT.get(c, ''), 0) > 0) if c in PLAN_EVENT else 0
            out[(g.get('rival', '?'), c)].append((int(g.get('res') == 'win'), act))
    return out


def table(label: str, data) -> List[str]:
    foes = sorted({f for f, _c in data}, key=lambda f: list(FOE_NAMES).index(f) if f in FOE_NAMES else 99)
    L = [f'### {label}', '', '| Rival | ' + ' | '.join(CLASSES) + ' |', '|---|' + '---|' * len(CLASSES)]
    for f in foes:
        cells = []
        for c in CLASSES:
            xs = data.get((f, c)) or []
            if not xs:
                cells.append('—')
                continue
            w = 100 * sum(a for a, _b in xs) / len(xs)
            ex = f' · plan {100 * sum(b for _a, b in xs) / len(xs):.0f} %' if c in PLAN_EVENT else ''
            cells.append(f'{w:.0f} % (n={len(xs)}){ex}')
        L.append(f'| {FOE_NAMES.get(f, f)} | ' + ' | '.join(cells) + ' |')
    return L + ['']


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    cls_of = class_index()
    L = ['# Brecha por arquetipo: victorias del agente por clase del equipo rival', '',
         'Cada celda: % de victorias del agente (n partidas) · % de partidas en que el rival activó su plan.', '']
    for spec in argv[1:]:
        label, pat = spec.split('=', 1)
        L += table(label, collect(sorted(glob.glob(pat)), cls_of))
    txt = '\n'.join(L) + '\n'
    out.write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
