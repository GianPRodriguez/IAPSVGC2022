"""Elección de semilla de PPO v3 / DDQN v2 por `val` (decisión del usuario, 29-11-2026).

Igual que en PPO v2: `policy_diag` sobre `val`, 200 partidas por rival. Criterio: la media de las 3 heurísticas
(greedy_solo, greedy_joint, expectimax). Desempate: el nivel 3 (métrica secundaria fija, §2). Se informan también
random y el nivel 3. La semilla elegida es la última versión, no la final.

Uso: python scripts/analysis/l3_val_select.py <dir con val/ev_<fam>_s<k>.json> [título]  -> imprime Markdown

También sirve para PPO v4 / DDQN v3 (``v4_val_queue.sh``, mismo criterio): el título cambia y, si hay partidas
contra el nivel 4, se informa como columna descriptiva (no entra en el criterio).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

FAMS = ('ppo', 'ddqn')
SEEDS = (0, 1, 2)
HEUR = ('greedy_solo', 'greedy_joint', 'expectimax_bayesian')
L3 = 'greedy_joint_arq3'
L4 = 'greedy_joint_arq4'


def rate(res: dict, foes: Sequence[str]) -> Optional[float]:
    w = n = 0
    for f in foes:
        r = res.get(f)
        if not r:
            return None
        w += r.get('win', 0)
        n += sum(r.values())
    return 100.0 * w / n if n else None


def load(d: Path, fam: str, k: int) -> Optional[dict]:
    p = d / f'ev_{fam}_s{k}.json'
    try:
        return json.loads(p.read_text(encoding='utf-8')).get('resultados') or {}
    except (OSError, ValueError):
        return None


def choose(rows: Dict[int, Dict[str, Optional[float]]]) -> Optional[int]:
    ok = {k: r for k, r in rows.items() if r['heur'] is not None}
    if not ok:
        return None
    return max(ok, key=lambda k: (ok[k]['heur'], ok[k]['l3'] if ok[k]['l3'] is not None else -1, -k))


def build(d: Path, title: str = 'PPO v3 / DDQN v2') -> str:
    has_l4 = any((load(d, fam, k) or {}).get(L4) for fam in FAMS for k in SEEDS)
    out = [f'# Elección de semilla de {title} por `val`', '',
           'Criterio: media de las 3 heurísticas en `val` (200 partidas por rival); desempate por el nivel 3.'
           + (' El nivel 4 es descriptivo.' if has_l4 else ''), '',
           '| Familia | Semilla | 3 heurísticas | nivel 3 | random | ' + ('nivel 4 | ' if has_l4 else '') + 'Elegida |',
           '|---|---|---|---|---|' + ('---|' if has_l4 else '') + '---|']
    picks = {}
    for fam in FAMS:
        rows = {}
        for k in SEEDS:
            res = load(d, fam, k)
            rows[k] = {'heur': rate(res, HEUR) if res is not None else None,
                       'l3': rate(res, (L3,)) if res is not None else None,
                       'rnd': rate(res, ('random',)) if res is not None else None,
                       'l4': rate(res, (L4,)) if res is not None and res.get(L4) else None}
        picks[fam] = choose(rows)
        for k, r in rows.items():
            f = lambda v: 'sin datos' if v is None else f'{v:.1f} %'
            out.append(f"| {fam} | s{k} | {f(r['heur'])} | {f(r['l3'])} | {f(r['rnd'])} | "
                       + (f"{f(r['l4'])} | " if has_l4 else '') + f"{'**sí**' if picks[fam] == k else ''} |")
    out.append('')
    for fam in FAMS:
        out.append(f'Elegida {fam}: ' + ('sin datos' if picks[fam] is None else f's{picks[fam]}'))
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    print(build(Path(sys.argv[1]), *(sys.argv[2:3])))
