"""Informe de §4.64: G 8 con la red de F como prior de la raíz (``GN``) frente a G 8 (``GS``).

Lee ``<root>/series/<brazo>_s<semilla>.jsonl`` (``ROBUST_SERIES_JSONL``); sufijo 3 = contra greedy_joint nivel 3, 0 = contra
el joint normal. Los pares son la misma semilla, dirección y equipos.

- **R-GN1 (mejora):** GN3 > GS3 en series, McNemar de un lado, p < 0,05.
- **R-GN2 (sin retroceso):** GN0 no inferior a GS0, margen 1,5 pts, p < 0,05.
- **Adopción:** las dos (por eso no hace falta corregir por dos pruebas).

``python -m showdown.rl.mcts_puct.net_report <root>``           → ``g_net.md`` / ``g_net.json``
``python -m showdown.rl.mcts_puct.net_report peso <root> 0.25 0.5 0.75`` → peso elegido en ``val`` (stdout)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

from scripts.server.gh_plan_stats import MARGIN, load, paired, rate

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')


def pick_weight(root: Path, weights) -> Tuple[str, dict]:
    """Más series ganadas en el piloto, solo con las series que jugaron todos los pesos; en empate, el más chico."""
    runs = {w: load(str(root / 'piloto'), f'W{w}') for w in weights}
    keys = set.intersection(*(set(r) for r in runs.values()))
    if not keys:
        raise ValueError('piloto sin series en común')
    r = {w: sum(x[k][0] for k in keys) / len(keys) for w, x in runs.items()}
    return max(sorted(weights, key=float), key=lambda w: r[w]), {**r, 'series': len(keys)}


def build(root: Path, cls: Optional[Callable[[str], str]] = None) -> Tuple[str, dict]:
    if cls is None:
        from scripts.server.gh_md_stats import md_classes
        cls = md_classes()
    d = str(root / 'series')
    x = {a: load(d, a) for a in ('GS3', 'GN3', 'GS0', 'GN0')}
    r1, r2 = paired(x['GN3'], x['GS3']), paired(x['GN0'], x['GS0'], shift=-MARGIN)
    if r1 is None or r2 is None:
        raise ValueError(f'faltan series pareadas en {d}')
    a, b = bool(r1['p'] < 0.05 and r1['diff'] > 0), bool(r2['p'] < 0.05)
    data = {'R-GN1': a, 'R-GN2': b, 'adopta': a and b, 'mejora': r1, 'no_inferior': r2}
    ok = lambda v: '✅' if v else '❌'  # noqa: E731
    L = ['# G 8 guiado por la red de F (protocolo §4.64)', '', '| Brazo | Series ganadas |', '|---|---|']
    L += [f'| {k} | {rate(v)} |' for k, v in x.items()]
    L += ['', '| Regla | Diferencia (cota inferior) | p | Pares | Resultado |', '|---|---|---|---|---|']
    L += [f"| {k} | {r['diff']:+.2f} pts ({r['lo95']:+.2f}) | {r['p']:.3g} | {r['n']} | {ok(v)} |"
          for k, r, v in (('R-GN1', r1, a), ('R-GN2', r2, b))]
    L += ['', '| Clase del equipo de G (descriptivo, nivel 3) | GN3 − GS3 | Pares |', '|---|---|---|']
    data['clase'] = {}
    for c in CLASSES:
        r = paired(x['GN3'], x['GS3'], keep=lambda t, c=c: cls(t) == c)
        if r:
            data['clase'][c] = r
            L.append(f"| {c} | {r['diff']:+.2f} pts | {r['n']} |")
    L += ['', f"Decisión: {'se adopta la red de F como prior de G' if data['adopta'] else 'G se queda en 8'}.", '']
    return '\n'.join(L), data


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[0] == 'peso':
        w, r = pick_weight(Path(a[1]), a[2:])
        print(r, file=sys.stderr)
        print(w)
        return 0
    root = Path(a[0])
    md, data = build(root)
    (root / 'g_net.md').write_text(md, encoding='utf-8')
    (root / 'g_net.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
