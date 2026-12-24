"""Informe de §4.61: F' + 1M pasos con el BC al 50 % (``bch``) frente al mosaico de siempre, BC al 25 % (``ctl``).

``<root>/s<k>/diag`` guarda las evaluaciones pareadas de cada semilla de entrenamiento (0, 1, 2), como §4.56.

- **R-FB1 (mejora):** bch > ctl en N2a ``eval_md`` (McNemar de un lado, α = 0,05, semillas juntas) y a favor en al menos
  2 de las 3 semillas.
- **R-FB2 (sin retroceso):** cota inferior pareada > −1,5 pts en N2b y en N2a ``eval``.
- **Adopción:** las dos.

``python -m showdown.rl.f_bc_report <root>`` → ``f_bc.md`` / ``f_bc.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc.level2_report import MARGIN, mcnemar_better, paired_lower
from showdown.rl.qd_ppo import ijk_corte_report as R

ARM, SEEDS = 'bch', (0, 1, 2)


def build(root: Path) -> Tuple[str, dict]:
    by_seed = [R.groups(root / f's{s}' / 'diag', ARM) for s in SEEDS]
    for s, g in zip(SEEDS, by_seed):
        if not all(g[k] for k in ('n2amd', 'n2a', 'n2b')):
            raise FileNotFoundError(f'semilla {s}: faltan evaluaciones pareadas en {root}/s{s}/diag')
    g = {k: [p for x in by_seed for p in x[k]] for k in by_seed[0]}
    for k in ('n2amd', 'n2a'):   # solo H: htr_md también es un BC y podría favorecer al brazo con más BC
        g[f'{k}|solo H'] = [p for s in SEEDS for p in R.pairs(root / f's{s}' / 'diag', k, ARM, R.CLASSES, ('mcts_h',))]
    cells = {k: R.cell(v) for k, v in g.items() if v}
    seeds = [R.cell(x['n2amd'])['diff'] for x in by_seed]
    r1 = mcnemar_better(R.wins(g['n2amd']))
    lo_b, lo_a = paired_lower(R.wins(g['n2b'])), paired_lower(R.wins(g['n2a']))
    fb1 = bool(r1['p'] < 0.05 and sum(x > 0 for x in seeds) >= 2)
    fb2 = bool(lo_b['cota'] > MARGIN and lo_a['cota'] > MARGIN)
    data = {'celdas': cells, 'n2amd_por_semilla': seeds, 'mejora': r1, 'cota_n2b': lo_b, 'cota_n2a': lo_a,
            'R-FB1': fb1, 'R-FB2': fb2, 'adopta': fb1 and fb2}
    L = ["# F' con el BC al 50 % frente al 25 % (protocolo §4.61)", '',
         '| Grupo | Pares | BC 25 % | BC 50 % | Diferencia (IC 95 %) |', '|---|---|---|---|---|']
    L += [f"| {k} | {v['n']} | {v['control']:.1f} % | {v['qd']:.1f} % | {v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] |"
          for k, v in cells.items()]
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L += ['', '| Regla | Indicador | Resultado |', '|---|---|---|',
          f"| R-FB1 | p = {r1['p']:.4f}; por semilla {', '.join(f'{x:+.1f}' for x in seeds)} | {ok(fb1)} |",
          f"| R-FB2 | cota N2b {lo_b['cota']:+.1f}, N2a {lo_a['cota']:+.1f} (> {MARGIN}) | {ok(fb2)} |", '',
          f"Decisión: {'se adopta el mosaico con BC al 50 %' if data['adopta'] else 'no se adopta'}.", '']
    return '\n'.join(L), data


def main(argv=None) -> int:
    root = Path((sys.argv[1:] if argv is None else argv)[0])
    md, data = build(root)
    (root / 'f_bc.md').write_text(md, encoding='utf-8')
    (root / 'f_bc.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
