"""Informe del arreglo de la Mega (protocolo §4.56, BORRADOR): F con ``obs_mega_live`` frente a su control.

Archivos (``<root>/diag``), como en ``ijk_corte_report``: ``<prefijo>_<brazo>[_<clase>].json`` de ``policy_diag`` con
brazo ``ctl`` (F del corte + los mismos pasos, sin la bandera) y ``mega`` (F del corte + los mismos pasos, con
``obs_mega_live``), misma semilla base (partidas pareadas).

Reglas del borrador (§4.56; se fijan con el OK del usuario):
- R-MG1 (adopción, no inferioridad): cota inferior pareada de mega − ctl > −1,5 pts en N2a (`eval_md` y `eval` juntos) y
  en N2b.
- R-MG2 (mejora, secundaria): mega > ctl en N2a `eval_md` (McNemar de un lado, α = 0,05).
- Descriptivo: cada clase, `descmd`.

``python -m showdown.rl.mega_fix_report <root>`` → ``mega.md`` / ``mega.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc.level2_report import MARGIN, mcnemar_better, paired_lower
from showdown.rl.qd_ppo import ijk_corte_report as R

ARM = 'mega'


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    g = R.groups(diag, ARM)
    L = ['# Arreglo de la Mega: F con `obs_mega_live` frente a su control (protocolo §4.56)', '']
    if not any(g[k] for k in ('n2amd', 'n2a', 'n2b')):
        return '\n'.join(L + ['Sin datos.', '']), {}
    cells = {k: R.cell(v) for k, v in g.items() if v}
    n2a_all = g['n2amd'] + g['n2a']
    lo_a = paired_lower(R.wins(n2a_all)) if n2a_all else {}
    lo_b = paired_lower(R.wins(g['n2b'])) if g['n2b'] else {}
    r2 = mcnemar_better(R.wins(g['n2amd'])) if g['n2amd'] else {}
    mg1 = bool(lo_a and lo_b and lo_a.get('cota', -99) > MARGIN and lo_b.get('cota', -99) > MARGIN)
    mg2 = bool(r2 and r2.get('p', 1.0) < 0.05)
    data = {'celdas': cells, 'cota_n2a': lo_a, 'cota_n2b': lo_b, 'mejora_n2amd': r2,
            'R-MG1': mg1, 'R-MG2': mg2, 'adopta': mg1}
    L += ['| Grupo | Pares | Control | Mega | Diferencia (IC 95 %) |', '|---|---|---|---|---|']
    for k, v in cells.items():
        L.append(f"| {k} | {v['n']} | {v['control']:.1f} % | {v['qd']:.1f} % | "
                 f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] |")
    L += ['', '| Regla | Indicador | Resultado |', '|---|---|---|',
          f"| R-MG1 (no inferioridad, adopción) | cota N2a {lo_a.get('cota', float('nan')):+.1f}, "
          f"cota N2b {lo_b.get('cota', float('nan')):+.1f} (> {MARGIN}) | {'✅' if mg1 else '❌'} |",
          f"| R-MG2 (mejora en `eval_md`) | b/c = {r2.get('b')}/{r2.get('c')}, p = {r2.get('p', float('nan')):.4f} "
          f"(< 0,05) | {'✅' if mg2 else '❌'} |", '',
          f"Decisión según la regla: {'se adopta `obs_mega_live` en F' if mg1 else 'no se adopta'}.", '']
    return '\n'.join(L), data


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(args[0])
    md, data = build(root)
    (root / 'mega.md').write_text(md, encoding='utf-8')
    (root / 'mega.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    print(md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
