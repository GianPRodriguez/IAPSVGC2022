"""Informe de la línea Reg M-D, versión 2 (protocolo §4.47): BCMDW (receta de la línea M-D + regla ``trtw`` en el
compañero BC) frente a BCMD. Solo PPO.

Mismo diseño y mismas reglas que BC11 (§4.43), aplicadas a los brazos M-D (``bc11_report.build`` con otros nombres):
- R-MW1 (Holm sobre 2 pruebas), clase tailwind BCMD → BCMDW: a) N2a (H 2.3 + ``htr_md``), b) contra ``htw_md``;
- R-MW2 sin retroceso (N2a 3 clases y N2b, cota > −1,5); BCMDW mejora si R-MW1 y R-MW2;
- R-MW3 C5MD → BCMDW (N2a 3 clases p < 0,05 y N2b cota > −1,5);
- secundarias propias de v2: trick room sin retroceso (BCMD → BCMDW, cota > −1,5: la regla nueva no debe deshacer lo
  del currículo de TR) y N2md (solo rivales M-D, p < 0,05).

``python -m showdown.human_bc.md2_report <root>`` → ``md2.md`` / ``md2.json``
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import bc11_report as R
from showdown.human_bc.bc7_report import UNSEEN, win_pairs
from showdown.human_bc.level2_report import ALPHA, MARGIN, mcnemar_better, paired_lower

C, A, B = 'C5MD', 'BCMD', 'BCMDW'
_RENAME = [(r'\bBC6TW\b', B), (r'\bBC6T\b', A), (r'\bC5\b', C), ('htw_arq', 'htw_md'), ('htr_arq', 'htr_md'),
           ('R-W', 'R-MW'), (r'BC11 \(protocolo §4\.43\)', 'Línea M-D v2 (protocolo §4.47)'),
           ('compañero BC con regla de tailwind', 'receta M-D + regla de tailwind')]


def _rename(txt: str) -> str:
    for a, b in _RENAME:
        txt = re.sub(a, b, txt)
    return txt


def build(root: Path) -> Tuple[str, dict]:
    old = (R.C, R.A, R.B)
    R.C, R.A, R.B = C, A, B
    try:
        txt, res = R.build(root)
    finally:
        R.C, R.A, R.B = old
    diag = root / 'diag'
    tr = paired_lower(win_pairs(diag, 'n2a', A, B, UNSEEN, ('trick_room',), R.SEEDS))
    md_pr = win_pairs(diag, 'n2md', A, B, UNSEEN, ('md',), R.SEEDS)
    md_m = mcnemar_better(md_pr)
    res['S_TR_sin_retroceso'] = {**tr, 'cumple': bool(tr['pares'] and tr['cota'] > MARGIN)}
    res['S_N2md'] = {**md_m, 'efecto': AB.boot_effect(md_pr)[0], 'cumple': bool(md_m['pares'] and md_m['p'] < ALPHA)}
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    e = res['S_N2md']['efecto']
    extra = ['', '## Secundarias de la versión 2', '',
             '| Indicador | Pares | Diferencia | Prueba | Cumple |', '|---|---|---|---|---|',
             f"| Trick room sin retroceso (BCMD → BCMDW) | {tr['pares']} | {f1(tr['diff'])} | cota {f1(tr['cota'])} > −1,5 | "
             f"{mk(res['S_TR_sin_retroceso']['cumple'])} |",
             f"| N2md, solo rivales M-D (BCMD → BCMDW) | {md_m['pares']} | {f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}] | "
             f"b/c = {md_m['b']}/{md_m['c']}, p = {md_m['p']:.4f} | {mk(res['S_N2md']['cumple'])} |"]
    return _rename(txt) + '\n'.join(extra) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'md2.md').write_text(txt, encoding='utf-8')
    (root / 'md2.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
