"""Informe de la línea Reg M-D, versión 3 (protocolo §4.48): vista previa con efectos de campo (opción 2). Solo PPO.

Intercambio de vista previa sobre los mismos checkpoints de combate BCMD de md1 (6 corridas; la corrida k usa la vista
previa de semilla k mód 10):
- ``BCMDc``: vista previa de control (receta pvMD sin efectos de campo; semilla 0 = pvMD de md1);
- ``BCMDF``: vista previa pvMDF (misma receta con ``obs_field``).

Reglas:
- **R-F1** (principal, el mecanismo del anexo a §5.44): N2a clase clima, BCMDc → BCMDF, McNemar unilateral p < 0,05;
- **R-F2** sin retroceso: N2a de las 3 clases y N2b, cota inferior de la diferencia pareada > −1,5;
- BCMDF **mejora** si R-F1 y R-F2.
Secundarias: S-F1 N2a 3 clases (p < 0,05); S-F2 N2sol (equipos que ponen sol); S-F3 N2md; S-F4 N2c (cota > −1,5).
Mecanismo (descriptivo): formación distinta y especies traídas por clase (Arcanine-H, Primarina, Gholdengo, Rillaboom).

``python -m showdown.human_bc.md3_report <root>`` → ``md3.md`` / ``md3.json``
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc.bc7_report import UNSEEN, win_pairs
from showdown.human_bc.bc12_diag import _recs, lineup, pct, win
from showdown.human_bc.bc12_report import SEEDS, compare
from showdown.human_bc.level2_report import ALPHA, MARGIN, mcnemar_better

A, B = 'BCMDc', 'BCMDF'
CLASSES = ('clima', 'trick_room', 'tailwind')
WATCH = ('arcaninehisui', 'primarina', 'gholdengo', 'rillaboom', 'raichu', 'staraptor')


def _test(diag: Path, prefix: str, classes) -> dict:
    pr = win_pairs(diag, prefix, A, B, UNSEEN, classes, SEEDS)
    m = mcnemar_better(pr)
    return {**m, 'efecto': AB.boot_effect(pr)[0], 'cumple': bool(m['pares'] and m['p'] < ALPHA)}


def mechanism(root: Path) -> dict:
    res = {}
    for c in CLASSES + ('sol',):
        same, diff = [0, 0, 0], [0, 0, 0]
        br = {A: Counter(), B: Counter()}
        n = {A: 0, B: 0}
        for s in SEEDS:
            ra, rb = _recs(root, A, s, c), _recs(root, B, s, c)
            for arm, recs in ((A, ra), (B, rb)):
                for r in recs.values():
                    br[arm].update(lineup(r)[1])
                    n[arm] += 1
            for k in set(ra) & set(rb):
                d = (str(ra[k].get('formacion')) != str(rb[k].get('formacion'))) or lineup(ra[k])[0] != lineup(rb[k])[0]
                t = diff if d else same
                t[0] += 1
                t[1] += win(ra[k])
                t[2] += win(rb[k])
        res[c] = {'misma': same, 'distinta': diff,
                  'trae': {arm: {sp: pct(br[arm][sp], n[arm]) for sp in WATCH} for arm in (A, B)}}
    return res


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    cmp = compare(diag, A, B)
    r1 = _test(diag, 'n2a', ('clima',))
    r2 = cmp['sin_retroceso']
    ok = bool(r1['cumple'] and r2['cumple'])
    s2 = _test(diag, 'n2sol', ('sol',))
    s3 = _test(diag, 'n2md', ('md',))
    mech = mechanism(root)
    res = {'R_F1': r1, 'R_F2': r2, 'mejora': ok, 'S_F1': cmp['tres'], 'S_F2': s2, 'S_F3': s3,
           'S_F4': {**cmp['N2c'], 'cumple': bool(cmp['N2c']['pares'] and cmp['N2c']['cota'] > MARGIN)},
           'por_clase': cmp['por_clase'], 'por_celda': cmp['por_celda'], 'mecanismo': mech}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda c: '✅' if c else '❌'  # noqa: E731
    ci = lambda e: f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]"  # noqa: E731

    def trow(lab, m):
        return (f"| {lab} | {m['pares']} | {pc(m['wr_c5'])} | {pc(m['wr_bc5'])} | {ci(m['efecto'])} | "
                f"b/c = {m['b']}/{m['c']}, p = {m['p']:.4f} | {mk(m['cumple'])} |")

    def brow(lab, m):
        good = bool(m['pares'] and m['cota'] > MARGIN)
        return (f"| {lab} | {m['pares']} | {pc(m.get('wr_c5', float('nan')))} | {pc(m.get('wr_bc5', float('nan')))} | "
                f"{f1(m['diff'])} | cota {f1(m['cota'])} > −1,5 | {mk(good)} |")

    L = ['# Línea Reg M-D v3 (protocolo §4.48): vista previa con efectos de campo (opción 2)', '',
         'Mismos checkpoints de combate BCMD (md1), 6 corridas; solo cambia la vista previa: control sin efectos de '
         'campo (BCMDc) frente a pvMDF (BCMDF). Pares por corrida, clase, rival y partida.', '',
         '| Regla | Pares | BCMDc | BCMDF | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
         trow('**R-F1: N2a clima**', r1),
         brow('**R-F2: N2a 3 clases sin retroceso**', r2['N2a']),
         brow('**R-F2: N2b sin retroceso**', r2['N2b']),
         trow('S-F1: N2a 3 clases', cmp['tres']),
         trow('S-F2: N2sol (equipos que ponen sol)', s2),
         trow('S-F3: N2md (solo rivales M-D)', s3),
         brow('S-F4: N2c (series)', cmp['N2c']), '',
         f"**R-F1 {'se cumple' if r1['cumple'] else 'no se cumple'}; R-F2 {'se cumple' if r2['cumple'] else 'no se cumple'}"
         f"; BCMDF {'mejora' if ok else 'no mejora'}.** Por clase: " +
         '; '.join(f'{c} {ci(e)}' for c, e in cmp['por_clase'].items()) + '.', '',
         '## Mecanismo (descriptivo)', '',
         '| Clase | Pares | % otra formación | Victoria misma (c / F) | Victoria otra (c / F) | Trae (c → F, % de partidas) |',
         '|---|---|---|---|---|---|']
    for c, m in mech.items():
        sa, di = m['misma'], m['distinta']
        n = sa[0] + di[0]
        tr = ', '.join(f"{sp} {m['trae'][A][sp]:.0f}→{m['trae'][B][sp]:.0f}" for sp in WATCH
                       if m['trae'][A][sp] == m['trae'][A][sp])
        L.append(f'| {c} | {n} | {pc(pct(di[0], n))} | {pc(pct(sa[1], sa[0]))} / {pc(pct(sa[2], sa[0]))} | '
                 f'{pc(pct(di[1], di[0]))} / {pc(pct(di[2], di[0]))} | {tr} |')
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'md3.md').write_text(txt, encoding='utf-8')
    (root / 'md3.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
