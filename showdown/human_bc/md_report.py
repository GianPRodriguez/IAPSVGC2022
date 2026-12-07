"""Informe de la línea Reg M-D (protocolo §4.46): C5 frente a la receta BC en M-D con el pool v2. Solo PPO.

Brazos (nombre en ``diag``), 6 corridas (semillas 0, 1, 2, 10, 11, 12), mismas partidas para todos (semilla
29000 + 1000·índice), así que los pares se arman entre brazos de la misma corrida:
- ``C5MD``: receta C5 (sin BC) entrenada en M-D;
- ``BCMD``: receta BC (BC6TR, o BC6TRS si BC12 lo confirmó) entrenada en M-D con el BC M-D como compañero;
- ``BC6TRmc``: los checkpoints BC6TR de M-C (BC10) evaluados en M-D sin reentrenar (referencia de transferencia).

Reglas: **R-MD1** C5MD → BCMD, N2a de las 3 clases McNemar unilateral p < 0,05 **y** N2b con cota > −1,5 (la pregunta
del baseline 5 en M-D). Secundarias: S-MD1 N2md (solo equipos rivales M-D, p < 0,05); S-MD2 N2c cota > −1,5; S-MD3
BC6TRmc → BCMD en N2a de las 3 clases (¿reentrenar en M-D suma frente a transferir?).

``python -m showdown.human_bc.md_report <root>`` → ``md.md`` / ``md.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc.bc7_report import UNSEEN, win_pairs
from showdown.human_bc.bc12_report import SEEDS, compare
from showdown.human_bc.level2_report import ALPHA, MARGIN, mcnemar_better, paired_lower

C5, BC, MC = 'C5MD', 'BCMD', 'BC6TRmc'


def decide(bc12: Path, bc11: Path = None) -> dict:
    """Reglas condicionales de §4.46, fijadas antes de ver BC11 / BC12 y M-D.

    - Compañero BC: con apoyo al TR (``HUMAN_BC_TR_SUPPORT=1``, receta BC6TRS) solo si BC12 parte S mejora (R-S1 y R-S2);
      si no, BC6TR.
    - Vista previa M-D: con currículo de TR 0,5 solo si BC12 parte T mejora (R-T1 y R-T2); si no, 0.
    - BC11 (regla ``trtw``) no entra sola: se midió frente a BC6T, no frente a BC6TR. Se informa para el usuario.
    - Sin ``bc12.json`` legible: BC6TR y currículo 0 (desvío declarado en el registro)."""
    out = {'companero': 'BC6TR', 'tr_support': 0, 'preview_tr_curriculum': 0.0, 'bc12': 'sin informe',
           'bc11_trtw': 'sin informe'}
    try:
        r = json.loads(Path(bc12).read_text(encoding='utf-8'))
        s_ok, t_ok = bool(r['S']['mejora']), bool(r['T']['mejora'])
        out['bc12'] = f"parte S {'mejora' if s_ok else 'no mejora'}, parte T {'mejora' if t_ok else 'no mejora'}"
        if s_ok:
            out['companero'], out['tr_support'] = 'BC6TRS', 1
        if t_ok:
            out['preview_tr_curriculum'] = 0.5
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if bc11 is not None:
        try:
            r = json.loads(Path(bc11).read_text(encoding='utf-8'))
            m = r.get('mejora', r.get('BC6TW_mejora'))
            out['bc11_trtw'] = 'sin dato' if m is None else ('mejora: proponer al usuario' if m else 'no mejora')
        except (OSError, ValueError, AttributeError):
            pass
    return out


def md_only(diag: Path, a: str, b: str) -> dict:
    pr = win_pairs(diag, 'n2md', a, b, UNSEEN, ('md',), SEEDS)
    m = mcnemar_better(pr)
    return {**m, 'efecto': AB.boot_effect(pr)[0], 'cumple': bool(m['pares'] and m['p'] < ALPHA)}


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    main = compare(diag, C5, BC)
    ok1 = bool(main['tres']['cumple'] and main['N2b']['pares'] and main['N2b']['cota'] > MARGIN)
    s1 = md_only(diag, C5, BC)
    s3 = compare(diag, MC, BC)
    s3md = md_only(diag, MC, BC)
    try:
        dec = json.loads((root / 'decision.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        dec = {}
    res = {'decision': dec, 'R_MD1': {'N2a': main['tres'], 'N2b': main['N2b'], 'cumple': ok1},
           'S_MD1': s1, 'S_MD2': main['N2c'], 'S_MD3': {'N2a': s3['tres'], 'N2b': s3['N2b'], 'N2md': s3md},
           'detalle': {'C5MD_BCMD': main, 'BC6TRmc_BCMD': s3}}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    ci = lambda e: f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]"  # noqa: E731
    nan = float('nan')

    def test_row(lab, m):
        return (f"| {lab} | {m['pares']} | {pc(m['wr_c5'])} | {pc(m['wr_bc5'])} | {ci(m['efecto'])} | "
                f"b/c = {m['b']}/{m['c']}, p = {m['p']:.4f} | {mk(m['cumple'])} |")

    def bound_row(lab, m):
        return (f"| {lab} | {m['pares']} | {pc(m.get('wr_c5', nan))} | {pc(m.get('wr_bc5', nan))} | {f1(m['diff'])} | "
                f"cota {f1(m['cota'])} > −1,5 | {mk(m['pares'] and m['cota'] > MARGIN)} |")

    head = ['| Regla | Pares | A | B | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|']
    L = ['# Línea Reg M-D (protocolo §4.46): C5 frente a la receta BC en M-D, pool v2, 6 corridas', '',
         '**Configuración aplicada por las reglas condicionales:** ' +
         (', '.join(f'{k} = {v}' for k, v in dec.items()) if dec else 'sin decision.json') + '.', '',
         '## R-MD1: C5MD → BCMD (¿entrenar con el BC hace mejor a PPO ante arquetipos en M-D?)', ''] + head + [
        test_row('**R-MD1: N2a 3 clases**', main['tres']),
        bound_row('**R-MD1: N2b sin retroceso**', main['N2b']),
        test_row('S-MD1: N2md (solo rivales M-D)', s1),
        bound_row('S-MD2: N2c', main['N2c']), '',
        f"**R-MD1: {'se cumple' if ok1 else 'no se cumple'}.** Por clase: " +
        '; '.join(f'{c} {ci(e)}' for c, e in main['por_clase'].items()) + '.', '',
        '## S-MD3: BC6TRmc → BCMD (reentrenar en M-D frente a transferir los checkpoints M-C)', ''] + head + [
        test_row('N2a 3 clases', s3['tres']), bound_row('N2b', s3['N2b']), test_row('N2md (solo rivales M-D)', s3md), '',
        'Por clase: ' + '; '.join(f'{c} {ci(e)}' for c, e in s3['por_clase'].items()) + '.']
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    if argv and argv[0] == '--decide':  # --decide <bc12.json> [<bc11.json>] → JSON en stdout
        print(json.dumps(decide(Path(argv[1]), Path(argv[2]) if len(argv) > 2 else None), ensure_ascii=False))
        return 0
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'md.md').write_text(txt, encoding='utf-8')
    (root / 'md.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
