"""Informe del arreglo de la Mega (protocolo §4.56, BORRADOR): F con ``obs_mega_live`` frente a su control.

Archivos (``<root>/diag``), como en ``ijk_corte_report``: ``<prefijo>_<brazo>[_<clase>].json`` de ``policy_diag`` con
brazo ``ctl`` (F del corte + los mismos pasos, sin la bandera) y ``mega`` (F del corte + los mismos pasos, con
``obs_mega_live``), misma semilla base (partidas pareadas).

Reglas (§4.56, fijadas el 16-12-2026 antes de medir):
- R-MG1 (adopción, no inferioridad): cota inferior pareada de mega − ctl > −1,5 pts en N2a (`eval_md` y `eval` juntos) y
  en N2b.
- R-MG2 (mejora, secundaria): mega > ctl en N2a `eval_md` (McNemar de un lado, α = 0,05).
- R-MG3 (memoria de serie en Reg M-D, §4.56 ampliado): series BO3 con la memoria > las mismas series con la memoria en
  blanco (``RL_SERIES_MEMORY_BLANK=1``), pares por serie de los dos brazos juntos (McNemar de un lado, α = 0,05).
  Archivos ``ser_<brazo>_<mem|blank>_<clase>.json``.
- Descriptivo: cada clase, `descmd`, partidas 2–3 de las series.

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
SER_CLASSES = ('clima', 'trick_room', 'tailwind')


def series_results(diag: Path, arm: str, mode: str):
    """{(clase, rival, serie): (serie ganada, [resultados de las partidas 2–3])}."""
    out = {}
    for c in SER_CLASSES:
        d = R._load(diag / f'ser_{arm}_{mode}_{c}.json') or {}
        by = {}
        for g in d.get('partidas') or []:
            if 'serie' not in g:
                continue
            by.setdefault((c, str(g.get('rival')), int(g['serie'])), []).append(g)
        for k, games in by.items():
            games = sorted(games, key=lambda x: int(x.get('partida', 1)))
            w = sum(1 for x in games if x.get('res') == 'win')
            lost = sum(1 for x in games if x.get('res') == 'loss')
            if w < 2 and lost < 2:
                continue  # serie cortada
            out[k] = (int(w >= 2), [int(x.get('res') == 'win') for x in games if int(x.get('partida', 1)) > 1])
    return out


def memory_test(diag: Path) -> dict:
    pr, late_m, late_b = [], [], []
    for arm in ('ctl', ARM):
        m, b = series_results(diag, arm, 'mem'), series_results(diag, arm, 'blank')
        for k in sorted(set(m) & set(b)):
            pr.append((b[k][0], m[k][0]))
            late_m += m[k][1]
            late_b += b[k][1]
    if not pr:
        return {}
    r = mcnemar_better(pr)
    n = len(pr)
    return {'series': n, 'blanco': 100.0 * sum(x for x, _ in pr) / n, 'memoria': 100.0 * sum(y for _, y in pr) / n,
            'b': r.get('b'), 'c': r.get('c'), 'p': r.get('p'),
            'partidas_2_3': {'memoria': 100.0 * sum(late_m) / max(1, len(late_m)), 'n_memoria': len(late_m),
                             'blanco': 100.0 * sum(late_b) / max(1, len(late_b)), 'n_blanco': len(late_b)},
            'cumple': bool(r.get('p', 1.0) < 0.05)}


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
    mem = memory_test(diag)
    data = {'celdas': cells, 'cota_n2a': lo_a, 'cota_n2b': lo_b, 'mejora_n2amd': r2,
            'R-MG1': mg1, 'R-MG2': mg2, 'adopta': mg1, 'R-MG3': bool(mem.get('cumple')), 'memoria': mem}
    L += ['| Grupo | Pares | Control | Mega | Diferencia (IC 95 %) |', '|---|---|---|---|---|']
    for k, v in cells.items():
        L.append(f"| {k} | {v['n']} | {v['control']:.1f} % | {v['qd']:.1f} % | "
                 f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] |")
    L += ['', '| Regla | Indicador | Resultado |', '|---|---|---|',
          f"| R-MG1 (no inferioridad, adopción) | cota N2a {lo_a.get('cota', float('nan')):+.1f}, "
          f"cota N2b {lo_b.get('cota', float('nan')):+.1f} (> {MARGIN}) | {'✅' if mg1 else '❌'} |",
          f"| R-MG2 (mejora en `eval_md`) | b/c = {r2.get('b')}/{r2.get('c')}, p = {r2.get('p', float('nan')):.4f} "
          f"(< 0,05) | {'✅' if mg2 else '❌'} |",
          (f"| R-MG3 (memoria de serie) | series {mem['memoria']:.1f} % con memoria frente a {mem['blanco']:.1f} % en blanco "
           f"({mem['series']} pares), b/c = {mem['b']}/{mem['c']}, p = {mem['p']:.4f}; partidas 2–3: "
           f"{mem['partidas_2_3']['memoria']:.1f} % / {mem['partidas_2_3']['blanco']:.1f} % | {'✅' if mem['cumple'] else '❌'} |"
           if mem else '| R-MG3 (memoria de serie) | sin datos | — |'), '',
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
