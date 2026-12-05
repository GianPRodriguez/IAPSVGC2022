"""Informe de BC8 (protocolo §4.40): Q1 (BC6T + `pv7`), Q2 (réplica concurrente de BC6T frente a C5 / BC5) y Q3
(series BO3 de BC6T). Solo PPO; todas las partidas son nuevas y de la misma corrida (semillas de partida s + 1000).

Lee ``<root>/diag/{n2a,n2b,n2c}_ppo_<brazo>_s<k>[_<clase>].json`` (brazos C5, BC5, BC6T, BC6Tpv7) y
``<root>/replays/replays_ppo_<brazo>_s<k>_<clase>.jsonl``. Escribe ``bc8.md`` y ``bc8.json``.
``python -m showdown.human_bc.bc8_report <root>``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import level2_report as L2
from showdown.human_bc.bc7_report import CLASSES, SEEDS, STALL_CLASSES, UNSEEN, win_pairs
from showdown.human_bc.level2_report import ALPHA, MARGIN, NI_FOES, mcnemar_better, paired_lower


def series_pairs(diag: Path, a: str, b: str):
    out = []
    for s in SEEDS:
        for c in CLASSES:
            ga = L2.series(L2._load(diag / f'n2c_ppo_{a}_s{s}_{c}.json'))
            gb = L2.series(L2._load(diag / f'n2c_ppo_{b}_s{s}_{c}.json'))
            out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in UNSEEN]
    return out


def compare(root: Path, a: str, b: str, stall: bool = False) -> dict:
    diag = root / 'diag'
    pr = win_pairs(diag, 'n2a', a, b, UNSEEN)
    n2a = mcnemar_better(pr)
    n2b = paired_lower(win_pairs(diag, 'n2b', a, b, NI_FOES, classes=('',)))
    eff, _ = AB.boot_effect(pr)
    out = {'N2a': n2a, 'N2b': n2b, 'efecto': eff,
           'cumple': bool(n2a['pares'] and n2a['p'] < ALPHA and n2b['pares'] and n2b['cota'] > MARGIN),
           'por_semilla': {s: mcnemar_better(win_pairs(diag, 'n2a', a, b, UNSEEN, seeds=(s,))) for s in SEEDS},
           'por_celda': {f'{f}|{c}': mcnemar_better(win_pairs(diag, 'n2a', a, b, (f,), (c,))) for f in UNSEEN
                         for c in CLASSES}}
    if stall:
        pairs = []
        for s in SEEDS:
            for c in STALL_CLASSES:
                ra = AB.replay_metrics(root / 'replays' / f'replays_ppo_{a}_s{s}_{c}.jsonl', c)
                rb = AB.replay_metrics(root / 'replays' / f'replays_ppo_{b}_s{s}_{c}.jsonl', c)
                pairs += [(ra[k], rb[k]) for k in sorted(set(ra) & set(rb), key=str) if k[0] in UNSEEN]
        out['B3'] = AB.boot_ratio_diff(pairs, 'protect_plan_activo', 'acciones_plan_activo')
        out['B2'] = AB.boot_ratio_diff(pairs, 'dano_a_los_demas', None)
    return out


def build(root: Path) -> Tuple[str, dict]:
    q1 = compare(root, 'BC6T', 'BC6Tpv7')
    q2 = compare(root, 'C5', 'BC6T', stall=True)
    q2b = compare(root, 'BC5', 'BC6T', stall=True)
    n2c = paired_lower(series_pairs(root / 'diag', 'C5', 'BC6T'))
    q3 = {'N2c': n2c, 'cumple': bool(n2c['pares'] and n2c['cota'] > MARGIN)}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    L = ['# BC8 (protocolo §4.40): solo PPO, partidas nuevas (semillas de partida s + 1000)', '',
         '| Pregunta | A → B | Pares N2a | N2a A → B | Efecto (IC 95 %) | McNemar p | N2b A → B | N2b cota | Cumple |',
         '|---|---|---|---|---|---|---|---|---|']
    for lab, (a, b), r in (('Q1: BC6T + `pv7` suma', ('BC6T', 'BC6Tpv7'), q1),
                           ('Q2: BC6T > C5 (réplica)', ('C5', 'BC6T'), q2),
                           ('Q2b: BC6T > BC5 (secundaria)', ('BC5', 'BC6T'), q2b)):
        m, n, e = r['N2a'], r['N2b'], r['efecto']
        L.append(f"| {lab} | {a} → {b} | {m['pares']} | {pc(m['wr_c5'])} → {pc(m['wr_bc5'])} | "
                 f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}] | {m['p']:.4f} | "
                 f"{pc(n.get('wr_c5', float('nan')))} → {pc(n.get('wr_bc5', float('nan')))} | {f1(n['cota'])} | "
                 f"{mk(r['cumple'])} |")
    L += ['', f"**Q3: series BO3 (N2c, C5 → BC6T):** {n2c['pares']} series, {pc(n2c.get('wr_c5', float('nan')))} → "
          f"{pc(n2c.get('wr_bc5', float('nan')))}, diferencia {f1(n2c['diff'])} pts, cota {f1(n2c['cota'])} > −1,5: "
          f"{mk(q3['cumple'])}", '',
          '## Por semilla (N2a)', '', '| Comparación | s0 | s1 | s2 |', '|---|---|---|---|']
    for lab, r in (('Q1 BC6T → BC6Tpv7', q1), ('Q2 C5 → BC6T', q2), ('Q2b BC5 → BC6T', q2b)):
        L.append(f'| {lab} | ' + ' | '.join(f"{pc(v['wr_c5'])} → {pc(v['wr_bc5'])} (p = {v['p']:.3f})"
                                         for v in r['por_semilla'].values()) + ' |')
    L += ['', '## Por rival y clase (N2a, puntos B − A)', '',
          '| Comparación | ' + ' | '.join(f'{f} {c}' for f in UNSEEN for c in CLASSES) + ' |', '|---|' + '---|' * 6]
    for lab, r in (('Q1 BC6T → BC6Tpv7', q1), ('Q2 C5 → BC6T', q2), ('Q2b BC5 → BC6T', q2b)):
        L.append(f'| {lab} | ' + ' | '.join(f1(v['wr_bc5'] - v['wr_c5']) for v in r['por_celda'].values()) + ' |')
    L += ['', '## Conducta (descriptivo; trick room + tailwind, logs de N2a)', '',
          '| Comparación | B3 Protect con plan activo | B2 daño a los demás |', '|---|---|---|']
    for lab, r in (('C5 → BC6T', q2), ('BC5 → BC6T', q2b)):
        b3, b2 = r['B3'], r['B2']
        L.append(f"| {lab} | {100 * b3['a']:.1f} → {100 * b3['b']:.1f} % [{f1(100 * b3['lo'])}, {f1(100 * b3['hi'])}] | "
                 f"{b2['a']:.0f} → {b2['b']:.0f} [{f1(b2['lo'])}, {f1(b2['hi'])}] |")
    return '\n'.join(L) + '\n', {'Q1': q1, 'Q2': q2, 'Q2b': q2b, 'Q3': q3}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc8.md').write_text(txt, encoding='utf-8')
    (root / 'bc8.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
