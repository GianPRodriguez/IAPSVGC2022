"""Informe de BC9 (protocolo §4.41): BC6T frente a C5 con más corridas de entrenamiento. Solo PPO.

Corridas: s0–s2 de BC8 (partidas de §5.40, ``<bc8>/diag``) y s10–s12 nuevas (``<bc9>/diag``; semilla de entrenamiento
k, arranque desde PPO v4 ``ppo_M_s{k-10}``).

- **Regla principal (réplica independiente):** solo las 3 corridas nuevas, partidas nuevas (N2a con 120 partidas por
  celda): N2a McNemar unilateral p < 0,05 y N2b cota inferior 95 % > −1,5 pts. N2c de las nuevas: cota > −1,5.
  La primera mirada (BC8, §5.40) ya gastó α = 0,05; por eso la agrupada no decide.
- Descriptivo: las 6 corridas agrupadas, efecto por corrida, por rival × clase, conducta B2 / B3.

``python -m showdown.human_bc.bc9_report <bc9_root> [<bc8_root>]`` → ``bc9.md`` / ``bc9.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import level2_report as L2
from showdown.human_bc.bc7_report import CLASSES, STALL_CLASSES, UNSEEN, win_pairs
from showdown.human_bc.level2_report import MARGIN, NI_FOES, mcnemar_better, paired_lower

OLD = (0, 1, 2)
NEW = (10, 11, 12)
ALPHA = 0.05
A, B = 'C5', 'BC6T'


def runs(old: Path, new: Path, which=('old', 'new')):
    out = []
    if 'old' in which:
        out.append((old / 'diag', OLD))
    if 'new' in which:
        out.append((new / 'diag', NEW))
    return out


def pooled(src, prefix, foes, classes=CLASSES) -> List[Tuple[int, int]]:
    pr = []
    for diag, seeds in src:
        pr += win_pairs(diag, prefix, A, B, foes, classes, seeds)
    return pr


def series_pairs(src) -> List[Tuple[int, int]]:
    out = []
    for diag, seeds in src:
        for s in seeds:
            for c in CLASSES:
                ga = L2.series(L2._load(diag / f'n2c_ppo_{A}_s{s}_{c}.json'))
                gb = L2.series(L2._load(diag / f'n2c_ppo_{B}_s{s}_{c}.json'))
                out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in UNSEEN]
    return out


def build(new: Path, old: Path) -> Tuple[str, dict]:
    src_all, src_new = runs(old, new), runs(old, new, ('new',))
    n2a = mcnemar_better(pooled(src_all, 'n2a', UNSEEN))
    n2b = paired_lower(pooled(src_all, 'n2b', NI_FOES, ('',)))
    n2c = paired_lower(series_pairs(src_all))
    eff, _ = AB.boot_effect(pooled(src_all, 'n2a', UNSEEN))
    new_a = mcnemar_better(pooled(src_new, 'n2a', UNSEEN))
    new_b = paired_lower(pooled(src_new, 'n2b', NI_FOES, ('',)))
    new_c = paired_lower(series_pairs(src_new))
    new_eff, _ = AB.boot_effect(pooled(src_new, 'n2a', UNSEEN))
    main_ok = bool(new_a['pares'] and new_a['p'] < ALPHA and new_b['pares'] and new_b['cota'] > MARGIN)
    per_run = {}
    for diag, seeds in src_all:
        for s in seeds:
            m = mcnemar_better(win_pairs(diag, 'n2a', A, B, UNSEEN, seeds=(s,)))
            per_run[s] = {**m, 'diff': m['wr_bc5'] - m['wr_c5'] if m['pares'] else float('nan')}
    cells = {f'{f}|{c}': mcnemar_better(pooled(src_all, 'n2a', (f,), (c,))) for f in UNSEEN for c in CLASSES}
    pairs = []
    for diag, seeds in src_new:
        root = diag.parent
        for s in seeds:
            for c in STALL_CLASSES:
                ra = AB.replay_metrics(root / 'replays' / f'replays_ppo_{A}_s{s}_{c}.jsonl', c)
                rb = AB.replay_metrics(root / 'replays' / f'replays_ppo_{B}_s{s}_{c}.jsonl', c)
                pairs += [(ra[k], rb[k]) for k in sorted(set(ra) & set(rb), key=str) if k[0] in UNSEEN]
    b3 = AB.boot_ratio_diff(pairs, 'protect_plan_activo', 'acciones_plan_activo')
    b2 = AB.boot_ratio_diff(pairs, 'dano_a_los_demas', None)
    res = {'principal': {'N2a': new_a, 'N2b': new_b, 'efecto': new_eff, 'cumple': main_ok},
           'N2c': {**new_c, 'cumple': bool(new_c['pares'] and new_c['cota'] > MARGIN)},
           'agrupada': {'N2a': n2a, 'N2b': n2b, 'N2c': n2c, 'efecto': eff},
           'por_corrida': per_run, 'corridas_a_favor': sum(1 for v in per_run.values() if v['diff'] > 0),
           'por_celda': cells, 'B3_nuevas': b3, 'B2_nuevas': b2}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    L = ['# BC9 (protocolo §4.41): BC6T frente a C5 con más corridas de entrenamiento (solo PPO)', '',
         '| Regla | Pares | C5 | BC6T | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
         f"| **Principal: N2a, corridas nuevas** | {new_a['pares']} | {pc(new_a['wr_c5'])} | {pc(new_a['wr_bc5'])} | "
         f"{f1(new_eff['diff'])} [{f1(new_eff['lo'])}, {f1(new_eff['hi'])}] | McNemar b/c = {new_a['b']}/{new_a['c']}, "
         f"p = {new_a['p']:.4f} < 0,05 | {mk(new_a['pares'] and new_a['p'] < ALPHA)} |",
         f"| **Principal: N2b, corridas nuevas** | {new_b['pares']} | {pc(new_b.get('wr_c5', float('nan')))} | "
         f"{pc(new_b.get('wr_bc5', float('nan')))} | {f1(new_b['diff'])} | cota {f1(new_b['cota'])} > −1,5 | "
         f"{mk(new_b['pares'] and new_b['cota'] > MARGIN)} |",
         f"| N2c, corridas nuevas (series) | {new_c['pares']} | {pc(new_c.get('wr_c5', float('nan')))} | "
         f"{pc(new_c.get('wr_bc5', float('nan')))} | {f1(new_c['diff'])} | cota {f1(new_c['cota'])} > −1,5 | "
         f"{mk(res['N2c']['cumple'])} |",
         f"| Descriptivo: N2a, 6 corridas | {n2a['pares']} | {pc(n2a['wr_c5'])} | {pc(n2a['wr_bc5'])} | "
         f"{f1(eff['diff'])} [{f1(eff['lo'])}, {f1(eff['hi'])}] | p = {n2a['p']:.4f} (no decide) | — |",
         f"| Descriptivo: N2b, 6 corridas | {n2b['pares']} | {pc(n2b.get('wr_c5', float('nan')))} | "
         f"{pc(n2b.get('wr_bc5', float('nan')))} | {f1(n2b['diff'])} | cota {f1(n2b['cota'])} | — |",
         f"| Descriptivo: N2c, 6 corridas | {n2c['pares']} | {pc(n2c.get('wr_c5', float('nan')))} | "
         f"{pc(n2c.get('wr_bc5', float('nan')))} | {f1(n2c['diff'])} | cota {f1(n2c['cota'])} | — |", '',
         f"**Regla principal: {'se cumple' if main_ok else 'no se cumple'}.**", '',
         '## Por corrida (N2a, C5 → BC6T)', '', '| Corrida | Arranque | C5 | BC6T | Diferencia | p |',
         '|---|---|---|---|---|---|']
    for s, v in per_run.items():
        L.append(f"| s{s} | PPO v4 s{s % 10} | {pc(v['wr_c5'])} | {pc(v['wr_bc5'])} | {f1(v['diff'])} | {v['p']:.3f} |")
    L += ['', f"Corridas con BC6T por encima: {res['corridas_a_favor']} de {len(per_run)}.", '',
          '## Por rival y clase (N2a agrupada, puntos BC6T − C5)', '',
          '| ' + ' | '.join(f'{f} {c}' for f in UNSEEN for c in CLASSES) + ' |', '|' + '---|' * 6,
          '| ' + ' | '.join(f1(v['wr_bc5'] - v['wr_c5']) for v in cells.values()) + ' |', '',
          '## Conducta en corridas nuevas (trick room + tailwind)', '',
          f"B3 Protect con plan activo: {100 * b3['a']:.1f} → {100 * b3['b']:.1f} % [{f1(100 * b3['lo'])}, "
          f"{f1(100 * b3['hi'])}]; B2 daño a los demás: {b2['a']:.0f} → {b2['b']:.0f} [{f1(b2['lo'])}, {f1(b2['hi'])}]."]
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    new = Path(argv[0]).expanduser()
    old = Path(argv[1]).expanduser() if len(argv) > 1 else new.parent / 'bc8'
    txt, res = build(new, old)
    (new / 'bc9.md').write_text(txt, encoding='utf-8')
    (new / 'bc9.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
