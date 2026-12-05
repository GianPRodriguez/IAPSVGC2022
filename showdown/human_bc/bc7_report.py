"""Informe de BC7 (protocolo §4.39): parte P (vista previa `pv7`) y parte O (BC6T / BC6P frente a BC5).

Lee de ``<root>``:
- ``diag/{n2a,n2b,desc}_ppo_<brazo>_s<k>[_<clase>].json`` con brazos BC5, BC5pv7, BC6T, BC6P;
- ``replays/replays_ppo_<brazo>_s<k>_<clase>.jsonl`` (BC5 de §5.38, BC6T, BC6P) para B3.

Escribe ``bc7.md`` y ``bc7.json``.  ``python -m showdown.human_bc.bc7_report <root>``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc.level2_report import ALPHA, MARGIN, NI_FOES, mcnemar_better, paired_lower

SEEDS = (0, 1, 2)
CLASSES = ('clima', 'trick_room', 'tailwind')
UNSEEN = ('mcts_h', 'human_bc')
L4 = 'greedy_joint_arq4'
BASE = 'BC5'
PV7 = 'BC5pv7'
O_ARMS = ('BC6T', 'BC6P')
STALL_CLASSES = ('trick_room', 'tailwind')


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def win_pairs(diag: Path, prefix: str, a: str, b: str, foes, classes=CLASSES, seeds=SEEDS) -> List[Tuple[int, int]]:
    out = []
    for s in seeds:
        for c in classes:
            suf = f'_{c}' if c else ''
            ga = {(g.get('rival'), int(g.get('g', -1))): int(g.get('res') == 'win')
                  for g in (_load(diag / f'{prefix}_ppo_{a}_s{s}{suf}.json') or {}).get('partidas') or []}
            gb = {(g.get('rival'), int(g.get('g', -1))): int(g.get('res') == 'win')
                  for g in (_load(diag / f'{prefix}_ppo_{b}_s{s}{suf}.json') or {}).get('partidas') or []}
            out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in foes]
    return out


def part_p(root: Path) -> dict:
    diag = root / 'diag'
    n2a = mcnemar_better(win_pairs(diag, 'n2a', BASE, PV7, UNSEEN))
    n2b = paired_lower(win_pairs(diag, 'n2b', BASE, PV7, NI_FOES, classes=('',)))
    unseen, ru = AB.boot_effect(win_pairs(diag, 'n2a', BASE, PV7, UNSEEN), seed=0)
    l4, rl = AB.boot_effect(win_pairs(diag, 'desc', BASE, PV7, (L4,)), seed=1)
    inter = {'diff': l4['diff'] - unseen['diff'], 'lo': float('nan'), 'hi': float('nan')}
    if ru and rl:
        d = sorted(x - y for x, y in zip(rl, ru))
        inter.update(lo=d[int(0.025 * AB.N_BOOT)], hi=d[int(0.975 * AB.N_BOOT) - 1])
    por_clase = {c: mcnemar_better(win_pairs(diag, 'n2a', BASE, PV7, UNSEEN, (c,))) for c in CLASSES}
    ok = bool(n2a['pares'] and n2a['p'] < ALPHA and n2b['pares'] and n2b['cota'] > MARGIN)
    return {'N2a': n2a, 'N2b': n2b, 'no_vistos': unseen, 'nivel_4': l4, 'interaccion': inter,
            'sobreajuste': bool(inter['lo'] == inter['lo'] and inter['lo'] > 0), 'por_clase': por_clase, 'mejora': ok}


def _stall(root: Path, arm: str) -> dict:
    pairs = []
    for s in SEEDS:
        for c in STALL_CLASSES:
            a = AB.replay_metrics(root / 'replays' / f'replays_ppo_{BASE}_s{s}_{c}.jsonl', c)
            b = AB.replay_metrics(root / 'replays' / f'replays_ppo_{arm}_s{s}_{c}.jsonl', c)
            pairs += [(a[k], b[k]) for k in sorted(set(a) & set(b), key=str) if k[0] in UNSEEN]
    return {'B3': AB.boot_ratio_diff(pairs, 'protect_plan_activo', 'acciones_plan_activo'),
            'B2': AB.boot_ratio_diff(pairs, 'dano_a_los_demas', None)}


def part_o(root: Path) -> dict:
    diag = root / 'diag'
    res = {}
    for arm in O_ARMS:
        pr = win_pairs(diag, 'n2a', BASE, arm, UNSEEN)
        eff, _ = AB.boot_effect(pr)
        mc = mcnemar_better(pr)
        n2b = paired_lower(win_pairs(diag, 'n2b', BASE, arm, NI_FOES, classes=('',)))
        st = _stall(root, arm)
        res[arm] = {'N2a': mc, 'efecto': eff, 'N2b': n2b, **st,
                    'por_clase': {c: AB.boot_effect(win_pairs(diag, 'n2a', BASE, arm, UNSEEN, (c,)))[0]
                                  for c in CLASSES},
                    'resta': bool(eff['n'] and eff['hi'] < 0),
                    'mejora': bool(mc['pares'] and mc['p'] < ALPHA and n2b['pares'] and n2b['cota'] > MARGIN),
                    'espera_con_protect': bool(st['B3']['n'] and st['B3']['lo'] > 0)}
    return res


def build(root: Path) -> Tuple[str, dict]:
    p, o = part_p(root), part_o(root)
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    L = ['# BC7 (protocolo §4.39)', '', '## Parte P: vista previa `pv7` (BC5 con `pv7` frente a BC5 con la v2.1b)', '',
         '| Indicador | Pares | v2.1b | `pv7` | Diferencia | Prueba | Cumple |', '|---|---|---|---|---|---|---|']
    a, b = p['N2a'], p['N2b']
    L.append(f"| N2a, no vistos | {a['pares']} | {pc(a['wr_c5'])} | {pc(a['wr_bc5'])} | "
             f"{f1(a['wr_bc5'] - a['wr_c5'])} pts | McNemar b/c = {a['b']}/{a['c']}, p = {a['p']:.4f} | "
             f"{mk(a['pares'] and a['p'] < ALPHA)} |")
    L.append(f"| N2b, sin retroceso | {b['pares']} | {pc(b.get('wr_c5', float('nan')))} | "
             f"{pc(b.get('wr_bc5', float('nan')))} | {f1(b['diff'])} pts | cota {f1(b['cota'])} > −1,5 | "
             f"{mk(b['pares'] and b['cota'] > MARGIN)} |")
    i = p['interaccion']
    L += ['', f"**`pv7` mejora (regla P):** {'sí' if p['mejora'] else 'no'}", '',
          '| Rivales | Efecto de `pv7` | IC 95 % |', '|---|---|---|',
          f"| no vistos | {f1(p['no_vistos']['diff'])} | [{f1(p['no_vistos']['lo'])}, {f1(p['no_vistos']['hi'])}] |",
          f"| nivel 4 | {f1(p['nivel_4']['diff'])} | [{f1(p['nivel_4']['lo'])}, {f1(p['nivel_4']['hi'])}] |",
          f"| interacción | {f1(i['diff'])} | [{f1(i['lo'])}, {f1(i['hi'])}] |", '',
          f"Sobreajuste (interacción > 0): {'sí' if p['sobreajuste'] else 'no'}. Por clase (N2a): " +
          '; '.join(f"{c} {pc(v['wr_c5'])} → {pc(v['wr_bc5'])}" for c, v in p['por_clase'].items()) + '.', '',
          '## Parte O: componentes de la observación (frente a BC5, vista previa v2.1b)', '',
          '| Brazo | N2a BC5 → brazo | Efecto (IC 95 %) | McNemar p | N2b cota | B3 Protect con plan activo (TR + TW) | '
          'B2 daño a los demás | Resta | Mejora | Espera con Protect |', '|---|---|---|---|---|---|---|---|---|---|']
    for arm, r in o.items():
        e, m, n, b3, b2 = r['efecto'], r['N2a'], r['N2b'], r['B3'], r['B2']
        L.append(f"| {arm} | {pc(m['wr_c5'])} → {pc(m['wr_bc5'])} | {f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}] | "
                 f"{m['p']:.4f} | {f1(n['cota'])} | {100 * b3['a']:.1f} → {100 * b3['b']:.1f} % "
                 f"[{f1(100 * b3['lo'])}, {f1(100 * b3['hi'])}] | {b2['a']:.1f} → {b2['b']:.1f} | "
                 f"{mk(r['resta'])} | {mk(r['mejora'])} | {mk(r['espera_con_protect'])} |")
    L += ['', '| Brazo | ' + ' | '.join(CLASSES) + ' |', '|---|---|---|---|']
    for arm, r in o.items():
        L.append(f'| {arm} | ' + ' | '.join(f"{f1(r['por_clase'][c]['diff'])}" for c in CLASSES) + ' |')
    return '\n'.join(L) + '\n', {'P': p, 'O': o}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc7.md').write_text(txt, encoding='utf-8')
    (root / 'bc7.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
