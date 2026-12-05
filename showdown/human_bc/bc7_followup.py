"""Análisis A1–A3 tras BC7 (§5.39), previo al pre-registro §4.40. Descriptivo, no confirmatorio.

- A1: por qué BC6T s2 no mejora (efecto por semilla, conducta B2 / B3 por semilla, curva de validación).
- A2: formaciones de `pv7` en trick room y su victoria por rival (frente a la v2.1b).
- A3: BC6T en trick room contra `htr_arq`: qué separa victorias de derrotas.

``python -m showdown.human_bc.bc7_followup <bc7_root> [<bc_nivel2_root>]`` → ``<bc7_root>/a123.md``
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import bc7_report as R
from showdown.human_bc.level2_report import mcnemar_better

VAL = re.compile(r'validación paso (\d+): media=([0-9.]+)')
METRICS = ('ataques_temprano_al_que_pone', 'ataques_temprano', 'dano_al_que_pone', 'dano_a_los_demas',
           'protect_plan_activo', 'acciones_plan_activo', 'turnos_plan_activo', 'turnos', 'ko_temprano')


def _games(p: Path):
    return (R._load(p) or {}).get('partidas') or []


def val_curve(txt: Path):
    try:
        return [(int(a), float(b)) for a, b in VAL.findall(txt.read_text(encoding='utf-8', errors='replace'))]
    except OSError:
        return []


def a1(root: Path, l2: Path):
    L = ['## A1: BC6T por semilla', '',
         '| Semilla | N2a BC5 → BC6T | p | N2b BC5 → BC6T | B3 TR+TW (BC5 → BC6T) | B2 TR+TW | Validación BC5 | Validación BC6T |',
         '|---|---|---|---|---|---|---|---|']
    diag = root / 'diag'
    for s in R.SEEDS:
        m = mcnemar_better(R.win_pairs(diag, 'n2a', 'BC5', 'BC6T', R.UNSEEN, seeds=(s,)))
        nb = R.win_pairs(diag, 'n2b', 'BC5', 'BC6T', ('greedy_solo', 'greedy_joint', 'greedy_joint_arq3',
                                                     'expectimax_bayesian'), classes=('',), seeds=(s,))
        pairs = []
        for c in R.STALL_CLASSES:
            a = AB.replay_metrics(root / 'replays' / f'replays_ppo_BC5_s{s}_{c}.jsonl', c)
            b = AB.replay_metrics(root / 'replays' / f'replays_ppo_BC6T_s{s}_{c}.jsonl', c)
            pairs += [(a[k], b[k]) for k in sorted(set(a) & set(b), key=str)]
        b3 = AB.boot_ratio_diff(pairs, 'protect_plan_activo', 'acciones_plan_activo')
        b2 = AB.boot_ratio_diff(pairs, 'dano_a_los_demas', None)
        vb = val_curve(l2 / f'ppo_BC5_s{s}.txt')
        vt = val_curve(root / f'ppo_BC6T_s{s}.txt')
        fmt = lambda v: ' / '.join(f'{x:.3f}' for _, x in v) or '—'  # noqa: E731
        nbx = (100 * sum(x for x, _ in nb) / len(nb), 100 * sum(y for _, y in nb) / len(nb)) if nb else (0, 0)
        L.append(f"| s{s} | {m['wr_c5']:.1f} → {m['wr_bc5']:.1f} % | {m['p']:.3f} | {nbx[0]:.1f} → {nbx[1]:.1f} % | "
                 f"{100 * b3['a']:.1f} → {100 * b3['b']:.1f} % | {b2['a']:.0f} → {b2['b']:.0f} | {fmt(vb)} | {fmt(vt)} |")
    L += ['', 'Por semilla, rival y clase (N2a, BC5 → BC6T):', '', '| Semilla | Rival | Clima | Trick room | Tailwind |',
          '|---|---|---|---|---|']
    for s in R.SEEDS:
        for f in R.UNSEEN:
            cells = []
            for c in R.CLASSES:
                m = mcnemar_better(R.win_pairs(diag, 'n2a', 'BC5', 'BC6T', (f,), (c,), seeds=(s,)))
                cells.append(f"{m['wr_c5']:.0f} → {m['wr_bc5']:.0f}")
            L.append(f'| s{s} | {f} | ' + ' | '.join(cells) + ' |')
    return L


def a2(root: Path):
    diag = root / 'diag'
    L = ['', '## A2: formaciones de `pv7` en trick room', '']
    rows = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # arm -> (foe, form) -> [wins, n]
    changed, tot = Counter(), Counter()
    tr_on = defaultdict(lambda: [0, 0])
    for s in R.SEEDS:
        ga = {(g['rival'], g['g']): g for g in _games(diag / f'n2a_ppo_BC5_s{s}_trick_room.json')}
        gb = {(g['rival'], g['g']): g for g in _games(diag / f'n2a_ppo_BC5pv7_s{s}_trick_room.json')}
        for arm, gs in (('v2.1b', ga), ('pv7', gb)):
            for (f, _), g in gs.items():
                r = rows[arm][(f, g.get('formacion'))]
                r[0] += g.get('res') == 'win'
                r[1] += 1
                ev = ((g.get('eventos') or {}).get('rival') or {})
                tr_on[(arm, f)][0] += int(ev.get('trick_room_activado', 0) > 0)
                tr_on[(arm, f)][1] += 1
        for k in set(ga) & set(gb):
            tot[k[0]] += 1
            changed[k[0]] += ga[k].get('formacion') != gb[k].get('formacion')
    L += ['| Rival | Pares con otra formación | TR activado por el rival (v2.1b → `pv7`) |', '|---|---|---|']
    for f in R.UNSEEN:
        a, b = tr_on[('v2.1b', f)], tr_on[('pv7', f)]
        L.append(f"| {f} | {100 * changed[f] / max(1, tot[f]):.0f} % | "
                 f"{100 * a[0] / max(1, a[1]):.0f} → {100 * b[0] / max(1, b[1]):.0f} % |")
    for f in R.UNSEEN:
        L += ['', f'Formaciones más usadas contra {f} (victoria, partidas):', '',
              '| Vista previa | Formación | Partidas | Victoria |', '|---|---|---|---|']
        for arm in ('v2.1b', 'pv7'):
            top = sorted(((k[1], v) for k, v in rows[arm].items() if k[0] == f), key=lambda x: -x[1][1])[:4]
            for form, (w, n) in top:
                L.append(f'| {arm} | {form} | {n} | {100 * w / n:.0f} % |')
    return L


def a3(root: Path):
    L = ['', '## A3: BC6T en trick room, por rival (logs de N2a)', '']
    agg = defaultdict(lambda: defaultdict(list))
    for s in R.SEEDS:
        for arm in ('BC5', 'BC6T'):
            rm = AB.replay_metrics(root / 'replays' / f'replays_ppo_{arm}_s{s}_trick_room.jsonl', 'trick_room')
            for k, m in rm.items():
                # del propio log: los logs de BC5 son de la repetición de §5.38, no de los diag de §5.35
                m = dict(m, tr_activado=int(m.get('turnos_plan_activo', 0) > 0))
                agg[(arm, k[0])]['todas'].append(m)
                agg[(arm, k[0])]['gana' if m['win'] else 'pierde'].append(m)
                agg[(arm, k[0])]['tr_on' if m['tr_activado'] else 'tr_off'].append(m)
    cols = ('win', 'tr_activado') + METRICS
    L += ['| Brazo | Rival | Grupo | n | ' + ' | '.join(cols) + ' |', '|' + '---|' * (4 + len(cols))]
    for f in R.UNSEEN:
        for arm in ('BC5', 'BC6T'):
            for grp in ('todas', 'gana', 'pierde', 'tr_on', 'tr_off'):
                ms = agg[(arm, f)][grp]
                if not ms:
                    continue
                vals = [sum(m.get(c, 0) for m in ms) / len(ms) for c in cols]
                L.append(f'| {arm} | {f} | {grp} | {len(ms)} | ' + ' | '.join(f'{v:.2f}' for v in vals) + ' |')
    return L


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    l2 = Path(argv[1]).expanduser() if len(argv) > 1 else root.parent / 'bc_nivel2'
    txt = '\n'.join(['# A1–A3 tras BC7 (descriptivo)', ''] + a1(root, l2) + a2(root) + a3(root)) + '\n'
    (root / 'a123.md').write_text(txt, encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
