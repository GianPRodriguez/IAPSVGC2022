"""Informe de BC13 (protocolo §4.45): ¿dejar fuera a Primarina contra equipos de sol mejora? Solo PPO, diagnóstico.

BC6TR (6 corridas de BC10) contra los equipos de clima de ``eval`` que ponen sol (``--foe-weather sun``), con las mismas
partidas: vista previa v2.1b tal cual (``BC6TRsol``) frente a v2.1b sin poder traer a Primarina (``BC6TRsinP``,
``PREVIEW_EXCLUDE=primarina``: elige su mejor formación entre las otras cinco).
- **R-P1:** McNemar unilateral BC6TRsol → BC6TRsinP, p < 0,05 (H 2.3 + ``htr_arq``).
- Secundarias: por rival; prueba bilateral (¿Primarina es mejor?); victoria según si el sol llegó a ponerse.
- Mecanismo (descriptivo): especies traídas y de entrada, partidas con sol rival.

``python -m showdown.human_bc.bc13_report <root>`` → ``bc13.md`` / ``bc13.json``
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc.bc7_report import UNSEEN, win_pairs
from showdown.human_bc.level2_report import ALPHA, mcnemar_better

SEEDS = (0, 1, 2, 10, 11, 12)
A, B = 'BC6TRsol', 'BC6TRsinP'
SUN = {'SunnyDay', 'DesolateLand'}


def _sid(x: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(x).lower())


def two_sided(m: dict) -> float:
    """p bilateral exacta de McNemar a partir de b / c."""
    b, c = int(m['b']), int(m['c'])
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(0, k + 1)) / (1 << n))


def game_info(rec: dict) -> dict:
    me = str(rec.get('rol') or 'p1')
    turn, brought, lead, sun = 0, set(), set(), False
    for m in rec.get('msgs') or []:
        if len(m) < 2:
            continue
        if m[1] == 'turn':
            turn += 1
        elif m[1] in ('switch', 'drag') and len(m) > 3 and str(m[2]).startswith(me):
            sp = _sid(str(m[3]).split(',')[0])
            brought.add(sp)
            if turn == 0:
                lead.add(sp)
        elif m[1] == '-weather' and len(m) > 2 and m[2] in SUN:
            sun = True
    return {'win': int(rec.get('res') == 'win'), 'rival': str(rec.get('rival')), 'brought': brought, 'lead': lead,
            'sun': sun}


def mechanism(root: Path) -> dict:
    out = {}
    for arm in (A, B):
        games = []
        for s in SEEDS:
            p = root / 'replays' / f'replays_ppo_{arm}_s{s}_sol.jsonl'
            try:
                games += [game_info(json.loads(ln)) for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]
            except OSError:
                continue
        n = len(games)
        if not n:
            out[arm] = {'n': 0}
            continue
        tr, ld = Counter(), Counter()
        for g in games:
            tr.update(g['brought'])
            ld.update(g['lead'])
        sun = [g for g in games if g['sun']]
        nos = [g for g in games if not g['sun']]
        rate = lambda gs: 100.0 * sum(g['win'] for g in gs) / len(gs) if gs else float('nan')  # noqa: E731
        out[arm] = {'n': n, 'win': rate(games), 'sol_puesto': 100.0 * len(sun) / n, 'win_con_sol': rate(sun),
                    'win_sin_sol': rate(nos), 'traidos': {k: 100.0 * v / n for k, v in tr.most_common()},
                    'entrada': {k: 100.0 * v / n for k, v in ld.most_common()}}
    return out


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    pr = win_pairs(diag, 'sol', A, B, UNSEEN, ('',), SEEDS)
    m = mcnemar_better(pr)
    eff = AB.boot_effect(pr)[0]
    ok = bool(m['pares'] and m['p'] < ALPHA)
    per_foe = {f: {**mcnemar_better(win_pairs(diag, 'sol', A, B, (f,), ('',), SEEDS)),
                   'efecto': AB.boot_effect(win_pairs(diag, 'sol', A, B, (f,), ('',), SEEDS))[0]} for f in UNSEEN}
    per_run = {s: mcnemar_better(win_pairs(diag, 'sol', A, B, UNSEEN, ('',), (s,))) for s in SEEDS}
    mech = mechanism(root)
    res = {'R_P1': {**m, 'efecto': eff, 'p_bilateral': two_sided(m), 'cumple': ok}, 'por_rival': per_foe,
           'por_corrida': per_run, 'mecanismo': mech}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    ci = lambda e: f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]"  # noqa: E731
    L = ['# BC13 (protocolo §4.45): Primarina contra equipos de sol (BC6TR, 6 corridas)', '',
         '| Regla | Pares | Con Primarina (v2.1b) | Sin Primarina | Diferencia (IC 95 %) | Prueba | Cumple |',
         '|---|---|---|---|---|---|---|',
         f"| **R-P1: sin Primarina mejora** | {m['pares']} | {pc(m['wr_c5'])} | {pc(m['wr_bc5'])} | {ci(eff)} | "
         f"b/c = {m['b']}/{m['c']}, p = {m['p']:.4f} (bilateral {res['R_P1']['p_bilateral']:.4f}) | "
         f"{'✅' if ok else '❌'} |"]
    for f, v in per_foe.items():
        L.append(f"| {f} (secundaria) | {v['pares']} | {pc(v['wr_c5'])} | {pc(v['wr_bc5'])} | {ci(v['efecto'])} | "
                 f"p = {v['p']:.4f} | — |")
    L += ['', f"**R-P1: {'se cumple' if ok else 'no se cumple'}.**", '',
          '| Por corrida | ' + ' | '.join(f's{s}' for s in SEEDS) + ' |', '|---|' + '---|' * len(SEEDS),
          '| Con → sin Primarina | ' + ' | '.join(f"{pc(v['wr_c5'])} → {pc(v['wr_bc5'])}" for v in per_run.values()) + ' |',
          '', '## Mecanismo (descriptivo)', '',
          '| Brazo | n | Victoria | Sol rival puesto | Victoria con / sin sol | Traídos (% partidas) | De entrada |',
          '|---|---|---|---|---|---|---|']
    for arm, v in mech.items():
        if not v.get('n'):
            L.append(f'| {arm} | 0 | — | — | — | — | — |')
            continue
        L.append(f"| {arm} | {v['n']} | {pc(v['win'])} | {pc(v['sol_puesto'])} | {pc(v['win_con_sol'])} / "
                 f"{pc(v['win_sin_sol'])} | " + ', '.join(f'{k} {x:.0f}' for k, x in v['traidos'].items()) + ' | '
                 + ', '.join(f'{k} {x:.0f}' for k, x in v['entrada'].items()) + ' |')
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc13.md').write_text(txt, encoding='utf-8')
    (root / 'bc13.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
