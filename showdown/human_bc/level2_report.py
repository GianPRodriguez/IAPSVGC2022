"""Nivel 2 del baseline 5 (protocolo §4.35): BC5 (híbrido en la mezcla) frente a C5 (control), por familia.

Archivos en ``DIR/diag`` (policy_diag, mismas semillas en los dos brazos):
- ``n2a_<fam>_<brazo>_s<k>_<clase>.json``: H 2.3 (``mcts_h``) y ``htr_arq`` (``human_bc``), 60 partidas, ``--paired``;
- ``n2b_<fam>_<brazo>_s<k>.json``: greedy_solo, greedy_joint, expectimax y nivel 3, 200 partidas;
- ``n2c_<fam>_<brazo>_s<k>_<clase>.json``: series BO3 contra los dos rivales no vistos;
- ``desc_<fam>_<brazo>_s<k>_<clase>.json``: nivel 4 y ``k_tr_arq`` (descriptivo).

Pares por (semilla, clase, rival, índice de partida o de serie). Escribe ``nivel2.json`` (formato de
``closure_report --nivel2``) y ``nivel2_report.md``.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

FAMS = (('ppo', 'PPO'), ('ddqn', 'DDQN'))
ARMS = ('C5', 'BC5')


def arms() -> tuple:
    """Brazos a comparar (control, tratamiento); ``L2_ARMS='C5,BC6'`` para BC6 (§4.37) o los cortes descriptivos."""
    import os
    raw = [x.strip() for x in os.environ.get('L2_ARMS', '').split(',') if x.strip()]
    return tuple(raw) if len(raw) == 2 else ARMS
SEEDS = (0, 1, 2)
CLASSES = ('clima', 'trick_room', 'tailwind')
UNSEEN = ('mcts_h', 'human_bc')
NI_FOES = ('greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'greedy_joint_arq3')
MARGIN = -1.5  # pts
ALPHA = 0.05
Z95 = 1.6448536269514722
IND = {  # textos de closure_report.LEVEL2
    ('N2a', 'ppo'): 'PPO: mejora contra arquetipos (rivales no vistos al entrenar)',
    ('N2a', 'ddqn'): 'DDQN: mejora contra arquetipos (rivales no vistos al entrenar)',
    ('N2b', 'ppo'): 'PPO: sin retroceso general (3 heurísticas + nivel 3)',
    ('N2b', 'ddqn'): 'DDQN: sin retroceso general (3 heurísticas + nivel 3)',
    ('N2c', 'ppo'): 'PPO: series BO3 contra arquetipos',
    ('N2c', 'ddqn'): 'DDQN: series BO3 contra arquetipos',
}


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def binom_upper_p(k: int, n: int) -> float:
    """P(X ≥ k), X ~ Bin(n, 1/2)."""
    if n <= 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (1 << n)  # entero exacto: 2.0 ** n desborda con n > 1023


def games(d: Optional[dict]) -> Dict[Tuple[str, int], int]:
    """{(rival, g): 1 si ganó el agente}."""
    return {(g.get('rival'), int(g.get('g', -1))): int(g.get('res') == 'win') for g in (d or {}).get('partidas') or []}


def series(d: Optional[dict]) -> Dict[Tuple[str, int], int]:
    """{(rival, serie): 1 si el agente ganó la serie (más partidas ganadas que perdidas)}."""
    acc: Dict[Tuple[str, int], List[int]] = defaultdict(lambda: [0, 0])
    for g in (d or {}).get('partidas') or []:
        if g.get('serie') is None:
            continue
        k = (g.get('rival'), int(g['serie']))
        acc[k][0 if g.get('res') == 'win' else 1] += 1
    return {k: int(w > l) for k, (w, l) in acc.items()}


def pairs(diag: Path, prefix: str, fam: str, classes, reader, foes=None) -> List[Tuple[int, int]]:
    """[(C5 gana, BC5 gana)] con la misma semilla, clase, rival e índice."""
    out = []
    for s in SEEDS:
        for c in classes:
            suf = f'_{c}' if c else ''
            ca, cb = arms()
            a = reader(_load(diag / f'{prefix}_{fam}_{ca}_s{s}{suf}.json'))
            b = reader(_load(diag / f'{prefix}_{fam}_{cb}_s{s}{suf}.json'))
            out += [(a[k], b[k]) for k in sorted(set(a) & set(b), key=str) if foes is None or k[0] in foes]
    return out


def mcnemar_better(pr: List[Tuple[int, int]]) -> dict:
    b = sum(1 for x, y in pr if x == 1 and y == 0)  # C5 gana, BC5 pierde
    c = sum(1 for x, y in pr if x == 0 and y == 1)  # BC5 gana, C5 pierde
    n = len(pr)
    return {'pares': n, 'b': b, 'c': c, 'wr_c5': _rate([x for x, _ in pr]), 'wr_bc5': _rate([y for _, y in pr]),
            'p': binom_upper_p(c, b + c)}


def paired_lower(pr: List[Tuple[int, int]]) -> dict:
    n = len(pr)
    n10 = sum(1 for x, y in pr if y == 1 and x == 0)  # BC5 mejor
    n01 = sum(1 for x, y in pr if y == 0 and x == 1)
    if n == 0:
        return {'pares': 0, 'diff': float('nan'), 'cota': float('nan')}
    d = (n10 - n01) / n
    se = math.sqrt(max(0.0, n10 + n01 - (n10 - n01) ** 2 / n)) / n
    return {'pares': n, 'wr_c5': _rate([x for x, _ in pr]), 'wr_bc5': _rate([y for _, y in pr]),
            'diff': 100 * d, 'cota': 100 * (d - Z95 * se)}


def _rate(xs) -> float:
    return 100.0 * sum(xs) / len(xs) if xs else float('nan')


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    res: dict = {'indicadores': [], 'familias': {}}
    A, B = arms()
    L = [f'# Nivel 2 del baseline 5: {B} frente a {A} (protocolo §4.35 / §4.37)', '',
         'BC5 = receta oficial + el híbrido en el 25 % de los pasos; C5 = la misma receta sin él (+1M pasos desde PPO v4 '
         '/ DDQN v3, s0–s2). Evaluación en `eval`, pares por semilla, clase, rival e índice.', '',
         f'| Indicador | Familia | Pares | {A} | {B} | Diferencia | Prueba | Cumple |', '|---|---|---|---|---|---|---|---|']
    f1 = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    for fam, name in FAMS:
        fr: dict = {}
        a = mcnemar_better(pairs(diag, 'n2a', fam, CLASSES, games, UNSEEN))
        ok_a = a['pares'] > 0 and a['p'] < ALPHA
        b = paired_lower(pairs(diag, 'n2b', fam, ('',), games, NI_FOES))
        ok_b = b['pares'] > 0 and b['cota'] > MARGIN
        c = paired_lower(pairs(diag, 'n2c', fam, CLASSES, series, UNSEEN))
        ok_c = c['pares'] > 0 and c['cota'] > MARGIN
        fr.update({'N2a': {**a, 'ok': ok_a}, 'N2b': {**b, 'ok': ok_b}, 'N2c': {**c, 'ok': ok_c}})
        by_foe = {}
        for foe in UNSEEN:
            by_foe[foe] = mcnemar_better(pairs(diag, 'n2a', fam, CLASSES, games, (foe,)))
        fr['N2a_por_rival'] = by_foe
        fr['N2a_por_clase'] = {cl: mcnemar_better(pairs(diag, 'n2a', fam, (cl,), games, UNSEEN)) for cl in CLASSES}
        fr['descriptivo'] = {foe: paired_lower(pairs(diag, 'desc', fam, CLASSES, games, (foe,)))
                             for foe in ('greedy_joint_arq4', 'human_bc')}
        res['familias'][fam] = fr
        mk = lambda ok, n: ('✅' if ok else '❌') if n else '⚪'  # noqa: E731
        L.append(f"| N2a, rivales no vistos | {name} | {a['pares']} | {f1(a['wr_c5'])} | {f1(a['wr_bc5'])} | "
                 f"{a['wr_bc5'] - a['wr_c5']:+.1f} pts | McNemar b/c = {a['b']}/{a['c']}, p = {a['p']:.4f} | "
                 f"{mk(ok_a, a['pares'])} |")
        L.append(f"| N2b, sin retroceso | {name} | {b['pares']} | {f1(b.get('wr_c5', float('nan')))} | "
                 f"{f1(b.get('wr_bc5', float('nan')))} | {b['diff']:+.1f} pts | cota 95 % {b['cota']:+.2f} > −1,5 | "
                 f"{mk(ok_b, b['pares'])} |")
        L.append(f"| N2c, series BO3 | {name} | {c['pares']} | {f1(c.get('wr_c5', float('nan')))} | "
                 f"{f1(c.get('wr_bc5', float('nan')))} | {c['diff']:+.1f} pts | cota 95 % {c['cota']:+.2f} > −1,5 | "
                 f"{mk(ok_c, c['pares'])} |")
        for key, r, ok, val in (
                ('N2a', a, ok_a, f"{B} {f1(a['wr_bc5'])} frente a {A} {f1(a['wr_c5'])} (p = {a['p']:.4f})"),
                ('N2b', b, ok_b, f"diferencia {b['diff']:+.1f} pts, cota {b['cota']:+.2f}"),
                ('N2c', c, ok_c, f"diferencia {c['diff']:+.1f} pts, cota {c['cota']:+.2f}")):
            if r['pares']:
                res['indicadores'].append({'indicador': IND[(key, fam)], 'valor': val, 'cumple': bool(ok)})
    L += ['', '## Detalle de N2a', '', f'| Familia | Corte | Pares | {A} | {B} | b / c | p |', '|---|---|---|---|---|---|---|']
    for fam, name in FAMS:
        fr = res['familias'][fam]
        for lab, r in [(f'rival {k}', v) for k, v in fr['N2a_por_rival'].items()] + \
                      [(f'clase {k}', v) for k, v in fr['N2a_por_clase'].items()]:
            L.append(f"| {name} | {lab} | {r['pares']} | {f1(r['wr_c5'])} | {f1(r['wr_bc5'])} | {r['b']} / {r['c']} | "
                     f"{r['p']:.4f} |")
    L += ['', '## Descriptivo: contra el nivel 4 y el propio `k_tr_arq` (no cuenta)', '',
          f'| Familia | Rival | Pares | {A} | {B} | Diferencia |', '|---|---|---|---|---|---|']
    for fam, name in FAMS:
        for foe, r in res['familias'][fam]['descriptivo'].items():
            lab = 'nivel 4' if foe == 'greedy_joint_arq4' else '`k_tr_arq`'
            L.append(f"| {name} | {lab} | {r['pares']} | {f1(r.get('wr_c5', float('nan')))} | "
                     f"{f1(r.get('wr_bc5', float('nan')))} | {r['diff']:+.1f} pts |")
    L += ['', 'N2d (web) queda sin datos hasta el OK del usuario para publicar.']
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'nivel2_report.md').write_text(txt, encoding='utf-8')
    (root / 'nivel2.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
