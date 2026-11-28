"""Estadística pre-registrada de la confirmación de G 8 / H 2.3 (protocolo §4.21). Bloque C19 = 11101–11117.

Uso: python gh_conf_stats.py <dir_raw> <dir_reports>
Brazos (300 BO3 por semilla), sufijo 3 = contra greedy_joint nivel 3, sufijo 0 = contra joint normal:
  G3 / G0: G 5.2       GS3 / GS0: G + serie BO3
  H3 / H0: H 2.2       HA3 / HA0: H + arquetipos   HS3 / HS0: H + serie   HAS3 / HAS0: H + arquetipos + serie
  Gec3: G 5.2 con 270 sims (igual costo que GS)   Hec3: H 2.2 con 380 sims (igual costo que HS)   (descriptivos)
Pruebas (Holm m = 8):
  Sup_X: X > base contra el nivel 3 (McNemar pareado, p unilateral), X ∈ {GS, HA, HS, HAS}.
  NI_X:  X no inferior a la base contra el nivel 0 (H0: d ≤ −1,5 pts, p unilateral), mismas X.
Decisión: G 8 = G 5.2 + S si Sup_GS y NI_GS se rechazan. H 2.3: entre las variantes con Sup y NI rechazadas, A + S
si está entre ellas y su diferencia contra el nivel 3 no es menor que la de S sola; si no, la confirmada con mayor
diferencia contra el nivel 3. Sin variante confirmada, se quedan G 5.2 / H 2.2.
"""
from __future__ import annotations

import glob
import math
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from showdown.inference_sim.confirm_stats import binom_report, holm, mcnemar, parse_series

BLOCK = '111'
MARGIN = -0.015
CANDS = (('GS', 'G'), ('HA', 'H'), ('HS', 'H'), ('HAS', 'H'))


def files(raw: str, arm: str) -> List[str]:
    return sorted(glob.glob(os.path.join(raw, f'{arm}_s{BLOCK}*.txt')))


def secs(rep: str, arm: str) -> float:
    vals = []
    for p in glob.glob(os.path.join(rep, f'{arm}_s{BLOCK}*.sec')):
        with open(p, encoding='utf-8') as fh:
            vals.append(float(fh.read().strip()))
    return sum(vals) / len(vals) if vals else float('nan')


def paired(raw: str, a: str, b: str, shift: float = 0.0) -> Optional[Dict[str, float]]:
    """a − b pareado; p unilateral de H0: d ≤ −shift (shift = 0: superioridad)."""
    sa, sb = parse_series(files(raw, a)), parse_series(files(raw, b))
    if not sa or not sb:
        return None
    r = mcnemar(sa, sb)
    n, n10, n01 = r['matched'], r['a_better'], r['b_better']
    if not n:
        return None
    d = (n10 - n01) / n
    se = math.sqrt(max(1e-12, ((n10 + n01) / n - d * d) / n))
    z = (d + shift) / se
    return {'diff': 100 * d, 'lo95': 100 * (d - 1.645 * se), 'p': 0.5 * math.erfc(z / math.sqrt(2)),
            'n': n, 'up': n10, 'down': n01}


def rate(raw: str, arm: str) -> str:
    s = parse_series(files(raw, arm))
    if not s:
        return 'sin datos'
    r = binom_report(s)
    return f"{100 * r['rate']:.2f} % [{100 * r['ci_lo']:.2f}, {100 * r['ci_hi']:.2f}] ({r['n']} series)"


def main(raw: str, rep: str) -> int:
    print('=== Confirmación de G 8 / H 2.3 (protocolo §4.21), C19 = 11101–11117 ===\n')
    for arm in ('G3', 'GS3', 'Gec3', 'H3', 'HA3', 'HS3', 'HAS3', 'Hec3', 'G0', 'GS0', 'H0', 'HA0', 'HS0', 'HAS0'):
        print(f'{arm:5s} {rate(raw, arm)}  ({secs(rep, arm):.0f} s/semilla)')
    names, pvals, res = [], [], {}
    for x, base in CANDS:
        sup = paired(raw, f'{x}3', f'{base}3')
        ni = paired(raw, f'{x}0', f'{base}0', shift=-MARGIN)
        res[x] = (sup, ni)
        for kind, r in (('Sup', sup), ('NI', ni)):
            if r is not None:
                names.append(f'{kind}_{x}')
                pvals.append(r['p'])
    hm = dict(zip(names, holm(pvals))) if pvals else {}
    print('\n--- Pruebas (Holm m = %d)' % len(pvals))
    ok = {}
    for x, base in CANDS:
        sup, ni = res[x]
        line = []
        for kind, r in (('Sup', sup), ('NI', ni)):
            if r is None:
                line.append(f'{kind}_{x}: sin datos')
                continue
            p, ph, rej = hm[f'{kind}_{x}']
            line.append(f"{kind}_{x}: {r['diff']:+.2f} pts (cota inf. {r['lo95']:+.2f}, {r['up']}/{r['down']}) p = {p:.3g}, "
                        f"p Holm = {ph:.3g} -> {'rechaza' if rej else 'no rechaza'}")
        print('\n'.join(line))
        ok[x] = bool(sup and ni and hm[f'Sup_{x}'][2] and hm[f'NI_{x}'][2])
    print('\n--- Descriptivo: igual costo contra el nivel 3')
    for a, b in (('GS3', 'Gec3'), ('HS3', 'Hec3'), ('HAS3', 'Hec3'), ('Gec3', 'G3'), ('Hec3', 'H3')):
        r = paired(raw, a, b)
        print(f'{a} − {b}: ' + ('sin datos' if r is None else f"{r['diff']:+.2f} pts (p unilateral {r['p']:.3g})"))
    g = 'G 8 = G 5.2 + serie BO3' if ok.get('GS') else 'G se queda en 5.2'
    hs = [x for x in ('HA', 'HS', 'HAS') if ok.get(x)]
    if not hs:
        h = 'H se queda en 2.2'
    elif 'HAS' in hs and (not ok.get('HS') or res['HAS'][0]['diff'] >= res['HS'][0]['diff']):
        h = 'H 2.3 = H 2.2 + arquetipos + serie BO3'
    else:
        best = max(hs, key=lambda x: res[x][0]['diff'])
        h = f"H 2.3 = H 2.2 + {'arquetipos' if best == 'HA' else ('serie BO3' if best == 'HS' else 'arquetipos + serie BO3')}"
    print(f'\nDecisión pre-registrada: {g}; {h}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], sys.argv[2]))
