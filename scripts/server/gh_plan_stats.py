"""Estadística pre-registrada de H-P1 / H-P2 (protocolo §4.22). Bloque C20 = 11201–11234.

Uso: python gh_plan_stats.py <dir_series>      (archivos <brazo>_s<semilla>.jsonl de ROBUST_SERIES_JSONL)

Brazos (300 BO3 por semilla; sufijo 3 = contra greedy_joint nivel 3, 0 = contra joint normal):
  G3: G 5.2 (sin serie)   GS3 / GS0: G 8 (G + serie)   GSP3 / GSP0: G 8 + P (plan propio)
  HAS3 / HAS0: H 2.3 (H + arquetipos + serie)   HASP3 / HASP0: H 2.3 + P
Clase del equipo que pilota el agente: plan principal de greedy_joint.archetypes.detect_plans
(scripts/analysis/pilot_archetype.py).

Pruebas (Holm m = 5, α = 0,05, p unilaterales):
  P1_G: GSP3 > GS3 en las series donde G pilota un equipo de clima (McNemar pareado por semilla, dirección y equipos).
  P1_H: HASP3 > HAS3, ídem.
  NI_G: GSP0 no inferior a GS0 en todas las series (H0: d ≤ −1,5 pts).
  NI_H: HASP0 no inferior a HAS0, ídem.
  P2_G: (GS3 − G3 con equipo de Trick Room) > (GS3 − G3 con el resto). Diferencia de medias de las diferencias
        pareadas, con error estándar robusto por clúster (equipo que pilota G).
Decisión: P pasa a G (G 8.1) si P1_G y NI_G se rechazan, y a H (H 2.4) si P1_H y NI_H se rechazan. P2 es un
hallazgo descriptivo-confirmatorio y no cambia ningún default.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from showdown.inference_sim.confirm_stats import holm  # noqa: E402

MARGIN = -0.015
Key = Tuple[str, str, str, str]          # (semilla, dirección, equipo A, equipo B)


def load(series_dir: str, arm: str) -> Dict[Key, Tuple[float, str]]:
    """{clave: (1 si el agente gana la serie, equipo que pilota el agente)}; sin series con error."""
    out: Dict[Key, Tuple[float, str]] = {}
    for p in sorted(glob.glob(os.path.join(series_dir, f'{arm}_s*.jsonl'))):
        with open(p, encoding='utf-8') as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get('error'):
                    continue
                k = (str(r['seed']), r['dir'], r['team_a'], r['team_b'])
                out[k] = (1.0 if r.get('a_won') else 0.0, r['team_a'])
    return out


def _z_p(d: float, se: float, shift: float = 0.0) -> float:
    z = (d + shift) / max(se, 1e-12)
    return 0.5 * math.erfc(z / math.sqrt(2))


def paired(a: Dict[Key, Tuple[float, str]], b: Dict[Key, Tuple[float, str]], keep=None,
           shift: float = 0.0) -> Optional[Dict[str, float]]:
    """a − b pareado (McNemar, aproximación normal como §4.21); p unilateral de H0: d ≤ −shift."""
    ks = [k for k in set(a) & set(b) if keep is None or keep(a[k][1])]
    n = len(ks)
    if not n:
        return None
    up = sum(1 for k in ks if a[k][0] > b[k][0])
    down = sum(1 for k in ks if a[k][0] < b[k][0])
    d = (up - down) / n
    se = math.sqrt(max(1e-12, ((up + down) / n - d * d) / n))
    return {'diff': 100 * d, 'lo95': 100 * (d - 1.645 * se), 'p': _z_p(d, se, shift), 'n': n, 'up': up,
            'down': down}


def _cluster_mean(diffs: Dict[str, List[float]]) -> Tuple[float, float, int]:
    """Media de las diferencias y su varianza robusta por clúster (equipo)."""
    n = sum(len(v) for v in diffs.values())
    if not n:
        return 0.0, float('inf'), 0
    m = sum(sum(v) for v in diffs.values()) / n
    var = sum((sum(v) - len(v) * m) ** 2 for v in diffs.values()) / (n * n)
    return m, var, n


def interaction(a, b, cls, target: str) -> Optional[Dict[str, float]]:
    """(a − b | clase == target) − (a − b | resto), p unilateral (> 0)."""
    groups: Dict[bool, Dict[str, List[float]]] = {True: defaultdict(list), False: defaultdict(list)}
    for k in set(a) & set(b):
        team = a[k][1]
        groups[cls(team) == target][team].append(a[k][0] - b[k][0])
    m1, v1, n1 = _cluster_mean(groups[True])
    m0, v0, n0 = _cluster_mean(groups[False])
    if not n1 or not n0:
        return None
    d = m1 - m0
    se = math.sqrt(v1 + v0)
    return {'diff': 100 * d, 'in': 100 * m1, 'out': 100 * m0, 'n_in': n1, 'n_out': n0,
            'lo95': 100 * (d - 1.645 * se), 'p': _z_p(d, se)}


def rate(x: Dict[Key, Tuple[float, str]]) -> str:
    if not x:
        return 'sin datos'
    return f'{100 * sum(v for v, _t in x.values()) / len(x):.2f} % ({len(x)} series)'


def build(series_dir: str, cls=None) -> str:
    if cls is None:
        from scripts.analysis.pilot_archetype import load_pool, norm
        pool = load_pool()
        cls = lambda team: pool.get(norm(team), ('?', '?'))[0]  # noqa: E731
    arms = {a: load(series_dir, a) for a in ('G3', 'GS3', 'GSP3', 'HAS3', 'HASP3', 'GS0', 'GSP0', 'HAS0', 'HASP0')}
    out = ['=== H-P1 / H-P2 (protocolo §4.22), C20 = 11201–11234 ===', '']
    for a, x in arms.items():
        out.append(f'{a:6s} {rate(x)}')
    weather = lambda t: cls(t) == 'clima'  # noqa: E731
    tests = {
        'P1_G': paired(arms['GSP3'], arms['GS3'], keep=weather),
        'P1_H': paired(arms['HASP3'], arms['HAS3'], keep=weather),
        'NI_G': paired(arms['GSP0'], arms['GS0'], shift=-MARGIN),
        'NI_H': paired(arms['HASP0'], arms['HAS0'], shift=-MARGIN),
        'P2_G': interaction(arms['GS3'], arms['G3'], cls, 'trick_room'),
    }
    names = [k for k, v in tests.items() if v is not None]
    hm = dict(zip(names, holm([tests[k]['p'] for k in names]))) if names else {}
    out += ['', f'--- Pruebas (Holm m = {len(names)})']
    for k, r in tests.items():
        if r is None:
            out.append(f'{k}: sin datos')
            continue
        p, ph, rej = hm[k]
        extra = (f" (con Trick Room {r['in']:+.2f} en {r['n_in']} series, resto {r['out']:+.2f} en {r['n_out']})"
                 if k == 'P2_G' else f" ({r['up']}/{r['down']} de {r['n']})")
        out.append(f"{k}: {r['diff']:+.2f} pts (cota inf. {r['lo95']:+.2f}){extra} p = {p:.3g}, p Holm = {ph:.3g} "
                   f"-> {'rechaza' if rej else 'no rechaza'}")
    out += ['', '--- Descriptivo: P por clase del equipo propio (contra el nivel 3)']
    for x, base in (('GSP3', 'GS3'), ('HASP3', 'HAS3')):
        for c in ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno'):
            r = paired(arms[x], arms[base], keep=lambda t, c=c: cls(t) == c)
            if r:
                out.append(f"{x} − {base} [{c}]: {r['diff']:+.2f} pts ({r['n']} series)")
    ok = lambda k: bool(k in hm and hm[k][2])  # noqa: E731
    g = 'G 8.1 = G 8 + P' if ok('P1_G') and ok('NI_G') else 'G se queda en 8'
    h = 'H 2.4 = H 2.3 + P' if ok('P1_H') and ok('NI_H') else 'H se queda en 2.3'
    p2 = 'H-P2 confirmada' if ok('P2_G') else 'H-P2 no confirmada'
    out += ['', f'Decisión pre-registrada: {g}; {h}; {p2}']
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    print(build(sys.argv[1]))
