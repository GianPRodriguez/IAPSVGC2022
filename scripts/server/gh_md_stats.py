"""Estadística pre-registrada de G y H en Reg M-D (protocolo §4.49). Bloque C21 = 11401–11434.

Uso: python gh_md_stats.py <dir_series>      (archivos <brazo>_s<semilla>.jsonl de ROBUST_SERIES_JSONL)
Necesita el entorno de la base M-D (PS_TEAM_POOL=v3, CHAMPIONS_DEX=md, INFERENCE_SIM_FORMAT M-D): la clase de cada
equipo sale de ``foe_pool._plan_class`` sobre los equipos de ``eval_md``, igual que en la cola del corte (§4.54).

Brazos (300 BO3 por semilla, los dos jugadores con equipos de eval_md; sufijo 3 = contra greedy_joint nivel 3,
0 = contra joint normal):
  G3: G 5.2 (sin serie)   GS3 / GS0: G 8   GSP3 / GSP0: G 8 + P (plan propio)
  HAS3 / HAS0: H 2.3   HASP3 / HASP0: H 2.3 + P

Pruebas (Holm m = 5, α = 0,05, p unilaterales). Cambio frente a §4.22: P1 usa los equipos donde P actúa, clima **y
terreno** (planes que pone una habilidad al entrar); en eval_md terreno es la clase más grande de las dos.
  P1_G: GSP3 > GS3 en las series donde G pilota un equipo de clima o terreno (McNemar pareado).
  P1_H: HASP3 > HAS3, ídem.
  NI_G: GSP0 no inferior a GS0 en todas las series (H0: d ≤ −1,5 pts).
  NI_H: HASP0 no inferior a HAS0, ídem.
  P2_G: (GS3 − G3 con equipo de Trick Room) > (GS3 − G3 con el resto), error estándar robusto por equipo.
Decisión: G 8.1 = G 8 + P si P1_G y NI_G se rechazan; H 2.4 = H 2.3 + P si P1_H y NI_H se rechazan. P2 no cambia
ningún default.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from collections import Counter
from typing import Callable, Dict, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.server.gh_plan_stats import MARGIN, interaction, load, paired, rate  # noqa: E402
from showdown.inference_sim.confirm_stats import holm  # noqa: E402

ARMS = ('G3', 'GS3', 'GSP3', 'HAS3', 'HASP3', 'GS0', 'GSP0', 'HAS0', 'HASP0')
P_CLASSES = ('clima', 'terreno')
CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')


def md_classes() -> Callable[[str], str]:
    from showdown.inference_sim.team_factory import active_teams
    from showdown.rl.foe_pool import _plan_class
    m = {t.name: _plan_class(t) for t in active_teams('eval_md')}
    if not m:
        raise RuntimeError('eval_md vacío: falta el entorno de la base M-D')
    return lambda team: m.get(team, '?')


def inference_by_species(reports_dir: Optional[str]) -> str:
    """Fallos de inferencia de SP por especie, sumados de los reportes (descriptivo; §4.49, límite de Regidrago)."""
    if not reports_dir or not os.path.isdir(reports_dir):
        return 'sin reportes'
    c: Counter = Counter()
    for p in glob.glob(os.path.join(reports_dir, '*.txt')):
        with open(p, encoding='utf-8', errors='replace') as fh:
            for line in fh:
                m = re.match(r'- ([a-z0-9]+)\.[a-z]+: true_sp=', line)
                if m:
                    c[m.group(1)] += 1
    return ', '.join(f'{k} {v}' for k, v in c.most_common(10)) or 'ninguno en las muestras'


def build(series_dir: str, cls: Optional[Callable[[str], str]] = None, reports_dir: Optional[str] = None) -> str:
    cls = cls or md_classes()
    arms = {a: load(series_dir, a) for a in ARMS}
    out = ['=== G y H en Reg M-D (protocolo §4.49), C21 = 11401–11434, equipos eval_md ===', '']
    for a, x in arms.items():
        out.append(f'{a:6s} {rate(x)}')
    planned = lambda t: cls(t) in P_CLASSES  # noqa: E731
    tests = {
        'P1_G': paired(arms['GSP3'], arms['GS3'], keep=planned),
        'P1_H': paired(arms['HASP3'], arms['HAS3'], keep=planned),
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
    out += ['', '--- Descriptivo: P por clase del equipo propio']
    for x, base in (('GSP3', 'GS3'), ('HASP3', 'HAS3'), ('GSP0', 'GS0'), ('HASP0', 'HAS0')):
        for c in CLASSES:
            r = paired(arms[x], arms[base], keep=lambda t, c=c: cls(t) == c)
            if r:
                out.append(f"{x} − {base} [{c}]: {r['diff']:+.2f} pts ({r['n']} series)")
    out += ['', '--- Descriptivo: % de series ganadas por clase del equipo propio']
    for a, x in arms.items():
        cells = []
        for c in CLASSES:
            v = [w for w, t in x.values() if cls(t) == c]
            if v:
                cells.append(f'{c} {100 * sum(v) / len(v):.1f} ({len(v)})')
        out.append(f"{a:6s} {' | '.join(cells) or 'sin datos'}")
    out += ['', f'--- Fallos de inferencia de SP por especie (muestras de los reportes): {inference_by_species(reports_dir)}']
    ok = lambda k: bool(k in hm and hm[k][2])  # noqa: E731
    g = 'G 8.1 = G 8 + P' if ok('P1_G') and ok('NI_G') else 'G se queda en 8'
    h = 'H 2.4 = H 2.3 + P' if ok('P1_H') and ok('NI_H') else 'H se queda en 2.3'
    p2 = 'H-P2 confirmada' if ok('P2_G') else 'H-P2 no confirmada'
    out += ['', f'Decisión pre-registrada: {g}; {h}; {p2}']
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    d = sys.argv[1]
    print(build(d, reports_dir=os.path.join(os.path.dirname(os.path.abspath(d)), 'reports')))
