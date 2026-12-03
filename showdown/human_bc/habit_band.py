"""Banda de hábitos del BC (criterio 4 de la fase B; protocolo §4.26 y recalibración §4.30).

- **Por defecto (§4.26):** Protect 6–14 % y cambios voluntarios 3–9 % de las acciones, de 25 partidas de personas
  jugando en la web contra nuestro bot.
- **Escalera (§4.30, decisión del usuario del 02-12-2026):** rango intercuartílico (P25–P75) de las tasas **por
  jugador** en las repeticiones de la escalera, con el mismo contador (``context_diag.count_events``), contando solo
  jugadores con al menos ``MIN_ACTIONS`` acciones. Se guarda en un JSON y se activa con ``HUMAN_BC_HABIT_BAND=<ruta>``.

    python -m showdown.human_bc.habit_band --out ~/iapsvgc_runs/human_bc/banda_escalera.json \
        --bots ~/iapsvgc_data/human_replays/audit/bots.json ~/iapsvgc_data/human_replays/bo3 ~/iapsvgc_data/human_replays/bo1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

DEFAULT = {'protect': (6.0, 14.0), 'cambios': (3.0, 9.0),
           'fuente': 'personas en la web (25 partidas, §4.26): Protect ~9 %, cambios ~6,5 %'}
MIN_ACTIONS = 100


def band() -> Dict:
    """Banda vigente: la de ``HUMAN_BC_HABIT_BAND`` (JSON) o la de §4.26."""
    path = os.environ.get('HUMAN_BC_HABIT_BAND', '').strip()
    if not path:
        return dict(DEFAULT)
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    return {'protect': tuple(d['protect']), 'cambios': tuple(d['cambios']), 'fuente': d.get('fuente', path)}


def in_band(protect: float, cambios: float, b: Optional[Dict] = None) -> bool:
    b = b or band()
    return b['protect'][0] <= protect <= b['protect'][1] and b['cambios'][0] <= cambios <= b['cambios'][1]


def quantile(xs: List[float], q: float) -> float:
    """Cuantil con interpolación lineal (como numpy por defecto)."""
    s = sorted(xs)
    if not s:
        return float('nan')
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def per_player(counts: Dict[str, Dict[str, int]], min_actions: int = MIN_ACTIONS) -> Dict:
    """Tasas por jugador (≥ ``min_actions``) → banda P25–P75 y tasas agregadas."""
    rows = [(100.0 * c['protect'] / c['acciones'], 100.0 * c['cambio_voluntario'] / c['acciones'])
            for c in counts.values() if c['acciones'] >= min_actions]
    tot = {k: sum(c[k] for c in counts.values()) for k in ('acciones', 'protect', 'cambio_voluntario')}
    pr = [r[0] for r in rows]
    sw = [r[1] for r in rows]
    a = tot['acciones'] or 1
    return {'protect': [round(quantile(pr, 0.25), 2), round(quantile(pr, 0.75), 2)],
            'cambios': [round(quantile(sw, 0.25), 2), round(quantile(sw, 0.75), 2)],
            'jugadores': len(rows), 'jugadores_total': len(counts), 'min_acciones': min_actions,
            'agregado': {'protect': round(100.0 * tot['protect'] / a, 2),
                         'cambios': round(100.0 * tot['cambio_voluntario'] / a, 2), 'acciones': tot['acciones']},
            'mediana': {'protect': round(quantile(pr, 0.5), 2), 'cambios': round(quantile(sw, 0.5), 2)},
            'fuente': f'escalera, P25–P75 por jugador (≥ {min_actions} acciones; {len(rows)} jugadores; §4.30)'}


def ladder_counts(dirs: List[Path], bots_path: Optional[Path]) -> Dict[str, Dict[str, int]]:
    from showdown.human_bc.audit import iter_records
    from showdown.human_bc.convert import perspectives
    from showdown.rl.context_diag import count_events
    bots = json.loads(bots_path.read_text(encoding='utf-8')) if bots_path and bots_path.exists() else None
    acc: Dict[str, Dict[str, int]] = defaultdict(lambda: {'acciones': 0, 'protect': 0, 'cambio_voluntario': 0})
    for rec in iter_records(dirs):
        msgs = [ln.split('|') for ln in (rec.get('log') or '').split('\n')]
        for role in perspectives(rec, bots):
            ev = count_events(SimpleNamespace(player_role=role, _replay_data=msgs))['nuestro']
            c = acc[str(rec['jugadores'][role])]
            for k in c:
                c[k] += int(ev.get(k, 0) or 0)
    return dict(acc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', type=Path, nargs='+')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--bots', type=Path, default=None)
    ap.add_argument('--min-actions', type=int, default=MIN_ACTIONS)
    a = ap.parse_args(argv)
    res = per_player(ladder_counts(a.dirs, a.bots), a.min_actions)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
