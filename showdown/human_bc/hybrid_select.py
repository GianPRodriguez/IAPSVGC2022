"""Elección del híbrido BC + plan en `val` (protocolo §4.29).

Variantes: el BC con τ = 0 (`t0_bc`, §5.27) y la regla de plan (``HUMAN_BC_PLAN``):
- ``tr``: si el plan del equipo es trick room, no está activo y un activo puede ponerlo, ese hueco usa Trick Room;
- ``plan``: lo mismo con el movimiento que pone cualquier plan (Trick Room, Tailwind, clima o campo).
Cada una con la vista previa del BC (``bc``) o la regla de arquetipos (``arq``). ``h0_bc`` (= `t0_bc`, sin regla) se
mide de nuevo como referencia y no es elegible.

**Regla (fijada en §4.29 antes de medir):** la variante híbrida que deja a PPO v4 con **menor tasa de victorias en
clima + trick room**; si dos quedan a menos de 1 pt, la de mayor activación media del plan. Los hábitos se reportan
pero no filtran: la regla de plan no toca Protect ni los cambios, y la banda de §4.26 está en revisión (§5.27).

    python -m showdown.human_bc.hybrid_select ~/iapsvgc_runs/human_bc/hibrido_val
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from showdown.human_bc.variant_select import BC, L4, TIE_PTS, band_distance, stats

BASE = ('h0_bc', '0', 'bc', '')


def variants() -> List[Tuple[str, str, str, str]]:
    """(nombre, τ, vista previa, regla de plan); la primera es la referencia sin regla."""
    return [BASE] + [(f'h{pl}_{pv}', '0', pv, pl) for pl in ('tr', 'plan') for pv in ('bc', 'arq')]


def choose(rows: Dict[str, Dict[str, float]]) -> Optional[str]:
    cand = {k: r for k, r in rows.items() if k != BASE[0] and r.get('n')}
    if not cand:
        return None
    best = min(r['wr_clave'] for r in cand.values())
    near = [k for k, r in cand.items() if r['wr_clave'] <= best + TIE_PTS]
    return max(near, key=lambda k: (cand[k]['plan_media'], -cand[k]['wr_clave']))


def build(root: Path) -> Tuple[str, dict]:
    vs = variants()
    rows = {n: stats(root / n, BC) for n, *_ in vs}
    ref = stats(root / 'ref_l4', L4)
    pick = choose(rows)
    f = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    L = ['# Híbrido BC + plan en `val` (protocolo §4.29)', '',
         'PPO v4 s0–s2 contra cada variante (τ = 0), equipos rivales de clima, trick room y tailwind de `val`, semillas '
         'pareadas. Hábitos en % de las acciones del BC (no filtran).', '',
         '| Variante | Regla de plan | Vista previa | Partidas | PPO v4 gana (clima + TR) | Protect | Cambios | '
         'Plan clima | Plan TR | Plan tailwind | Banda |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for n, _t, pv, pl in vs:
        r = rows[n]
        if not r.get('n'):
            L.append(f'| {n} | {pl or "—"} | {pv} | 0 | sin datos | | | | | | |')
            continue
        nm = f'**{n}**' if n == pick else (f'{n} (referencia)' if n == BASE[0] else n)
        L.append(f"| {nm} | {pl or '—'} | {pv} | {r['n']} | {f(r['wr_clave'])} | {f(r['protect'])} | "
                 f"{f(r['cambios'])} | {f(r['plan_clima'])} | {f(r['plan_trick_room'])} | {f(r['plan_tailwind'])} | "
                 f"{'✅' if band_distance(r) == 0 else '❌'} |")
    if ref.get('n'):
        L.append(f"| nivel 4 (referencia) | — | — | {ref['n']} | {f(ref['wr_clave'])} | {f(ref['protect'])} | "
                 f"{f(ref['cambios'])} | {f(ref['plan_clima'])} | {f(ref['plan_trick_room'])} | "
                 f"{f(ref['plan_tailwind'])} | |")
    sel = next(((t, pv, pl) for n, t, pv, pl in vs if n == pick), (None, None, None))
    L += ['', f'**Elegida: {pick}** (regla de plan {sel[2]}, vista previa {sel[1]}).' if pick else '**Sin datos.**']
    res = {'elegida': pick, 'tau': sel[0], 'vista_previa': sel[1], 'plan': sel[2], 'filas': rows, 'nivel_4': ref}
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'hibrido_val.md').write_text(txt, encoding='utf-8')
    (root / 'elegida.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    if res['elegida']:
        print(f"ELEGIDA {res['elegida']} {res['tau']} {res['vista_previa']} {res['plan']}")
    return 0 if res['elegida'] else 1


if __name__ == '__main__':
    sys.exit(main())
