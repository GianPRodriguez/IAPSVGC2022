"""Baseline 5 híbrido (protocolo §4.34): elección del candidato en ``val`` por chequeos alineados con el tablero.

Chequeos (6): hábitos en la banda; activación del plan ≥ nivel 4 en clima, trick room y tailwind; PPO v4 gana menos
que contra el nivel 4 en clima + trick room y en tailwind. Gana el de más chequeos; empate → menor victoria de PPO v4
en clima + trick room; empate a ≤ 1 pt → mayor activación media de planes.

    python -m showdown.human_bc.hybrid_board_select ~/iapsvgc_runs/human_bc/hibrido_tablero_val
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from showdown.human_bc.variant_select import BC, CLASSES, L4, TIE_PTS, _games, band_distance, stats

# (nombre, red: m3 | m0, τ, top-p, regla de plan, vista previa)
CANDIDATES: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ('k_tr_bc', 'm3', '1.0', '0.95', 'tr', 'bc'),
    ('k_tr_arq', 'm3', '1.0', '0.95', 'tr', 'arq'),
    ('k_plan_bc', 'm3', '1.0', '0.95', 'plan', 'bc'),
    ('k_plan_arq', 'm3', '1.0', '0.95', 'plan', 'arq'),
    ('htr_arq', 'm0', '0', '1', 'tr', 'arq'),
)


def wr_class(d: Path, foe: str, cls: str) -> float:
    g = [x for c, x in _games(d, foe) if c == cls]
    return 100.0 * sum(int(x.get('res') == 'win') for x in g) / len(g) if g else float('nan')


def row(d: Path, foe: str) -> Dict[str, float]:
    r = stats(d, foe)
    if r.get('n'):
        r['wr_tailwind'] = wr_class(d, foe, 'tailwind')
    return r


def checks(r: Dict[str, float], ref: Dict[str, float]) -> Dict[str, bool]:
    c = {'banda': band_distance(r) == 0.0}
    for cls in CLASSES:
        c[f'plan {cls}'] = r[f'plan_{cls}'] >= ref[f'plan_{cls}']
    c['PPO v4 < nivel 4 (clima + TR)'] = r['wr_clave'] < ref['wr_clave']
    c['PPO v4 < nivel 4 (tailwind)'] = r['wr_tailwind'] < ref['wr_tailwind']
    return c


def choose(rows: Dict[str, Dict[str, float]], ref: Dict[str, float]) -> Optional[str]:
    have = {k: r for k, r in rows.items() if r.get('n')}
    if not have or not ref.get('n'):
        return None
    score = {k: sum(checks(r, ref).values()) for k, r in have.items()}
    top = max(score.values())
    tied = {k: have[k] for k, s in score.items() if s == top}
    best = min(r['wr_clave'] for r in tied.values())
    near = [k for k, r in tied.items() if r['wr_clave'] <= best + TIE_PTS]
    return max(near, key=lambda k: (tied[k]['plan_media'], -tied[k]['wr_clave'], k))


def build(grid: Path) -> Tuple[str, dict]:
    from showdown.human_bc.habit_band import band
    rows = {n: row(grid / n, BC) for n, *_ in CANDIDATES}
    ref = row(grid / 'ref_l4', L4)
    pick = choose(rows, ref)
    hb = band()
    f = lambda v: '—' if v is None or v != v else f'{v:.1f} %'  # noqa: E731
    L = ['# Baseline 5 híbrido: elección en `val` (protocolo §4.34)', '',
         f"Banda: Protect {hb['protect'][0]:g}–{hb['protect'][1]:g} %, cambios {hb['cambios'][0]:g}–{hb['cambios'][1]:g} %.",
         '', '| Candidato | Red | τ / top-p | Regla | Vista previa | Partidas | PPO v4 gana (clima + TR) | PPO v4 gana '
         '(tailwind) | Protect | Cambios | Plan clima | Plan TR | Plan tailwind | Chequeos |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    res_rows: Dict[str, dict] = {}
    for n, net, tau, tp, plan, pv in CANDIDATES:
        r = rows[n]
        if not r.get('n') or not ref.get('n'):
            L.append(f'| {n} | {net.upper()} | {tau} / {tp} | {plan} | {pv} | 0 | sin datos | | | | | | | |')
            continue
        c = checks(r, ref)
        res_rows[n] = {**r, 'chequeos': c}
        nm = f'**{n}**' if n == pick else n
        L.append(f"| {nm} | {net.upper()} | {tau} / {tp} | {plan} | {pv} | {r['n']} | {f(r['wr_clave'])} | "
                 f"{f(r['wr_tailwind'])} | {f(r['protect'])} | {f(r['cambios'])} | {f(r['plan_clima'])} | "
                 f"{f(r['plan_trick_room'])} | {f(r['plan_tailwind'])} | {sum(c.values())} de {len(c)} |")
    if ref.get('n'):
        L.append(f"| nivel 4 (referencia) | — | — | — | — | {ref['n']} | {f(ref['wr_clave'])} | {f(ref['wr_tailwind'])} | "
                 f"{f(ref['protect'])} | {f(ref['cambios'])} | {f(ref['plan_clima'])} | {f(ref['plan_trick_room'])} | "
                 f"{f(ref['plan_tailwind'])} | |")
    sel = next((c for c in CANDIDATES if c[0] == pick), None)
    if pick:
        miss = [k for k, v in res_rows[pick]['chequeos'].items() if not v]
        L += ['', f'**Elegido: {pick}**' + (f' (falla en `val`: {", ".join(miss)})' if miss else ' (cumple los 6)') + '.']
    else:
        L += ['', '**Sin datos.**']
    out = {'elegido': pick, 'candidato': list(sel) if sel else None, 'filas': res_rows, 'nivel_4': ref}
    return '\n'.join(L) + '\n', out


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    grid = Path(argv[0]).expanduser()
    txt, res = build(grid)
    (grid / 'hibrido_tablero.md').write_text(txt, encoding='utf-8')
    (grid / 'hibrido_tablero.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print(txt)
    if res['elegido']:
        print('ELEGIDO ' + ' '.join(res['candidato']))
    return 0 if res['elegido'] else 1


if __name__ == '__main__':
    sys.exit(main())
