"""Paso 4 del BC (protocolo §4.33): elección de λ de piKL en ``val``.

Candidatos: λ con cobertura del núcleo 0,95 del BC ≥ 90 % (en vivo) y hábitos en la banda vigente. Entre ellos, el de
menor tasa de victorias de PPO v4 en clima + trick room; empate ≤ 1 pt → mayor activación media de planes. Sin
candidatos: entre los de cobertura ≥ 90 %, el más cercano a la banda; si ninguno llega al 90 %, el de mayor cobertura.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple

LAMBDAS = (('l5', '5'), ('l10', '10'), ('l25', '25'), ('l50', '50'))
COVERAGE_MIN = 0.90
TIE_PTS = 1.0


def coverage(d: Path) -> Dict[str, float]:
    c: Counter = Counter()
    for f in sorted(d.glob('*.json')):
        g = ((json.loads(f.read_text(encoding='utf-8')).get('rival_decisiones') or {}).get('human_bc') or {})
        c.update(g.get('pikl') or {})
    from showdown.human_bc.phase_b_report import pikl_summary
    return pikl_summary(c)


def choose(rows: Dict[str, dict]) -> Tuple[Optional[str], str]:
    """(λ elegido, motivo). ``rows[n]`` = stats de ``variant_select`` + 'cobertura' + 'banda' (distancia)."""
    have = {k: r for k, r in rows.items() if r.get('n')}
    if not have:
        return None, 'sin datos'
    cov = {k: r for k, r in have.items() if (r.get('cobertura') or 0) >= COVERAGE_MIN}
    ok = {k: r for k, r in cov.items() if r['banda'] == 0.0}
    if ok:
        best = min(r['wr_clave'] for r in ok.values())
        near = [k for k, r in ok.items() if r['wr_clave'] <= best + TIE_PTS]
        return max(near, key=lambda k: (ok[k]['plan_media'], -ok[k]['wr_clave'])), 'candidato'
    if cov:
        return min(cov, key=lambda k: (cov[k]['banda'], cov[k]['wr_clave'])), 'sin candidatos: el más cercano a la banda'
    return max(have, key=lambda k: (have[k].get('cobertura') or 0)), 'ninguno con cobertura ≥ 90 %: el de mayor cobertura'


def build(grid: Path) -> Tuple[str, dict]:
    from showdown.human_bc.habit_band import band
    from showdown.human_bc.variant_select import BC, L4, band_distance, stats
    rows = {}
    for n, _lam in LAMBDAS:
        r = stats(grid / n, BC)
        if r.get('n'):
            r['cobertura'] = coverage(grid / n).get('cobertura')
            r['banda'] = band_distance(r)
        rows[n] = r
    ref = stats(grid / 'ref_l4', L4)
    pick, why = choose(rows)
    hb = band()
    fmt = lambda v: '—' if v is None or v != v else f'{v:.1f} %'  # noqa: E731
    L = ['# Paso 4 del BC: λ de piKL en `val` (protocolo §4.33)', '',
         f"Banda: Protect {hb['protect'][0]:g}–{hb['protect'][1]:g} %, cambios {hb['cambios'][0]:g}–{hb['cambios'][1]:g} %. "
         'Cobertura = % de decisiones con puntajes cuyo par elegido está en el núcleo 0,95 del BC (umbral 90 %).', '',
         '| λ | Partidas | Cobertura del núcleo | PPO v4 gana (clima + TR) | Protect | Cambios | Plan clima | Plan TR | '
         'Plan tailwind | Banda |', '|---|---|---|---|---|---|---|---|---|---|']
    for n, lam in LAMBDAS:
        r = rows[n]
        if not r.get('n'):
            L.append(f'| {lam} | 0 | sin datos | | | | | | | |')
            continue
        cv = r.get('cobertura')
        nm = f'**{lam}**' if n == pick else lam
        L.append(f"| {nm} | {r['n']} | {fmt(None if cv is None else 100 * cv)} | {fmt(r['wr_clave'])} | "
                 f"{fmt(r['protect'])} | {fmt(r['cambios'])} | {fmt(r['plan_clima'])} | {fmt(r['plan_trick_room'])} | "
                 f"{fmt(r['plan_tailwind'])} | {'✅' if r['banda'] == 0 else '❌'} |")
    if ref.get('n'):
        L.append(f"| nivel 4 (referencia) | {ref['n']} | — | {fmt(ref['wr_clave'])} | {fmt(ref['protect'])} | "
                 f"{fmt(ref['cambios'])} | {fmt(ref['plan_clima'])} | {fmt(ref['plan_trick_room'])} | "
                 f"{fmt(ref['plan_tailwind'])} | |")
    lam = dict(LAMBDAS).get(pick)
    L += ['', f'**Elegido: λ = {lam}** ({why}).' if pick else '**Sin datos.**']
    return '\n'.join(L) + '\n', {'elegido': pick, 'lambda': lam, 'motivo': why, 'filas': rows, 'nivel_4': ref}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    grid = Path(argv[0]).expanduser()
    txt, res = build(grid)
    (grid / 'paso4_lambda.md').write_text(txt, encoding='utf-8')
    (grid / 'paso4_lambda.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print(txt)
    if res['elegido']:
        print(f"ELEGIDO {res['elegido']} {res['lambda']}")
    return 0 if res['elegido'] else 1


if __name__ == '__main__':
    sys.exit(main())
