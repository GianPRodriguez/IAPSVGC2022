"""Elección de la variante del BC en `val` (protocolo §4.27; docs/human_bc_spec.md §5).

Variantes = temperatura del combate (1,0 / 0,5 / 0,3 / 0 = determinista) × vista previa (``bc`` con sorteo,
``bc_greedy``, ``arq`` = regla de arquetipos del nivel 3). Todas con el mismo BC elegido (`cero_todo`), sin reentrenar.

Datos: ``<val>/<variante>/cls_ppo_s{s}_{clase}.json`` (PPO v4 contra el BC, equipos de una clase, semillas
pareadas) y ``<val>/ref_l4/...`` (lo mismo contra el nivel 4, referencia).

**Regla (fijada en §4.27 antes de medir):**
1. Elegibles: hábitos del BC dentro de la banda (Protect 6–14 %, cambios voluntarios 3–9 % de sus acciones).
2. Entre las elegibles, la que deja a PPO v4 con **menor tasa de victorias en clima + trick room**. Si dos quedan a
   menos de 1 pt, la de mayor activación media del plan (clima, trick room, tailwind).
3. Si ninguna es elegible: la más cercana a la banda (suma de distancias fuera de ella); desempate por la menor tasa
   de victorias de PPO v4.

    python -m showdown.human_bc.variant_select ~/iapsvgc_runs/human_bc/variantes_val
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BC = 'human_bc'
L4 = 'greedy_joint_arq4'
SEEDS = (0, 1, 2)
CLASSES = ('clima', 'trick_room', 'tailwind')
KEY = ('clima', 'trick_room')
PLAN_EVENT = {'clima': 'clima_activado', 'trick_room': 'trick_room_activado', 'tailwind': 'tailwind_activado'}
TIE_PTS = 1.0
TAUS = ('1.0', '0.5', '0.3', '0')
PREVIEWS = ('bc', 'bc_greedy', 'arq')


def variants() -> List[Tuple[str, str, str]]:
    """(nombre, τ, vista previa) de la rejilla, en un orden fijo."""
    return [(f't{t.replace(".", "")}_{p}', t, p) for t in TAUS for p in PREVIEWS]


def _games(d: Path, foe: str) -> List[Tuple[str, dict]]:
    out = []
    for s in SEEDS:
        for c in CLASSES:
            try:
                data = json.loads((d / f'cls_ppo_s{s}_{c}.json').read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            out += [(c, g) for g in data.get('partidas') or [] if g.get('rival') == foe]
    return out


def stats(d: Path, foe: str) -> Dict[str, float]:
    g = _games(d, foe)
    if not g:
        return {'n': 0}
    key = [x for c, x in g if c in KEY]
    tot: Counter = Counter()
    for _c, x in g:
        tot.update(((x.get('eventos') or {}).get('rival') or {}))
    a = tot.get('acciones', 0) or 1
    plans = {}
    for c in CLASSES:
        xs = [x for cc, x in g if cc == c]
        plans[c] = 100.0 * sum(int(((x.get('eventos') or {}).get('rival') or {}).get(PLAN_EVENT[c], 0) > 0)
                               for x in xs) / len(xs) if xs else float('nan')
    return {'n': len(g), 'n_clave': len(key),
            'wr_clave': 100.0 * sum(int(x.get('res') == 'win') for x in key) / len(key) if key else float('nan'),
            'protect': 100.0 * tot.get('protect', 0) / a, 'cambios': 100.0 * tot.get('cambio_voluntario', 0) / a,
            **{f'plan_{c}': v for c, v in plans.items()},
            'plan_media': sum(plans.values()) / len(plans)}


def band_distance(r: Dict[str, float]) -> float:
    """Distancia fuera de la banda de hábitos vigente (``habit_band.band``; por defecto la de §4.26)."""
    from showdown.human_bc.habit_band import band
    hb = band()
    d = 0.0
    for v, (lo, hi) in ((r['protect'], hb['protect']), (r['cambios'], hb['cambios'])):
        d += max(0.0, lo - v) + max(0.0, v - hi)
    return d


def choose(rows: Dict[str, Dict[str, float]]) -> Tuple[Optional[str], bool]:
    """(variante elegida, si cumplía la banda)."""
    ok = {k: r for k, r in rows.items() if r.get('n') and band_distance(r) == 0.0}
    if ok:
        best = min(r['wr_clave'] for r in ok.values())
        near = [k for k, r in ok.items() if r['wr_clave'] <= best + TIE_PTS]
        return max(near, key=lambda k: (ok[k]['plan_media'], -ok[k]['wr_clave'])), True
    have = {k: r for k, r in rows.items() if r.get('n')}
    if not have:
        return None, False
    return min(have, key=lambda k: (band_distance(have[k]), have[k]['wr_clave'])), False


def build(root: Path) -> Tuple[str, dict]:
    rows = {name: stats(root / name, BC) for name, _t, _p in variants()}
    ref = stats(root / 'ref_l4', L4)
    pick, in_band = choose(rows)
    L = ['# Variantes del BC en `val` (protocolo §4.27)', '',
         'PPO v4 s0–s2 contra cada variante, con equipos rivales de clima, trick room y tailwind de `val` y semillas '
         'pareadas. Hábitos en % de las acciones del BC.', '',
         '| Variante | τ | Vista previa | Partidas | PPO v4 gana (clima + TR) | Protect | Cambios | Plan clima | '
         'Plan TR | Plan tailwind | Banda |', '|---|---|---|---|---|---|---|---|---|---|---|']
    f = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    for name, t, p in variants():
        r = rows[name]
        if not r.get('n'):
            L.append(f'| {name} | {t} | {p} | 0 | sin datos | | | | | | |')
            continue
        mark = '✅' if band_distance(r) == 0 else '❌'
        nm = f'**{name}**' if name == pick else name
        L.append(f"| {nm} | {t} | {p} | {r['n']} | {f(r['wr_clave'])} | {f(r['protect'])} | {f(r['cambios'])} | "
                 f"{f(r['plan_clima'])} | {f(r['plan_trick_room'])} | {f(r['plan_tailwind'])} | {mark} |")
    if ref.get('n'):
        L.append(f"| nivel 4 (referencia) | — | — | {ref['n']} | {f(ref['wr_clave'])} | {f(ref['protect'])} | "
                 f"{f(ref['cambios'])} | {f(ref['plan_clima'])} | {f(ref['plan_trick_room'])} | "
                 f"{f(ref['plan_tailwind'])} | |")
    sel = next(((t, p) for n, t, p in variants() if n == pick), (None, None))
    L += ['', (f'**Elegida: {pick}** (τ = {sel[0]}, vista previa {sel[1]})'
               + ('' if in_band else '; ninguna variante cumple la banda: se elige la más cercana (regla 3)') + '.')
          if pick else '**Sin datos.**']
    res = {'elegida': pick, 'tau': sel[0], 'vista_previa': sel[1], 'en_banda': in_band, 'filas': rows,
           'nivel_4': ref}
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'variantes_val.md').write_text(txt, encoding='utf-8')
    (root / 'elegida.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    if res['elegida']:
        print(f"ELEGIDA {res['elegida']} {res['tau']} {res['vista_previa']}")
    return 0 if res['elegida'] else 1


if __name__ == '__main__':
    sys.exit(main())
