"""Paso 3 del BC (protocolo §4.32): elección del modelo y de la forma de elegir.

**Modelo** (``modelos RUNS CALIB``): M0 (BC actual), M1 (bloque de plan), M2 (+ rating), M3 (M2 afinado en clima /
trick room). Elegibles: pasan la fase A (A1 top-1 ≥ 2 × azar, A2 NLL < PPO v4, A3 cada clase con ≥ 300 slots
≥ 0,8 × top-1 global) y NLL de prueba ≤ 1,372. Entre M1–M3 elegibles, el de mayor razón de calibración de Trick Room
en ``val`` (probabilidad del BC a τ = 1 / frecuencia humana, ``tr_calib --split val``). Si dos quedan a menos de 0,02,
el de menor NLL de validación. Si ninguno supera a M0, se queda M0.

**Forma de elegir** (``forma GRID``): el modelo elegido con τ = 1 y con top-p 0,95, en vivo en ``val``. Regla del
paso 2 de §4.31: entre las que tienen hábitos en la banda vigente (la de la escalera), la de menor tasa de victorias de
PPO v4 en clima + trick room; si ninguna, la más cercana a la banda.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

MODELS = ('M0', 'M1', 'M2', 'M3')
NLL_MAX = 1.372
RATIO_TIE = 0.02
MIN_SLOTS, CLASS_RATIO, RANDOM_FACTOR = 300, 0.8, 2.0
CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
DECODINGS = (('d_t1', '1.0', '1'), ('d_topp095', '1.0', '0.95'))  # (nombre, τ, top-p)


def model_dirs(runs: Path) -> Dict[str, Path]:
    return {'M0': runs / 'elegido', 'M1': runs / 'paso3' / 'm1', 'M2': runs / 'paso3' / 'm2', 'M3': runs / 'paso3' / 'm3'}


def phase_a(res: dict) -> Tuple[bool, Dict[str, bool]]:
    t = res['test']
    ref = res.get('test_ppo_v4') or {}
    thr = CLASS_RATIO * t['top1']
    checks = {'A1': t['top1'] >= RANDOM_FACTOR * t['azar'],
              'A2': bool(ref) and t['nll'] < ref['nll'],
              'A3': all(g['top1'] >= thr for c in CLASSES if (g := t.get(f'clase={c}')) and g['n'] >= MIN_SLOTS),
              'NLL ≤ 1,372': t['nll'] <= NLL_MAX}
    return all(checks.values()), checks


def ratio(calib: Optional[dict], group: str = 'val') -> Optional[float]:
    g = ((calib or {}).get('tr') or {}).get(group)
    if not g or not g.get('humanos'):
        return None
    return g['τ = 1'] / g['humanos']


def choose_model(rows: Dict[str, dict]) -> str:
    """``rows[m]`` = {'ok': bool, 'ratio': float | None, 'nll_val': float}."""
    base = rows.get('M0', {}).get('ratio')
    cand = {m: r for m, r in rows.items() if m != 'M0' and r.get('ok') and r.get('ratio') is not None}
    if not cand:
        return 'M0'
    top = max(r['ratio'] for r in cand.values())
    near = [m for m, r in cand.items() if r['ratio'] >= top - RATIO_TIE]
    best = min(near, key=lambda m: (cand[m]['nll_val'], m))
    if base is not None and cand[best]['ratio'] <= base:
        return 'M0'
    return best


def build_models(runs: Path, calib_root: Path) -> Tuple[str, dict]:
    rows: Dict[str, dict] = {}
    for m, d in model_dirs(runs).items():
        f = d / 'bc_result.json'
        if not f.is_file():
            rows[m] = {'ok': False, 'falta': True}
            continue
        res = json.loads(f.read_text(encoding='utf-8'))
        ok, checks = phase_a(res)
        cf = calib_root / f'calib_{m.lower()}' / 'tr_calib.json'
        cal = json.loads(cf.read_text(encoding='utf-8')) if cf.is_file() else None
        rows[m] = {'ok': ok, 'checks': checks, 'nll_test': res['test']['nll'], 'nll_val': (res.get('val_todo') or res['val'])['nll'],
                   'top1_test': res['test']['top1'], 'ratio': ratio(cal), 'ratio_t1': ratio(cal, 'turno 1'),
                   'checkpoint': str(d / 'bc.pt')}
    pick = choose_model(rows)
    f = lambda v, k=3: '—' if v is None else f'{v:.{k}f}'  # noqa: E731
    L = ['# Paso 3 del BC: elección del modelo (protocolo §4.32)', '',
         '| Modelo | Fase A + NLL ≤ 1,372 | NLL prueba | Top-1 prueba | NLL val | Razón TR (val) | Razón TR turno 1 (val) |',
         '|---|---|---|---|---|---|---|']
    names = {'M0': 'M0 (BC actual)', 'M1': 'M1 (bloque de plan)', 'M2': 'M2 (+ rating)', 'M3': 'M3 (M2 afinado clima / TR)'}
    for m in MODELS:
        r = rows.get(m, {})
        if r.get('falta'):
            L.append(f'| {names[m]} | sin datos | | | | | |')
            continue
        bad = [k for k, v in r['checks'].items() if not v]
        nm = f'**{names[m]}**' if m == pick else names[m]
        L.append(f"| {nm} | {'✅' if r['ok'] else '❌ ' + ', '.join(bad)} | {f(r['nll_test'])} | "
                 f"{100 * r['top1_test']:.1f} % | {f(r['nll_val'])} | {f(r['ratio'], 2)} | {f(r['ratio_t1'], 2)} |")
    L += ['', f'**Elegido: {names[pick]}.**']
    res = {'elegido': pick, 'checkpoint': rows[pick].get('checkpoint'), 'filas': rows}
    return '\n'.join(L) + '\n', res


def build_decoding(grid: Path) -> Tuple[str, dict]:
    from showdown.human_bc.habit_band import band
    from showdown.human_bc.variant_select import BC, L4, band_distance, choose, stats
    rows = {n: stats(grid / n, BC) for n, _t, _p in DECODINGS}
    ref = stats(grid / 'ref_l4', L4)
    pick, in_band = choose(rows)
    hb = band()
    fmt = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    L = ['# Paso 3 del BC: forma de elegir en `val` (protocolo §4.32 / §4.31 paso 2)', '',
         f"Banda: Protect {hb['protect'][0]:g}–{hb['protect'][1]:g} %, cambios {hb['cambios'][0]:g}–{hb['cambios'][1]:g} % "
         f"({hb['fuente']}).", '',
         '| Forma | τ | top-p | Partidas | PPO v4 gana (clima + TR) | Protect | Cambios | Plan clima | Plan TR | '
         'Plan tailwind | Banda |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for n, tau, tp in DECODINGS:
        r = rows[n]
        if not r.get('n'):
            L.append(f'| {n} | {tau} | {tp} | 0 | sin datos | | | | | | |')
            continue
        nm = f'**{n}**' if n == pick else n
        L.append(f"| {nm} | {tau} | {tp} | {r['n']} | {fmt(r['wr_clave'])} | {fmt(r['protect'])} | {fmt(r['cambios'])} | "
                 f"{fmt(r['plan_clima'])} | {fmt(r['plan_trick_room'])} | {fmt(r['plan_tailwind'])} | "
                 f"{'✅' if band_distance(r) == 0 else '❌'} |")
    if ref.get('n'):
        L.append(f"| nivel 4 (referencia) | — | — | {ref['n']} | {fmt(ref['wr_clave'])} | {fmt(ref['protect'])} | "
                 f"{fmt(ref['cambios'])} | {fmt(ref['plan_clima'])} | {fmt(ref['plan_trick_room'])} | "
                 f"{fmt(ref['plan_tailwind'])} | |")
    sel = next(((t, p) for n, t, p in DECODINGS if n == pick), (None, None))
    L += ['', (f'**Elegida: {pick}** (τ = {sel[0]}, top-p {sel[1]})'
               + ('' if in_band else '; ninguna queda en la banda: se elige la más cercana') + '.') if pick
          else '**Sin datos.**']
    return '\n'.join(L) + '\n', {'elegida': pick, 'tau': sel[0], 'top_p': sel[1], 'en_banda': in_band,
                                 'filas': rows, 'nivel_4': ref}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    if argv[0] == 'modelos':
        runs, calib = Path(argv[1]).expanduser(), Path(argv[2]).expanduser()
        txt, res = build_models(runs, calib)
        (calib / 'paso3_modelo.md').write_text(txt, encoding='utf-8')
        (calib / 'paso3_modelo.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str),
                                                 encoding='utf-8')
        print(txt)
        print(f"ELEGIDO {res['elegido']} {res['checkpoint']}")
        return 0
    if argv[0] == 'forma':
        grid = Path(argv[1]).expanduser()
        txt, res = build_decoding(grid)
        (grid / 'paso3_forma.md').write_text(txt, encoding='utf-8')
        (grid / 'paso3_forma.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
        print(txt)
        if res['elegida']:
            print(f"ELEGIDA {res['elegida']} {res['tau']} {res['top_p']}")
        return 0 if res['elegida'] else 1
    raise SystemExit('uso: step3_select modelos RUNS CALIB | forma GRID')


if __name__ == '__main__':
    sys.exit(main())
