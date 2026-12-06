"""Fase B del baseline 5 (BC): validación en vivo (protocolo §4.26, criterios 4–6 e hipótesis H-BC1).

Lee los ``policy_diag --context`` de la cola ``human_bc_phase_b_queue.sh``:

- ``cls_ppo_s{s}_{clase}.json``: PPO v4 contra el BC y contra el nivel 4 con equipos rivales de una sola clase
  (clima, trick_room, tailwind) y **semillas pareadas** (misma semilla y mismo equipo por partida ``g``);
- ``hab_{fam}_s{s}.json``: PPO v4 / DDQN v3 contra el BC, el nivel 3 y el nivel 4 con el sorteo normal de equipos;
- ``serie_ppo_s0.json``: series BO3 contra el BC (prueba de integración de su memoria de serie).

Criterios (fijados en §4.26 antes de medir):
4. Hábitos del BC: Protect 6–14 % y cambios voluntarios 3–9 % de sus acciones, frente a PPO v4 y frente a DDQN v3
   (desvío: el arnés no enfrenta el BC al nivel 3, que no es un agente RL; DDQN v3 lo reemplaza).
5. Activación del plan del BC en clima / trick room / tailwind ≥ la del nivel 4 en las mismas partidas pareadas.
6. H-BC1: PPO v4 gana menos contra el BC que contra el nivel 4 en clima y en trick room. McNemar exacto unilateral
   pareado por (semilla, partida), α = 0,05 en cada arquetipo. Expectativa pre-registrada: ≥ 8 pts.

    python -m showdown.human_bc.phase_b_report ~/iapsvgc_runs/human_bc/fase_b
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BC = 'human_bc'
L3 = 'greedy_joint_arq3'
L4 = 'greedy_joint_arq4'
NAMES = {BC: 'BC', L3: 'nivel 3', L4: 'nivel 4'}
SEEDS = (0, 1, 2)
PLAN_CLASSES = ('clima', 'trick_room', 'tailwind')
TEST_CLASSES = ('clima', 'trick_room')
PLAN_EVENT = {'clima': 'clima_activado', 'trick_room': 'trick_room_activado', 'tailwind': 'tailwind_activado',
              'terreno': 'campo_activado'}
ALPHA = 0.05
EXPECT_PTS = 8.0
MAX_FOE_EXC = 0.01


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def binom_upper_p(k: int, n: int) -> float:
    """P(X ≥ k) con X ~ Bin(n, 1/2): McNemar exacto unilateral."""
    if n <= 0:
        return 1.0
    return min(1.0, sum(math.comb(n, i) for i in range(k, n + 1)) / (1 << n))  # entero exacto: 2.0 ** n desborda con n > 1023


def mcnemar_less(pairs: List[Tuple[int, int]]) -> Dict[str, float]:
    """pairs = (gana contra el nivel 4, gana contra el BC). H1: gana menos contra el BC."""
    b = sum(1 for a, c in pairs if a and not c)   # gana a L4, pierde con BC
    c = sum(1 for a, cc in pairs if cc and not a)
    n = len(pairs)
    return {'n': n, 'wr_l4': 100.0 * sum(a for a, _ in pairs) / n if n else float('nan'),
            'wr_bc': 100.0 * sum(x for _, x in pairs) / n if n else float('nan'),
            'b': b, 'c': c, 'diff': 100.0 * (b - c) / n if n else float('nan'), 'p': binom_upper_p(b, b + c)}


def paired(runs: Path, clase: str, fam: str = 'ppo') -> List[Tuple[int, int]]:
    out = []
    for s in SEEDS:
        d = _load(runs / f'cls_{fam}_s{s}_{clase}.json') or {}
        by = defaultdict(dict)
        for g in d.get('partidas') or []:
            by[g.get('g')][g.get('rival')] = int(g.get('res') == 'win')
        out += [(v[L4], v[BC]) for _g, v in sorted(by.items(), key=lambda kv: kv[0]) if L4 in v and BC in v]
    return out


def plan_rate(runs: Path, clase: str, foe: str) -> Tuple[float, int]:
    ev, n = PLAN_EVENT[clase], 0
    act = 0
    for s in SEEDS:
        for g in (_load(runs / f'cls_ppo_s{s}_{clase}.json') or {}).get('partidas') or []:
            if g.get('rival') == foe:
                n += 1
                act += int(((g.get('eventos') or {}).get('rival') or {}).get(ev, 0) > 0)
    return (100.0 * act / n if n else float('nan')), n


def habits(paths: List[Path], foe: str) -> Dict[str, float]:
    tot: Counter = Counter()
    n = 0
    for p in paths:
        for g in (_load(p) or {}).get('partidas') or []:
            if g.get('rival') == foe:
                n += 1
                tot.update(((g.get('eventos') or {}).get('rival') or {}))
    a = tot.get('acciones', 0)
    pct = (lambda k: 100.0 * tot.get(k, 0) / a if a else float('nan'))  # noqa: E731
    return {'partidas': n, 'acciones': a, 'protect': pct('protect'), 'cambio_voluntario': pct('cambio_voluntario')}


def guard(paths: List[Path]) -> Dict[str, float]:
    dec = exc = 0
    errs: Counter = Counter()
    copies: Counter = Counter()
    pikl: Counter = Counter()
    plan: Counter = Counter()
    for p in paths:
        g = ((_load(p) or {}).get('rival_decisiones') or {}).get(BC) or {}
        dec += int(g.get('decisions', 0))
        exc += int(g.get('exceptions', 0))
        errs.update(g.get('by_error') or {})
        copies.update(g.get('copias') or {})
        pikl.update(g.get('pikl') or {})
        plan.update(g.get('plan') or {})
    return {'decisiones': dec, 'excepciones': exc, 'tasa': exc / dec if dec else float('nan'), 'errores': dict(errs),
            'copias': dict(copies), 'pikl': pikl_summary(pikl), 'plan': dict(plan),
            'forzadas': (plan.get('forzado', 0) / dec) if dec else None}


def pikl_summary(c) -> dict:
    """Contadores de piKL (§4.33): cobertura del núcleo 0,95 del BC sobre las decisiones con puntajes."""
    c = dict(c or {})
    n = int(c.get('con_puntajes', 0))
    return {**c, 'cobertura': (c.get('en_nucleo', 0) / n) if n else None}


def _bc_mode() -> str:
    """Cómo jugó el BC (variables de la cola; §4.27)."""
    import os
    tau = os.environ.get('HUMAN_BC_TEMPERATURE', '').strip() or '1.0'
    pm = os.environ.get('HUMAN_BC_PREVIEW_MODE', '').strip() or 'bc'
    combate = 'juega su acción más probable (τ = 0)' if float(tau) == 0 else f'muestrea a τ = {tau}'
    plan = os.environ.get('HUMAN_BC_PLAN', '').strip()
    regla = f'; regla de plan `{plan}` (§4.29)' if plan else ''
    tp = os.environ.get('HUMAN_BC_TOP_P', '').strip()
    rec = f'; sorteo recortado top-p {tp}' if tp and float(tp) < 1 else ''
    lam = os.environ.get('HUMAN_BC_PIKL_LAMBDA', '').strip()
    kl = f'; piKL con el nivel 4, λ = {lam} (§4.33)' if lam else ''
    ck = os.environ.get('HUMAN_BC_CHECKPOINT', '').strip()
    mod = f' Modelo: `{"/".join(ck.split("/")[-3:-1])}`.' if ck else ''
    return f'El BC {combate}{rec}{kl}; vista previa `{pm}`{regla}.{mod}'


def mark(ok: bool) -> str:
    return '✅' if ok else '❌'


def build(runs: Path, label: str = '') -> Tuple[str, dict]:
    files = sorted(runs.glob('*.json'))
    L = ['# Fase B del baseline 5 (BC): validación en vivo (protocolo §4.26)'
         + (f' — {label}' if label else ''), '',
         'Partidas sobre `eval`, PPO v4 = M s0–s2, DDQN v3 = L4 s0–s2, nivel 4 v2. ' + _bc_mode(), '']
    res: dict = {}
    # 0. integridad
    gd = guard(files)
    ok_g = gd['decisiones'] > 0 and gd['tasa'] <= MAX_FOE_EXC
    res['integridad'] = {**gd, 'ok': ok_g}
    ser = (_load(runs / 'serie_ppo_s0.json') or {}).get('series') or {}
    sr = (ser.get('por_rival') or {}).get(BC) or {}
    L += ['## 0. Integridad', '',
          f"- Decisiones del BC: {gd['decisiones']}; excepciones: {gd['excepciones']} "
          f"({100 * gd['tasa']:.2f} %) {mark(ok_g)} (tope {100 * MAX_FOE_EXC:.0f} %)"
          + (f"; errores: {gd['errores']}" if gd['errores'] else '') + '.',
          f"- Partidas del BC por modelo (general o copia por arquetipo, criterio 3): {gd['copias'] or '—'}.",
          *([f"- Regla de plan (§4.34, descriptivo): {gd['plan'].get('forzado', 0)} decisiones forzadas de {gd['decisiones']} "
             f"({100 * gd['forzadas']:.1f} %); sin acción legal del plan: {gd['plan'].get('no_legal', 0)}."]
            if gd['plan'] and gd['forzadas'] is not None else []),
          *([f"- piKL (§4.33): {gd['pikl'].get('con_puntajes', 0)} decisiones con puntajes del nivel 4 de "
             f"{gd['pikl'].get('decisiones', 0)}; cobertura del núcleo 0,95 del BC "
             f"{100 * gd['pikl']['cobertura']:.1f} %; sin puntajes {gd['pikl'].get('sin_puntajes', 0)}, "
             f"errores {gd['pikl'].get('error', 0)}."] if gd['pikl'].get('decisiones') else []),
          f"- Series BO3 contra el BC (memoria de serie del BC en uso): {sr.get('n_series', 0)} series; PPO v4 gana "
          + (f"{100 * sr['wr_series']:.1f} %" if sr.get('n_series') else '—') + '.', '']
    # 4. hábitos
    L += ['## 4. Hábitos del BC (% de sus acciones)', '',
          '| Frente a | Rival | Partidas | Protect | Cambios voluntarios | Banda |', '|---|---|---|---|---|---|']
    ok4 = True
    from showdown.human_bc.habit_band import band as habit_band, in_band
    hb = habit_band()
    res['banda_habitos'] = {'protect': list(hb['protect']), 'cambios': list(hb['cambios']), 'fuente': hb['fuente']}
    for fam, name in (('ppo', 'PPO v4'), ('ddqn', 'DDQN v3')):
        paths = [p for p in files if p.name.startswith((f'hab_{fam}_', f'cls_{fam}_'))]
        for foe in (BC, L4, L3):
            h = habits(paths, foe)
            if not h['partidas']:
                continue
            band = in_band(h['protect'], h['cambio_voluntario'], hb)
            if foe == BC:
                ok4 = ok4 and band
                res.setdefault('habitos', {})[fam] = {**h, 'banda': band}
            L.append(f"| {name} | {NAMES[foe]} | {h['partidas']} | {h['protect']:.1f} % | "
                     f"{h['cambio_voluntario']:.1f} % | {mark(band) if foe == BC else '(referencia)'} |")
    ok4 = ok4 and bool(res.get('habitos'))
    L += ['', f'**Criterio 4: {"cumple" if ok4 else "no cumple"}.** Banda: Protect {hb["protect"][0]:g}–'
              f'{hb["protect"][1]:g} %, cambios {hb["cambios"][0]:g}–{hb["cambios"][1]:g} % ({hb["fuente"]}).', '']
    # 5. planes
    L += ['## 5. Activación del plan (% de partidas en que el rival activó el de su clase)', '',
          '| Clase | Partidas | BC | Nivel 4 | BC ≥ nivel 4 |', '|---|---|---|---|---|']
    ok5 = True
    for c in PLAN_CLASSES:
        rb, nb = plan_rate(runs, c, BC)
        r4, _n4 = plan_rate(runs, c, L4)
        if not nb:
            ok5 = False
            L.append(f'| {c} | 0 | — | — | sin datos |')
            continue
        ok = rb >= r4
        ok5 = ok5 and ok
        res.setdefault('planes', {})[c] = {'bc': rb, 'l4': r4, 'n': nb, 'ok': ok}
        L.append(f'| {c} | {nb} | {rb:.1f} % | {r4:.1f} % | {mark(ok)} |')
    L += ['', f'**Criterio 5: {"cumple" if ok5 else "no cumple"}.**', '']
    # 6. H-BC1
    L += ['## 6. H-BC1: PPO v4 contra el BC frente al nivel 4 (pares por semilla y equipo)', '',
          '| Clase | Pares | Gana a nivel 4 | Gana al BC | Diferencia | b / c | p (unilateral) | Confirma | ≥ 8 pts |',
          '|---|---|---|---|---|---|---|---|---|']
    ok6, exp6 = True, True
    for c in TEST_CLASSES + ('tailwind',):
        m = mcnemar_less(paired(runs, c))
        if not m['n']:
            L.append(f'| {c} | 0 | — | — | — | — | — | sin datos | — |')
            if c in TEST_CLASSES:
                ok6 = False
            continue
        conf = m['p'] < ALPHA
        test = c in TEST_CLASSES
        if test:
            ok6 = ok6 and conf
            exp6 = exp6 and m['diff'] >= EXPECT_PTS
            res.setdefault('h_bc1', {})[c] = {**m, 'confirma': conf}
        L.append(f"| {c}{'' if test else ' (descriptivo)'} | {m['n']} | {m['wr_l4']:.1f} % | {m['wr_bc']:.1f} % | "
                 f"{m['diff']:+.1f} pts | {m['b']} / {m['c']} | {m['p']:.4f} | "
                 f"{mark(conf) if test else '—'} | {mark(m['diff'] >= EXPECT_PTS) if test else '—'} |")
    L += ['', f'**Criterio 6 (H-BC1, α = 0,05 por arquetipo): {"se confirma" if ok6 else "no se confirma"}.** '
              f'Expectativa de ≥ 8 pts: {"se cumple" if exp6 else "no se cumple"}.', '']
    # 6b. H-BC1 ampliado (§4.32, nivel 1 del tablero): DDQN v3 en clima / trick room y PPO v4 en tailwind.
    L += ['## 6b. H-BC1 ampliado (§4.32): DDQN v3 y tailwind', '',
          '| Familia | Clase | Pares | Gana a nivel 4 | Gana al BC | Diferencia | b / c | p (unilateral) | Confirma |',
          '|---|---|---|---|---|---|---|---|---|']
    for fam, name, c in (('ddqn', 'DDQN v3', 'clima'), ('ddqn', 'DDQN v3', 'trick_room'), ('ppo', 'PPO v4', 'tailwind')):
        m = mcnemar_less(paired(runs, c, fam))
        if not m['n']:
            L.append(f'| {name} | {c} | 0 | — | — | — | — | — | sin datos |')
            continue
        conf = m['p'] < ALPHA
        res.setdefault('h_bc1_amp', {})[f'{fam}:{c}'] = {**m, 'confirma': conf}
        L.append(f"| {name} | {c} | {m['n']} | {m['wr_l4']:.1f} % | {m['wr_bc']:.1f} % | {m['diff']:+.1f} pts | "
                 f"{m['b']} / {m['c']} | {m['p']:.4f} | {mark(conf)} |")
    L.append('')
    allok = ok_g and ok4 and ok5 and ok6
    res.update({'criterio_4': ok4, 'criterio_5': ok5, 'criterio_6': ok6, 'expectativa_8': exp6, 'pasa_b': allok})
    L += ['## Conclusión', '',
          f"- Fase B: **{'pasa' if allok else 'no pasa'}** (integridad {mark(ok_g)}, hábitos {mark(ok4)}, planes "
          f"{mark(ok5)}, H-BC1 {mark(ok6)}).",
          '- Si pasa A y B, el BC entra como baseline 5 en la mezcla de entrenamiento (fase pre-registrada aparte) y '
          'como rival de la métrica secundaria por arquetipo (§4.26).']
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    runs = Path(argv[0]).expanduser()
    txt, res = build(runs, argv[1] if len(argv) > 1 else '')
    (runs / 'fase_b_report.md').write_text(txt, encoding='utf-8')
    (runs / 'fase_b_result.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
