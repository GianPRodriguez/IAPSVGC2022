"""Informe de la fase 4 de PPO v4 / DDQN v3 (protocolo §4.25): nivel 4 v3, tarea auxiliar sin memoria y recompensa
con vida propia.

Partes (``<OUT>`` = carpeta de la cola ``phase4_queue.sh``; ``<MEM>`` = la de la fase 3, para N y M):

1. **Revalidación del nivel 4 v3** (``<OUT>/acts/rv_<fam>_s<k>_<variante>.json``; variantes ``v2``, ``v3a`` = solo
   menos azar, ``v3b`` = menos azar + lecturas). Regla de elección pre-registrada:
   - hábitos del rival: Protect 6–14 % y cambios 3–9 % de sus acciones;
   - dificultad: PPO v4 gana al menos 3 pts menos contra la variante que contra el nivel 3.
   Entre las que cumplen, la más difícil para PPO v4. Si ninguna cumple, se sigue con el v2 (queda registrado).
   ``python scripts/analysis/phase4_report.py select <OUT>`` escribe ``<OUT>/l4_version.json`` e imprime la versión.
2. **Brazo A (PPO): tarea auxiliar sin memoria** frente a N y M de la fase 3, mismas semillas de serie. Holm m = 3:
   - TA: A > N en series contra el nivel 4 (v2);
   - TMA: M > A en series contra el nivel 4 (¿la memoria suma sobre la tarea auxiliar?);
   - NA: A no inferior a N en partidas sueltas (3 heurísticas + nivel 3), margen −1,5 pts.
3. **Brazos R / C (PPO, DDQN): recompensa con vida propia** (``--reward-hp-self 1``) frente al control, mismo punto de
   partida (PPO v4 = M, DDQN v3 = L4) y misma mezcla (con el nivel 4 elegido en 1). Holm m = 4:
   - TR: R > C en series contra el nivel 4 elegido;
   - NR: R no inferior a C en partidas sueltas, margen −1,5 pts.
   Descriptivo: hábitos (cambios voluntarios, Protect) de R y C.

    python scripts/analysis/phase4_report.py <OUT> <MEM>      # escribe <OUT>/phase4_report.md
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.l3_report import FAMS, SEEDS, holm  # noqa: E402
from scripts.analysis.mem_report import (  # noqa: E402
    HABITS,
    L4,
    NI_FOES,
    _paired,
    series,
)

L3 = 'greedy_joint_arq3'
VARIANTS = ('v3a', 'v3b')
PROTECT_RANGE = (6.0, 14.0)
SWITCH_RANGE = (3.0, 9.0)
HARDER_PTS = 3.0


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _rates(evs: List[dict]) -> Dict[str, float]:
    tot: Dict[str, float] = defaultdict(float)
    for c in evs:
        for k, v in (c or {}).items():
            tot[k] += float(v)
    n = tot.get('acciones', 0.0)
    return {k: (100.0 * tot.get(k, 0.0) / n if n else float('nan')) for k in HABITS}


# ------------------------------------------------------------------------------------------------ 1. revalidación
def reval_stats(out: Path, fam: str, variant: str, foe: str) -> Dict[str, float]:
    """Tasa de victorias del agente y hábitos del rival (las 3 semillas juntas)."""
    wins, foe_ev, our_ev = [], [], []
    for k in SEEDS:
        for g in (_load(out / 'acts' / f'rv_{fam}_s{k}_{variant}.json') or {}).get('partidas') or []:
            if g.get('rival') != foe:
                continue
            wins.append(1 if g.get('res') == 'win' else 0)
            ev = g.get('eventos') or {}
            foe_ev.append(ev.get('rival') or {})
            our_ev.append(ev.get('nuestro') or {})
    r = {'n': float(len(wins)), 'win': (100.0 * sum(wins) / len(wins)) if wins else float('nan')}
    r.update({f'rival_{k}': v for k, v in _rates(foe_ev).items()})
    r.update({f'agente_{k}': v for k, v in _rates(our_ev).items()})
    return r


def select_version(out: Path) -> Tuple[str, List[str]]:
    """('3a' | '3b' | '2', líneas de la tabla de revalidación)."""
    base = reval_stats(out, 'ppo', 'v2', L3)
    lines = ['## 1. Revalidación del nivel 4 v3', '',
             'PPO v4 y DDQN v3, 200 partidas por rival y semilla sobre `eval`. Hábitos del rival en % de sus acciones.',
             '', '| Agente | Rival | Partidas | Gana el agente | Protect del rival | Cambios del rival | '
                 'Cambios del agente | Protect del agente |', '|---|---|---|---|---|---|---|---|']
    for fam in FAMS:
        for variant, foe, name in (('v2', L3, 'nivel 3'), ('v2', L4, 'nivel 4 v2'),
                                   ('v3a', L4, 'nivel 4 v3a (menos azar)'),
                                   ('v3b', L4, 'nivel 4 v3b (menos azar + lecturas)')):
            r = reval_stats(out, fam, variant, foe)
            if not r['n']:
                continue
            lines.append(f"| {fam.upper()} | {name} | {int(r['n'])} | {r['win']:.1f} % | "
                         f"{r['rival_protect']:.1f} % | {r['rival_cambio_voluntario']:.1f} % | "
                         f"{r['agente_cambio_voluntario']:.1f} % | {r['agente_protect']:.1f} % |")
    chosen, best = '2', None
    lines += ['', '| Variante | Protect 6–14 % | Cambios 3–9 % | PPO v4 ≥ 3 pts peor que contra el nivel 3 | Cumple |',
              '|---|---|---|---|---|']
    for v in VARIANTS:
        r = reval_stats(out, 'ppo', v, L4)
        if not r['n'] or not base['n']:
            lines.append(f'| {v} | — | — | — | sin datos |')
            continue
        ok_p = PROTECT_RANGE[0] <= r['rival_protect'] <= PROTECT_RANGE[1]
        ok_s = SWITCH_RANGE[0] <= r['rival_cambio_voluntario'] <= SWITCH_RANGE[1]
        gap = base['win'] - r['win']
        ok_d = gap >= HARDER_PTS
        ok = ok_p and ok_s and ok_d
        mark = lambda b: '✅' if b else '❌'  # noqa: E731
        lines.append(f"| {v} | {mark(ok_p)} {r['rival_protect']:.1f} % | {mark(ok_s)} {r['rival_cambio_voluntario']:.1f} % "
                     f"| {mark(ok_d)} {gap:+.1f} pts | {'**sí**' if ok else 'no'} |")
        if ok and (best is None or r['win'] < best):
            chosen, best = v[1:], r['win']
    lines += ['', f'**Versión elegida para los brazos R / C: nivel 4 {"v" + chosen}**'
              + ('' if chosen != '2' else ' (ninguna variante v3 cumple; se sigue con el v2, regla §4.25)') + '.']
    return chosen, lines


# ------------------------------------------------------------------------------------------------ 2 y 3. pruebas
def series_pairs(paths_a: List[Path], paths_b: List[Path], foe: str) -> List[Tuple[int, int]]:
    """Series ganadas pareadas (a, b) por (semilla, rival, serie); paths_* en el orden de SEEDS."""
    pairs = []
    for pa, pb in zip(paths_a, paths_b):
        a, b = series(_load(pa)), series(_load(pb))
        for key in sorted(set(a) & set(b)):
            if key[0] == foe:
                pairs.append((int(a[key]['ganada']), int(b[key]['ganada'])))
    return pairs


def game_pairs(paths_a: List[Path], paths_b: List[Path], foes) -> List[Tuple[int, int]]:
    pairs = []
    for pa, pb in zip(paths_a, paths_b):
        da, db = _load(pa), _load(pb)
        if not da or not db:
            continue
        ga, gb = defaultdict(list), defaultdict(list)
        for g in da.get('partidas') or []:
            ga[g['rival']].append(int(g['res'] == 'win'))
        for g in db.get('partidas') or []:
            gb[g['rival']].append(int(g['res'] == 'win'))
        for f in foes:
            pairs += list(zip(ga[f], gb[f]))
    return pairs


def habits(paths: List[Path], foe: str) -> Dict[str, float]:
    evs = []
    for p in paths:
        for g in (_load(p) or {}).get('partidas') or []:
            if g.get('rival') == foe:
                evs.append((g.get('eventos') or {}).get('nuestro') or {})
    return _rates(evs)


def _row(name: str, r: Dict[str, float], p: float, hm: Dict[str, tuple], key: str) -> str:
    if not r.get('n'):
        return f'| {name} | 0 | – | – | – | – | sin datos |'
    ph, rej = hm.get(key, (float('nan'), False))
    return (f"| {name} | {r['n']} | {100 * r['diff']:+.2f} pts | {100 * r['lo95']:+.2f} pts | {p:.3g} | {ph:.3g} | "
            f"{'**se confirma**' if rej else 'no se confirma'} |")


def arm_a_section(out: Path, mem: Path) -> List[str]:
    d, md = out / 'diag', mem / 'diag'
    ser = lambda base, arm: [base / f'ser_ppo_{arm}_s{k}.json' for k in SEEDS]  # noqa: E731
    ev = lambda base, arm: [base / f'ev_ppo_{arm}_s{k}.json' for k in SEEDS]  # noqa: E731
    rows = {'TA': _paired(series_pairs(ser(md, 'N'), ser(d, 'A'), L4)),
            'TMA': _paired(series_pairs(ser(d, 'A'), ser(md, 'M'), L4)),
            'NA': _paired(game_pairs(ev(md, 'N'), ev(d, 'A'), NI_FOES))}
    tests = {k: (r['p_ni'] if k == 'NA' else r['p_sup']) for k, r in rows.items() if r.get('n')}
    hm = holm(tests) if tests else {}
    L = ['', '## 2. Brazo A (PPO): tarea auxiliar sin memoria, frente a N y M de la fase 3', '',
         '| Prueba | Pares | Diferencia | Cota inf. 95 % | p | p Holm (m = 3) | Resultado |',
         '|---|---|---|---|---|---|---|']
    names = {'TA': 'TA: A > N en series contra el nivel 4', 'TMA': 'TMA: M > A en series contra el nivel 4',
             'NA': 'NA: A no inferior a N en partidas (3 heurísticas + nivel 3)'}
    for k in ('TA', 'TMA', 'NA'):
        L.append(_row(names[k], rows[k], tests.get(k, float('nan')), hm, k))
    L += ['', '| Brazo | Series vs joint | Series vs nivel 3 | Series vs nivel 4 | Cambios (nivel 4) | Protect (nivel 4) |',
          '|---|---|---|---|---|---|']
    for arm, base in (('N', md), ('A', d), ('M', md)):
        cells = []
        for foe in ('greedy_joint', L3, L4):
            won = [s['ganada'] for p in ser(base, arm) for key, s in series(_load(p)).items() if key[0] == foe]
            cells.append(f'{100 * sum(won) / len(won):.1f} %' if won else '—')
        h = habits(ser(base, arm), L4)
        L.append(f"| {arm} | {' | '.join(cells)} | {h['cambio_voluntario']:.1f} % | {h['protect']:.1f} % |")
    return L


def arm_r_section(out: Path, version: str) -> List[str]:
    d = out / 'diag'
    rows, tests = {}, {}
    for fam in FAMS:
        ser = lambda arm: [d / f'ser_{fam}_{arm}_s{k}.json' for k in SEEDS]  # noqa: E731
        ev = lambda arm: [d / f'ev_{fam}_{arm}_s{k}.json' for k in SEEDS]  # noqa: E731
        rows[f'TR_{fam}'] = _paired(series_pairs(ser('C'), ser('R'), L4))
        rows[f'NR_{fam}'] = _paired(game_pairs(ev('C'), ev('R'), NI_FOES))
        for k in (f'TR_{fam}', f'NR_{fam}'):
            if rows[k].get('n'):
                tests[k] = rows[k]['p_ni'] if k.startswith('NR') else rows[k]['p_sup']
    hm = holm(tests) if tests else {}
    L = ['', f'## 3. Brazos R / C: recompensa con vida propia (mezcla con el nivel 4 v{version})', '',
         '| Prueba | Pares | R − C | Cota inf. 95 % | p | p Holm (m = 4) | Resultado |', '|---|---|---|---|---|---|---|']
    for fam in FAMS:
        L.append(_row(f'TR {fam.upper()}: R > C en series contra el nivel 4', rows[f'TR_{fam}'],
                      tests.get(f'TR_{fam}', float('nan')), hm, f'TR_{fam}'))
        L.append(_row(f'NR {fam.upper()}: R no inferior a C en partidas', rows[f'NR_{fam}'],
                      tests.get(f'NR_{fam}', float('nan')), hm, f'NR_{fam}'))
    L += ['', '**Hábitos** (% de las acciones del agente):', '',
          '| Familia | Brazo | Contra | Protect | Cambio voluntario | Setup | Ataque al Protect |', '|---|---|---|---|---|---|---|']
    for fam in FAMS:
        for arm in ('C', 'R'):
            for prefix, foe, name in (('ser', L4, 'nivel 4, series'), ('ev', L3, 'nivel 3, sueltas')):
                h = habits([d / f'{prefix}_{fam}_{arm}_s{k}.json' for k in SEEDS], foe)
                if h['protect'] != h['protect']:
                    continue
                L.append(f"| {fam} | {arm} | {name} | {h['protect']:.1f} % | {h['cambio_voluntario']:.1f} % | "
                         f"{h['setup']:.1f} % | {h['ataque_al_protect']:.1f} % |")
    L += ['', 'Referencia: personas (web) Protect ~9 %, cambios ~6,5 %.']
    return L


def build(out: Path, mem: Path) -> str:
    version, lines = select_version(out)
    try:
        version = json.loads((out / 'l4_version.json').read_text(encoding='utf-8')).get('version', version)
    except (OSError, ValueError):
        pass
    L = ['# Fase 4 de PPO v4 / DDQN v3 (protocolo §4.25)', ''] + lines + arm_a_section(out, mem) + \
        arm_r_section(out, version)
    L += ['', 'Decisiones pre-registradas (§4.25):',
          '- brazo A: atribución de la ganancia de PPO v4 (tarea auxiliar frente a memoria), sin cambio de versión;',
          '- brazos R / C: en cada familia donde TR y NR se confirman, el brazo R pasa a ser PPO v4 / DDQN v3.']
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sys.stdout.reconfigure(encoding='utf-8')
    if argv and argv[0] == 'select':
        out = Path(argv[1])
        version, _lines = select_version(out)
        (out / 'l4_version.json').write_text(json.dumps({'version': version}), encoding='utf-8')
        print(version)
        return 0
    out, mem = Path(argv[0]), Path(argv[1])
    txt = build(out, mem)
    (out / 'phase4_report.md').write_text(txt, encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
