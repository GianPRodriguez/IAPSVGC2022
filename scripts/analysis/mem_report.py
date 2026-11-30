"""Informe de la fase 3 (protocolo §4.24): memoria de serie con tarea auxiliar, brazo M frente a N.

Lee ``<OUT>/diag``:
- ``ser_<fam>_{M,N}_s<k>.json``: policy_diag --series (80 series BO3 por rival), pareado por (semilla, rival, serie);
- ``ev_<fam>_{M,N}_s<k>.json``: partidas sueltas (200 por rival), pareadas por orden dentro de cada rival.

Pruebas (Holm m = 4, α = 0,05, p unilaterales):
- **TM (PPO, DDQN):** M > N en series ganadas contra el nivel 4 (McNemar sobre series pareadas).
- **NM (PPO, DDQN):** M no inferior a N en partidas contra las 3 heurísticas y el nivel 3 (H0: d ≤ −1,5 pts).
Descriptivo: series contra joint y nivel 3; victorias en la partida 1 frente a las partidas 2–3 (la memoria solo
puede ayudar desde la partida 2); hábitos (Protect, cambios voluntarios, setup, ataques al Protect) de M y N contra el
nivel 4 (series, partida 1 y partidas 2–3) y contra el nivel 3 (partidas sueltas), desde los contadores de
``policy_diag --context``.

    python scripts/analysis/mem_report.py <OUT>     # escribe <OUT>/mem_report.md
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.l3_report import FAMS, SEEDS, holm  # noqa: E402

MARGIN = 0.015
L4 = 'greedy_joint_arq4'
NI_FOES = ('greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'greedy_joint_arq3')
SER_FOES = ('greedy_joint', 'greedy_joint_arq3', L4)


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def series(d: Optional[dict]) -> Dict[Tuple[str, int], dict]:
    """{(rival, serie): {'ganada': bool, 'p1': bool, 'p23': [bool, ...]}}."""
    acc: Dict[tuple, List[tuple]] = defaultdict(list)
    for g in (d or {}).get('partidas') or []:
        if 'serie' in g:
            acc[(g['rival'], int(g['serie']))].append((int(g.get('partida', 1)), g.get('res') == 'win'))
    out = {}
    for k, gs in acc.items():
        gs.sort()
        out[k] = {'ganada': sum(1 for _i, w in gs if w) >= 2, 'p1': gs[0][1], 'p23': [w for i, w in gs if i >= 2]}
    return out


def _paired(pairs: List[Tuple[int, int]]) -> Dict[str, float]:
    n = len(pairs)
    if not n:
        return {'n': 0}
    up = sum(1 for a, b in pairs if b and not a)
    down = sum(1 for a, b in pairs if a and not b)
    d = (up - down) / n
    se = math.sqrt(max(1e-12, (up + down) - (up - down) ** 2 / n)) / n
    return {'n': n, 'diff': d, 'lo95': d - 1.645 * se, 'p_sup': 1.0 - _phi(d / se),
            'p_ni': 1.0 - _phi((d + MARGIN) / se)}


def series_pairs(diag: Path, fam: str, foe: str) -> List[Tuple[int, int]]:
    pairs = []
    for k in SEEDS:
        a = series(_load(diag / f'ser_{fam}_N_s{k}.json'))
        b = series(_load(diag / f'ser_{fam}_M_s{k}.json'))
        for key in sorted(set(a) & set(b)):
            if key[0] == foe:
                pairs.append((int(a[key]['ganada']), int(b[key]['ganada'])))
    return pairs


def game_pairs(diag: Path, fam: str, foes) -> List[Tuple[int, int]]:
    pairs = []
    for k in SEEDS:
        da, db = _load(diag / f'ev_{fam}_N_s{k}.json'), _load(diag / f'ev_{fam}_M_s{k}.json')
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


def by_game_index(diag: Path, fam: str, arm: str, foe: str) -> Tuple[Optional[float], Optional[float]]:
    p1, p23 = [], []
    for k in SEEDS:
        for key, s in series(_load(diag / f'ser_{fam}_{arm}_s{k}.json')).items():
            if key[0] == foe:
                p1.append(s['p1'])
                p23 += s['p23']
    f = lambda x: (100.0 * sum(x) / len(x)) if x else None  # noqa: E731
    return f(p1), f(p23)


HABITS = ('protect', 'cambio_voluntario', 'setup', 'ataque_al_protect')


def habits(diag: Path, prefix: str, fam: str, arm: str, foe: str, games=None) -> Dict[str, float]:
    """% de las acciones propias; ``games`` filtra por número de partida en la serie (None = todas)."""
    tot: Dict[str, float] = defaultdict(float)
    for k in SEEDS:
        for g in (_load(diag / f'{prefix}_{fam}_{arm}_s{k}.json') or {}).get('partidas') or []:
            if g.get('rival') != foe or (games is not None and int(g.get('partida', 1)) not in games):
                continue
            for key, v in ((g.get('eventos') or {}).get('nuestro') or {}).items():
                tot[key] += float(v)
    n = tot.get('acciones', 0.0)
    return {k: (100 * tot.get(k, 0.0) / n if n else float('nan')) for k in HABITS}


def habits_table(diag: Path) -> List[str]:
    L = ['', '## Descriptivo: hábitos (% de las acciones)', '',
         '| Familia | Brazo | Contra | Protect | Cambio voluntario | Setup | Ataque al Protect |',
         '|---|---|---|---|---|---|---|']
    cases = (('ser', L4, None, 'nivel 4, series'), ('ser', L4, (1,), 'nivel 4, partida 1'),
             ('ser', L4, (2, 3), 'nivel 4, partidas 2–3'), ('ev', 'greedy_joint_arq3', None, 'nivel 3, sueltas'))
    any_row = False
    for fam in FAMS:
        for arm in ('N', 'M'):
            for prefix, foe, games, name in cases:
                h = habits(diag, prefix, fam, arm, foe, games)
                if h['protect'] != h['protect']:
                    continue
                any_row = True
                L.append(f"| {fam} | {arm} | {name} | {h['protect']:.1f} % | {h['cambio_voluntario']:.1f} % | "
                         f"{h['setup']:.1f} % | {h['ataque_al_protect']:.1f} % |")
    if not any_row:
        L.append('| — | — | sin contadores (`--context`) | — | — | — | — |')
    L += ['', 'Referencia: personas (web, 29–30-11) Protect ~9 %, cambios ~6,5 %; fase 2 contra el nivel 4 (§5.22): '
          'PPO v3 Protect 17,1 % y cambios 2,6 %; DDQN v3 (L4) Protect 17,8 % y cambios 7,6 %.']
    return L


def build(out: Path) -> str:
    diag = out / 'diag'
    rows, tests = {}, {}
    for fam in FAMS:
        rows[f'TM_{fam}'] = _paired(series_pairs(diag, fam, L4))
        rows[f'NM_{fam}'] = _paired(game_pairs(diag, fam, NI_FOES))
        if rows[f'TM_{fam}'].get('n'):
            tests[f'TM_{fam}'] = rows[f'TM_{fam}']['p_sup']
        if rows[f'NM_{fam}'].get('n'):
            tests[f'NM_{fam}'] = rows[f'NM_{fam}']['p_ni']
    hm = holm(tests) if tests else {}
    L = ['# Fase 3: memoria de serie con tarea auxiliar, M frente a N (protocolo §4.24)', '',
         '| Prueba | Pares | M − N | Cota inf. 95 % | p | p Holm | Resultado |', '|---|---|---|---|---|---|---|']
    names = {'TM': 'M > N en series contra el nivel 4', 'NM': 'M no inferior a N en partidas (3 heurísticas + nivel 3)'}
    for fam in FAMS:
        for t in ('TM', 'NM'):
            k = f'{t}_{fam}'
            r = rows[k]
            if not r.get('n'):
                L.append(f'| {t} {fam.upper()}: {names[t]} | 0 | – | – | – | – | sin datos |')
                continue
            p = r['p_sup'] if t == 'TM' else r['p_ni']
            ph, rej = hm.get(k, (float('nan'), False))
            L.append(f"| {t} {fam.upper()}: {names[t]} | {r['n']} | {100 * r['diff']:+.2f} pts | {100 * r['lo95']:+.2f} pts | "
                     f"{p:.3g} | {ph:.3g} | {'**se confirma**' if rej else 'no se confirma'} |")
    L += ['', '## Descriptivo: series y partidas 1 frente a 2–3', '',
          '| Familia | Rival | Series M − N | Partida 1 M / N | Partidas 2–3 M / N |', '|---|---|---|---|---|']
    for fam in FAMS:
        for foe in SER_FOES:
            r = _paired(series_pairs(diag, fam, foe))
            m1, m23 = by_game_index(diag, fam, 'M', foe)
            n1, n23 = by_game_index(diag, fam, 'N', foe)
            f = lambda x: '—' if x is None else f'{x:.1f} %'  # noqa: E731
            L.append(f"| {fam} | {foe} | {'—' if not r.get('n') else f'{100 * r['diff']:+.2f} pts ({r['n']})'} | "
                     f"{f(m1)} / {f(n1)} | {f(m23)} / {f(n23)} |")
    L += habits_table(diag)
    L += ['', 'Decisión pre-registrada (§4.24): en cada familia donde TM y NM se confirman, el brazo M (memoria + tarea '
          'auxiliar) pasa a la siguiente versión.']
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    txt = build(out)
    (out / 'mem_report.md').write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
