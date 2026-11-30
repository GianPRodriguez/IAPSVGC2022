"""Informe de la fase 0 de PPO v4 / DDQN v3 (protocolo §4.23). Diagnóstico, no confirmatorio.

    python scripts/analysis/rl4_phase0_report.py <OUT>     (OUT = ~/iapsvgc_runs/rl4_p0)

Secciones:
1. **D-acts y validación del nivel 4:** hábitos del agente (PPO v3 / DDQN v2) y de cada rival, por rival
   (``OUT/acts/ev_<fam>_s<k>.json``, ``policy_diag --context``), frente a las personas de la web
   (``logs/online_web``).
2. **D-search-preview:** PPO v3 con el preview v2.1b frente al preview por búsqueda de G, en series BO3
   (``OUT/sp/ev_ppo_<v21b|search>_s<k>.json``), pareado por partida.
3. **D-team:** G 8 pilotando el equipo fijo del agente frente a G 8 con los equipos del pool, contra greedy_joint
   nivel 3, por clase del equipo rival; y G 8 contra el nivel 4 (``OUT/team/series/<brazo>_s<semilla>.jsonl``).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FOES = ('random', 'greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'greedy_joint_arq3', 'greedy_joint_arq4')
HABITS = ('protect', 'cambio_voluntario', 'setup', 'ataque_al_protect')


def _load(p: str):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _rates(counters: List[Dict[str, int]]) -> Dict[str, float]:
    tot = defaultdict(float)
    for c in counters:
        for k, v in (c or {}).items():
            tot[k] += float(v)
    n = tot.get('acciones', 0.0)
    out = {k: (100.0 * tot.get(k, 0.0) / n if n else float('nan')) for k in HABITS}
    out['acciones'] = n
    return out


def _f(x: float) -> str:
    return '—' if x != x else f'{x:.1f} %'


def acts_section(out: Path) -> List[str]:
    lines = ['## 1. D-acts y validación del nivel 4', '',
             'Porcentaje de las acciones (movimientos + cambios voluntarios; los reemplazos no cuentan).', '',
             '| Quién | Contra / rival | Partidas | Gana el agente | Protect | Cambio voluntario | Setup | Ataque al Protect |',
             '|---|---|---|---|---|---|---|---|']
    foe_side: Dict[str, List[dict]] = defaultdict(list)
    for fam in ('ppo', 'ddqn'):
        per_foe: Dict[str, List[dict]] = defaultdict(list)
        wins: Dict[str, List[int]] = defaultdict(list)
        for p in sorted(glob.glob(str(out / 'acts' / f'ev_{fam}_s*.json'))):
            d = _load(p) or {}
            for g in d.get('partidas') or []:
                ev = g.get('eventos') or {}
                per_foe[g['rival']].append(ev.get('nuestro') or {})
                foe_side[g['rival']].append(ev.get('rival') or {})
                wins[g['rival']].append(1 if g.get('res') == 'win' else 0)
        for foe in FOES:
            if not per_foe.get(foe):
                continue
            r = _rates(per_foe[foe])
            w = wins[foe]
            lines.append(f"| {fam.upper()} | {foe} | {len(w)} | {100 * sum(w) / len(w):.1f} % | {_f(r['protect'])} | "
                         f"{_f(r['cambio_voluntario'])} | {_f(r['setup'])} | {_f(r['ataque_al_protect'])} |")
    for foe in FOES:
        if foe_side.get(foe):
            r = _rates(foe_side[foe])
            lines.append(f"| rival | {foe} | {len(foe_side[foe])} | — | {_f(r['protect'])} | "
                         f"{_f(r['cambio_voluntario'])} | {_f(r['setup'])} | {_f(r['ataque_al_protect'])} |")
    try:
        from scripts.analysis import web_replay_analysis as W
        games = W.load_games('20261129')
        for who, sel in (('PPO v3 (web)', lambda g: g.agent == 'PPO v3'), ('DDQN v2 (web)', lambda g: g.agent == 'DDQN v2')):
            gs = [g for g in games if sel(g)]
            n = sum(g.bot_actions for g in gs)
            if n:
                lines.append(f"| {who} | personas | {len(gs)} | {100 * sum(1 for g in gs if g.won) / len(gs):.1f} % | "
                             f"{_f(100 * sum(g.bot_protect for g in gs) / n)} | {_f(100 * sum(g.bot_switches for g in gs) / n)} | "
                             f"{_f(100 * sum(g.bot_setup for g in gs) / n)} | {_f(100 * sum(g.bot_into_protect for g in gs) / n)} |")
        hn = sum(sum(g.foe_moves.values()) + g.foe_switches for g in games)
        if hn:
            lines.append(f"| **personas** (rivales de la web) | — | {len(games)} | — | "
                         f"{_f(100 * sum(g.foe_protect for g in games) / hn)} | {_f(100 * sum(g.foe_switches for g in games) / hn)} | "
                         f"— | — |")
    except Exception as exc:  # noqa: BLE001 - la web es una referencia opcional
        lines.append(f'| personas | (sin datos: {exc}) | | | | | | |')
    lines += ['', 'Lectura esperada (§4.23): el nivel 4 debe acercarse a las personas en Protect (~9 %) y cambios (~6,5 %); '
              'si el agente tampoco cambia contra los baselines (~0 %), el problema es de entrenamiento y se decide el '
              'término simétrico de vida.']
    return lines


def _series_outcomes(path: str):
    """{(rival, serie): (ganó la serie, ganó la partida 1)} de un policy_diag --series."""
    d = _load(path) or {}
    acc: Dict[tuple, List[tuple]] = defaultdict(list)
    for g in d.get('partidas') or []:
        if 'serie' in g:
            acc[(g['rival'], g['serie'])].append((int(g.get('partida', 1)), g.get('res') == 'win'))
    out = {}
    for k, games in acc.items():
        games.sort()
        w = sum(1 for _i, x in games if x)
        out[k] = (w >= 2, games[0][1])
    return out


def _mcnemar(pairs):
    import math
    n = len(pairs)
    up = sum(1 for a, b in pairs if b and not a)
    down = sum(1 for a, b in pairs if a and not b)
    if not n:
        return None
    d = (up - down) / n
    se = math.sqrt(max(1e-12, (up + down) / n - d * d) / n)
    return {'n': n, 'diff': 100 * d, 'p': 0.5 * math.erfc((d / se) / math.sqrt(2))}


def search_preview_section(out: Path) -> List[str]:
    lines = ['', '## 2. D-search-preview (PPO v3, series BO3, pareado por serie)', '',
             '| Rival | Series | Series: búsqueda − v2.1b | p | Partida 1: búsqueda − v2.1b | p |', '|---|---|---|---|---|---|']
    d = out / 'sp'
    for foe in ('greedy_joint', 'greedy_joint_arq3', 'greedy_joint_arq4'):
        ps, pg = [], []
        for k in (0, 1, 2):
            a = _series_outcomes(str(d / f'ev_ppo_v21b_s{k}.json'))
            b = _series_outcomes(str(d / f'ev_ppo_search_s{k}.json'))
            for key in set(a) & set(b):
                if key[0] == foe:
                    ps.append((a[key][0], b[key][0]))
                    pg.append((a[key][1], b[key][1]))
        rs, rg = _mcnemar(ps), _mcnemar(pg)
        if not rs:
            lines.append(f'| {foe} | 0 | sin datos | — | — | — |')
            continue
        lines.append(f"| {foe} | {rs['n']} | {rs['diff']:+.2f} pts | {rs['p']:.3g} | {rg['diff']:+.2f} pts | {rg['p']:.3g} |")
    return lines


def team_section(out: Path) -> List[str]:
    from scripts.server.gh_plan_stats import load, paired
    from scripts.analysis.pilot_archetype import load_pool, norm
    pool = load_pool()
    cls = lambda t: pool.get(norm(t), ('?', '?'))[0]  # noqa: E731
    d = str(out / 'team' / 'series')
    fixed, normal, l4 = load(d, 'GT3'), load(d, 'GN3'), load(d, 'GN4')
    lines = ['', '## 3. D-team (G 8 contra greedy_joint nivel 3)', '',
             '| Clase del equipo rival | G 8 con el equipo fijo | G 8 con equipos del pool |', '|---|---|---|']

    def rate_by(x, foe_idx):
        acc: Dict[str, List[float]] = defaultdict(list)
        for k, (won, _team) in x.items():
            if k[1] != 'fwd':
                continue
            acc[cls(k[3])].append(won)
        return acc
    a, b = rate_by(fixed, 3), rate_by(normal, 3)
    for c in ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno'):
        fa, fb = a.get(c) or [], b.get(c) or []
        lines.append(f"| {c} | {(100 * sum(fa) / len(fa)) if fa else float('nan'):.1f} % ({len(fa)}) | "
                     f"{(100 * sum(fb) / len(fb)) if fb else float('nan'):.1f} % ({len(fb)}) |")
    r = paired(l4, normal)
    lines += ['', 'G 8 contra el nivel 4 frente al nivel 3 (mismas semillas y equipos): ' +
              ('sin datos' if not r else f"{r['diff']:+.2f} pts ({r['n']} series)")]
    return lines


def build(out: str) -> str:
    o = Path(out)
    lines = ['# Fase 0 de PPO v4 / DDQN v3 (protocolo §4.23): diagnósticos', '']
    lines += acts_section(o)
    lines += search_preview_section(o)
    lines += team_section(o)
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    txt = build(sys.argv[1])
    Path(sys.argv[1], 'rl4_phase0_report.md').write_text(txt, encoding='utf-8')
    print(txt)
