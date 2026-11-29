"""¿G y H pilotan igual de bien cualquier equipo? Tasa de victorias según el arquetipo del equipo propio.

Exploratorio (protocolo §1): no hay pre-registro. Sirve para generar hipótesis.

Datos: logs crudos de ``run_robust_e2e`` (una línea ``[k/n] WIN|LOSS ... | equipoA vs equipoB`` por serie). En el
diseño cruzado, cada par (A, B) se juega dos veces en la misma semilla: primero el agente pilota A y joint pilota
B (A→B), después al revés (A←B). Las líneas vienen truncadas a ~150 caracteres y sin la flecha, pero en una
semilla cada equipo del pool A aparece en exactamente un par. Por eso se usa solo el primer nombre:
- la 1.ª aparición de A es el agente pilotando A;
- la 2.ª aparición es joint pilotando A (el agente gana si gana la serie).
Entre semillas los pools se rebarajan, así que cada equipo cae del lado A en ~la mitad de las semillas.

Clase de cada equipo: el plan de mayor puntaje de ``greedy_joint.archetypes.detect_plans``. Las clases son sin
plan, clima, trick_room, tailwind y terreno.

Métricas por clase (unidad de remuestreo = equipo, bootstrap por clúster):
- ``agente``: % de series que gana el agente pilotando equipos de la clase.
- ``joint``: % que gana joint pilotando esos mismos equipos (contra el agente).
- ``ventaja`` = agente − joint, con el mismo equipo. Controla la fuerza del equipo.
- Efecto de una extensión X sobre la base Y (p. ej., HA − H): diferencia pareada por (semilla, equipo) en las
  series donde el agente pilota el equipo.

    python scripts/analysis/pilot_archetype.py <dir con <brazo>_s<semilla>.txt> [--out informe.md]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

POOL = ROOT / 'showdown' / 'inference_sim' / 'metavgc_regmc_teams.json'
_LINE = re.compile(r'^\[\d+/\d+\]\s+(WIN|LOSS|DRAW)\b')
_FILE = re.compile(r'(?:pr_)?([A-Za-z0-9]+)_s(\d+)\.txt$')
CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
KIND = {'weather': 'clima', 'terrain': 'terreno'}


def norm(s: str) -> str:
    """El log reemplaza lo que no es ASCII por '?': se normaliza igual para comparar."""
    return ''.join(c if ord(c) < 128 else '?' for c in s).strip()


def team_class(mons: Sequence[dict]) -> Tuple[str, str]:
    """(clase, plan principal) del equipo según detect_plans."""
    from showdown.battle_bots.greedy_joint.archetypes import detect_plans, mon_info
    infos = [mon_info(i + 1, m.get('species', ''), m.get('ability', ''), m.get('item', ''), m.get('moves') or ())
             for i, m in enumerate(mons)]
    fits = detect_plans(infos)
    if not fits:
        return 'sin plan', '-'
    p = fits[0].plan
    return (KIND.get(p.kind) or p.name), p.name


def load_pool(path: Path = POOL) -> Dict[str, Tuple[str, str]]:
    """nombre normalizado -> (clase, plan)."""
    teams = json.loads(Path(path).read_text(encoding='utf-8'))
    return {norm(t['name']): team_class(t['mons']) for t in teams}


def resolve_a(label: str, names: Sequence[str]) -> Optional[str]:
    """Primer equipo de la etiqueta (truncada): el nombre del pool más largo seguido de ' vs', o el único
    nombre del que la etiqueta es prefijo."""
    best = None
    for n in names:
        if label.startswith(n + ' vs') and (best is None or len(n) > len(best)):
            best = n
    if best:
        return best
    cands = [n for n in names if n.startswith(label)]
    return cands[0] if len(cands) == 1 else None


def parse_file(path: str, names: Sequence[str]) -> Tuple[Dict[str, Tuple[float, float]], int]:
    """{equipo A: (gana el agente pilotándolo, gana el agente cuando joint lo pilota)} y nº de descartes."""
    seen: Dict[str, List[float]] = defaultdict(list)
    bad = 0
    with open(path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            line = line.rstrip('\n')
            m = _LINE.match(line)
            if not m:
                continue
            parts = line.split(' | ', 2)
            if len(parts) < 3:
                bad += 1
                continue
            a = resolve_a(norm(parts[2]), names)
            if a is None:
                bad += 1
                continue
            seen[a].append({'WIN': 1.0, 'LOSS': 0.0, 'DRAW': 0.5}[m.group(1)])
    out = {}
    for a, rs in seen.items():
        if len(rs) == 2:
            out[a] = (rs[0], rs[1])
        else:
            bad += len(rs)
    return out, bad


def load_arm(raw: str, arm: str, names: Sequence[str]) -> Tuple[Dict[Tuple[str, str], Tuple[float, float]], int]:
    """{(semilla, equipo): (agente pilota y gana, agente gana contra joint que pilota)} de todas las semillas."""
    res, bad = {}, 0
    for p in sorted(glob.glob(os.path.join(raw, f'*{arm}_s*.txt'))):
        m = _FILE.search(os.path.basename(p))
        if not m or m.group(1) != arm:
            continue
        d, b = parse_file(p, names)
        bad += b
        for team, v in d.items():
            res[(m.group(2), team)] = v
    return res, bad


def _boot(groups: Dict[str, List[float]], reps: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Media y IC 95 % por bootstrap de clústeres (equipos)."""
    keys = [k for k, v in groups.items() if v]
    if not keys:
        return float('nan'), float('nan'), float('nan')
    flat = [x for k in keys for x in groups[k]]
    mean = sum(flat) / len(flat)
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        s = n = 0.0
        for _k in keys:
            g = groups[keys[rng.randrange(len(keys))]]
            s += sum(g)
            n += len(g)
        stats.append(s / n)
    stats.sort()
    return 100 * mean, 100 * stats[int(0.025 * reps)], 100 * stats[int(0.975 * reps) - 1]


def by_class(data: Dict[Tuple[str, str], Tuple[float, float]], pool: Dict[str, Tuple[str, str]],
             fn) -> Dict[str, Dict[str, List[float]]]:
    out: Dict[str, Dict[str, List[float]]] = {c: defaultdict(list) for c in CLASSES}
    for (seed, team), v in data.items():
        out[pool[team][0]][team].append(fn(v))
    return out


def fmt(t: Tuple[float, float, float]) -> str:
    m, lo, hi = t
    return 'sin datos' if m != m else f'{m:.1f} [{lo:.1f}, {hi:.1f}]'


def pilot_table(arms: Sequence[str], raw: str, pool, names) -> List[str]:
    lines = ['| Brazo | Clase | Equipos | Series | Agente pilota (% gana) | Joint pilota (% gana) | Ventaja agente − joint |',
             '|---|---|---|---|---|---|---|']
    for arm in arms:
        data, bad = load_arm(raw, arm, names)
        if not data:
            lines.append(f'| {arm} | — | — | — | sin datos | — | — |')
            continue
        ag = by_class(data, pool, lambda v: v[0])
        jo = by_class(data, pool, lambda v: 1 - v[1])
        dv = by_class(data, pool, lambda v: v[0] - (1 - v[1]))
        for c in CLASSES:
            nt, ns = len(ag[c]), sum(len(x) for x in ag[c].values())
            if not nt:
                continue
            lines.append(f'| {arm} | {c} | {nt} | {ns} | {fmt(_boot(ag[c]))} | {fmt(_boot(jo[c]))} | '
                         f'{fmt(_boot(dv[c]))} |')
        lines.append(f'| {arm} | descartadas por nombre | | {bad} | | | |')
    return lines


def ext_table(pairs: Sequence[Tuple[str, str]], raw: str, pool, names) -> List[str]:
    lines = ['| Extensión − base | Clase del equipo propio | Pares (semilla, equipo) | Diferencia al pilotar (pts) |',
             '|---|---|---|---|']
    for x, base in pairs:
        dx, _ = load_arm(raw, x, names)
        db, _ = load_arm(raw, base, names)
        common = set(dx) & set(db)
        if not common:
            lines.append(f'| {x} − {base} | — | 0 | sin datos |')
            continue
        groups: Dict[str, Dict[str, List[float]]] = {c: defaultdict(list) for c in CLASSES}
        allg: Dict[str, List[float]] = defaultdict(list)
        for k in common:
            d = dx[k][0] - db[k][0]
            groups[pool[k[1]][0]][k[1]].append(d)
            allg[k[1]].append(d)
        for c in CLASSES:
            n = sum(len(v) for v in groups[c].values())
            if n:
                lines.append(f'| {x} − {base} | {c} | {n} | {fmt(_boot(groups[c]))} |')
        lines.append(f'| {x} − {base} | **todas** | {len(common)} | {fmt(_boot(allg))} |')
    return lines


def build(raw: str, pool_path: Path = POOL, arms: Sequence[str] = ('G0', 'G3', 'H0', 'H3'),
          ext_pairs: Optional[Sequence[Tuple[str, str]]] = None) -> str:
    pool = load_pool(pool_path)
    names = sorted(pool, key=len, reverse=True)
    counts: Dict[str, int] = defaultdict(int)
    plans: Dict[str, int] = defaultdict(int)
    for c, p in pool.values():
        counts[c] += 1
        plans[p] += 1
    out = ['# G y H pilotando equipos según su arquetipo (exploratorio)', '',
           'Pool de 300 equipos por clase (plan principal de `detect_plans`): ' +
           ', '.join(f'{c} {counts[c]}' for c in CLASSES) + '.',
           'Planes: ' + ', '.join(f'{p} {n}' for p, n in sorted(plans.items(), key=lambda t: -t[1])) + '.', '',
           '## Agente frente a joint pilotando el mismo equipo', '',
           'Porcentaje de series ganadas por quien pilota el equipo, con IC 95 % por bootstrap de equipos.', '']
    out += pilot_table(arms, raw, pool, names)
    out += ['', '## Efecto de las extensiones según el arquetipo del equipo propio', '',
            'Diferencia pareada por (semilla, equipo) en las series donde el agente pilota el equipo, en pts.', '']
    pairs = ext_pairs if ext_pairs is not None else (('HA3', 'H3'), ('HA0', 'H0'), ('HAS3', 'HS3'), ('HAS0', 'HS0'),
                                                     ('GS3', 'G3'), ('HS3', 'H3'))
    out += ext_table(pairs, raw, pool, names)
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('raw')
    ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    txt = build(a.raw)
    if a.out:
        Path(a.out).write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
