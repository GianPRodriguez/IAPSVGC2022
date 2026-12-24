"""Informe del ladder Reg M-D BO3 (protocolo §4.58, parte B). Solo cifras agregadas: ni cuentas ni rivales.

    python scripts/online/ladder_report.py --root ~/iapsvgc_online/ladder [--out informe.md]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import List, Sequence

AGENTS = ('F', 'I', 'J', 'K')
CLASSES = ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')


def wilson(k: int, n: int, z: float = 1.959964):
    if not n:
        return 0.0, 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)


def pct(k: int, n: int) -> str:
    p, lo, hi = wilson(k, n)
    return f'{k}/{n} = {p:.1f} % [{lo:.1f}, {hi:.1f}]' if n else '—'


def rows(f: Path) -> List[dict]:
    return [json.loads(x) for x in f.read_text(encoding='utf-8').splitlines() if x.strip()] if f.is_file() else []


def decided(s: Sequence[dict]) -> List[dict]:
    return [r for r in s if r['resultado'] in ('ganada', 'perdida') and not r.get('contra_propia')]


def line(name: str, s: Sequence[dict]) -> str:
    d = decided(s)
    g = [[x['ganó'] for r in d for i, x in enumerate(r['partidas']) if i == k and x.get('ganó') is not None] for k in range(3)]
    return (f"| {name} | {pct(sum(r['resultado'] == 'ganada' for r in d), len(d))} | "
            + ' | '.join(f'{100 * sum(x) / len(x):.0f} % ({len(x)})' if x else '—' for x in g) + ' |')


def report(root: Path) -> str:
    data = {a: rows(root / a / 'series.jsonl') for a in AGENTS}
    every = [r for s in data.values() for r in s]
    L = ['| Agente | Series ganadas [IC 95 % de Wilson] | Partida 1 | Partida 2 | Partida 3 |', '|---|---|---|---|---|']
    L += [line(f"{a}'", s) for a, s in data.items()] + [line('Total', every)]
    L += ['', '| Agente | Rating final | Rating máximo | Rating mediano del rival | Series jugadas | Sin decidir | Contra propia | Excluidas | '
          'Cierre forzado | Decisiones | Excepciones | Rivales distintos |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for a, s in data.items():
        rt = [r['rating_despues'] for r in s if r.get('rating_despues')]
        op = sorted(r['rating_rival'] for r in s if r.get('rating_rival'))
        dc = [r.get('decisiones') or {} for r in s]
        L.append(f"| {a}' | {rt[-1] if rt else '—'} | {max(rt) if rt else '—'} | {op[len(op) // 2] if op else '—'} | {len(s)} | "
                 f"{sum(r['resultado'] not in ('ganada', 'perdida') for r in s)} | {sum(bool(r.get('contra_propia')) for r in s)} | "
                 f"{len(rows(root / a / 'series_excluidas.jsonl'))} | {sum(bool(r.get('cierre_forzado')) for r in s)} | "
                 f"{sum(x.get('decisions', 0) for x in dc)} | {sum(x.get('exceptions', 0) for x in dc)} | {len({r['rival'] for r in s})} |")
    for t, k in (('Clase del equipo propio', 'clase_propia'), ('Clase del equipo rival', 'clase_rival')):
        L += ['', f'| {t} | Series ganadas [IC 95 %] | Partida 1 | Partida 2 | Partida 3 |', '|---|---|---|---|---|']
        L += [line(c, [r for r in every if r[k] == c]) for c in CLASSES]
    d = decided(every)
    sc = Counter((r['victorias'], r['derrotas']) for r in d)
    tu = {w: sorted(x['turnos'] for r in d for x in r['partidas'] if x.get('ganó') is w) for w in (True, False)}
    L += ['', '- Marcadores: ' + ', '.join(f'{a}-{b}: {n}' for (a, b), n in sorted(sc.items(), reverse=True)) + '.',
          '- Turnos medianos: ' + ', '.join(f"{'ganadas' if w else 'perdidas'} {v[len(v) // 2]}" for w, v in tu.items() if v) + '.',
          f"- Partidas de 3 turnos o menos: ganadas {sum(t <= 3 for t in tu[True])}, perdidas {sum(t <= 3 for t in tu[False])}."]
    many = [n for _r, n in Counter(r['rival'] for r in d).items() if n >= 3]
    L += [f"- Rivales distintos en total: {len({r['rival'] for r in d})}; con 3 series o más: {len(many)} ({sum(many)} series)."]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    t = report(Path(os.path.expanduser(a.root)))
    if a.out:
        Path(a.out).write_text(t, encoding='utf-8')
    print(t)
    return 0


if __name__ == '__main__':
    sys.exit(main())
