"""¿Dicen algo los valores Q de E? (protocolo §4.65).

``policy_diag --q-log <jsonl>`` guarda una fila por decisión con más de una jugada legal: el Q de la jugada elegida (``q``),
el de la segunda mejor (``q2``) y el retorno descontado que obtuvo de verdad (``ret``, recompensa densa y gamma del
entrenamiento). Este módulo las resume:

- **sesgo** = media de Q − retorno; positivo = E cree que está mejor de lo que está;
- **rho** = correlación por rangos entre Q y retorno: si es casi 0, Q no distingue posiciones buenas de malas;
- **margen** = mediana de ``q − q2``: cuánto separa la red a la jugada elegida de la siguiente.

Regla para probar los retornos de n pasos (R-EQ): en los turnos 1 a 3, |sesgo| ≥ 0,10 con un IC 95 % que excluye 0, o
rho < 0,20. El remuestreo es por partida.

``python -m showdown.rl.ddqn.q_diag <jsonl>... --out <carpeta>`` → ``q_diag.md`` / ``q_diag.json``
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

BIAS_MIN, RHO_MIN = 0.10, 0.20
PHASES = (('turnos 1–3', 1, 3), ('turnos 4–6', 4, 6), ('turno 7 o más', 7, 999))


class QLog:
    """Junta las decisiones de una partida y las escribe al terminar, cuando ya se conoce el retorno de cada una."""

    def __init__(self, path: str, gamma: float):
        self.path, self.gamma = path, float(gamma)
        self.rows: List[dict] = []
        self.rewards: List[float] = []

    def step(self, q: np.ndarray, mask: np.ndarray, action: int, turn: int) -> None:
        legal = np.asarray(q, dtype=np.float64)[np.asarray(mask) > 0.5]
        if legal.size > 1:
            self.rows.append({'i': len(self.rewards), 'turno': int(turn), 'q': float(q[int(action)]),
                              'q2': float(np.sort(legal)[-2]), 'legales': int(legal.size)})

    def reward(self, r: float) -> None:
        self.rewards.append(float(r))

    def end(self, complete: bool, **meta) -> None:
        """``complete=False`` (partida cortada): el retorno no es comparable y la partida no se guarda."""
        if complete:
            ret, acc = [0.0] * len(self.rewards), 0.0
            for i in range(len(self.rewards) - 1, -1, -1):
                acc = self.rewards[i] + self.gamma * acc
                ret[i] = acc
            with open(self.path, 'a', encoding='utf-8') as fh:
                for row in self.rows:
                    fh.write(json.dumps({**meta, **row, 'ret': ret[row['i']]}, ensure_ascii=False) + '\n')
        self.rows, self.rewards = [], []


def _rank(x: np.ndarray) -> np.ndarray:
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2.0)[inv]


def _rho(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rank(a), _rank(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0


def cell(rows: Sequence[dict], boot: int = 1000, seed: int = 0) -> Optional[dict]:
    if not rows:
        return None
    q, ret = np.array([r['q'] for r in rows]), np.array([r['ret'] for r in rows])
    gap = np.array([r['q'] - r['q2'] for r in rows])
    _, g = np.unique([r['partida'] for r in rows], return_inverse=True)
    n_g = int(g.max()) + 1
    s, n = np.bincount(g, q - ret, n_g), np.bincount(g, minlength=n_g)
    pick = np.random.default_rng(seed).integers(0, n_g, (boot, n_g))
    bias = s[pick].sum(1) / n[pick].sum(1)
    return {'decisiones': len(rows), 'partidas': n_g, 'q': float(q.mean()), 'retorno': float(ret.mean()),
            'sesgo': float((q - ret).mean()), 'lo': float(np.percentile(bias, 2.5)), 'hi': float(np.percentile(bias, 97.5)),
            'rho': _rho(q, ret), 'margen': float(np.median(gap))}


def summarize(rows: Sequence[dict]) -> dict:
    out: Dict[str, dict] = {'todas': cell(rows)}
    for name, lo, hi in PHASES:
        out[name] = cell([r for r in rows if lo <= r['turno'] <= hi])
    for key in ('clase', 'rival'):
        by = defaultdict(list)
        for r in rows:
            by[r.get(key) or '?'].append(r)
        for k in sorted(by):
            out[f'{key}: {k}'] = cell(by[k])
    c = out[PHASES[0][0]]
    if c is None:
        raise ValueError('sin decisiones de los turnos 1 a 3')
    biased = abs(c['sesgo']) >= BIAS_MIN and (c['lo'] > 0 or c['hi'] < 0)
    return {'celdas': {k: v for k, v in out.items() if v}, 'sesgado': bool(biased), 'sin_orden': bool(c['rho'] < RHO_MIN),
            'R-EQ': bool(biased or c['rho'] < RHO_MIN)}


def markdown(d: dict) -> str:
    L = ['# Valores Q de E frente al retorno real (protocolo §4.65)', '',
         '| Grupo | Decisiones (partidas) | Q media | Retorno | Sesgo (IC 95 %) | rho | Margen |', '|---|---|---|---|---|---|---|']
    L += [f"| {k} | {c['decisiones']} ({c['partidas']}) | {c['q']:+.2f} | {c['retorno']:+.2f} | "
          f"{c['sesgo']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] | {c['rho']:.2f} | {c['margen']:.3f} |" for k, c in d['celdas'].items()]
    why = [t for t, on in (('Q sesgado', d['sesgado']), ('Q no ordena posiciones', d['sin_orden'])) if on]
    L += ['', f"R-EQ: {'se cumple (' + ' y '.join(why) + '): tiene sentido probar los retornos de n pasos' if d['R-EQ'] else 'no se cumple: el problema de E no está en los valores Q de los primeros turnos'}.", '']
    return '\n'.join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    rows: List[dict] = []
    for p in a.logs:
        with open(p, encoding='utf-8') as fh:
            rows += [{**r, 'partida': f"{Path(p).stem}:{r['partida']}"} for r in map(json.loads, fh)]
    d = summarize(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'q_diag.json').write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding='utf-8')
    (out / 'q_diag.md').write_text(markdown(d), encoding='utf-8')
    print(markdown(d))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
