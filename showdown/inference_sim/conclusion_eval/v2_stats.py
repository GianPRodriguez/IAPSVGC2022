"""Estadística de la Conclusión 2.0 (docs/conclusion_eval_protocol.md §9).

- ``bradley_terry``: fuerza θ de cada participante con el algoritmo MM de Hunter (2004) sobre las series; un previo
  débil (``prior`` series ganadas y perdidas contra cada rival jugado) evita θ infinitos. θ del participante de
  referencia (A, aleatorio) = 0; Elo equivalente = 400 · log₁₀(e) · θ.
- ``bootstrap_bt``: IC 95 % de θ y del puesto, remuestreando grupos (clúster = cruce × combinación × bloque de
  repeticiones).
- ``wilson``, ``binom_one_sided_p``, ``holm``: % por cruce y confirmación de los puestos contiguos (etapa 2).
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

ELO_PER_THETA = 400.0 * math.log10(math.e)

Series = Tuple[int, int]            # (ganador, perdedor), índices de participante


def bradley_terry(n: int, series: Sequence[Series], *, prior: float = 0.5, ref: int = 0,
                  iters: int = 2000, tol: float = 1e-10) -> List[float]:
    """θ (log-fuerza) de los ``n`` participantes, con θ[ref] = 0."""
    wins = [0.0] * n
    games: Dict[Tuple[int, int], float] = defaultdict(float)
    for w, l in series:
        wins[w] += 1.0
        games[(min(w, l), max(w, l))] += 1.0
    for (i, j) in list(games):
        games[(i, j)] += 2.0 * prior
        wins[i] += prior
        wins[j] += prior
    nbr: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for (i, j), g in games.items():
        nbr[i].append((j, g))
        nbr[j].append((i, g))
    p = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            den = sum(g / (p[i] + p[j]) for j, g in nbr[i])
            new.append(wins[i] / den if den > 0 else p[i])
        s = sum(new) / n
        new = [x / s for x in new]
        delta = max(abs(math.log(a) - math.log(b)) for a, b in zip(new, p) if a > 0 and b > 0)
        p = new
        if delta < tol:
            break
    base = math.log(p[ref]) if p[ref] > 0 else 0.0
    return [math.log(x) - base if x > 0 else float('-inf') for x in p]


def ranks_of(theta: Sequence[float]) -> List[int]:
    """Puesto (1 = el más fuerte) de cada participante."""
    order = sorted(range(len(theta)), key=lambda i: -theta[i])
    r = [0] * len(theta)
    for k, i in enumerate(order):
        r[i] = k + 1
    return r


def bootstrap_bt(n: int, clusters: Dict[Hashable, List[Series]], *, reps: int = 1000, seed: int = 0,
                 ref: int = 0) -> Dict[str, List[Tuple[float, float]]]:
    """IC 95 % de θ y del puesto por bootstrap de grupos."""
    keys = sorted(clusters, key=str)
    rng = random.Random(seed)
    thetas: List[List[float]] = []
    rankss: List[List[int]] = []
    for _ in range(int(reps)):
        sample: List[Series] = []
        for _k in keys:
            sample += clusters[keys[rng.randrange(len(keys))]]
        th = bradley_terry(n, sample, ref=ref, iters=500, tol=1e-8)
        thetas.append(th)
        rankss.append(ranks_of(th))

    def ci(vals: List[float]) -> Tuple[float, float]:
        v = sorted(vals)
        return v[int(0.025 * len(v))], v[max(0, int(math.ceil(0.975 * len(v))) - 1)]
    return {'theta': [ci([t[i] for t in thetas]) for i in range(n)],
            'rank': [ci([float(r[i]) for r in rankss]) for i in range(n)]}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return float('nan'), float('nan')
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def binom_one_sided_p(k: int, n: int) -> float:
    """P(X ≥ k) con X ~ Bin(n, 1/2): ¿el primero gana más de la mitad?"""
    if n <= 0:
        return 1.0
    tot = 0.0
    for x in range(k, n + 1):
        tot += math.exp(math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(n - x + 1) - n * math.log(2))
    return min(1.0, tot)


def holm(pvals: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Rechazos de Holm (paso a paso hacia abajo)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    rej = [False] * m
    for k, i in enumerate(order):
        if pvals[i] <= alpha / (m - k):
            rej[i] = True
        else:
            break
    return rej


def cluster_ci_rate(clusters: Dict[Hashable, List[int]], *, reps: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """IC 95 % de una tasa (lista de 0/1 por grupo) por bootstrap de grupos."""
    keys = sorted(clusters, key=str)
    if not keys:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    vals = []
    for _ in range(int(reps)):
        k = n = 0
        for _x in keys:
            c = clusters[keys[rng.randrange(len(keys))]]
            k += sum(c)
            n += len(c)
        vals.append(k / n if n else float('nan'))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[max(0, int(math.ceil(0.975 * len(vals))) - 1)]


def contiguous_pairs(order: Sequence[int]) -> List[Tuple[int, int]]:
    """Pares contiguos del ranking: (puesto k, puesto k + 1)."""
    return [(order[k], order[k + 1]) for k in range(len(order) - 1)]


def confirm_pair(wins_hi: int, n: int, clusters: Dict[Hashable, List[int]], *, threshold: float = 0.55,
                 seed: int = 0) -> Dict[str, Optional[float]]:
    """Etapa 2 de un par: p de un lado (el de arriba gana más de la mitad) e IC por grupos de su tasa."""
    lo, hi = cluster_ci_rate(clusters, seed=seed)
    return {'n': n, 'wins_hi': wins_hi, 'rate': wins_hi / n if n else float('nan'),
            'p': binom_one_sided_p(wins_hi, n), 'ci_lo': lo, 'ci_hi': hi,
            'practical': bool(n and lo >= threshold)}
