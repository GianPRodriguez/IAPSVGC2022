"""Separación de equipos: 200 para entrenar y 100 para evaluar (checklist DDQN, punto 11).

Si los agentes RL entrenan con los mismos equipos con que se evalúan, la evaluación mide en
parte memorización (cada rival se ve ~800 veces en 2M pasos) y la red aprende de hecho los
SP reales de esos equipos, información que los heurísticos no tienen (prior leave-one-out).
Por eso el pool se divide en dos grupos fijos, guardados en ``team_split.json``:

- ``train`` (200): entrenamiento de todos los agentes RL y previews, y base del "meta
  conocido" (prior de SP y mundos de expectimax) cuando se usa la separación.
- ``eval`` (100): solo evaluación final (round-robin de la Conclusión); ningún agente los ve
  antes.

``PS_TEAM_SPLIT=all|train|eval`` elige el grupo (por defecto ``all``: comportamiento previo,
con el que se midieron los baselines). Los entornos RL usan ``train`` por defecto.

Validación reservada (16-11-2026): ``val`` es un subgrupo de ``train`` (grupos de clones
completos, ~30 equipos) que no se usa para entrenar cuando ``RL_HOLDOUT_VAL=1``; ``fit`` es
``train`` sin ``val``. Elegir ``best.pt`` con equipos que el agente entrenó premia la
memorización (cuarta cola: 84 % con equipos ``train`` frente a 50 % con ``eval``).

    python -m showdown.inference_sim.team_split --make     # genera team_split.json (una vez)
    python -m showdown.inference_sim.team_split --report   # balance entre grupos
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

SPLIT_PATH = Path(__file__).resolve().parent / 'team_split.json'
SPLIT_SEED = 20261115
N_TRAIN = 200
SPLITS = ('all', 'train', 'eval', 'fit', 'val', 'eval_md')  # eval_md: solo en el pool v3
N_VAL = 30


def team_key(team) -> str:
    """Clave estable de un equipo (TeamMeta o fila del JSON): URL de origen o nombre."""
    if isinstance(team, dict):
        return str(team.get('source_url') or team.get('slug') or team.get('name') or '')
    return str(getattr(team, 'source_url', '') or getattr(team, 'name', '') or '')


def current_split(default: str = 'all') -> str:
    s = os.environ.get('PS_TEAM_SPLIT', '').strip().lower() or default
    if s not in SPLITS:
        raise ValueError(f'PS_TEAM_SPLIT inválido: {s!r} (opciones: {", ".join(SPLITS)})')
    return s


def prior_split(default: str = 'all') -> str:
    """Grupo del que sale el prior de SP / mundos: con separación, siempre ``train``."""
    return 'all' if current_split(default) == 'all' else 'train'


def team_pool() -> str:
    """Versión del pool (env ``PS_TEAM_POOL``): ``v1`` (default, 300 M-C), ``v2`` (M-C + M-D, ``pool_v2``)
    o ``v3`` (v2 + equipos M-D nuevos y grupo ``eval_md``, ``pool_v3``)."""
    v = os.environ.get('PS_TEAM_POOL', 'v1').strip().lower() or 'v1'
    if v not in ('v1', 'v2', 'v3'):
        raise ValueError(f'PS_TEAM_POOL inválido: {v!r} (v1, v2 o v3)')
    return v


def split_path() -> Path:
    if team_pool() == 'v2':
        from showdown.inference_sim.pool_v2 import SPLIT_V2_PATH
        return SPLIT_V2_PATH
    if team_pool() == 'v3':
        from showdown.inference_sim.pool_v3 import split_v3_path
        return split_v3_path()
    return SPLIT_PATH


def _load() -> Dict[str, List[str]]:
    return _load_path(str(split_path()))


@lru_cache(maxsize=4)
def _load_path(path: str) -> Dict[str, List[str]]:
    p = Path(path)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding='utf-8'))


_load.cache_clear = _load_path.cache_clear  # compatibilidad con llamadas existentes


def split_keys(which: str) -> Optional[Set[str]]:
    """Claves del grupo; ``None`` = todos (``all`` o sin archivo de separación)."""
    if which == 'all':
        return None
    data = _load()
    if not data:
        raise RuntimeError(f'Falta {split_path().name}: genera la separación con --make')
    if which in ('fit', 'val'):
        if 'val' not in data:
            raise RuntimeError(f'{SPLIT_PATH.name} no tiene el subgrupo val: genéralo con --make-val')
        val = set(data['val'])
        return val if which == 'val' else set(data['train']) - val
    if which not in data:
        raise RuntimeError(f'{split_path().name} no tiene el grupo {which} (eval_md necesita PS_TEAM_POOL=v3)')
    return set(data[which])


def filter_teams(teams: Iterable, which: Optional[str] = None) -> List:
    which = current_split() if which is None else which
    keys = split_keys(which)
    teams = list(teams)
    return teams if keys is None else [t for t in teams if team_key(t) in keys]


def clone_key(team) -> str:
    """Grupo de "clones": equipos con las mismas 6 especies (cambian ítems, SP o movimientos).

    El pool repite arquetipos (300 equipos, 167 combinaciones de especies; la más común
    aparece 17 veces). Si un clon quedara en train y otro en eval, el de evaluación no
    sería realmente "no visto", así que la separación se sortea por grupo.
    """
    mons = team.get('mons') if isinstance(team, dict) else getattr(team, 'mons', [])
    names = []
    for m in mons or []:
        sp = m.get('species') if isinstance(m, dict) else getattr(m, 'species', '')
        names.append(''.join(ch for ch in str(sp or '').lower() if ch.isalnum()))
    return '|'.join(sorted(names))


def make_split(teams: List, *, seed: int = SPLIT_SEED, n_train: int = N_TRAIN) -> Dict[str, List[str]]:
    """Sortea grupos de clones completos hasta juntar ``len(teams) - n_train`` en eval."""
    groups: Dict[str, List[str]] = {}
    for t in teams:
        groups.setdefault(clone_key(t), []).append(team_key(t))
    order = sorted(groups)
    rng = random.Random(int(seed))
    rng.shuffle(order)
    n_eval = len({team_key(t) for t in teams}) - int(n_train)
    ev: List[str] = []
    for g in order:
        members = sorted(set(groups[g]))
        if len(ev) + len(members) <= n_eval:
            ev.extend(members)
        if len(ev) == n_eval:
            break
    ev_set = set(ev)
    train = sorted({team_key(t) for t in teams} - ev_set)
    return {'seed': seed, 'group_by': 'species', 'train': train, 'eval': sorted(ev_set)}


def imbalance(teams: List, split: Dict[str, List[str]], top: int = 15) -> float:
    """Suma de |% en train − % en eval| de las ``top`` especies más usadas (menor = mejor)."""
    tr, ev = set(split['train']), set(split['eval'])
    c_tr, c_ev = Counter(), Counter()
    for t in teams:
        sp = {m.species for m in t.mons}
        (c_tr if team_key(t) in tr else c_ev).update(sp)
    n_tr, n_ev = max(1, len(tr)), max(1, len(ev))
    return sum(abs(100 * c_tr[s] / n_tr - 100 * c_ev[s] / n_ev)
               for s, _ in (c_tr + c_ev).most_common(top))


def make_balanced_split(teams: List, *, seeds: Iterable[int] = range(500),
                        n_train: int = N_TRAIN) -> Dict[str, List[str]]:
    """Entre varias semillas, la separación por grupos con menor desbalance de especies.

    El criterio solo mira la composición de los equipos (no resultados de juego): es una
    estratificación, fijada antes de entrenar o evaluar nada con la separación.
    """
    best, best_score = None, float('inf')
    n_all = len({team_key(t) for t in teams})
    for seed in seeds:
        sp = make_split(teams, seed=seed, n_train=n_train)
        if len(sp['eval']) != n_all - n_train:
            continue
        score = imbalance(teams, sp)
        if score < best_score:
            best, best_score = sp, score
    if best is None:
        raise RuntimeError('ninguna semilla dio el tamaño pedido')
    best['criterion'] = 'min sum |train% - eval%| top-15 species, seeds 0..499'
    best['imbalance'] = round(best_score, 2)
    return best


def make_val_split(teams: List, split: Dict[str, List[str]], *, n_val: int = N_VAL) -> List[str]:
    """Subgrupo ``val`` de ``train``: grupos de clones completos, estratificado como ``make_split``."""
    tr = set(split['train'])
    train_teams = [t for t in teams if team_key(t) in tr]
    sub = make_balanced_split(train_teams, n_train=len({team_key(t) for t in train_teams}) - int(n_val))
    return sorted(sub['eval'])


def balance_report(teams: List, split: Dict[str, List[str]], top: int = 15) -> str:
    """Frecuencia de las especies más comunes en cada grupo (para revisar el balance)."""
    by = {'train': set(split['train']), 'eval': set(split['eval'])}
    cnt = {k: Counter() for k in by}
    n = {k: 0 for k in by}
    for t in teams:
        k = team_key(t)
        for g, ks in by.items():
            if k in ks:
                n[g] += 1
                cnt[g].update({m.species for m in t.mons})
    allc = cnt['train'] + cnt['eval']
    lines = [f"equipos: train={n['train']} eval={n['eval']}",
             f"{'especie':20s} {'train %':>8s} {'eval %':>8s}"]
    for sp, _c in allc.most_common(top):
        lines.append(f"{sp:20s} {100 * cnt['train'][sp] / max(1, n['train']):8.1f} "
                     f"{100 * cnt['eval'][sp] / max(1, n['eval']):8.1f}")
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--make', action='store_true')
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--make-val', type=int, default=0, metavar='N',
                    help='agrega el subgrupo val (N equipos de train, grupos de clones completos)')
    args = ap.parse_args(argv)
    from showdown.inference_sim.team_factory import active_teams
    os.environ['PS_TEAM_SPLIT'] = 'all'
    teams = active_teams()
    if args.make:
        split = make_balanced_split(teams)
        SPLIT_PATH.write_text(json.dumps(split, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        _load.cache_clear()
        print(f'OK {SPLIT_PATH.name}: train={len(split["train"])} eval={len(split["eval"])}')
    if args.make_val:
        data = dict(_load())
        data['val'] = make_val_split(teams, data, n_val=args.make_val)
        data['val_criterion'] = (f'{args.make_val} equipos de train por grupos de clones; mismo criterio de '
                                 'balance (semillas 0..499)')
        SPLIT_PATH.write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        _load.cache_clear()
        print(f'OK val={len(data["val"])} fit={len(set(data["train"]) - set(data["val"]))}')
        tr_fit = {'train': sorted(set(data['train']) - set(data['val'])), 'eval': data['val']}
        print(balance_report(teams, tr_fit).replace('eval', 'val ').replace('train', 'fit  '))
    data = _load()
    if args.report or args.make:
        print(balance_report(teams, data))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
