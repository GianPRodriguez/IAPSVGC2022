"""Pool de equipos v2 (línea Reg M-D): M-C con tope por grupo de clones + M-D que aportan diversidad.

Decisión del usuario (06-12-2026), ver ``docs/human_bc_spec.md`` 0.43:

- Tamaño ~300 (200 ``train`` / 100 ``eval``), igual que el pool v1 (solo M-C).
- **M-C**: como mucho ``CAP`` = 3 equipos por grupo de clones (mismas 6 especies); se quedan los primeros en un orden
  fijo por hash. Ningún grupo de clones, especie ni arquetipo de M-C se pierde. Cada grupo conserva su lado de la
  separación v1 (``team_split.json``).
- **M-D** (``metavgc_regmd_teams.json``, ya validados con el validador M-D): llenan los lugares libres de a uno.
  En cada paso entra el candidato con mayor prioridad:
    1. que su grupo de clones tenga menos de ``CAP`` equipos en el pool (si no, no entra);
    2. que su arquetipo no pase el ``MAX_CLASS`` (40 %) de los grupos del pool (si pasa, va al final);
    3. que su arquetipo esté por debajo del ``MIN_CLASS`` (15 %) de los grupos para trick room y clima;
    4. que abra un grupo de clones nuevo;
    5. que traiga especies poco vistas en el pool (suma de 1 / (1 + apariciones));
    6. desempate fijo por hash.
- **M-C nuevos** (``metavgc_regmc_extra_teams.json``, regional de Las Vegas 2027): candidatos detrás de los M-D, con
  las mismas reglas; si abren un grupo de clones nuevo pueden reemplazar la tercera copia de un grupo v1.
- **Separación**: un M-D de un grupo de clones que ya existe hereda su lado; los grupos M-D nuevos se reparten por
  grupos completos hasta llegar a 100 en ``eval`` (mismo criterio de balance de especies que v1). ``val`` = 30
  equipos de ``train`` por grupos completos.

Las semanas siguientes, con más equipos M-D, se arma una versión nueva (v3, …) con las mismas reglas y otro
pre-registro; el ``eval`` de cada versión queda congelado.

    python -m showdown.inference_sim.pool_v2 --make     # escribe team_pool_v2.json y team_split_v2.json
    python -m showdown.inference_sim.pool_v2 --report

Uso: ``PS_TEAM_POOL=v2`` (``team_factory`` y ``team_split`` leen estos archivos).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
POOL_PATH = HERE / 'team_pool_v2.json'
SPLIT_V2_PATH = HERE / 'team_split_v2.json'
MC_JSON = HERE / 'metavgc_regmc_teams.json'
MD_JSON = HERE / 'metavgc_regmd_teams.json'
MC_EXTRA_JSON = HERE / 'metavgc_regmc_extra_teams.json'  # regional de Las Vegas 2027 (M-C, etiquetado regd en MetaVGC)
N_TOTAL, N_EVAL, N_VAL, CAP = 300, 100, 30, 3
MAX_CLASS, MIN_CLASS = 0.40, 0.15
MIN_CLASSES = ('trick_room', 'clima')


def _h(key: str) -> str:
    return hashlib.sha256(('pool_v2|' + key).encode('utf-8')).hexdigest()


def _species(team) -> List[str]:
    return [re.sub(r'mega[xyz]?$', '', re.sub(r'[^a-z0-9]', '', str(m.species).lower())) for m in team.mons]


def select(mc: List, md: List, v1_split: Dict[str, List[str]], cls_of,
           mc_extra: List = ()) -> Tuple[List, Dict[str, str], dict]:
    """(equipos del pool, {clave: 'mc'|'md'}, informe). ``cls_of(team)`` = arquetipo.

    ``mc_extra``: candidatos M-C nuevos (regional de Las Vegas 2027, decisión del usuario 06-12-2026). Compiten por
    los lugares libres detrás de los M-D (los M-D siempre van primero) y, si abren un grupo de clones nuevo, pueden
    reemplazar la tercera copia de un grupo v1 que ya tiene 3 (el grupo queda con 2; ningún grupo v1 desaparece)."""
    from showdown.inference_sim.team_split import clone_key, team_key

    groups: Dict[str, List] = defaultdict(list)
    for t in sorted(mc, key=lambda t: _h(team_key(t))):
        groups[clone_key(t)].append(t)
    kept = [t for g in groups.values() for t in g[:CAP]]
    v1_groups = set(groups)
    known = {team_key(t) for t in mc}
    md_c = [t for t in md if team_key(t) not in known]
    known |= {team_key(t) for t in md_c}
    ex_c = []
    for t in sorted(mc_extra, key=lambda t: _h(team_key(t))):
        if team_key(t) not in known:
            known.add(team_key(t))
            ex_c.append(t)
    # Reemplazo: terceras copias de grupos v1 que ceden su lugar a un M-C nuevo de grupo nuevo.
    new_group_extra = len({clone_key(t) for t in ex_c} - v1_groups - {clone_key(t) for t in md_c})
    third = [g[CAP - 1] for g in groups.values() if len(g) >= CAP]
    big_cls = Counter(cls_of(t) for t in kept)
    third.sort(key=lambda t: (-big_cls[cls_of(t)], -len(groups[clone_key(t)]), _h(team_key(t))))
    removed = third[:new_group_extra]
    rm_keys = {team_key(t) for t in removed}
    kept = [t for t in kept if team_key(t) not in rm_keys]
    reg = {team_key(t): 'mc' for t in kept}
    origin = {team_key(t): 'mc_v1' for t in kept}
    in_pool = Counter(clone_key(t) for t in kept)
    group_cls = {clone_key(t): cls_of(t) for t in kept}
    spc = Counter(s for t in kept for s in _species(t))
    cands = [(t, 'md') for t in md_c] + [(t, 'mc_lv') for t in ex_c]
    cand_cls = {team_key(t): cls_of(t) for t, _ in cands}
    chosen: List = []
    while len(kept) + len(chosen) < N_TOTAL and cands:
        n_groups = max(1, len(group_cls))
        share = Counter(group_cls.values())

        def prio(item):
            t, src = item
            c, g = cand_cls[team_key(t)], clone_key(t)
            new_g = g not in group_cls
            after = (share[c] + int(new_g)) / (n_groups + int(new_g))
            return (src == 'md', after <= MAX_CLASS, c in MIN_CLASSES and share[c] / n_groups < MIN_CLASS, new_g,
                    sum(1.0 / (1 + spc[s]) for s in _species(t)), _h(team_key(t)))

        ok = [it for it in cands if in_pool[clone_key(it[0])] < CAP]
        if not ok:
            break
        best = max(ok, key=prio)
        cands.remove(best)
        t, src = best
        g = clone_key(t)
        in_pool[g] += 1
        group_cls.setdefault(g, cand_cls[team_key(t)])
        spc.update(_species(t))
        chosen.append(t)
        reg[team_key(t)] = 'md' if src == 'md' else 'mc'
        origin[team_key(t)] = src
    pool = kept + chosen
    src_n = Counter(origin[team_key(t)] for t in pool)
    rep = {'mc_v1': len(mc), 'mc_v1_tope': len(kept) + len(removed), 'mc_v1_reemplazados': len(removed),
           'mc_v1_quedan': src_n['mc_v1'], 'md_candidatos': len(md), 'md_elegidos': src_n['md'],
           'lv_candidatos': len(mc_extra), 'lv_elegidos': src_n['mc_lv'],
           'total': len(pool), 'grupos': len(group_cls),
           'clase_grupos': dict(Counter(group_cls.values()).most_common()),
           'clase_equipos': dict(Counter(cls_of(t) for t in pool).most_common()),
           'especies': len({s for t in pool for s in _species(t)}), 'origen': origin}
    return pool, reg, rep


def make_split_v2(pool: List, reg: Dict[str, str], v1_split: Dict[str, List[str]]) -> Dict[str, List[str]]:
    from showdown.inference_sim.team_split import clone_key, make_balanced_split, make_val_split, team_key

    v1_eval = set(v1_split.get('eval') or [])
    v1_all = v1_eval | set(v1_split.get('train') or [])
    side_of_group: Dict[str, str] = {}
    for t in pool:  # solo los equipos del pool v1 fijan el lado de su grupo
        if team_key(t) in v1_all:
            side_of_group[clone_key(t)] = 'eval' if team_key(t) in v1_eval else 'train'
    fixed_eval = [team_key(t) for t in pool if side_of_group.get(clone_key(t)) == 'eval']
    fixed_train = [team_key(t) for t in pool if side_of_group.get(clone_key(t)) == 'train']
    free = [t for t in pool if clone_key(t) not in side_of_group]
    need = max(0, N_EVAL - len(fixed_eval))
    if free and need:
        sub = make_balanced_split(free, n_train=max(0, len(free) - min(need, len(free))))
        ev_new, tr_new = sub['eval'], sub['train']
    else:
        ev_new, tr_new = [], [team_key(t) for t in free]
    split = {'version': 'v2', 'train': sorted(fixed_train + tr_new), 'eval': sorted(fixed_eval + ev_new)}
    split['val'] = make_val_split(pool, split, n_val=N_VAL)
    split['criterion'] = ('M-C: lado de team_split.json por grupo de clones; M-D nuevos: grupos completos hasta 100 '
                          'en eval, menor desbalance de especies (semillas 0..499); val: 30 de train por grupos')
    return split


def build(write: bool = True) -> dict:
    import os
    os.environ.setdefault('REGMC_SKIP_PS_VALIDATE', '1')  # el JSON M-D ya se validó con el validador M-D
    from showdown.inference_sim.team_factory import load_scraped_teams
    from showdown.inference_sim.team_split import SPLIT_PATH, team_key
    from showdown.rl.foe_pool import _plan_class

    mc, md = load_scraped_teams(MC_JSON), load_scraped_teams(MD_JSON)
    extra = load_scraped_teams(MC_EXTRA_JSON) if MC_EXTRA_JSON.is_file() else []
    v1 = json.loads(SPLIT_PATH.read_text(encoding='utf-8'))
    pool, reg, rep = select(mc, md, v1, _plan_class, extra)
    origin = rep.pop('origen')
    split = make_split_v2(pool, reg, v1)
    ev = set(split['eval'])
    rep['train'], rep['eval'], rep['val'] = len(split['train']), len(split['eval']), len(split['val'])
    rep['md_train'] = sum(1 for k, r in reg.items() if r == 'md' and k not in ev)
    rep['md_eval'] = sum(1 for k, r in reg.items() if r == 'md' and k in ev)
    if write:
        POOL_PATH.write_text(json.dumps({'version': 'v2', 'regulacion': reg, 'origen': origin, 'informe': rep,
                                         'reglas': {'total': N_TOTAL, 'tope_grupo': CAP, 'max_clase': MAX_CLASS,
                                                    'min_clase': MIN_CLASS, 'min_clases': list(MIN_CLASSES)}},
                                        indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
        SPLIT_V2_PATH.write_text(json.dumps(split, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--make', action='store_true')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args(argv)
    if a.make:
        rep = build(write=True)
    else:
        rep = json.loads(POOL_PATH.read_text(encoding='utf-8'))['informe']
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
