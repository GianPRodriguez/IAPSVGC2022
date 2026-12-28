"""Pool de equipos v3 (línea Reg M-D): v2 intacto + equipos M-D nuevos, representativos por arquetipo.

Decisiones del usuario (10-12-2026), protocolo §4.51 y ``docs/human_bc_spec.md`` §27:

- **v2 no cambia**: sus 300 equipos conservan su grupo (``train`` / ``eval`` / ``val``), así md1–md3 siguen siendo
  comparables. Los equipos M-D nuevos van a ``train`` (y una parte a ``val``) o al grupo nuevo ``eval_md``.
- **Fuentes**: MetaVGC M-D (públicos) y hojas abiertas de repeticiones M-D (robot espectador y Showdown).
- **Publicación**: el repositorio es público, así que los equipos de repeticiones quedan solo en el servidor y en la
  laptop. Todo el pool v3 vive fuera del repositorio (``PS_POOL_V3_DIR``; por defecto ``~/iapsvgc_data/pool_v3/build``).
- **Representativo por arquetipo**: entre los equipos nuevos, cada una de las 5 clases ocupa entre ``MIN_CLASS`` (10 %)
  y ``MAX_CLASS`` (35 %); lo que sobra de las clases dominantes queda en ``reserva.json``. La separación es
  estratificada por clase.

Reglas (fijadas antes de ver el conjunto final):
  1. Hoja distinta de todo el pool v2 y legal con el validador M-D (con sus stat points ya puestos).
  2. Como mucho ``CAP`` = 3 equipos por grupo de clones (mismas 6 especies), contando los de v2. Prioridad dentro del
     grupo: MetaVGC, más jugadores distintos, hash fijo.
  3. Cuota por clase: el mayor total T con las cinco clases en [MIN, MAX]; primero se sueltan terceras y segundas copias
     y después los grupos con menos jugadores.
  4. Separación por grupos de clones completos: un grupo de v2 hereda su lado (``eval`` → ``eval_md``; ``val`` →
     ``val``; ``train`` → ``train``). Los grupos nuevos: 30 % de los equipos de cada clase a ``eval_md`` y 15 % del
     resto a ``val``.

Los stat points no vienen en la hoja: se usa ``convert.default_sp`` y el reparto queda congelado al armar el pool. Por
eso los equipos de repeticiones nunca alimentan el prior de SP.

Desde el pool v6 (§4.70), dos opciones apagadas por defecto: ``--near-cap N`` limita los casi iguales (ver ``near_filter``) y
``--prev DIR`` conserva el grupo de los equipos del pool anterior.

    python -m showdown.inference_sim.pool_v3 --make --meta metavgc_md.json --sheets hojas.json
    python -m showdown.inference_sim.pool_v3 --report

Uso: ``PS_TEAM_POOL=v3`` y, para el grupo nuevo, ``PS_TEAM_SPLIT=eval_md``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CAP = 3
MIN_CLASS, MAX_CLASS = 0.10, 0.35
EVAL_FRAC, VAL_FRAC = 0.30, 0.15
CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
DEFAULT_DIR = '~/iapsvgc_data/pool_v3/build'


def data_dir() -> Path:
    return Path(os.path.expanduser(os.environ.get('PS_POOL_V3_DIR', '').strip() or DEFAULT_DIR))


def pool_path() -> Path:
    return data_dir() / 'team_pool_v3.json'


def split_v3_path() -> Path:
    return data_dir() / 'team_split_v3.json'


def teams_json() -> Path:
    """Equipos nuevos (los de v2 se leen de los JSON del repositorio)."""
    return data_dir() / 'teams_md.json'


def _h(key: str) -> str:
    return hashlib.sha256(('pool_v3|' + key).encode('utf-8')).hexdigest()


def _id(x) -> str:
    return ''.join(ch for ch in str(x or '').lower() if ch.isalnum())


def content_sig(team) -> str:
    """Contenido de la hoja abierta (sin stat points ni naturaleza: v2 y la hoja difieren en esos datos)."""
    return json.dumps(sorted([_id(m.species), _id(m.item), _id(m.ability), sorted(_id(x) for x in m.moves)]
                             for m in team.mons))


# --------------------------------------------------------------------------- selección


def class_quota(n: Dict[str, int], lo: float = MIN_CLASS, hi: float = MAX_CLASS) -> Dict[str, int]:
    """Equipos por clase: el mayor total T tal que, rebajando solo las clases grandes, todas quedan en [lo, hi].

    Clases sin candidatos no bloquean (se informan). Si ningún T cumple, se devuelve el reparto más parejo posible."""
    live = {c: v for c, v in n.items() if v > 0}
    if not live:
        return {c: 0 for c in n}
    best = None
    for level in range(max(live.values()), 0, -1):
        q = {c: min(v, level) for c, v in live.items()}
        t = sum(q.values())
        if max(q.values()) <= hi * t and min(q.values()) >= lo * t:
            best = q
            break
    if best is None:
        best = {c: min(v, min(live.values())) for c, v in live.items()}
    return {c: best.get(c, 0) for c in n}


def _species(t) -> frozenset:
    return frozenset(_id(m.species) for m in t.mons)


def near_filter(rows: List[tuple], base: List, cap: int) -> Tuple[List[tuple], List[tuple]]:
    """Diversidad: en orden de prioridad, un equipo entra si comparte 5 de sus 6 especies con menos de ``cap`` de los que ya
    entraron. ``rows`` = [(clave, equipo, origen)]. Devuelve (entran, quedan en reserva)."""
    from itertools import combinations
    n = Counter(k for t in base for k in combinations(sorted(_species(t)), 5))
    same = Counter(_species(t) for t in base)
    keep, out = [], []
    for r in sorted(rows, key=lambda x: x[0]):
        s = _species(r[1])
        fives = list(combinations(sorted(s), 5))
        # Un clon exacto suma en sus 6 quintetos: no cuenta aquí, ya lo limita CAP. Un casi igual suma en uno solo.
        if sum(n[k] - same[s] for k in fives) >= cap:
            out.append(r)
            continue
        keep.append(r)
        n.update(fives)
        same[s] += 1
    return keep, out


def diversity(teams: List) -> dict:
    """Medidas de diversidad para comparar pools: especies distintas y efectivas, combinaciones y casi iguales por equipo."""
    from itertools import combinations
    sets = [_species(t) for t in teams]
    if not sets:
        return {'equipos': 0}
    c = Counter(x for s in sets for x in s)
    tot = sum(c.values())
    n, same = Counter(k for s in sets for k in combinations(sorted(s), 5)), Counter(sets)
    near = sorted(sum(n[k] - same[s] for k in combinations(sorted(s), 5)) for s in sets)
    return {'equipos': len(sets), 'combinaciones': len(same), 'especies': len(c),
            'especies_efectivas': round(1 / sum((v / tot) ** 2 for v in c.values()), 1),
            'casi_iguales': {'media': round(sum(near) / len(near), 2), 'p90': near[int(0.9 * (len(near) - 1))], 'max': near[-1]},
            'mas_usadas_pct': {k: round(100 * v / len(sets), 1) for k, v in c.most_common(6)}}


def select(cands: List[Tuple[object, str, int]], v2_teams: List, cls_of, near_cap: int = 0) -> Tuple[List, List, dict]:
    """(elegidos, reserva, informe). ``cands`` = [(equipo, origen 'metavgc'|'replay', jugadores distintos)]."""
    from showdown.inference_sim.team_split import clone_key, team_key
    known = {content_sig(t) for t in v2_teams}
    in_v2 = Counter(clone_key(t) for t in v2_teams)
    order = sorted(cands, key=lambda c: (c[1] != 'metavgc', -c[2], _h(team_key(c[0]))))
    groups: Dict[str, List] = defaultdict(list)
    rep = Counter()
    for t, src, n in order:
        sig = content_sig(t)
        if sig in known:
            rep['repetidos'] += 1
            continue
        known.add(sig)
        g = clone_key(t)
        if in_v2[g] + len(groups.get(g, ())) >= CAP:
            rep['sobre_tope_de_clones'] += 1
            continue
        groups[g].append((t, src, n))
    cls = {g: cls_of(v[0][0]) for g, v in groups.items()}
    per: Dict[str, List] = {c: [] for c in CLASSES}
    for g, v in groups.items():
        sup = max(n for _t, _s, n in v)
        for i, (t, src, n) in enumerate(v):  # i = número de copia: primero un equipo por grupo (diversidad)
            per.setdefault(cls[g], []).append(((in_v2[g] + i, src != 'metavgc', -sup, _h(team_key(t))), t, src))
    chosen, reserve = [], []
    if near_cap:   # antes de la cuota: así las clases se equilibran con los equipos que de verdad pueden entrar
        keep, out_ = near_filter([(k, t, (src, c)) for c, v in per.items() for k, t, src in v], v2_teams, near_cap)
        rep['sobre_tope_de_casi_iguales'] = len(out_)
        reserve += [(t, src, c) for _k, t, (src, c) in out_]
        per = {c: [(k, t, src) for k, t, (src, cc) in keep if cc == c] for c in per}
    quota = class_quota({c: len(v) for c, v in per.items()})
    for c, v in per.items():
        v.sort(key=lambda x: x[0])
        chosen += [(t, src, c) for _k, t, src in v[:quota[c]]]
        reserve += [(t, src, c) for _k, t, src in v[quota[c]:]]
    tot = max(1, len(chosen))
    out = {'candidatos': len(cands), **dict(rep), 'grupos_candidatos': len(groups),
           'por_clase_candidatos': {c: len(v) for c, v in per.items()}, 'por_clase_elegidos': quota,
           'porcentaje_clase': {c: round(100 * q / tot, 1) for c, q in quota.items()},
           'elegidos': len(chosen), 'reserva': len(reserve),
           'cumple_cuotas': all(MIN_CLASS * tot <= q <= MAX_CLASS * tot for q in quota.values())}
    return chosen, reserve, out


def make_split_v3(chosen: List[Tuple[object, str, str]], v2_teams: List, v2_split: Dict[str, List[str]],
                  prev: Optional[Dict[str, str]] = None) -> dict:
    """``prev`` = {grupo de clones: lado} del pool anterior: esos grupos conservan su lado.

    Separación v3: la de v2 sin cambios + los nuevos por grupos completos, estratificada por clase."""
    from showdown.inference_sim.team_split import clone_key, team_key
    v2_ev, v2_val = set(v2_split['eval']), set(v2_split['val'])
    side: Dict[str, str] = {}
    for t in v2_teams:
        k = team_key(t)
        side[clone_key(t)] = 'eval_md' if k in v2_ev else 'val' if k in v2_val else 'train'
    side = {**(prev or {}), **side}
    new: Dict[str, List[str]] = {'train': [], 'val': [], 'eval_md': []}
    inherited = 0
    for c in sorted({c for _t, _s, c in chosen}):
        groups: Dict[str, List[str]] = defaultdict(list)
        for t, _s, cc in chosen:
            if cc == c:
                groups[clone_key(t)].append(team_key(t))
        total = sum(len(v) for v in groups.values())
        n = Counter()
        free = []
        for g, ks in groups.items():
            if g in side:
                new[side[g]] += ks
                n[side[g]] += len(ks)
                inherited += len(ks)
            else:
                free.append(g)
        want_ev = round(EVAL_FRAC * total)
        want_val = round(VAL_FRAC * (total - want_ev))
        for g in sorted(free, key=_h):
            dst = 'train'
            if n['eval_md'] + len(groups[g]) <= want_ev:
                dst = 'eval_md'
            elif n['val'] + len(groups[g]) <= want_val:
                dst = 'val'
            side[g] = dst
            new[dst] += groups[g]
            n[dst] += len(groups[g])
    return {'version': 'v3', 'train': sorted(set(v2_split['train']) | set(new['train']) | set(new['val'])),
            'eval': sorted(v2_split['eval']), 'val': sorted(v2_val | set(new['val'])),
            'eval_md': sorted(new['eval_md']), 'heredan_lado_de_v2': inherited,
            'criterion': 'v2 sin cambios; M-D nuevos por grupos de clones completos, 30 % por clase a eval_md'}


# --------------------------------------------------------------------------- armado


def sheet_team(row: dict):
    """Fila de ``hojas.json`` ({'mons': hoja abierta, 'jugadores': n}) → equipo con clave propia y anónima."""
    from showdown.human_bc.teams import team_from_sheet
    t = team_from_sheet(row['mons'])
    key = _h(content_sig(t))[:16]
    t.name, t.source_url = f'Reg M-D replay {key[:8]}', f'replay-md:{key}'
    return t


def _team_row(t, src: str, cls: str) -> dict:
    return {'name': t.name, 'source_url': t.source_url, 'origen': src, 'clase': cls, 'regulation': 'md',
            'mons': [asdict(m) for m in t.mons]}


def v2_teams() -> List:
    from showdown.inference_sim import pool_v2 as P2
    from showdown.inference_sim.team_factory import load_scraped_teams
    from showdown.inference_sim.team_split import team_key
    keys = json.loads(P2.POOL_PATH.read_text(encoding='utf-8'))['regulacion']
    out, seen = [], set()
    for t in load_scraped_teams() + load_scraped_teams(P2.MD_JSON) + load_scraped_teams(P2.MC_EXTRA_JSON):
        k = team_key(t)
        if k in keys and k not in seen:
            seen.add(k)
            out.append(t)
    return out


def coverage(teams: List) -> dict:
    """Equipos con alguna especie, objeto o habilidad fuera del vocabulario de la vista previa."""
    from showdown.human_bc.audit import oov, vocab
    voc, tok, bad = vocab(), Counter(), 0
    for t in teams:
        miss = oov([{'species': m.species, 'item': m.item, 'ability': m.ability, 'moves': m.moves} for m in t.mons], voc)
        bad += bool(miss)
        tok.update(f'{k} {v}' for k, v in miss)
    return {'equipos_fuera': bad, 'equipos': len(teams), 'tokens': dict(tok.most_common(15))}


def known_species(name: str) -> bool:
    """¿La reconoce poke-env? El validador de Showdown acepta alias (Tatsugiri Curly) con los que poke-env falla al jugar."""
    from poke_env.data import GenData
    return _id(name) in GenData.from_gen(9).pokedex


def near_clones(split: dict, by_key: Dict[str, object]) -> dict:
    """Equipos de ``eval_md`` que comparten 5 de 6 especies con alguno de entrenamiento (informativo)."""
    sp = {k: {_id(m.species) for m in t.mons} for k, t in by_key.items()}
    tr = [sp[k] for k in split['train'] if k in sp]
    near = sum(any(len(sp[k] & x) >= 5 for x in tr) for k in split['eval_md'])
    return {'eval_md_con_5_de_6_en_train': near, 'eval_md': len(split['eval_md'])}


def prev_sides(folder: Path) -> Dict[str, str]:
    """Lado de cada grupo de clones en un pool ya armado (§4.70): lo que fue evaluación no pasa a entrenamiento ni al revés."""
    from showdown.inference_sim.team_split import clone_key, team_key
    split = json.loads((folder / 'team_split_v3.json').read_text(encoding='utf-8'))
    ev, val = set(split['eval_md']), set(split['val'])
    out: Dict[str, str] = {}
    for r in json.loads((folder / 'teams_md.json').read_text(encoding='utf-8')):
        k = team_key(r)
        out[clone_key(r)] = 'eval_md' if k in ev else 'val' if k in val else 'train'
    return out


def build(meta: Path, sheets: Path, *, format_id: Optional[str] = None, force: bool = False, near_cap: int = 0,
          prev: Optional[Path] = None) -> dict:
    from showdown.inference_sim import pool_v2 as P2
    from showdown.inference_sim.team_factory import load_scraped_teams, team_passes_item_clause
    from showdown.inference_sim.team_split import team_key
    from showdown.inference_sim.validate_regmc_teams import DEFAULT_FORMAT, validate_team_metas
    from showdown.rl.foe_pool import _plan_class
    fmt = format_id or DEFAULT_FORMAT
    if 'regmd' not in fmt:
        raise RuntimeError(f'pool v3: el validador debe ser de Reg M-D (POKEMON_MODE={fmt})')
    out = data_dir()
    if pool_path().is_file() and not force:
        raise RuntimeError(f'{pool_path()} ya existe: el pool v3 queda congelado (usar otra carpeta para otra versión)')
    base = v2_teams()
    rows = json.loads(Path(sheets).read_text(encoding='utf-8'))
    cands, err = [(t, 'metavgc', 1) for t in load_scraped_teams(Path(meta))], 0
    for r in rows:
        try:
            cands.append((sheet_team(r), 'replay', int(r.get('jugadores') or 1)))
        except Exception:  # noqa: BLE001 - especie o movimiento fuera del dex
            err += 1
    cands = [c for c in cands if len(c[0].mons) == 6 and all(len(m.moves) == 4 for m in c[0].mons)]
    raros = Counter(m.species for c in cands for m in c[0].mons if not known_species(m.species))
    cands = [c for c in cands if all(known_species(m.species) for m in c[0].mons)]
    ok, bad = validate_team_metas([c[0] for c in cands if team_passes_item_clause(c[0])], format_id=fmt)
    legal = {id(t) for t in ok}
    why = Counter(str((p or ['?'])[0])[:90] for _t, p in bad)
    n_before = len(cands)
    cands = [c for c in cands if id(c[0]) in legal]
    chosen, reserve, rep = select(cands, base, _plan_class, near_cap)
    v2_split = json.loads(P2.SPLIT_V2_PATH.read_text(encoding='utf-8'))
    split = make_split_v3(chosen, base, v2_split, prev_sides(Path(prev)) if prev else None)
    regs = dict(json.loads(P2.POOL_PATH.read_text(encoding='utf-8'))['regulacion'])
    regs.update({team_key(t): 'md' for t, _s, _c in chosen})
    by_key = {team_key(t): t for t in base} | {team_key(t): t for t, _s, _c in chosen}
    cls = {team_key(t): c for t, _s, c in chosen}
    new_train = [k for k in split['train'] if k in cls]
    rep.update({'especies_desconocidas': dict(raros), 'hojas_con_error': err, 'ilegales': n_before - len(cands), 'motivos_ilegales': dict(why.most_common(8)),
                'por_origen': dict(Counter(s for _t, s, _c in chosen)), 'total_pool': len(regs),
                'grupos': {g: len(split[g]) for g in ('train', 'val', 'eval', 'eval_md')},
                'heredan_lado_de_v2': split['heredan_lado_de_v2'],
                'clase_train_nuevos': dict(Counter(cls[k] for k in new_train)),
                'clase_eval_md': dict(Counter(cls[k] for k in split['eval_md'])),
                'diversidad': diversity([t for t, _s, _c in chosen]), 'tope_casi_iguales': near_cap,
                'vocabulario': coverage([t for t, _s, _c in chosen]), 'clones_cercanos': near_clones(split, by_key)})
    out.mkdir(parents=True, exist_ok=True)
    dump = lambda p, x: p.write_text(json.dumps(x, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')  # noqa: E731
    dump(teams_json(), [_team_row(*c) for c in chosen])
    dump(out / 'reserva.json', [_team_row(*c) for c in reserve])
    dump(split_v3_path(), split)
    dump(pool_path(), {'version': 'v3', 'regulacion': regs, 'informe': rep,  # al final: su existencia marca el armado
                       'reglas': {'tope_grupo': CAP, 'min_clase': MIN_CLASS, 'max_clase': MAX_CLASS,
                                  'eval_md': EVAL_FRAC, 'val': VAL_FRAC}})
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--make', action='store_true')
    ap.add_argument('--meta', help='JSON de MetaVGC M-D (público)')
    ap.add_argument('--sheets', help='hojas.json de human_bc.md_snapshot')
    ap.add_argument('--near-cap', type=int, default=0, help='tope de casi iguales (5 de 6 especies) por equipo; 0 = sin tope')
    ap.add_argument('--prev', default='', help='carpeta build del pool anterior: sus grupos conservan el lado')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--report', action='store_true')
    a = ap.parse_args(argv)
    if a.make:
        rep = build(Path(os.path.expanduser(a.meta)), Path(os.path.expanduser(a.sheets)), force=a.force,
                    near_cap=a.near_cap, prev=Path(os.path.expanduser(a.prev)) if a.prev else None)
    else:
        rep = json.loads(pool_path().read_text(encoding='utf-8'))['informe']
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
