"""Calibración del BC en trick room y hábitos según cómo elige (protocolo §4.31, paso 1; offline, sin partidas).

Pregunta: en los turnos en que un humano **podía** poner Trick Room (está entre sus movimientos legales y Trick Room no
está activo), ¿qué probabilidad le da el BC? Si se parece a la frecuencia humana, el hueco de §5.28 está en cómo elige
(τ = 0 nunca juega una acción del 22 %). Si es mucho menor, está en el modelo.

Se reconstruyen las partidas con el mismo conversor y la misma observación del entrenamiento (memoria de serie y
habilidades), mediante el gancho ``convert_perspective(on_turn=...)``. Perspectivas:
- equipos de la clase trick room (todas las divisiones; se reporta aparte `val` + `test`, jugadores que el BC no vio);
- todas las perspectivas de jugadores de `val` + `test`, para los hábitos.

Por cada forma de elegir (τ = 1 / 0,5 / 0,3 / 0 y sorteo recortado top-p a τ = 1) se calcula, sobre las mismas
situaciones humanas, la probabilidad esperada de Trick Room, de Protect y de cambio. El hueco 2 se condiciona en la
acción humana del hueco 1, como al entrenar.

    RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 python -m showdown.human_bc.tr_calib --checkpoint BC.pt --out DIR \
        --bots ~/iapsvgc_data/human_replays/audit/bots.json --procs 24 ~/iapsvgc_data/human_replays/bo3 ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

TR = 'trick_room'
DECODINGS: Tuple[Tuple[str, float, float], ...] = (
    ('τ = 1', 1.0, 1.0), ('τ = 0,5', 0.5, 1.0), ('τ = 0,3', 0.3, 1.0), ('τ = 0 (determinista)', 0.0, 1.0),
    ('top-p 0,95', 1.0, 0.95), ('top-p 0,9', 1.0, 0.9), ('top-p 0,8', 1.0, 0.8), ('top-p 0,7', 1.0, 0.7),
    ('top-p 0,5', 1.0, 0.5))


def move_ids(battle, slot: int, ids: set) -> np.ndarray:
    """Acciones (con y sin mega) del hueco que usan un movimiento de ``ids``."""
    from showdown.rl.constants import MEGA_BASE, N_MOVE_SLOTS, N_TARGETS, SLOT_ACTION_N
    from showdown.rl.context_diag import _id
    out = np.zeros(SLOT_ACTION_N, dtype=bool)
    moves = list(getattr(battle, 'available_moves', None) or [])
    mv = list(moves[slot]) if slot < len(moves) else []
    for mi, m in enumerate(mv[:N_MOVE_SLOTS]):
        if _id(getattr(m, 'id', m)) in ids:
            for ti in range(N_TARGETS):
                out[mi * N_TARGETS + ti] = True
                out[MEGA_BASE + mi * N_TARGETS + ti] = True
    return out


def tr_active(battle) -> bool:
    from showdown.battle_bots.greedy_joint.pokeenv_player import _field_key
    return 'TRICKROOM' in {_field_key(k) for k in (getattr(battle, 'fields', None) or {}).keys()}


def convert_unit(args) -> List[dict]:
    games, bots = args[0], args[1]
    only_split = args[2] if len(args) > 2 else None
    from showdown.human_bc import convert as V
    from showdown.human_bc.audit import plan_class, teams_of
    from showdown.human_bc.build_dataset import _won, split_of
    from showdown.rl.context_diag import PROTECT_MOVES
    rows: List[dict] = []
    for gi, rec in enumerate(games):
        if (rec.get('turnos') or 0) < 3:
            continue
        tms = teams_of(rec['log'])
        for role in V.perspectives(rec, bots):
            pid = rec['jugadores'][role]
            sp = split_of(pid)
            cls = plan_class(tms.get(role) or [])
            if only_split is not None:
                if sp != only_split:
                    continue
            elif cls != TR and sp == 0:
                continue
            rating = int((rec.get('ratings') or {}).get(role) or rec.get('rating_serie') or rec.get('rating') or 0)
            prev = []
            for g in games[:gi]:
                r2 = next((r for r, p in (g.get('jugadores') or {}).items() if p == pid), None)
                if r2 is not None:
                    prev.append((g['log'], r2, _won(g, r2)))
            mem = V.series_records(prev) if rec.get('serie') else []

            def hook(battle, s, sp=sp, cls=cls, rating=rating):
                rows.append({'obs': s.obs.astype(np.float16), 'm0': s.mask0 > 0, 'm1': s.mask1 > 0,
                             'y0': s.y0 > 0, 'y1': s.y1 > 0, 'split': sp, 'clase': cls, 'turno': s.turn,
                             'rating': rating,
                             'tr0': move_ids(battle, 0, {'trickroom'}), 'tr1': move_ids(battle, 1, {'trickroom'}),
                             'pr0': move_ids(battle, 0, PROTECT_MOVES), 'pr1': move_ids(battle, 1, PROTECT_MOVES),
                             'tr_on': tr_active(battle)})
            try:
                V.convert_perspective(rec, role, memory_records=mem, drop_last_turn=rec.get('fin') == 'abandono',
                                      on_turn=hook)
            except Exception:  # noqa: BLE001 - igual que build_dataset: la perspectiva se omite
                continue
    return rows


def decode(p: np.ndarray, tau: float, top_p: float) -> np.ndarray:
    """Distribución con la que se elige, desde las probabilidades a τ = 1 (filas = situaciones)."""
    if tau == 0.0:
        out = np.zeros_like(p)
        out[np.arange(len(p)), p.argmax(1)] = 1.0
        return out
    q = p
    if tau != 1.0:
        lq = np.log(np.clip(p, 1e-30, None)) / tau
        lq -= lq.max(1, keepdims=True)
        q = np.exp(lq) * (p > 0)
        q /= q.sum(1, keepdims=True)
    if top_p < 1.0:
        order = np.argsort(-q, axis=1)
        sq = np.take_along_axis(q, order, 1)
        keep_sorted = (np.cumsum(sq, 1) - sq) < top_p - 1e-9  # la primera siempre; hasta cubrir top_p (con tolerancia)
        keep = np.zeros_like(keep_sorted)
        np.put_along_axis(keep, order, keep_sorted, 1)
        q = q * keep
        q /= q.sum(1, keepdims=True)
    return q


def bc_probs(checkpoint: str, rows: List[dict], batch: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Probabilidades del BC por hueco (τ = 1, enmascaradas); el hueco 2 condicionado en la acción humana del 1."""
    import torch

    from showdown.human_bc.train_bc import teacher_a1
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    from showdown.rl.ppo.network import apply_mask_logits
    from showdown.human_bc.plan_obs import normalize_rating, rating_column
    from showdown.rl.constants import obs_dim_for
    ag = PPOAgent(PPOConfig(device='cpu'))
    ag.load(checkpoint, map_location='cpu')
    net = ag.net
    net.eval()
    cfg = ag.cfg
    have = len(rows[0]['obs']) if rows else 0
    if have < ag.obs_dim:
        raise ValueError(f'{checkpoint}: espera obs de {ag.obs_dim} y las situaciones tienen {have} '
                         '(¿falta RL_OBS_PLAN=1?)')
    base = obs_dim_for(bool(getattr(cfg, 'series_memory', False)))
    p0s, p1s = [], []
    y0 = np.stack([r['y0'] for r in rows]).astype(np.uint8)
    a1_all = teacher_a1(y0, np.random.default_rng(0))
    with torch.no_grad():
        for s in range(0, len(rows), batch):
            rb = rows[s:s + batch]
            ob = np.stack([r['obs'] for r in rb]).astype(np.float32)[:, :ag.obs_dim]
            if getattr(cfg, 'plan_obs', False) and getattr(cfg, 'rating_cond', False):
                # calibración: el rating real de cada jugador (imitar a esa persona), no el de juego
                ob[:, rating_column(base)] = [normalize_rating(r.get('rating', 0), cfg.rating_min, cfg.rating_max)
                                              for r in rb]
            obs = torch.as_tensor(ob)
            m0 = torch.as_tensor(np.stack([r['m0'] for r in rb]))
            m1 = torch.as_tensor(np.stack([r['m1'] for r in rb]))
            z1, z2, _v = net(obs, a1=torch.as_tensor(a1_all[s:s + batch]))
            p0s.append(torch.softmax(apply_mask_logits(z1, m0), -1).numpy())
            p1s.append(torch.softmax(apply_mask_logits(z2, m1), -1).numpy())
    return np.concatenate(p0s), np.concatenate(p1s)


def analyze(rows: List[dict], p0: np.ndarray, p1: np.ndarray) -> Dict:
    from showdown.rl.constants import N_SWITCH_SLOTS, SWITCH_BASE
    sw = np.zeros(p0.shape[1], dtype=bool)
    sw[SWITCH_BASE:SWITCH_BASE + N_SWITCH_SLOTS] = True
    out: Dict = {'tr': {}, 'habitos': {}}
    # Situaciones de Trick Room: hueco de un equipo trick room con Trick Room legal, sin TR activo y con etiqueta humana.
    acc = defaultdict(lambda: defaultdict(float))
    for slot, P, mk, yk, tk in ((0, p0, 'm0', 'y0', 'tr0'), (1, p1, 'm1', 'y1', 'tr1')):
        for i, r in enumerate(rows):
            if r['clase'] != TR or r['tr_on'] or not r[yk].any() or not (r[tk] & r[mk]).any():
                continue
            human = float((r[yk] & r[tk]).any())
            p = P[i:i + 1]
            got = {name: float(decode(p, tau, tp)[0, r[tk]].sum()) for name, tau, tp in DECODINGS}
            sp = {0: 'train', 1: 'val', 2: 'test'}.get(r['split'], 'train')
            for g in ('todas', 'val+test' if r['split'] > 0 else 'train', sp if r['split'] > 0 else 'train_',
                      'turno 1' if r['turno'] <= 1 else 'turno ≥ 2'):
                acc[g]['n'] += 1
                acc[g]['humanos'] += human
                acc[g]['p_si_humano'] += got['τ = 1'] * human
                for name, v in got.items():
                    acc[g][name] += v
    acc.pop('train_', None)
    for g, a in acc.items():
        n = max(a['n'], 1.0)
        out['tr'][g] = {'n': int(a['n']), 'humanos': 100 * a['humanos'] / n,
                        **{name: 100 * a[name] / n for name, _t, _p in DECODINGS},
                        'p_bc_cuando_humano_tr': 100 * a['p_si_humano'] / max(a['humanos'], 1.0)}
    # Hábitos: jugadores de val + test, todas las clases, huecos con etiqueta conocida.
    hab = defaultdict(float)
    sel = [i for i, r in enumerate(rows) if r['split'] > 0]
    for slot, p, yk, pk in ((0, p0, 'y0', 'pr0'), (1, p1, 'y1', 'pr1')):
        idx = [i for i in sel if rows[i][yk].any()]
        if not idx:
            continue
        P = p[idx]
        Y = np.stack([rows[i][yk] for i in idx])
        PR = np.stack([rows[i][pk] for i in idx])
        hab['n'] += len(idx)
        hab['humanos_protect'] += float((Y & PR).any(1).sum())
        hab['humanos_cambios'] += float((Y & sw).any(1).sum())
        for name, tau, tp in DECODINGS:
            Q = decode(P, tau, tp)
            hab[f'{name}|protect'] += float((Q * PR).sum())
            hab[f'{name}|cambios'] += float(Q[:, sw].sum())
            hab[f'{name}|cobertura'] += float(((Q > 0) & Y).any(1).sum())  # la jugada humana sigue siendo elegible
    n = max(hab['n'], 1.0)
    out['habitos'] = {'n': int(hab['n']), 'humanos': {'protect': 100 * hab['humanos_protect'] / n,
                                                      'cambios': 100 * hab['humanos_cambios'] / n},
                      **{name: {'protect': 100 * hab[f'{name}|protect'] / n, 'cambios': 100 * hab[f'{name}|cambios'] / n,
                                'cobertura': 100 * hab[f'{name}|cobertura'] / n}
                         for name, _t, _p in DECODINGS}}
    return out


def report(res: Dict) -> str:
    f = lambda v: f'{v:.1f} %'  # noqa: E731
    L = ['# Calibración del BC en trick room y hábitos según cómo elige (protocolo §4.31, paso 1)', '',
         'Situaciones humanas reconstruidas con el conversor del entrenamiento. Situación de trick room = hueco de un '
         'equipo de la clase trick room con Trick Room legal y sin trick room activo. Columnas = probabilidad esperada de '
         'elegir Trick Room con cada forma de elegir, sobre las mismas situaciones.', '']
    names = [n for n, _t, _p in DECODINGS]
    L += ['| Grupo | Situaciones | Humanos | ' + ' | '.join(names) + ' | p del BC cuando el humano lo usó |',
          '|---|---|---|' + '---|' * len(names) + '---|']
    for g in ('todas', 'val+test', 'val', 'test', 'train', 'turno 1', 'turno ≥ 2'):
        r = res['tr'].get(g)
        if r:
            L.append(f"| {g} | {r['n']} | {f(r['humanos'])} | " + ' | '.join(f(r[n]) for n in names)
                     + f" | {f(r['p_bc_cuando_humano_tr'])} |")
    h = res['habitos']
    L += ['', f"## Hábitos esperados (jugadores de val + test, {h['n']} huecos con etiqueta)", '',
          '| Forma de elegir | Protect | Cambios | Cobertura de las jugadas humanas |', '|---|---|---|---|',
          f"| humanos | {f(h['humanos']['protect'])} | {f(h['humanos']['cambios'])} | 100 % |"]
    for n in names:
        L.append(f"| {n} | {f(h[n]['protect'])} | {f(h[n]['cambios'])} | {f(h[n]['cobertura'])} |")
    L += ['', 'Hábitos en % de los huecos de turno con etiqueta (sin cambios forzados). Es offline: los estados vienen '
          'de partidas humanas, no de partidas contra PPO. Sirve para ordenar las formas de elegir, no para el criterio 4.']
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bots', default=None)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--limit-units', type=int, default=None)
    ap.add_argument('--split', choices=('train', 'val', 'test'), default=None,
                    help='solo perspectivas de jugadores de esa división (selección del paso 3 en val, §4.32)')
    a = ap.parse_args(argv)
    os.environ.setdefault('RL_OBS_SERIES_MEMORY', '1')
    os.environ.setdefault('RL_OBS_ABILITIES', '1')
    from showdown.human_bc.build_dataset import group_units, iter_all
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    bots = json.loads(Path(os.path.expanduser(a.bots)).read_text(encoding='utf-8')) if a.bots else {}
    units = group_units(list(iter_all([Path(os.path.expanduser(d)) for d in a.dirs])))
    units.sort(key=lambda u: u[0]['id'])
    if a.limit_units:
        units = units[:a.limit_units]
    t0 = time.time()
    rows: List[dict] = []
    with get_context('spawn').Pool(a.procs) as pool:
        only = {'train': 0, 'val': 1, 'test': 2}.get(a.split) if a.split else None
        for k, res in enumerate(pool.imap_unordered(convert_unit, [(u, bots, only) for u in units], chunksize=2), 1):
            rows.extend(res)
            if k % 500 == 0:
                print(f'[tr_calib] {k}/{len(units)} unidades, {len(rows)} situaciones, '
                      f'{(time.time() - t0) / 60:.1f} min', flush=True)
    print(f'[tr_calib] {len(rows)} situaciones de turno; red del BC...', flush=True)
    p0, p1 = bc_probs(os.path.expanduser(a.checkpoint), rows)
    res = analyze(rows, p0, p1)
    res['segundos'] = round(time.time() - t0)
    res['checkpoint'] = str(a.checkpoint)
    res['division'] = a.split or 'trick room (todas) + val/test'
    (out / 'tr_calib.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    txt = report(res)
    (out / 'tr_calib.md').write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
