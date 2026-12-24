"""Conclusión 2.0: todos contra todos en Reg M-D con series BO3 (docs/conclusion_eval_protocol.md).

Participantes (``participants.json``, lo escribe la cola): 11 agentes A–K y la referencia BC. Cada uno juega con los 5
equipos del pool contra cada equipo del rival (25 combinaciones por cruce).

Unidad de trabajo = bloque (i, j, r): las 25 combinaciones de un cruce en la repetición ``r``. En la repetición par
el participante i es p1 (manda el desafío); en la impar, j. Cada proceso trabajador tiene su servidor de Showdown y
juega bloques completos; cada serie terminada se anota en ``series/w<k>.jsonl``, así que la corrida se reanuda donde
quedó.

Etapas: ``pilot`` (r = 0, que cuenta como la primera repetición de la etapa 1), ``stage1`` (r = 1 … R − 1), ``stage2``
(pares contiguos del ranking de la etapa 1, bloques nuevos), ``report``.

Jugadores:
- todos, salvo el BC, con el envoltorio ``ValidatedBattleMixin`` (espejo del estado, hoja abierta y cuenta de la serie
  BO3); prior de SP en modo ``standard`` (la misma fuente que los equipos del pool);
- E, F, I, J y K: jugador PPO o DDQN con su checkpoint, su vista previa y la memoria de serie en vivo
  (``showdown.rl.live_series``). I/J/K juegan con el jugador PPO (sus élites son redes PPO; el jugador QD antiguo arma la
  observación de M-C); el repertorio por arquetipo cambia la red según la clase del equipo rival;
- BC: ``human_bc.foe.build_human_bc_foe`` con la configuración de ``participants.json`` (variables de entorno del
  proceso); su memoria de serie y la copia por clase se fijan en cada serie.

``python -m showdown.inference_sim.conclusion_eval.v2_run --out DIR --stage pilot|stage1|stage2|report|smoke``
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

STAGES = ('smoke', 'pilot', 'stage1', 'stage2')
MAX_ATTEMPTS = 2           # §8: se reintenta una vez la misma serie
COMBOS_PER_CROSS = 25
SLOW_KINDS = ('mcts_puct', 'mcts_puct_nash')

for _name in ('poke-env', 'poke_env', 'asyncio'):
    logging.getLogger(_name).setLevel(logging.WARNING)


# --------------------------------------------------------------------------- configuración

def load_participants(path: Path) -> List[Dict[str, Any]]:
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    rows = rows['participants'] if isinstance(rows, dict) else rows
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'ids repetidos en {path}: {ids}')
    return rows


def merged_env(parts: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Variables de entorno de todos los participantes; dos participantes no pueden fijar la misma con valores distintos."""
    out: Dict[str, str] = {}
    for p in parts:
        for k, v in (p.get('env') or {}).items():
            if k in out and out[k] != str(v):
                raise ValueError(f'{k}: {p["id"]} pide {v!r} y otro participante {out[k]!r}')
            out[k] = str(v)
    return out


def load_pool(pool_dir: Path):
    """Los 5 equipos del pool (orden alfabético de archivo) y su clase."""
    from showdown.inference_sim.team_factory import load_agent_team
    from showdown.rl.foe_pool import _plan_class
    teams = load_agent_team(pool_dir)
    if not isinstance(teams, list) or len(teams) != 5:
        raise ValueError(f'{pool_dir}: el pool debe tener 5 equipos')
    return teams, [_plan_class(t) for t in teams]


def crosses(n: int) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def combos() -> List[Tuple[int, int]]:
    return [(a, b) for a in range(5) for b in range(5)]


def blocks_for(stage: str, n: int, reps: Sequence[int], pairs: Optional[Sequence[Tuple[int, int]]] = None,
               seed: int = 20261220) -> List[Tuple[str, int, int, int]]:
    """Bloques (etapa, i, j, r) barajados con la semilla permanente (§10)."""
    import random
    cs = list(pairs) if pairs is not None else crosses(n)
    out = [(stage, i, j, r) for r in reps for (i, j) in cs]
    random.Random(seed + 7 * len(out) + sum(reps)).shuffle(out)
    return out


def series_key(stage: str, i: int, j: int, a: int, b: int, r: int) -> str:
    return f'{stage}|{i}|{j}|{a}|{b}|{r}'


def p1_is_i(r: int) -> bool:
    """Asientos alternados: en la repetición par manda el desafío i."""
    return r % 2 == 0


def load_done(out: Path) -> Dict[str, dict]:
    done: Dict[str, dict] = {}
    for f in sorted((out / 'series').glob('w*.jsonl')):
        for line in f.read_text(encoding='utf-8').splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            done[rec['key']] = rec
    return done


# --------------------------------------------------------------------------- jugadores

def build_player(spec: Dict[str, Any], *, team, opp_team, account: str, fmt: str, server):
    from poke_env.ps_client import AccountConfiguration

    from showdown.inference_sim.battle_state_check import StateCheckReport
    from showdown.inference_sim.team_factory import to_showdown_export
    from showdown.inference_sim.validated_greedy_player import (
        ValidatedBattleMixin,
        _player_log_level,
        validated_player_class,
    )
    kind = spec['kind']
    acc = AccountConfiguration(account[:18], None)
    if kind == 'human_bc':
        from showdown.human_bc.foe import build_human_bc_foe
        from showdown.rl.series_memory import GameRecord
        p = build_human_bc_foe(account_configuration=acc, battle_format=fmt, team=to_showdown_export(team),
                               server_configuration=server, log_level=_player_log_level(),
                               checkpoint=spec.get('checkpoint') or None)
        orig = p._battle_finished_callback

        def finished(battle, _orig=orig, _p=p):
            _orig(battle)
            try:
                rec = GameRecord.from_battle(battle)
                foe_role = 'p2' if str(getattr(battle, 'player_role', None) or 'p1') == 'p1' else 'p1'
                rec.own = GameRecord.from_messages(list(getattr(battle, '_replay_data', None) or []), our_role=foe_role)
                _p.series_add_record(rec)
            except Exception:  # noqa: BLE001
                _p.live_series_errors = getattr(_p, 'live_series_errors', 0) + 1
        p._battle_finished_callback = finished
        return p
    if kind == 'random':
        from poke_env.player import RandomPlayer
        cls = type('ValidatedRandomPlayer', (ValidatedBattleMixin, RandomPlayer), {})
    else:
        cls = validated_player_class('ppo' if kind == 'qd' else kind)
    kw: Dict[str, Any] = {}
    if kind in ('ppo', 'ddqn', 'qd'):
        kw = {'checkpoint': spec['checkpoint'], 'preview_checkpoint': spec.get('preview_checkpoint') or None,
              'preview_kind': spec.get('preview_kind') or None}
    p = cls(user_team=team, opp_team=opp_team, state_report=StateCheckReport(), soundness_report=None, skip_sync=False,
            account_configuration=acc, battle_format=fmt, server_configuration=server, **kw)
    p.sp_info_mode = 'standard'
    p.preview_override = None
    if kind in ('ppo', 'ddqn', 'qd'):
        from showdown.rl.live_series import enable_live_series_memory
        enable_live_series_memory(p)
        p._conc_ckpt = spec['checkpoint']
    return p


def repertoire_file(spec: Dict[str, Any], opp_class: str) -> str:
    """Checkpoint del repertorio por arquetipo para la clase del rival (el desplegado si no hay especialista)."""
    path = spec.get('repertorio') or ''
    if not path or not Path(path).is_file():
        return spec['checkpoint']
    rep = json.loads(Path(path).read_text(encoding='utf-8'))
    row = rep.get(opp_class) or {}
    f = row.get('archivo') or ''
    return str(Path(path).parent / f) if f and f != 'best_elite.pt' else spec['checkpoint']


def prepare_series(p, spec: Dict[str, Any], team, opp_team, opp_class: str) -> None:
    """Deja al jugador listo para una serie nueva: equipo, hoja rival, memoria de serie vacía, red del repertorio."""
    from showdown.inference_sim.bo3_runtime import reset_bo3_runtime_state
    from showdown.inference_sim.team_factory import to_showdown_export
    if spec['kind'] == 'human_bc':
        p.update_team(to_showdown_export(team))
        p.set_team_meta(team)
        p.series_reset()
        try:
            reset_bo3_runtime_state(p)
        except Exception:  # noqa: BLE001
            pass
        return
    p.reset_for_next_battle(team, opp_team)
    if hasattr(p, 'series_reset'):
        p.series_reset()
    if spec['kind'] == 'qd' and spec.get('repertorio'):
        want = repertoire_file(spec, opp_class)
        if want != getattr(p, '_conc_ckpt', None):
            p.agent.load(want)
            p._conc_ckpt = want


def player_stats(p, spec: Dict[str, Any]) -> Dict[str, Any]:
    ds = getattr(p, 'decision_stats', None)
    out: Dict[str, Any] = {}
    if ds is not None and hasattr(ds, 'as_dict'):
        d = ds.as_dict()
        out.update({'decisiones': d.get('decisions'), 'excepciones': d.get('exceptions'), 'error': d.get('last_error')})
    ms = getattr(p, 'mcts_stats', None)
    if isinstance(ms, dict):
        out.update({'decisiones': ms.get('decisions'), 'excepciones': ms.get('exceptions')})
    xs = getattr(p, 'xm_stats', None)  # expectimax (D): jugada por defecto por error o por tiempo
    if isinstance(xs, dict):
        out.update({'decisiones': xs.get('decisions'), 'excepciones': xs.get('exceptions'),
                    'tiempos_agotados': xs.get('timeouts'), 'error': xs.get('last_error')})
    out['errores_memoria'] = getattr(p, 'live_series_errors', 0)
    return out


async def run_series(challenger, accepter, tracker, *, timeout_s: float) -> Tuple[str, str]:
    """Una serie BO3: ``challenger`` manda el desafío (p1); ``tracker`` (con envoltorio) lleva la cuenta de partidas.

    Mismo control de cuelgues que ``run_robust_e2e._run_one_series``, con quien desafía y quien cuenta separados.
    """
    from showdown.inference_sim.bo3_runtime import bo3_series_decided
    from showdown.inference_sim.run_robust_e2e import (
        _cancel_challenges,
        _series_activity_fingerprint,
        _TeamRejectWatch,
    )
    reject_event = asyncio.Event()
    bucket: Dict[str, str] = {}
    watch = _TeamRejectWatch(reject_event, bucket)
    loggers = [logging.getLogger(getattr(x, 'username', '') or '') for x in (challenger, accepter)]
    loggers += [logging.getLogger('poke-env'), logging.getLogger('poke_env')]
    for lg in loggers:
        if lg.name:
            lg.addHandler(watch)
    task = asyncio.create_task(challenger.battle_against(accepter, n_battles=1))
    rtask = asyncio.create_task(reject_event.wait())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + float(timeout_s)
    last_fp = _series_activity_fingerprint(tracker)
    last_progress = loop.time()
    decided_since: Optional[float] = None
    stall_s = max(300.0, float(timeout_s) * 0.6)
    try:
        while loop.time() < deadline:
            done, _ = await asyncio.wait({task, rtask}, timeout=min(15.0, deadline - loop.time()),
                                         return_when=asyncio.FIRST_COMPLETED)
            games = list(getattr(tracker, 'series_games', None) or [])
            if rtask in done and reject_event.is_set():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
                await _cancel_challenges(challenger, accepter, drain_queue=True)
                return 'reject', bucket.get('msg') or 'team_rejected'
            if task in done:
                exc = task.exception()
                if bo3_series_decided(games):
                    return 'ok', (f'forced_ok_after_exc:{type(exc).__name__}' if exc else '')
                await _cancel_challenges(challenger, accepter, drain_queue=True)
                return 'error', repr(exc) if exc else f'short_bo3:games={len(games)}'
            fp = _series_activity_fingerprint(tracker)
            if fp != last_fp:
                last_fp, last_progress = fp, loop.time()
            if bo3_series_decided(games):
                decided_since = decided_since or loop.time()
                if loop.time() - decided_since >= 25.0:
                    break
            elif loop.time() - last_progress >= stall_s:
                break
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        await _cancel_challenges(challenger, accepter, drain_queue=True)
        games = list(getattr(tracker, 'series_games', None) or [])
        if bo3_series_decided(games):
            return 'ok', 'forced_ok_after_hang'
        return 'timeout', f'timeout({timeout_s:.0f}s, juegos={len(games)})'
    finally:
        if not rtask.done():
            rtask.cancel()
        for lg in loggers:
            if lg.name:
                try:
                    lg.removeHandler(watch)
                except Exception:  # noqa: BLE001
                    pass


def series_timeout(si: Dict[str, Any], sj: Dict[str, Any]) -> float:
    slow = sum(1 for s in (si, sj) if s['kind'] in SLOW_KINDS)
    return (900.0, 2400.0, 3600.0)[slow]


async def run_block(block, parts, teams, classes, *, port: int, fmt: str, worker: int, done_keys: set,
                    sink) -> Dict[str, Any]:
    """Las 25 combinaciones de un bloque (o las que falten). Devuelve estadísticas de los dos jugadores."""
    from showdown.inference_sim.paths import server_configuration_for_port
    stage, i, j, r = block
    si, sj = parts[i], parts[j]
    todo = [(a, b) for a, b in combos() if series_key(stage, i, j, a, b, r) not in done_keys]
    if stage == 'smoke':
        todo = todo[:2]
    if not todo:
        return {}
    server = server_configuration_for_port(port)
    stamp = int(time.time()) % 100000
    pi = build_player(si, team=teams[todo[0][0]], opp_team=teams[todo[0][1]], account=f'C{stamp}w{worker}a{i}',
                      fmt=fmt, server=server)
    pj = build_player(sj, team=teams[todo[0][1]], opp_team=teams[todo[0][0]], account=f'C{stamp}w{worker}b{j}',
                      fmt=fmt, server=server)
    tracker, tracker_is_i = (pj, False) if si['kind'] == 'human_bc' else (pi, True)
    timeout_s = series_timeout(si, sj)
    try:
        for a, b in todo:
            ta, tb = teams[a], teams[b]
            rec = {'key': series_key(stage, i, j, a, b, r), 'stage': stage, 'i': i, 'j': j, 'a': a, 'b': b, 'r': r,
                   'id_i': si['id'], 'id_j': sj['id'], 'class_i': classes[a], 'class_j': classes[b],
                   'p1': si['id'] if p1_is_i(r) else sj['id'], 'worker': worker}
            t0 = time.perf_counter()
            outcome, err, attempts = 'error', '', 0
            for attempts in range(1, MAX_ATTEMPTS + 1):
                prepare_series(pi, si, ta, tb, classes[b])
                prepare_series(pj, sj, tb, ta, classes[a])
                ch, ac = (pi, pj) if p1_is_i(r) else (pj, pi)
                outcome, err = await run_series(ch, ac, tracker, timeout_s=timeout_s)
                if outcome == 'ok':
                    break
                try:
                    pi.reset_battles()
                    pj.reset_battles()
                except Exception:  # noqa: BLE001
                    pass
            games = list(getattr(tracker, 'series_games', None) or [])
            t_won = [bool(w) for _t, w in games]
            i_won_games = [w if tracker_is_i else (not w) for w in t_won]
            rec.update({'status': 'ok' if outcome == 'ok' else 'fail', 'error': err, 'attempts': attempts,
                        'sec': round(time.perf_counter() - t0, 1),
                        'games': [{'winner': si['id'] if w else sj['id'], 'turns': int(t)}
                                  for (t, _w), w in zip(games, i_won_games)]})
            if outcome == 'ok':
                wins_i = sum(1 for w in i_won_games if w)
                rec['winner'] = si['id'] if wins_i >= 2 else sj['id']
            sink(rec)
    finally:
        stats = {si['id']: player_stats(pi, si), sj['id']: player_stats(pj, sj)}
        from showdown.inference_sim.run_robust_e2e import _stop_players
        await _stop_players(pi, pj)
    return stats


# --------------------------------------------------------------------------- trabajadores

def _worker_init(env: Dict[str, str]) -> None:
    os.environ.update(env)
    for _n in ('poke-env', 'poke_env', 'asyncio'):
        logging.getLogger(_n).setLevel(logging.WARNING)


def _worker_run(args) -> Dict[str, Any]:
    block, out, parts_path, pool_dir, fmt, port, worker = args
    parts = load_participants(Path(parts_path))
    teams, classes = load_pool(Path(pool_dir))
    out = Path(out)
    done_keys = set(load_done(out))
    path = out / 'series' / f'w{worker}.jsonl'

    def sink(rec):
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    t0 = time.perf_counter()
    try:
        stats = asyncio.run(run_block(block, parts, teams, classes, port=port, fmt=fmt, worker=worker,
                                      done_keys=done_keys, sink=sink))
        err = ''
    except Exception as exc:  # noqa: BLE001 - el bloque queda incompleto y se reintenta al reanudar
        stats, err = {}, repr(exc)
    rec = {'block': list(block), 'worker': worker, 'sec': round(time.perf_counter() - t0, 1), 'stats': stats,
           'error': err}
    with (out / 'blocks.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + '\n')
    return rec


def run_blocks(blocks: List[tuple], *, out: Path, parts_path: Path, pool_dir: Path, fmt: str, ports: List[int],
               env: Dict[str, str], log=print) -> None:
    """Reparte los bloques entre los trabajadores (uno por puerto de Showdown)."""
    (out / 'series').mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    manager = ctx.Manager()
    q = manager.Queue()
    for k, p in enumerate(ports):
        q.put((k, p))
    total = len(blocks)
    with ctx.Pool(len(ports), initializer=_slot_init, initargs=(env, q), maxtasksperchild=1) as pool:
        it = pool.imap_unordered(_slot_run, [(b, str(out), str(parts_path), str(pool_dir), fmt) for b in blocks])
        for n, rec in enumerate(it, 1):
            log(f'bloque {n}/{total} {rec["block"]} w{rec["worker"]} {rec["sec"]:.0f}s'
                + (f' ERROR {rec["error"]}' if rec['error'] else ''))


_SLOT: Dict[str, Any] = {}


def _slot_init(env: Dict[str, str], q) -> None:
    _worker_init(env)
    _SLOT['q'] = q


def _slot_run(args) -> Dict[str, Any]:
    q = _SLOT['q']
    worker, port = q.get()
    try:
        return _worker_run((*args, port, worker))
    finally:
        q.put((worker, port))


# --------------------------------------------------------------------------- etapas

def pilot_seconds(out: Path, stage: str = 'pilot') -> Dict[str, float]:
    """Segundos de pared por bloque en una etapa (de ``blocks.jsonl``)."""
    rows = []
    f = out / 'blocks.jsonl'
    if f.is_file():
        rows = [json.loads(x) for x in f.read_text(encoding='utf-8').splitlines() if x.strip()]
    secs = [r['sec'] for r in rows if r['block'][0] == stage and not r.get('error')]
    return {'blocks': len(secs), 'sum': float(sum(secs)), 'mean': float(sum(secs) / len(secs)) if secs else 0.0}


def choose_reps(pilot_wall_s: float, *, now: float, deadline: float, stage2_s_per_rep_unit: float,
                options: Sequence[int] = (8, 6, 4), stage2_full: int = 32, stage2_min: int = 8) -> Dict[str, int]:
    """Regla fijada (§12): R = la mayor de 8, 6, 4 que deja terminar la etapa 1 y la etapa 2 completa antes del plazo;
    si ninguna, R = 4 y la etapa 2 se recorta (repeticiones por combinación, mínimo ``stage2_min``) o no corre (0).

    ``pilot_wall_s``: pared de la repetición 0 (piloto); ``stage2_s_per_rep_unit``: pared estimada de 1 repetición de
    los pares contiguos (25 series por par)."""
    for r in options:
        end = now + pilot_wall_s * (r - 1) + stage2_s_per_rep_unit * stage2_full
        if end <= deadline:
            return {'reps': r, 'stage2_reps': stage2_full}
    left = deadline - now - pilot_wall_s * (options[-1] - 1)
    s2 = int(left // stage2_s_per_rep_unit) if stage2_s_per_rep_unit > 0 else 0
    s2 = s2 - (s2 % 2)
    return {'reps': options[-1], 'stage2_reps': s2 if s2 >= stage2_min else 0}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Conclusión 2.0 (todos contra todos, Reg M-D, BO3)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage', choices=STAGES + ('report',), required=True)
    ap.add_argument('--participants', default='')
    ap.add_argument('--pool', default='')
    ap.add_argument('--ports', default='', help='puertos de Showdown, uno por trabajador (8601,8602,…)')
    ap.add_argument('--start-ps', action='store_true')
    ap.add_argument('--format', default='', help='formato de las series (defecto: POKEMON_MODE)')
    ap.add_argument('--reps', type=int, default=8, help='etapa 1: repeticiones por combinación (incluye la 0 del piloto)')
    ap.add_argument('--stage2-reps', type=int, default=32)
    ap.add_argument('--smoke-pairs', default='', help='humo: pares "i-j,i-j" (por defecto, unos pocos que cubren todo)')
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'report':
        from showdown.inference_sim.conclusion_eval.v2_report import write_report
        write_report(out, load_participants(Path(args.participants or out / 'participants.json')),
                     load_pool(Path(args.pool))[1] if args.pool else None)
        return 0
    parts_path = Path(args.participants or out / 'participants.json')
    parts = load_participants(parts_path)
    env = merged_env(parts)
    os.environ.update(env)
    fmt = args.format or os.environ.get('POKEMON_MODE', '')   # el de las series, como run_robust_e2e
    if 'regmd' not in fmt or 'bo3' not in fmt:
        raise SystemExit(f'formato {fmt!r}: la Conclusión 2.0 es Reg M-D con BO3 (--format o POKEMON_MODE)')
    pool_dir = Path(args.pool)
    load_pool(pool_dir)
    ports = [int(x) for x in args.ports.split(',') if x.strip()]
    if not ports:
        raise SystemExit('--ports vacío')
    from showdown.inference_sim.ps_server import ensure_ps_ports
    if not ensure_ps_ports(ports, start=args.start_ps, restart=args.start_ps):
        raise SystemExit(f'Showdown no responde en {ports}')
    n = len(parts)
    if args.stage == 'smoke':
        pairs = [tuple(int(x) for x in s.split('-')) for s in args.smoke_pairs.split(',') if s.strip()]
        blocks = [('smoke', i, j, r) for (i, j) in pairs for r in (0, 1)]
    elif args.stage == 'pilot':
        blocks = blocks_for('pilot', n, [0])
    elif args.stage == 'stage1':
        blocks = blocks_for('stage1', n, list(range(1, int(args.reps))))
    else:
        from showdown.inference_sim.conclusion_eval.v2_report import stage1_ranking
        order = stage1_ranking(out, parts)['order']
        from showdown.inference_sim.conclusion_eval.v2_stats import contiguous_pairs
        pairs = [tuple(sorted(p)) for p in contiguous_pairs(order)]
        (out / 'stage2_pairs.json').write_text(json.dumps({'order': order, 'pairs': pairs}), encoding='utf-8')
        blocks = blocks_for('stage2', n, list(range(int(args.stage2_reps))), pairs=pairs)
    t0 = time.time()

    def log(msg):
        line = f'{time.strftime("%F %T")} [{args.stage}] {msg}'
        print(line, flush=True)
        with (out / 'run.log').open('a', encoding='utf-8') as f:
            f.write(line + '\n')
    log(f'{len(blocks)} bloques, {n} participantes, trabajadores {len(ports)}')
    run_blocks(blocks, out=out, parts_path=parts_path, pool_dir=pool_dir, fmt=fmt, ports=ports, env=env, log=log)
    (out / f'{args.stage}_wall.json').write_text(json.dumps({'wall_s': round(time.time() - t0, 1),
                                                             'blocks': len(blocks)}), encoding='utf-8')
    log(f'listo en {(time.time() - t0) / 60:.1f} min')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
