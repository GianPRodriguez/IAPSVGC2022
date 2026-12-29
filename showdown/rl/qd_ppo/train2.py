"""QD-PPO 2.0 (agente I 2.0) — docs/qd_ppo_spec.md §I 2.0 (decisiones del usuario, 25-11-2026).

MAP-Elites con PPO como operador de variación, **desde un PPO ya entrenado** (PPO v2 en M-C; la base M-D hoy):

1. Arranque: actor-crítico del checkpoint base (observación P5, equipo fijo y preview del
   checkpoint/CLI). Validación reservada: los rivales salen de ``fit``.
2. Descriptores calibrados: el arranque juega ``calibrate_games`` enfrentamientos; los límites de la
   rejilla son los percentiles 5–95 de los descriptores por partida. Esas partidas también dan la
   estimación inicial del arranque, que es la primera élite.
3. Generación: padre uniforme entre celdas ocupadas; hijo = copia completa (actor + crítico, optimizador
   nuevo) mejorada con ``child_updates`` actualizaciones PPO (``rollout`` pasos cada una, Cand. 2).
4. Comparación pareada: el hijo juega ``paired_games`` enfrentamientos nuevos; si su celda está ocupada,
   el ocupante juega los mismos y suma esas partidas a su estimación. El hijo reemplaza solo si gana
   más en esas partidas (diferencia pareada > 0). Celda vacía: entra directo.
5. Despliegue (``md_line.deploy``): las ``reeval_top`` élites con mejor estimación se reevalúan en los mismos
   enfrentamientos: ``reeval_games`` generales con equipos ``val`` y, en M-D, ``reeval_class_games`` por arquetipo.
   π* = la mejor; además, un especialista por arquetipo si supera a π* en partidas nuevas.

Reg M-D (§4.50, por defecto en la CLI): base de la línea M-D (memoria de serie, series BO3, tarea auxiliar; salen del
checkpoint), mosaico ``bcmd`` y entorno M-D obligatorio en vivo (``md_line.check_regulation``). Los enfrentamientos
de comparación son partidas sueltas (partida 1 de una serie nueva), como en N2a y N2b.

``--control``: misma receta sin archivo (PPO v2 que sigue entrenando con el mismo mosaico, preview,
equipo y pasos). Es el control de la hipótesis central "I > PPO v2 + el mismo presupuesto".

    python -m showdown.rl.qd_ppo.train2 --seed 0 --smoke
    python -m showdown.rl.qd_ppo.train2 --seed 0 --init-checkpoint <ppo_v2>/final.pt --start-ps \\
        --num-envs 32 --device cuda --preview-checkpoint <preview.pt> --checkpoint-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from showdown.rl.ppo.agent import PPOAgent, PPOConfig
from showdown.rl.qd_ppo.archive import Archive, UNIT_BOUNDS
from showdown.rl.qd_ppo.improve import ppo_improve
from showdown.rl.qd_ppo.matchups import make_matchups, paired_diff, play_matchups
from showdown.rl.qd_ppo.md_line import (
    add_md_cli_args, check_regulation, deploy, general_sampler, md_options, prepare_base, reevaluate, setup_preview_kind,
)
from showdown.rl.league import SnapshotStore
from showdown.rl.qd_ppo.mosaic import MOSAICS, make_sampler
from showdown.rl.train_log import TrainHeartbeat

DEFAULT_TEAM = str(Path(__file__).resolve().parents[1] / 'data' / 'ddqn_team.txt')
T_EXTRA = 1_000_000
N_EMIT = 2
CHILD_UPDATES = 2
ROLLOUT = 2048
PAIRED_GAMES = 32
G_MIN = 16
CALIBRATE_GAMES = 512
REEVAL_TOP = 10
REEVAL_GAMES = 300


def _state(agent: PPOAgent) -> Dict[str, Any]:
    return {k: v.detach().cpu().clone() for k, v in agent.net.state_dict().items()}


def _agent_from(cfg: PPOConfig, state: Dict[str, Any]) -> PPOAgent:
    """Agente nuevo (optimizador nuevo) con los pesos completos de ``state``."""
    a = PPOAgent(PPOConfig(**{k: getattr(cfg, k) for k in cfg.__dataclass_fields__}))
    a._ensure_torch()
    a.net.load_state_dict(state)
    return a


def calibrate_bounds(bds: List[Tuple[float, float]], lo_q: float = 5.0, hi_q: float = 95.0,
                     min_width: float = 0.05) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Límites de la rejilla: percentiles de los descriptores por partida (ancho mínimo ``min_width``)."""
    if len(bds) < 2:
        return UNIT_BOUNDS
    arr = np.asarray(bds, dtype=np.float64)
    out = []
    for d in range(2):
        lo, hi = float(np.percentile(arr[:, d], lo_q)), float(np.percentile(arr[:, d], hi_q))
        if hi - lo < min_width:
            c = 0.5 * (lo + hi)
            lo, hi = c - min_width / 2, c + min_width / 2
        out.append((max(0.0, lo), min(1.0, hi)))
    return out[0], out[1]


def setup_league(mosaic: str, control: bool, checkpoint_dir) -> bool:
    """§4.68: carpeta de fotos en el entorno, antes de crear los procesos que la leen. False si el mosaico no la usa."""
    if 'liga_pasado' not in MOSAICS[mosaic][0]:
        return False
    if not control:
        raise ValueError(f'el mosaico {mosaic} solo se usa con --control')
    os.environ['LIGA_DIR'] = str((Path(checkpoint_dir) / 'liga').resolve())
    return True


def _make_env(*, mock: bool, seed: int, start_ps: bool, num_envs: int, envs_per_server: int,
              base_port: Optional[int], agent_team: str, mask_kind: str = 'slot'):
    from showdown.rl.env import MockBattleBackend, VGCEnv
    from showdown.rl.reward import RewardCandidate
    from showdown.rl.vec_rollout import make_qd_env

    def single():
        if mock:
            backend = MockBattleBackend(max_turns=40)
        else:
            from showdown.inference_sim.team_factory import load_agent_team
            from showdown.rl.pokeenv_backend import PokeEnvBattleBackend
            backend = PokeEnvBattleBackend(
                opponent='random', start_ps=start_ps, account_prefix='QdPpo2',
                combat_family='qd_ppo', our_team=load_agent_team(agent_team) if agent_team else None,
            )
        return VGCEnv(reward_candidate=RewardCandidate.DENSE, backend=backend, max_episode_turns=40)

    return make_qd_env(
        make_single=single, mock=mock, num_envs=num_envs, seed=seed, start_ps=start_ps,
        account_prefix='QdPpo2', combat_family='qd_ppo', envs_per_server=envs_per_server,
        base_port=base_port, agent_team='' if mock else agent_team, mask_kind=mask_kind,
    )


def run_training(
    *,
    seed: int = 0,
    device: str = 'cpu',
    checkpoint_dir: str | Path = 'logs/qd_ppo2',
    init_checkpoint: Optional[str] = None,
    t_extra: int = T_EXTRA,
    n_emit: int = N_EMIT,
    child_updates: int = CHILD_UPDATES,
    rollout: int = ROLLOUT,
    paired_games: int = PAIRED_GAMES,
    g_min: int = G_MIN,
    calibrate_games: int = CALIBRATE_GAMES,
    bd_bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    reeval_top: int = REEVAL_TOP,
    reeval_games: int = REEVAL_GAMES,
    reeval_class_games: int = 0,
    regulation: str = 'md',
    reeval_split: Optional[str] = 'val',
    mosaic: str = 'bcmd',
    control: bool = False,
    smoke: bool = False,
    start_ps: bool = False,
    agent_team: str = DEFAULT_TEAM,
    num_envs: int = 1,
    envs_per_server: int = 4,
    base_port: Optional[int] = None,
    log_every: int = 10_000,
    log_every_sec: float = 120.0,
    mega_live: bool = False,
    tactic: bool = False,
    reset_optim: bool = False,
    bc_anchor: str = '',
    bc_anchor_coef: float = 0.05,
    bc_anchor_end: float = 0.0,
    gamma: Optional[float] = None,
    dense_until: float = 0.0,
) -> Dict[str, Any]:
    from showdown.rl.parallel import describe_resources, raise_nofile_limit, resolve_device

    raise_nofile_limit()
    device = resolve_device(device)
    if smoke:
        t_extra, rollout = min(t_extra, 1024), min(rollout, 128)
        paired_games, g_min, calibrate_games = min(paired_games, 4), min(g_min, 1), min(calibrate_games, 8)
        reeval_top, reeval_games = min(reeval_top, 2), min(reeval_games, 4)
        log_every, log_every_sec = 256, 15.0
    mock = bool(smoke or not start_ps)
    if mock:
        reeval_split, reeval_class_games = None, 0

    # ---------------------------------------------------------------- arranque
    agent = PPOAgent(PPOConfig(seed=seed, device=device, rollout_steps=rollout))
    agent._ensure_torch()
    mega_info = None
    if init_checkpoint:
        agent.load(init_checkpoint)
        if (mega_live and not agent.cfg.obs_mega_live) or (tactic and not agent.cfg.obs_tactic):
            # §4.56 (potencial Mega) y §4.69 (bloque táctico): la primera capa recibe las columnas nuevas, al final y en 0.
            if mega_live and agent.cfg.obs_tactic and not agent.cfg.obs_mega_live:
                raise ValueError('el potencial Mega va antes del bloque táctico: no se puede añadir después')
            agent.cfg.obs_mega_live = bool(mega_live or agent.cfg.obs_mega_live)
            agent.cfg.obs_tactic = bool(tactic or agent.cfg.obs_tactic)
            agent._rebuild_net()
            mega_info = agent.init_from_previous(init_checkpoint)
            print(f'[qd_ppo2] entradas nuevas: arranque en caliente {mega_info}', flush=True)
        elif reset_optim:
            agent._rebuild_net()  # §4.56: control con optimizador nuevo, como el brazo con el bloque Mega
            agent.init_from_previous(init_checkpoint)
    elif mega_live or tactic:
        agent.cfg.obs_mega_live, agent.cfg.obs_tactic = bool(mega_live), bool(tactic)
        agent._rebuild_net()
    agent.cfg.seed, agent.cfg.device, agent.cfg.rollout_steps = int(seed), str(device), int(rollout)
    if (gamma is not None or dense_until) and not control:   # §4.71: solo PPO; I/J/K comparan con la recompensa de siempre
        raise ValueError('--gamma y --dense-until solo se usan con --control')
    if gamma is not None:
        agent.cfg.gamma = float(gamma)
    # La observación del checkpoint (P5) también en los workers, que heredan el entorno.
    base_meta = prepare_base(agent, tag='qd_ppo2')
    cfg = agent.cfg
    if bc_anchor:  # §4.63: el imitador humano como freno, solo con --control
        if not control:
            raise ValueError('--bc-anchor solo se usa con --control')
        agent.set_anchor(bc_anchor, bc_anchor_coef, bc_anchor_end, t_extra)
        print(f'[qd_ppo2] ancla humana {bc_anchor} coef {bc_anchor_coef} -> {bc_anchor_end}', flush=True)
    init_state = _state(agent)
    print(f'[qd_ppo2] recursos: {describe_resources()} device={device} num_envs={num_envs} '
          f'init={init_checkpoint or "(nuevo)"} P5={cfg.obs_abilities} control={control} '
          f'mosaico={mosaic} equipo={agent_team or "pool"}', flush=True)

    rng = np.random.default_rng(int(seed) + 2027)
    sampler = (lambda _rng: 'mock') if mock else make_sampler(mosaic)
    general = general_sampler(regulation, mock)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    store = SnapshotStore(ckpt_dir / 'liga').attach(agent) if setup_league(mosaic, control, ckpt_dir) else None
    drawn: Dict[str, int] = {}
    if control:   # rivales sorteados, para comprobar la mezcla
        base_sampler = sampler

        def sampler(r):  # noqa: F811
            f = base_sampler(r)
            drawn[f] = drawn.get(f, 0) + 1
            return f
    env = _make_env(mock=mock, seed=seed, start_ps=start_ps, num_envs=num_envs,
                    envs_per_server=envs_per_server, base_port=base_port, agent_team=agent_team)
    hb = TrainHeartbeat(tag='qd_ppo2', t_total=max(1, int(t_extra)), log_every=int(log_every),
                        log_every_sec=float(log_every_sec))
    summary: Dict[str, Any] = {'seed': seed, 'init_checkpoint': init_checkpoint, 'control': control,
                               'mosaic': mosaic, 'regulation': regulation, 'base': base_meta, 't_extra': t_extra, 'smoke': smoke,
                               'obs_mega_live': bool(cfg.obs_mega_live), 'obs_tactic': bool(cfg.obs_tactic),
                               'reset_optim': bool(reset_optim or mega_info),
                               'mega_warm_start': mega_info,
                               'gamma': float(cfg.gamma), 'dense_until': float(dense_until),
                               'ancla': {'bc': str(bc_anchor), 'coef': float(bc_anchor_coef), 'coef_final': float(bc_anchor_end)}
                               if bc_anchor else None}
    try:
        if control:
            # El modelo se guarda antes de la medición final: si esta falla, al repetir solo se repite la medición.
            hecho, datos = ckpt_dir / 'entrenado.pt', ckpt_dir / 'entrenado.json'
            if datos.is_file():
                agent.load(str(hecho))
                summary.update(json.loads(datos.read_text(encoding='utf-8')))
                print(f'[qd_ppo2] entrenamiento ya hecho ({hecho}): solo falta la medición final', flush=True)
            else:
                part = _run_control(agent, env, rng, sampler, t_extra, hb, ckpt_dir, dense_until)
                part['rivales'] = dict(drawn)
                part['liga'] = {'fotos': store.count, 'cada': store.every} if store else None
                agent.save(hecho)
                datos.write_text(json.dumps(part, default=str), encoding='utf-8')
                summary.update(part)
            summary['reeval'], _raw = reevaluate(env, [agent], ['control_final'], rng, general, games=reeval_games,
                                                 class_games=reeval_class_games, split=reeval_split, tag='qd_ppo2')
            agent.save(ckpt_dir / 'final.pt')
        else:
            summary.update(_run_qd(cfg, agent, init_state, env, rng, sampler, hb, ckpt_dir,
                                   t_extra=t_extra, n_emit=n_emit, child_updates=child_updates,
                                   rollout=rollout, paired_games=paired_games, g_min=g_min,
                                   calibrate_games=calibrate_games, bd_bounds=bd_bounds,
                                   reeval_top=reeval_top, reeval_games=reeval_games,
                                   reeval_split=reeval_split, general=general,
                                   reeval_class_games=reeval_class_games))
    finally:
        env.close()
    (ckpt_dir / 'summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    hb.log(int(summary.get('global_steps', 0)), phase='DONE', extras={
        k: summary.get(k) for k in ('coverage', 'qd_score', 'best_reeval', 'accepts', 'children')
    }, force=True)
    return summary


def _run_control(agent, env, rng, sampler, t_extra, hb, ckpt_dir, dense_until=0.0) -> Dict[str, Any]:
    env, taken, metrics = ppo_improve(agent, env, steps=t_extra, rng=rng, global_steps=0,
                                      t_total=t_extra, use_mosaic=True, heartbeat=hb,
                                      phase='control', foe_sampler=sampler, dense_until=dense_until)
    return {'global_steps': int(taken), 'last_metrics': metrics}


def _run_qd(cfg, agent, init_state, env, rng, sampler, hb, ckpt_dir, *, t_extra, n_emit,
            child_updates, rollout, paired_games, g_min, calibrate_games, bd_bounds, reeval_top,
            reeval_games, reeval_split, general, reeval_class_games) -> Dict[str, Any]:
    # ------------------------------------------------ calibración + primera élite
    calib = play_matchups(agent, env, make_matchups(rng, calibrate_games, sampler))
    bounds = bd_bounds or calibrate_bounds(calib.eligible_bds())
    archive = Archive(bounds=bounds)
    bd0 = calib.bd() or (0.5, 0.5)
    archive.try_insert(bd1=bd0[0], bd2=bd0[1], fitness=calib.fitness, state_dict=init_state,
                       meta={'stage': 'init'}, returns=calib.valid_returns())
    print(f'[qd_ppo2] calibración: {len(calib.valid_returns())} partidas f={calib.fitness:+.3f} '
          f'bd={bd0} límites={bounds}', flush=True)
    stats = {'children': 0, 'accepts': 0, 'new_cells': 0, 'replaced': 0, 'rejected_gmin': 0,
             'paired_games_incumbent': 0}
    steps = 0
    it = 0
    while steps < t_extra:
        it += 1
        for _em in range(int(n_emit)):
            if steps >= t_extra:
                break
            parent_state, pkey = archive.sample_parent(rng, fallback_state=init_state)
            child = _agent_from(cfg, parent_state)
            env, taken, _m = ppo_improve(child, env, steps=int(rollout) * int(child_updates), rng=rng,
                                         global_steps=steps, t_total=t_extra, use_mosaic=True,
                                         heartbeat=hb, phase=f'gen={it}', foe_sampler=sampler)
            steps += taken
            stats['children'] += 1
            matches = make_matchups(rng, paired_games, sampler)
            res_c = play_matchups(child, env, matches)
            bd = res_c.bd()
            if bd is None or len(res_c.eligible_bds()) < int(g_min):
                stats['rejected_gmin'] += 1
                continue
            key = archive.key_of(*bd)
            inc = archive.cells.get(key)
            meta = {'gen': it, 'parent': list(pkey) if pkey else None, 'steps': steps}
            if inc is None:
                archive.try_insert(bd1=bd[0], bd2=bd[1], fitness=res_c.fitness,
                                   state_dict=_state(child), meta=meta,
                                   returns=res_c.valid_returns(), force=True)
                stats['accepts'] += 1
                stats['new_cells'] += 1
                continue
            res_i = play_matchups(_agent_from(cfg, inc.state_dict), env, matches)
            inc.add_games(res_i.valid_returns())
            stats['paired_games_incumbent'] += len(res_i.valid_returns())
            d = paired_diff(res_c, res_i)
            if d > 0:
                meta['paired_diff'] = d
                archive.try_insert(bd1=bd[0], bd2=bd[1], fitness=res_c.fitness,
                                   state_dict=_state(child), meta=meta,
                                   returns=res_c.valid_returns(), force=True)
                stats['accepts'] += 1
                stats['replaced'] += 1
        best = archive.best()
        hb.log(steps, phase=f'gen={it}', extras={
            'cov': round(archive.coverage(), 3), 'qd': round(archive.qd_score(), 2),
            'best_f': round(best.fitness, 3) if best else None,
            'acc': f"{stats['accepts']}/{stats['children']}",
        }, force=True)
        archive.save(ckpt_dir / 'archive.pt')

    # ------------------------------------------------ despliegue: reevaluación de las mejores
    dep = deploy(archive, env, rng, lambda sd: _agent_from(cfg, sd), ckpt_dir, top=reeval_top, games=reeval_games,
                 class_games=reeval_class_games, split=reeval_split, general=general, tag='qd_ppo2')
    archive.save(ckpt_dir / 'archive.pt')
    return {
        'global_steps': steps, 'generations': it, 'bounds': [list(b) for b in archive.bounds],
        'coverage': archive.coverage(), 'qd_score': archive.qd_score(), 'cells': len(archive.cells),
        **dep, **stats,
    }


def main(argv: Optional[list] = None) -> int:
    from showdown.rl.foe_pool import trainer_defaults

    p = argparse.ArgumentParser(description='QD-PPO 2.0 (MAP-Elites + PPO desde PPO v2)')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--checkpoint-dir', default='logs/qd_ppo2')
    p.add_argument('--init-checkpoint', default=None, help='final.pt de la base (M-D: PPO de la línea M-D)')
    p.add_argument('--t-extra', type=int, default=T_EXTRA)
    p.add_argument('--n-emit', type=int, default=N_EMIT)
    p.add_argument('--child-updates', type=int, default=CHILD_UPDATES)
    p.add_argument('--rollout', type=int, default=ROLLOUT)
    p.add_argument('--paired-games', type=int, default=PAIRED_GAMES)
    p.add_argument('--g-min', type=int, default=G_MIN)
    p.add_argument('--calibrate-games', type=int, default=CALIBRATE_GAMES)
    p.add_argument('--bd-bounds', default='', help='lo1,hi1,lo2,hi2 (sin calibración)')
    p.add_argument('--reeval-top', type=int, default=REEVAL_TOP)
    p.add_argument('--reeval-games', type=int, default=None, help='parte general (defecto: 400 en M-D, 300 en M-C)')
    add_md_cli_args(p)
    p.add_argument('--control', action='store_true', help='PPO v2 sigue entrenando sin archivo')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--obs-mega-live', type=int, choices=(0, 1), default=0,
                   help='§4.56: forma actual + potencial Mega (amplía la primera capa desde --init-checkpoint)')
    p.add_argument('--obs-tactic', type=int, choices=(0, 1), default=0,
                   help='§4.69: bloque táctico (amplía la primera capa desde --init-checkpoint)')
    p.add_argument('--reset-optim', action='store_true',
                   help='§4.56: optimizador nuevo al partir del checkpoint (el brazo Mega no puede reutilizarlo)')
    p.add_argument('--bc-anchor', default='', help='§4.63: checkpoint del BC (misma obs) que frena a la política; con --control')
    p.add_argument('--bc-anchor-coef', type=float, default=0.05, help='peso inicial de KL(política ‖ BC)')
    p.add_argument('--bc-anchor-end', type=float, default=0.0, help='peso al final del entrenamiento (baja en línea recta)')
    p.add_argument('--gamma', type=float, default=None, help='§4.71: descuento por turno (defecto: el del checkpoint, 0,95)')
    p.add_argument('--dense-until', type=float, default=0.0,
                   help='§4.71: fracción del entrenamiento en que los premios intermedios bajan a 0 (0 = no bajan)')
    p.add_argument('--start-ps', action='store_true')
    p.add_argument('--agent-team', default=DEFAULT_TEAM, help='"pool" = sorteo por reinicio')
    p.add_argument('--num-envs', type=int, default=1)
    p.add_argument('--envs-per-server', type=int, default=4)
    p.add_argument('--base-port', type=int, default=None)
    from showdown.rl.frozen_preview import add_preview_cli_args, configure_preview
    add_preview_cli_args(p)
    args = p.parse_args(argv)
    bounds = None
    if args.bd_bounds:
        v = [float(x) for x in args.bd_bounds.split(',')]
        bounds = ((v[0], v[1]), (v[2], v[3]))
    opts = md_options(args)
    setup_preview_kind(opts['regulation'])
    live = bool(args.start_ps and not args.smoke)
    setup_league(opts['mosaic'], args.control, args.checkpoint_dir)
    if live:
        check_regulation(opts['regulation'], mosaic=opts['mosaic'], preview_checkpoint=args.preview_checkpoint)
    with trainer_defaults():
        print('[qd_ppo2] ' + configure_preview('qd_ppo', checkpoint=args.preview_checkpoint,
                                              required=args.require_preview or (live and opts['regulation'] == 'md')), flush=True)
        if args.num_envs == 0:
            from showdown.rl.parallel import default_num_envs
            args.num_envs = default_num_envs()
        run_training(
            seed=args.seed, device=args.device, checkpoint_dir=args.checkpoint_dir,
            init_checkpoint=args.init_checkpoint, t_extra=args.t_extra, n_emit=args.n_emit,
            child_updates=args.child_updates, rollout=args.rollout, paired_games=args.paired_games,
            g_min=args.g_min, calibrate_games=args.calibrate_games, bd_bounds=bounds,
            reeval_top=args.reeval_top, **opts,
            control=args.control, smoke=args.smoke, start_ps=args.start_ps,
            agent_team='' if str(args.agent_team).lower() in ('pool', 'none', '') else args.agent_team,
            num_envs=args.num_envs, envs_per_server=args.envs_per_server, base_port=args.base_port,
            mega_live=bool(args.obs_mega_live), tactic=bool(args.obs_tactic), reset_optim=bool(args.reset_optim),
            bc_anchor=args.bc_anchor, bc_anchor_coef=args.bc_anchor_coef, bc_anchor_end=args.bc_anchor_end,
            gamma=args.gamma, dense_until=args.dense_until,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
