"""Piezas comunes de I, J, K y el control en Reg M-D (protocolo §4.50, etapa 0).

- ``prepare_base``: deja el proceso (y los workers, que heredan el entorno) con la observación y las opciones del
  checkpoint base: habilidades, memoria de serie, series BO3, turnos del campo, máscara de Protect y tarea auxiliar.
- ``check_regulation``: una corrida en vivo con ``--regulation md`` (el valor por defecto) no arranca si el dex, el pool,
  el formato, la cuota de rivales M-D, el BC o la vista previa no son los de la línea M-D.
- ``deploy``: elección del desplegado, común a los tres métodos. Ronda 1: las mejores élites del archivo juegan los
  mismos enfrentamientos, generales (equipos ``val``) y por arquetipo. Ronda 2: las 3 mejores de cada arquetipo se miden
  con partidas nuevas contra el mejor agente único; solo si lo superan ahí quedan como especialistas.

Equipos de la parte por arquetipo: grupo ``train`` (``fit`` + ``val``), porque ``val`` solo tiene 3 equipos de clima y 4 de
trick room en el pool v2. El grupo ``eval`` y el rival H 2.3 no se usan aquí: quedan para la evaluación final.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from showdown.rl.qd_ppo.matchups import class_matchups, make_matchups, paired_diff, play_matchups_multi
from showdown.rl.qd_ppo.mosaic import MOSAICS, make_sampler

CLASSES = ('trick_room', 'clima', 'tailwind')
CLASS_FOES = ('human_bc', 'greedy_joint_arq4')   # los que juegan el plan del arquetipo
CLASS_SPLIT = 'train'
REEVAL_GAMES_MD = 400
REEVAL_CLASS_GAMES = 200
FINALISTS = 3
_ENV_KEYS = ('CHAMPIONS_DEX', 'PREVIEW_VOCAB', 'PS_TEAM_POOL', 'PS_TEAM_MD_PROB', 'INFERENCE_SIM_FORMAT', 'POKEMON_MODE',
             'PREVIEW_KIND', 'PREVIEW_CHECKPOINT', 'RL_TR_CURRICULUM', 'RL_TR_CURRICULUM_FOES', 'RL_HOLDOUT_VAL',
             'RL_SERIES_BO3', 'RL_OBS_SERIES_MEMORY', 'RL_OBS_FIELD_TURNS', 'RL_COMBAT_VOCAB', 'RL_OBS_ABILITIES',
             'RL_OBS_MEGA_LIVE', 'RL_OBS_TACTIC',
             'RL_AUX_TARGETS', 'RL_MASK_PROTECT_STREAK', 'PS_RL_STRICT')


def add_md_cli_args(p, *, mosaic: bool = True) -> None:
    g = p.add_argument_group('Reg M-D (protocolo §4.50)')
    g.add_argument('--regulation', choices=('md', 'mc'), default='md',
                   help='md (por defecto): exige el entorno de la línea M-D; mc = recetas cerradas de M-C')
    if mosaic:
        g.add_argument('--mosaic', default=None, choices=tuple(MOSAICS),
                       help='rivales de entrenamiento (defecto: bcmd en M-D, ppo_v2 en M-C)')
    g.add_argument('--reeval-class-games', type=int, default=None,
                   help=f'partidas por arquetipo y élite al elegir el desplegado (defecto: {REEVAL_CLASS_GAMES} en M-D, 0 en M-C)')


def md_options(args) -> Dict[str, Any]:
    """Valores por defecto según la regulación: mosaico, partidas de la elección."""
    md = args.regulation == 'md'
    cls = args.reeval_class_games
    return {
        'regulation': args.regulation,
        'mosaic': args.mosaic or ('bcmd' if md else 'ppo_v2'),
        'reeval_games': args.reeval_games if args.reeval_games is not None else (REEVAL_GAMES_MD if md else 300),
        'reeval_class_games': cls if cls is not None else (REEVAL_CLASS_GAMES if md else 0),
    }


def setup_preview_kind(regulation: str) -> None:
    """En M-D la vista previa es la de la línea PPO (pvMD / pvMDF), también para los QD."""
    if regulation == 'md':
        os.environ['PREVIEW_KIND'] = 'team_preview_ppo'


def check_regulation(regulation: str, *, mosaic: str, preview_checkpoint: Optional[str]) -> None:
    """Falla con la lista completa de lo que falta para correr en vivo en Reg M-D."""
    if regulation != 'md':
        return
    from showdown.inference_sim.paths import BATTLE_FORMAT
    from showdown.rl.foe_pool import md_prob
    bad: List[str] = []
    for k, want in (('CHAMPIONS_DEX', ('md',)), ('PREVIEW_VOCAB', ('md', 'md2')), ('PS_TEAM_POOL', ('v2', 'v3'))):
        got = os.environ.get(k, '').strip().lower()
        if got not in want:
            bad.append(f'{k}={got or "(vacío)"}, debe ser {" o ".join(want)}')
    if 'regmd' not in BATTLE_FORMAT:
        bad.append(f'INFERENCE_SIM_FORMAT={BATTLE_FORMAT}, debe ser de Reg M-D')
    mode = os.environ.get('POKEMON_MODE', '')
    if 'regmd' not in mode:   # el validador M-C descartaría en silencio la mayoría de los equipos M-D del pool
        bad.append(f'POKEMON_MODE={mode or "(vacío)"}, debe ser de Reg M-D')
    if md_prob() <= 0.0:
        bad.append('PS_TEAM_MD_PROB=0, sin cuota de rivales M-D (la línea usa 0.3)')
    if 'human_bc' in MOSAICS[mosaic][0]:
        from showdown.human_bc.foe import checkpoint_path
        if not Path(checkpoint_path()).is_file():
            bad.append(f'HUMAN_BC_CHECKPOINT no existe: {checkpoint_path()}')
    from showdown.rl.league import missing_for
    bad += missing_for(MOSAICS[mosaic][0])
    if not preview_checkpoint:
        bad.append('--preview-checkpoint vacío (pvMD o la que gane en md3)')
    if bad:
        raise RuntimeError('Reg M-D: el entorno no es el de la línea M-D:\n  - ' + '\n  - '.join(bad))


def prepare_base(agent, *, tag: str) -> Dict[str, Any]:
    """Opciones del checkpoint cargado en el entorno del proceso (llamar antes de crear los entornos)."""
    from showdown.rl.series_options import apply_series_options
    os.environ['RL_OBS_ABILITIES'] = '1' if agent.cfg.obs_abilities else '0'
    meta = apply_series_options(agent, {}, tag=tag)
    meta['env'] = {k: os.environ.get(k, '') for k in _ENV_KEYS}
    return meta


# --------------------------------------------------------------------------- elección del desplegado
def _class_sets(rng, games: int) -> Dict[str, list]:
    return {c: class_matchups(rng, games, CLASS_FOES, c, split=CLASS_SPLIT) for c in CLASSES} if games > 0 else {}


def _win_rate(res) -> float:
    v = res.valid_returns()
    return sum(1 for r in v if r > 0) / max(1, len(v))


def reevaluate(env, agents: Sequence[Any], names: Sequence[str], rng, general, *, games: int, class_games: int,
               split: Optional[str], tag: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Mismos enfrentamientos para todos. Devuelve (filas, resultados por arquetipo de cada agente).

    ``score`` = media de la parte general y de la media de los arquetipos (solo la general si no hay arquetipos).
    """
    base = make_matchups(rng, games, general, split=split)
    per_class = _class_sets(rng, class_games)
    suites = [('general', base)] + list(per_class.items())
    groups = [m for _a in agents for _n, m in suites]
    flat = play_matchups_multi([a for a in agents for _s in suites], env, groups)
    rows, raw = [], []
    for i, name in enumerate(names):
        res = dict(zip([s for s, _m in suites], flat[i * len(suites):(i + 1) * len(suites)]))
        g = res['general']
        row: Dict[str, Any] = {'name': name, 'fitness': g.fitness, 'win_rate': _win_rate(g), 'games': len(g.valid_returns())}
        row['score'] = g.fitness
        if per_class:
            row['classes'] = {c: {'fitness': res[c].fitness, 'win_rate': _win_rate(res[c]),
                                  'games': len(res[c].valid_returns())} for c in per_class}
            row['score'] = 0.5 * g.fitness + 0.5 * float(np.mean([res[c].fitness for c in per_class]))
        rows.append(row)
        raw.append(res)
        cls = ' '.join(f'{c}={row["classes"][c]["win_rate"]:.3f}' for c in per_class)
        print(f'[{tag}] reeval {name}: puntaje={row["score"]:+.3f} general={row["win_rate"]:.3f} {cls} '
              f'(split={split})', flush=True)
    return rows, raw


def specialists(env, agents: Sequence[Any], rows: List[Dict[str, Any]], best: int, rng, *, class_games: int,
                tag: str) -> Dict[str, Dict[str, Any]]:
    """Ronda 2: por arquetipo, las ``FINALISTS`` mejores contra el mejor agente único, con partidas nuevas.

    La élite elegida es la de mayor fitness juntando las dos rondas; es especialista solo si en la ronda 2 supera al
    mejor agente único en los mismos enfrentamientos (la ronda 1 la eligió, así que no sirve para confirmarla).
    """
    out: Dict[str, Dict[str, Any]] = {}
    if class_games <= 0 or len(agents) < 2:
        return out
    for c in CLASSES:
        order = sorted(range(len(rows)), key=lambda i: rows[i]['classes'][c]['fitness'], reverse=True)
        fin = [i for i in order if i != best][:FINALISTS]
        matches = class_matchups(rng, class_games, CLASS_FOES, c, split=CLASS_SPLIT)
        res = play_matchups_multi([agents[best]] + [agents[i] for i in fin], env, [matches] * (1 + len(fin)))
        pooled = {i: 0.5 * (rows[i]['classes'][c]['fitness'] + r.fitness) for i, r in zip(fin, res[1:])}
        win = max(fin, key=lambda i: pooled[i])
        diff = paired_diff(res[1 + fin.index(win)], res[0])
        keep = diff > 0.0
        out[c] = {'index': win if keep else best, 'name': rows[win if keep else best]['name'], 'especialista': keep,
                  'candidata': rows[win]['name'], 'dif_ronda2': diff, 'win_rate_ronda2': _win_rate(res[1 + fin.index(win)]),
                  'win_rate_unico_ronda2': _win_rate(res[0])}
        print(f'[{tag}] arquetipo {c}: candidata {rows[win]["name"]} dif={diff:+.3f} frente al mejor agente único '
              f'→ {"especialista" if keep else "se usa el único"}', flush=True)
    return out


def deploy(archive, env, rng, agent_of, ckpt_dir: Path, *, top: int, games: int, class_games: int,
           split: Optional[str], general, tag: str) -> Dict[str, Any]:
    """Reevalúa las mejores élites y guarda ``best_elite.pt``, ``elite_<arquetipo>.pt``, ``repertorio.json`` y ``reeval.json``."""
    ranked = sorted(archive.cells.items(), key=lambda kv: kv[1].fitness, reverse=True)[:int(top)]
    if not ranked:
        return {'best_reeval': None, 'repertorio': {}}
    agents = [agent_of(e.state_dict) for _k, e in ranked]
    rows, _raw = reevaluate(env, agents, [f'{k[0]},{k[1]}' for k, _e in ranked], rng, general, games=games,
                            class_games=class_games, split=split, tag=tag)
    for row, (k, e) in zip(rows, ranked):
        row.update({'cell': list(k), 'bd': list(e.bd), 'archive_fitness': e.fitness, 'n_eval': e.n_eval,
                    'op': e.meta.get('op')})
    best = max(range(len(rows)), key=lambda i: rows[i]['score'])
    agents[best].save(ckpt_dir / 'best_elite.pt')
    rep = specialists(env, agents, rows, best, rng, class_games=class_games, tag=tag)
    table = {'defecto': {'archivo': 'best_elite.pt', 'elite': rows[best]['name']}}
    for c, r in rep.items():
        f = 'best_elite.pt'
        if r['especialista']:
            f = f'elite_{c}.pt'
            agents[r['index']].save(ckpt_dir / f)
        table[c] = {'archivo': f, 'elite': r['name'], **{k: v for k, v in r.items() if k not in ('index', 'name')}}
    (ckpt_dir / 'repertorio.json').write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding='utf-8')
    (ckpt_dir / 'reeval.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    return {'best_reeval': rows[best], 'repertorio': table}


def general_sampler(regulation: str, mock: bool):
    """Rivales de la parte general de la elección: los de N2b en M-D, los tres heurísticos en M-C."""
    if mock:
        return lambda _rng: 'mock'
    return make_sampler('n2b' if regulation == 'md' else 'heur')
