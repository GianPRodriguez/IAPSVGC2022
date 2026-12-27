"""Techo de la vista previa (protocolo §4.73, paso 1): cuánto se gana si se elige la mejor formación con el combate fijo.

Por enfrentamiento (equipo propio × equipo rival de ``val``) se prueban las 90 formaciones distintas contra el BC y se descartan
las peores en rondas. La que queda y la que elige la red juegan después partidas nuevas, contra el BC y contra H, que no
participó en la búsqueda. Las partidas de búsqueda nunca cuentan para el resultado.

    python -m showdown.rl.preview_ceiling run --checkpoint F.pt --preview-checkpoint pv.pt --agent-team pool5 --own 0 \\
        --port 8790 --out own0.jsonl            # una línea por partida; reanudable
    python -m showdown.rl.preview_ceiling report DIR   # DIR/own*.jsonl → techo.md / techo.json

- **R-T1 (hay margen):** mejor − actual contra el BC, en partidas nuevas: cota inferior de un lado del 95 % > +5 puntos.
- **R-T2 (se mantiene contra otro rival):** lo mismo contra H: cota inferior > 0.
Remuestreo por enfrentamiento dentro de cada equipo propio. Si la mejor es la actual, la diferencia cuenta 0.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from showdown.rl.team_preview_action import canonical_mask, decode_preview_action

CLASSES = ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')
ROUNDS = ((90, 4), (30, 8), (10, 24), (3, 60))   # (formaciones que quedan, partidas nuevas de cada una)
CONFIRM = (('human_bc', 100), ('mcts_h', 40))
MARGIN = 5.0
SEARCH_SEED, CONFIRM_SEED = 1_200_000, 1_300_000
FORMS = [''.join(str(i + 1) for i in decode_preview_action(a)) for a, ok in enumerate(canonical_mask()) if ok]
Play = Callable[[str, Optional[str], int], Tuple[int, str]]   # (rival, formación o None = la red, semilla) → (ganó, formación)


def same(form: str) -> str:
    """La formación escrita como una de las 90: el orden de los dos que abren y el de la reserva no cambian la partida."""
    return ''.join(sorted(form[:2]) + sorted(form[2:]))


def ranking(wins: Dict[str, List[int]], forms: Iterable[str]) -> List[str]:
    """De mejor a peor por tasa de victorias acumulada (empates: orden fijo de ``FORMS``)."""
    return sorted(forms, key=lambda f: (-float(np.mean(wins[f])) if wins[f] else 0.0, FORMS.index(f)))


def search_matchup(play: Play, done: Dict[tuple, dict], save: Callable[[dict], None], base: dict, *, rounds=ROUNDS, confirm=CONFIRM) -> dict:
    """Juega lo que falte de un enfrentamiento. ``done``: partidas ya guardadas, con clave (fase, rival, formación, semilla)."""
    seed0 = 1000 * int(base['duelo'])

    def game(phase: str, foe: str, form: Optional[str], seed: int) -> dict:
        key = (phase, foe, form or 'red', seed)
        if key not in done:
            w, played = play(foe, form, seed)
            done[key] = {**base, 'fase': phase, 'rival': foe, 'pide': form or 'red', 'formacion': played, 'semilla': seed, 'gano': int(w)}
            save(done[key])
        return done[key]

    wins: Dict[str, List[int]] = defaultdict(list)
    alive, g0 = list(FORMS), 0
    for n, games in rounds:
        alive = ranking(wins, alive)[:n]
        for g in range(g0, g0 + games):      # la misma semilla para todas las formaciones de la ronda
            for f in alive:
                wins[f].append(game('busca', 'human_bc', f, SEARCH_SEED + seed0 + g)['gano'])
        g0 += games
    best = ranking(wins, alive)[0]
    actual = None
    for foe, games in confirm:
        for g in range(games):
            r = game('confirma', foe, None, CONFIRM_SEED + seed0 + g)   # la que elige la red
            if actual not in (None, r['formacion']):
                raise RuntimeError(f'la red cambió de formación en el mismo enfrentamiento: {actual} y {r["formacion"]}')
            actual = r['formacion']
            if best != same(actual):
                game('confirma', foe, best, CONFIRM_SEED + seed0 + g)
    return {'mejor': best, 'actual': actual}


# --------------------------------------------------------------------------- partidas en vivo


class Player:
    """F con la vista previa congelada, un equipo propio y un rival cada vez."""

    def __init__(self, checkpoint: str, preview: str, port: int, own_team, series: bool = False):
        self.series = series
        from showdown.rl.frozen_preview import configure_preview
        from showdown.rl.ppo.agent import PPOAgent, PPOConfig
        print('[techo] ' + configure_preview('ppo', checkpoint=preview, required=True), flush=True)
        self.agent = PPOAgent(PPOConfig(device='cpu'))
        self.agent.load(checkpoint, map_location='cpu')
        self.port, self.own, self.env, self.foe = port, own_team, None, None
        c = self.agent.cfg
        os.environ['RL_MASK_PROTECT_STREAK'] = '1'      # como en la evaluación (--mask-protect 1)
        os.environ['PREVIEW_SERIES_CONDITION'] = '0'
        self.obs_kw = dict(abilities=bool(c.obs_abilities), memory=bool(getattr(c, 'series_memory', False)),
                           field_turns=bool(getattr(c, 'obs_field_turns', False)), foe_plan=bool(getattr(c, 'obs_foe_plan', False)),
                           vocab=str(getattr(c, 'combat_vocab', 'mc') or 'mc'), mega_live=bool(getattr(c, 'obs_mega_live', False)),
                           tactic=bool(getattr(c, 'obs_tactic', False)))

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
        self.env = self.foe = None

    def _open(self, foe: str) -> None:
        from showdown.rl.env import VGCEnv
        from showdown.rl.pokeenv_backend import PokeEnvBattleBackend
        from showdown.rl.reward import RewardCandidate
        self.close()
        b = PokeEnvBattleBackend(opponent=foe, start_ps=True, port=self.port, account_prefix='Techo', combat_family='ppo',
                                 our_team=self.own, foe_tie=False, series=self.series)
        self.env, self.foe = VGCEnv(reward_candidate=RewardCandidate.SPARSE, backend=b, max_episode_turns=40), foe

    def play(self, foe: str, form: Optional[str], seed: int, foe_team) -> Tuple[int, str]:
        if self.foe != foe:
            self._open(foe)
        env = self.env
        env.backend._opp_team_arg = foe_team
        pv = env.backend._preview_policy
        pv.force_order = tuple(int(c) for c in form) if form else None
        info = self.finish(seed)
        played = ''.join(str(x) for x in pv.last_order)
        if form and played != form:
            raise RuntimeError(f'se pidió {form} y se jugó {played}')
        return int(float(info.get('episode_return', 0.0)) > 0.05), played

    def finish(self, seed: int) -> dict:
        """Juega una partida entera con los equipos ya puestos."""
        from showdown.rl.observation import build_observation_ppo
        from showdown.rl.pe_adapter import pe_autoregressive_masks
        env = self.env
        env.reset(seed=int(seed))
        info: dict = {}
        for _ in range(80):
            battle = env.backend._battle
            m1, _ = pe_autoregressive_masks(battle, slot1_action_id=None)
            a1, a2, _lp, _v = self.agent.act(build_observation_ppo(env._snap, **self.obs_kw), m1,
                                             lambda x, _b=battle: pe_autoregressive_masks(_b, slot1_action_id=int(x))[1], greedy=True)
            _o, _r, term, trunc, info = env.step((a1, a2))
            if term or trunc:
                break
        return info


def foe_teams(per_class: int, seed: int = 73, distinct: bool = False) -> List[Tuple[str, object]]:
    """``per_class`` equipos de cada arquetipo del grupo activo (``val``), sorteados con semilla fija. ``distinct``: sin repetir
    las mismas 6 especies."""
    from showdown.inference_sim.team_factory import active_teams
    from showdown.inference_sim.team_split import clone_key, team_key
    from showdown.rl.foe_pool import _plan_class
    from showdown.rl.pokeenv_backend import rl_team_split
    by: Dict[str, list] = defaultdict(list)
    used = set()
    for t in sorted(active_teams(rl_team_split()), key=team_key):
        if distinct and clone_key(t) in used:
            continue
        used.add(clone_key(t))
        by[_plan_class(t)].append(t)
    rng, out = random.Random(seed), []
    for c in CLASSES:
        if len(by[c]) < per_class:
            raise ValueError(f'solo hay {len(by[c])} equipos de {c}')
        out += [(c, t) for t in rng.sample(by[c], per_class)]
    return out


def setters(team) -> List[int]:
    """Posiciones (1-based) de los propios que saben Trick Room."""
    from showdown.rl.team_preview_obs import to_id
    return [i for i, m in enumerate(team.mons, start=1) if 'trickroom' in {to_id(x) for x in m.moves}]


def cmd_run(a) -> int:
    from showdown.inference_sim.team_factory import load_agent_team
    from showdown.rl.episode_log import team_info
    own = load_agent_team(a.agent_team)[a.own]
    foes = foe_teams(a.per_class)
    if a.max_duels:
        foes = foes[:a.max_duels]
    rounds, confirm = ROUNDS, CONFIRM
    if a.smoke:
        rounds, confirm = ((3, 1), (2, 1)), (('human_bc', 2), ('mcts_h', 1))
    out, done = Path(a.out), defaultdict(dict)
    if out.is_file():
        for line in out.read_text(encoding='utf-8').splitlines():
            try:
                r = json.loads(line)
            except ValueError:      # última línea cortada por un apagado: esa partida se repite
                continue
            done[r['duelo']][(r['fase'], r['rival'], r['pide'], r['semilla'])] = r
    pl = Player(a.checkpoint, a.preview_checkpoint, a.port, own)
    with open(out, 'a', encoding='utf-8') as fh:
        if fh.tell():
            fh.write('\n')

        def save(r: dict) -> None:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
            fh.flush()
        try:
            for k, (c, t) in enumerate(foes):
                n = 100 * a.own + k
                base = {'duelo': n, 'propio': a.own, 'clase_propia': team_info(own)['clase_equipo'], 'clase_rival': c, 'tr': setters(own)}
                r = search_matchup(lambda f, o, s, _t=t: pl.play(f, o, s, _t), done[n], save, base, rounds=rounds, confirm=confirm)
                print(f'[techo] duelo {n} ({c}): mejor {r["mejor"]}, actual {r["actual"]}', flush=True)
        finally:
            pl.close()
    Path(str(out) + '.ok').write_text(json.dumps({'duelos': len(foes)}), encoding='utf-8')
    return 0


# --------------------------------------------------------------------------- informe


def duels(rows: Sequence[dict]) -> List[dict]:
    """Un registro por enfrentamiento: diferencia mejor − actual por rival, en partidas nuevas."""
    by: Dict[int, List[dict]] = defaultdict(list)
    for r in rows:
        by[r['duelo']].append(r)
    out = []
    for n, rs in sorted(by.items()):
        d = {k: rs[0][k] for k in ('duelo', 'propio', 'clase_propia', 'clase_rival')}
        for foe in sorted({r['rival'] for r in rs if r['fase'] == 'confirma'}):
            c = [r for r in rs if r['fase'] == 'confirma' and r['rival'] == foe]
            red, best = ({r['semilla']: r['gano'] for r in c if (r['pide'] == 'red') == q} for q in (True, False))
            if best and set(best) != set(red):
                raise ValueError(f'duelo {n}, {foe}: partidas sin pareja')
            d[foe] = {'actual': 100 * float(np.mean(list(red.values()))), 'n': len(red),
                      'mejor': 100 * float(np.mean(list((best or red).values())))}
            d[foe]['dif'] = d[foe]['mejor'] - d[foe]['actual']
            d['igual'] = not best
        out.append(d)
    return out


def boot(ds: Sequence[dict], foe: str, reps: int = 10_000, seed: int = 0) -> dict:
    """Media de las diferencias y remuestreo de enfrentamientos dentro de cada equipo propio."""
    groups: Dict[int, List[float]] = defaultdict(list)
    for d in ds:
        groups[d['propio']].append(d[foe]['dif'])
    rng, tot, n = np.random.default_rng(seed), np.zeros(reps), 0
    for v in groups.values():
        x = np.asarray(v)
        tot += x[rng.integers(0, len(x), (reps, len(x)))].sum(1)
        n += len(x)
    b = tot / n
    return {'duelos': n, 'actual': float(np.mean([d[foe]['actual'] for d in ds])), 'mejor': float(np.mean([d[foe]['mejor'] for d in ds])),
            'dif': float(np.mean([d[foe]['dif'] for d in ds])), 'lo': float(np.quantile(b, .025)), 'hi': float(np.quantile(b, .975)),
            'cota': float(np.quantile(b, .05))}


def tr_rows(rows: Sequence[dict]) -> Dict[str, Tuple[float, int]]:
    """Primera ronda (las 90 formaciones por igual) del equipo con Trick Room: victorias según dónde va quien lo pone."""
    out: Dict[str, List[int]] = defaultdict(list)
    for r in rows:
        if r['clase_propia'] == 'trick_room' and r['tr'] and r['fase'] == 'busca' and (r['semilla'] - SEARCH_SEED) % 1000 < ROUNDS[0][1]:
            s = {str(i) for i in r['tr']}
            f = r['formacion']
            out['abre' if s & set(f[:2]) else 'en la reserva' if s & set(f) else 'no va'].append(r['gano'])
    return {k: (100 * float(np.mean(v)), len(v)) for k, v in out.items()}


def report(root: Path, expect: int = 75) -> dict:
    rows = [json.loads(x) for f in sorted(root.glob('own*.jsonl')) for x in f.read_text(encoding='utf-8').splitlines()
            if x.strip() and x.rstrip().endswith('}')]
    ds = duels(rows)
    if len(ds) != expect or any(f not in d for d in ds for f, _ in CONFIRM):
        raise ValueError(f'faltan enfrentamientos: {len(ds)} de {expect}')
    r = {f: boot(ds, f) for f, _ in CONFIRM}
    r['R-T1'], r['R-T2'] = r['human_bc']['cota'] > MARGIN, r['mcts_h']['cota'] > 0
    r['la_actual_ya_es_la_mejor'] = sum(d['igual'] for d in ds)
    r['decision'] = ('hay margen: preparar el reentrenamiento (paso 3)' if r['R-T1'] and r['R-T2'] else
                     'el margen depende del rival: no entrenar contra uno solo' if r['R-T1'] else
                     'la vista previa no es el freno principal: seguir con el combate')
    r['por_equipo'] = {c: {f: boot([d for d in ds if d['clase_propia'] == c], f) for f, _ in CONFIRM} for c in sorted({d['clase_propia'] for d in ds})}
    r['trick_room'] = tr_rows(rows)
    s = lambda x: f'{x["dif"]:+.1f} [{x["lo"]:+.1f}, {x["hi"]:+.1f}]'  # noqa: E731
    L = ['# Techo de la vista previa (protocolo §4.73, paso 1)', '', '| Rival | Enfrentamientos | Formación actual | La mejor | Diferencia [IC 95 %] | Cota inferior de un lado | Regla |',
         '|---|---|---|---|---|---|---|']
    for (f, _), name, rule in zip(CONFIRM, ('BC', 'H (no participó en la búsqueda)'), ('R-T1', 'R-T2')):
        x = r[f]
        L.append(f'| {name} | {x["duelos"]} | {x["actual"]:.1f} % | {x["mejor"]:.1f} % | {s(x)} | {x["cota"]:+.1f} | {rule} {"✅" if r[rule] else "❌"} |')
    L += ['', f'La red ya elegía la mejor en {r["la_actual_ya_es_la_mejor"]} de {len(ds)}. Decisión: {r["decision"]}.', '',
          '| Equipo propio (descriptivo) | Contra el BC | Contra H |', '|---|---|---|']
    L += [f'| {c} | {s(v["human_bc"])} | {s(v["mcts_h"])} |' for c, v in r['por_equipo'].items()]
    if r['trick_room']:
        L += ['', '| Equipo de Trick Room, las 90 formaciones por igual (descriptivo) | Ganadas | Partidas |', '|---|---|---|']
        L += [f'| Quien lo pone {k} | {w:.1f} % | {n} |' for k, (w, n) in sorted(r['trick_room'].items())]
    (root / 'techo.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    (root / 'techo.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    for k in ('--checkpoint', '--preview-checkpoint', '--agent-team', '--out'):
        p.add_argument(k, required=True)
    p.add_argument('--own', type=int, required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--per-class', type=int, default=3)
    p.add_argument('--max-duels', type=int, default=0)
    p.add_argument('--smoke', action='store_true')
    q = sub.add_parser('report')
    q.add_argument('root')
    a = ap.parse_args(argv)
    if a.cmd == 'run':
        return cmd_run(a)
    print(json.dumps(report(Path(a.root)), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
