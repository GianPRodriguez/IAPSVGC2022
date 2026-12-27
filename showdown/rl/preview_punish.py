"""Rival que castiga repetir la pareja inicial (protocolo §4.73, paso 2).

Para cada enfrentamiento (equipo propio × equipo rival de ``val``) y cada pareja con que F puede abrir ahí, busca en partidas
simuladas cuál de las 90 formaciones del rival le gana más a F cuando repite esa pareja. En las series, desde la partida 2, el rival
(BC, ``HUMAN_BC_PREVIEW_PUNISH=tabla.json``) juega la respuesta a la pareja que vio en la partida anterior.

    python -m showdown.rl.preview_punish build --checkpoint F.pt --preview-checkpoint pv.pt --agent-team pool5 --own 0 --port 8790 \\
        --out DIR/busca_own0.jsonl                 # reanudable; al terminar deja .ok
    python -m showdown.rl.preview_punish table DIR   # DIR/busca_own*.jsonl.ok → DIR/tabla.json
    python -m showdown.rl.preview_punish series ... --foe castiga --out DIR/series/castiga_fija_own0.jsonl   # brazo: PREVIEW_VARY
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from showdown.rl.preview_ceiling import FORMS, Player, foe_teams, ranking
from showdown.rl.preview_vary import MIN_RATIO
from showdown.rl.team_preview_action import decode_preview_action

ROUNDS = ((90, 2), (30, 6), (10, 16), (3, 40))     # (respuestas que quedan, partidas nuevas de cada una)
MAX_LEADS = 4
REGLA = ''       # la vista previa de siempre del rival: compite en todas las rondas, para que la respuesta no sea peor que ella
SEARCH_SEED, CHECK_SEED, SERIES_SEED = 1_400_000, 1_500_000, 1_600_000


def shown_leads(p: np.ndarray, top: int = MAX_LEADS) -> List[str]:
    """Formaciones propias que hay que castigar: por cada pareja inicial, la más probable de la red. Entran las parejas que
    puede jugar ``sorteo`` y, como mínimo, las tres primeras (las que usa ``cambia``)."""
    best: Dict[frozenset, int] = {}
    for a in np.argsort(-p, kind='stable'):
        if p[a] <= 0:
            break
        best.setdefault(frozenset(decode_preview_action(int(a))[:2]), int(a))
    order = list(best.values())
    keep = [a for i, a in enumerate(order) if i < 3 or p[a] >= MIN_RATIO * p.max()][:top]
    return [''.join(str(i + 1) for i in decode_preview_action(a)) for a in keep]


def search_response(play: Callable[[str, int], int], done: Dict[tuple, int], save: Callable[[str, int, int], None], *,
                    rounds: Sequence[Tuple[int, int]] = ROUNDS) -> str:
    """Respuesta del rival con la que menos gana F (``REGLA`` si ninguna la mejora). ``play(respuesta, semilla)`` → 1 si gana F."""
    lost: Dict[str, List[int]] = defaultdict(list)
    alive, g0 = list(FORMS), 0
    for n, games in rounds:
        alive = ranking(lost, alive)[:n]
        for g in range(g0, g0 + games):
            for f in [*alive, REGLA]:
                if (f, g) not in done:
                    done[f, g] = play(f, g)
                    save(f, g, done[f, g])
                lost[f].append(1 - done[f, g])
        g0 += games
    best = ranking(lost, alive)[0]
    return best if np.mean(lost[best]) > np.mean(lost[REGLA]) else REGLA


def _rows(path: Path) -> List[dict]:
    out = []
    for line in path.read_text(encoding='utf-8').splitlines() if path.is_file() else ():
        try:
            out.append(json.loads(line))
        except ValueError:      # última línea cortada por un apagado
            continue
    return out


def _setup(a, series: bool):
    from showdown.inference_sim.team_factory import load_agent_team
    own = load_agent_team(a.agent_team)[a.own]
    foes = foe_teams(a.per_class, distinct=True)
    if a.smoke or a.pilot:      # rivales de clases distintas
        foes = [foes[(4 * a.own + 7 * i) % len(foes)] for i in range(a.pilot or 1)]
    return own, foes, Player(a.checkpoint, a.preview_checkpoint, a.port, own, series=series)


def cmd_build(a) -> int:
    from showdown.human_bc.foe import punish_key
    own, foes, pl = _setup(a, series=False)
    rounds = ((3, 1), (2, 1)) if a.smoke else ROUNDS
    out, done, leads = Path(a.out), defaultdict(dict), {}
    for r in _rows(out):
        if 'parejas' in r:
            leads[r['duelo']] = r['parejas']
        else:
            done[r['duelo'], r['nuestra']][r['responde'], r['g']] = r['gano']
    table, check = {}, []
    names = lambda t: [m.species for m in t.mons]  # noqa: E731
    with open(out, 'a', encoding='utf-8') as fh:
        if fh.tell():
            fh.write('\n')

        def write(r: dict) -> None:
            fh.write(json.dumps(r) + '\n')
            fh.flush()
        try:
            for k, (c, t) in enumerate(foes):
                n = 100 * a.own + k
                os.environ['HUMAN_BC_FORCE_ORDER'] = ''
                if n not in leads:      # una partida solo para leer las probabilidades de la red con las hojas reales
                    os.environ['PREVIEW_VARY'] = 'cambia'
                    pl.play('human_bc', None, SEARCH_SEED, t)
                    os.environ['PREVIEW_VARY'] = 'fija'
                    leads[n] = shown_leads(pl.env.backend._preview_policy.last_distribution, 1 if a.check else MAX_LEADS)
                    write({'duelo': n, 'parejas': leads[n]})
                for j, form in enumerate(leads[n]):
                    seed0 = 1000 * n + 100 * j

                    def play(resp: str, g: int, _f=form, _s=seed0, _t=t) -> int:
                        os.environ['HUMAN_BC_FORCE_ORDER'] = resp
                        return pl.play('human_bc', _f, SEARCH_SEED + _s + g, _t)[0]
                    best = search_response(play, done[n, form], lambda r, g, w, _n=n, _f=form: write(
                        {'duelo': _n, 'nuestra': _f, 'responde': r, 'g': g, 'gano': w}), rounds=rounds)
                    key = punish_key(names(own), names(t), [names(own)[int(i) - 1] for i in form[:2]])
                    if key in table:
                        raise ValueError('dos enfrentamientos con las mismas especies')
                    table[key] = best
                    print(f'[castigo] duelo {n} ({c}), nuestra {form}: responde {best or "la regla"}', flush=True)
                    if a.check:     # comprobación en partidas nuevas: la respuesta frente a la regla de siempre
                        w = {}
                        for name, resp in (('castiga', best), ('regla', '')):
                            os.environ['HUMAN_BC_FORCE_ORDER'] = resp
                            w[name] = [pl.play('human_bc', form, CHECK_SEED + seed0 + g, t)[0] for g in range(a.check)]
                        check.append({'duelo': n, 'clase': c, **{q: 100 * float(np.mean(v)) for q, v in w.items()}})
                        print('[castigo] comprobación', check[-1], flush=True)
        finally:
            pl.close()
    Path(str(out) + '.ok').write_text(json.dumps({'tabla': table, 'comprobacion': check}, ensure_ascii=False), encoding='utf-8')
    return 0


def make_table(root: Path, expect: int = 5) -> dict:
    files = sorted(root.glob('busca_own*.jsonl.ok'))
    if len(files) != expect:
        raise ValueError(f'faltan búsquedas: {len(files)} de {expect}')
    out: dict = {}
    for f in files:
        t = json.loads(f.read_text(encoding='utf-8'))['tabla']
        if out.keys() & t.keys():
            raise ValueError('claves repetidas entre equipos propios')
        out.update(t)
    (root / 'tabla.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    return out


def cmd_series(a) -> int:
    """``--games`` series BO3 por enfrentamiento. El brazo es ``PREVIEW_VARY`` y el rival se configura por entorno."""
    from showdown.rl.preview_vary import mode
    own, foes, pl = _setup(a, series=True)
    out = Path(a.out)
    have = {(r['duelo'], r['serie']) for r in _rows(out)}
    counts: Dict[str, int] = defaultdict(int)
    with open(out, 'a', encoding='utf-8') as fh:
        if fh.tell():
            fh.write('\n')
        try:
            for k, (c, t) in enumerate(foes):
                n = 100 * a.own + k
                for s in range(a.games):
                    if (n, s) in have:
                        continue
                    if pl.env is None:
                        pl._open('human_bc')
                    b = pl.env.backend
                    if b._series.records and not b._series.decided:
                        b._series_broken = True
                    b._opp_team_arg = t
                    games = []
                    for g in range(3):
                        info = pl.finish(SERIES_SEED + 10_000 * n + 3 * s + g)
                        ret = float(info.get('episode_return', 0.0))
                        games.append({'partida': g + 1, 'res': 'win' if ret > .05 else 'loss' if ret < -.05 else 'tie',
                                      'formacion': ''.join(str(x) for x in b._preview_policy.last_order)})
                        if b._series.decided or len(b._series.records) != g + 1:     # terminada, o cortada por una partida abortada
                            break
                    fh.write(json.dumps({'duelo': n, 'propio': a.own, 'clase': c, 'serie': s, 'partidas': games}) + '\n')
                    fh.flush()
            if pl.env is not None:
                counts.update(getattr(pl.env.backend._foe, 'preview_counts', {}))
        finally:
            pl.close()
    print(f'[series] {a.foe} {mode()} propio {a.own}: vistas previas del rival {dict(counts)}', flush=True)
    if a.foe == 'castiga' and counts['responde'] and counts['sin_tabla'] > .05 * counts['responde']:
        raise RuntimeError(f'el rival no encontró respuesta en {counts["sin_tabla"]} de {counts["responde"]}')
    Path(str(out) + '.ok').write_text(json.dumps(dict(counts)), encoding='utf-8')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('build', 'series'):
        p = sub.add_parser(name)
        for k in ('--checkpoint', '--preview-checkpoint', '--agent-team', '--out'):
            p.add_argument(k, required=True)
        p.add_argument('--own', type=int, required=True)
        p.add_argument('--port', type=int, required=True)
        p.add_argument('--per-class', type=int, default=3)
        p.add_argument('--smoke', action='store_true', help='un enfrentamiento y búsqueda mínima')
        p.add_argument('--pilot', type=int, default=0, help='solo N enfrentamientos')
        if name == 'build':
            p.add_argument('--check', type=int, default=0, help='solo la pareja habitual, con N partidas nuevas de comprobación')
        else:
            p.add_argument('--foe', choices=('castiga', 'humano', 'quieto'), required=True)
            p.add_argument('--games', type=int, required=True)
    q = sub.add_parser('table')
    q.add_argument('root')
    a = ap.parse_args(argv)
    if a.cmd == 'table':
        print(len(make_table(Path(a.root))), 'respuestas')
        return 0
    return cmd_build(a) if a.cmd == 'build' else cmd_series(a)


if __name__ == '__main__':
    sys.exit(main())
