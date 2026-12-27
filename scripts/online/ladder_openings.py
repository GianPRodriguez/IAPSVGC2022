"""Aperturas y vista previa en las partidas guardadas del ladder (descriptivo, solo agregados, sin especies ni nombres).

    python scripts/online/ladder_openings.py --root ~/iapsvgc_online/ladder [--sets teams_md.json --preview .../final.pt]

1. Cuántas veces se repite la pareja inicial en la partida siguiente de la serie, según se ganó o perdió, por lado.
2. Por equipo propio: cuánto varía la apertura y, en Trick Room, si se llevó al que lo pone.
3. Con ``--preview``: cuán concentrada está la vista previa. La hoja rival se completa con ``--sets`` (aproximado).
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_exam as E  # noqa: E402
import ladder_switches as LS  # noqa: E402


def leads(g: dict, role: str) -> Tuple[frozenset, frozenset]:
    """(pareja inicial, todos los que entraron a la batalla) del jugador ``role``."""
    first, seen = [], set()
    for x in g['log']:
        p = x.split('|')
        if len(p) > 3 and p[1] in ('switch', 'drag') and p[2][:2] == role:
            sp = LS.toid(LS.base(p[3]))
            if len(first) < 2:
                first.append(sp)
            seen.add(sp)
    return frozenset(first), frozenset(seen)


def repeats(games: List[dict]) -> Dict[str, Counter]:
    """{'yo'/'op': cuenta de pares de partidas seguidas y de las que repiten la pareja, tras perder y tras ganar}."""
    out = {'yo': Counter(), 'op': Counter()}
    by = {(g['nserie'], g['partida']): g for g in games}
    for (s, n), a in by.items():
        b = by.get((s, n + 1))
        if b is None:
            continue
        for who, c in out.items():
            k = 'ganar' if a['gana'] == (who == 'yo') else 'perder'
            c[k] += 1
            c[k + '_repite'] += leads(a, a[who])[0] == leads(b, b[who])[0]
    return out


def spread_of(p: np.ndarray, forms: List[tuple], setters=()) -> Dict[str, float]:
    """Concentración de la vista previa. ``forms``: índices de los 4 elegidos, los 2 primeros abren."""
    lead: Counter = Counter()
    for q, f in zip(p, forms):
        lead[frozenset(f[:2])] += float(q)
    d = {'formación más probable': float(p.max()), 'pareja más probable': max(lead.values()),
         'formaciones efectivas': float(np.exp(-sum(q * np.log(q) for q in p if q > 0)))}
    if setters:
        s = set(setters)
        d['P(lleva al que pone TR)'] = float(sum(q for q, f in zip(p, forms) if s & set(f[:4])))
        d['P(abre con él)'] = float(sum(q for q, f in zip(p, forms) if s & set(f[:2])))
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--models', default='')
    ap.add_argument('--sets', default='')
    ap.add_argument('--preview', default='')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root, models = Path(os.path.expanduser(a.root)), Path(os.path.expanduser(a.models or a.root + '/models'))
    games = E.load_games(root, models)
    own = {f.stem: t for t, f in zip(LS.own_teams(str(models / 'pool5')), sorted((models / 'pool5').glob('*.txt')))}
    print('| Lado | Repite la pareja tras perder | Tras ganar |\n|---|---|---|')
    for who, c in repeats(games).items():
        print(f"| {'Agente' if who == 'yo' else 'Rival'} | " + ' | '.join(f"{100 * c[k + '_repite'] / max(c[k], 1):.0f} % de {c[k]}" for k in ('perder', 'ganar')) + ' |')
    print('\n| Equipo | Partidas | Ganó | Pareja más usada | Gana con ella | Lleva al que pone TR | Gana con él / sin él |\n|---|---|---|---|---|---|---|')
    w = lambda v: f'{100 * np.mean([g["gana"] for g in v]):.0f} % de {len(v)}' if v else '—'  # noqa: E731
    for c, team in own.items():
        g = [x for x in games if x['clase'] == c]
        if not g:
            continue
        top = Counter(leads(x, x['yo'])[0] for x in g).most_common(1)[0][0]
        same = [x for x in g if leads(x, x['yo'])[0] == top]
        tr = {LS.toid(s['species']) for s in team if 'Trick Room' in s['moves']}
        yes, no = [x for x in g if leads(x, x['yo'])[1] & tr], [x for x in g if not leads(x, x['yo'])[1] & tr]
        print(f'| {c} | {len(g)} | {w(g)} | {len(same)} | {w(same)} | ' + (f'{len(yes)} (abre {sum(bool(leads(x, x["yo"])[0] & tr) for x in g)}) | {w(yes)} / {w(no)} |' if tr else '— | — |'))
    if not a.preview:
        return 0
    os.environ.update({**LS.ENV, **LS.ENV_NET})
    from showdown.human_bc.convert import default_sp
    from showdown.rl.frozen_preview import FrozenPreviewPolicy, decode_preview_action
    from showdown.rl.team_preview_obs import PreviewMonFeat, stats_from_sp
    pol = FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint=os.path.expanduser(a.preview))
    if not pol.available:
        raise RuntimeError(f'vista previa no cargada: {pol._load_error}')
    lib = LS.load_library(os.path.expanduser(a.sets))

    def feat(s, sp):
        return PreviewMonFeat(species=s['species'], item=s['item'], ability=s['ability'], nature=s['nature'],
                              moves=tuple(LS.toid(m) for m in s['moves']), stats=stats_from_sp(s['species'], sp, s['nature']))
    by, rows, hit = defaultdict(list), defaultdict(list), []
    for g in games:
        by[g['nserie']].append(g)
    for v in by.values():
        foe, g = [LS.fill(sp, d, lib, Counter()) for sp, d in LS.shown(v).items()], v[0]
        team = own.get(g['clase'])
        if team is None or len(foe) != 6:
            continue
        p = np.asarray(pol.distribution_from_feats([feat(s, s['sp']) for s in team], [feat(s, default_sp(s['species'], s['nature'], s['moves'])) for s in foe]))
        forms = [tuple(decode_preview_action(i)) for i in range(len(p))]
        hit.append({LS.toid(team[i]['species']) for i in forms[int(p.argmax())][:2]} == set(leads(g, g['yo'])[0]))
        rows[g['clase']].append(spread_of(p, forms, [i for i, s in enumerate(team) if 'Trick Room' in s['moves']]))
    print(f'\nRepite la pareja jugada: {100 * np.mean(hit):.0f} % de {len(hit)} series (hoja rival reconstruida).\n')
    for c, l in rows.items():
        print(f'- {c} ({len(l)} series): ' + '; '.join(f'{k} {np.mean([d[k] for d in l]):.2f}' for k in l[0]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
