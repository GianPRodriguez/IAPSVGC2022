"""¿Cuántas veces había un cambio claramente mejor en el ladder? (posterior y descriptivo, protocolo §5.61). Solo agregados.

Reconstruye cada turno de las repeticiones locales desde el lado del agente y desde el del rival, aplica el criterio de
``showdown.human_bc.switch_value`` y compara lo que hizo cada uno. Con ``--models`` calcula además la probabilidad de cambiar
que daba la red de cada agente en ese turno.

Las repeticiones guardadas no traen la hoja abierta. La del agente se conoce; la del rival se arma con lo que mostró en toda
la serie y, si falta algo, con el set más parecido de la misma especie en ``--sets`` (equipos públicos M-D).

    python scripts/online/ladder_switches.py --root ~/iapsvgc_online/ladder --sets teams_md.json --models <dir> --out x.npz
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

AGENTS = ('F', 'I', 'J', 'K')
CKPT = {'F': 'final.pt', 'I': 'best_elite.pt', 'J': 'best_elite.pt', 'K': 'best_elite.pt'}
ENV = {'CHAMPIONS_DEX': 'md', 'PREVIEW_VOCAB': 'md2', 'INFERENCE_SIM_FORMAT': 'gen9championsvgc2026regmd',
       'POKEMON_MODE': 'gen9championsvgc2026regmdbo3', 'RL_OBS_ABILITIES': '1', 'RL_OBS_SERIES_MEMORY': '1'}
# Opciones de la red de F' que el conjunto humano del BC no lleva.
ENV_NET = {'RL_OBS_FIELD_TURNS': '1', 'RL_COMBAT_VOCAB': 'md2', 'RL_OBS_MEGA_LIVE': '1'}
toid = lambda s: re.sub(r'[^a-z0-9]', '', str(s or '').lower())  # noqa: E731
base = lambda s: re.sub(r'-Mega(-[XYZ])?$', '', s.split(',')[0].strip())  # noqa: E731


def read_game(text: str, account: str) -> Optional[dict]:
    lines = [x for x in text.splitlines() if x.startswith('|') and x.split('|')[1] not in ('c', 'c:', 'j', 'l', 'n', 'raw', 'html', 'inactive', 'inactiveoff')]
    m = re.search(r'Game (\d).*?(game-bestof3-[a-z0-9-]+)', text)
    names, win = {}, None
    for x in lines:
        p = x.split('|')
        if p[1] == 'player' and len(p) > 3 and p[3]:
            names[p[2]] = toid(p[3])
        if p[1] == 'win':
            win = toid(p[2])
    me = next((k for k, v in names.items() if v == toid(account)), None)
    if me is None or len(names) != 2 or win is None or not m:
        return None
    opp = 'p2' if me == 'p1' else 'p1'
    return {'log': lines, 'yo': me, 'op': opp, 'serie': m.group(2), 'partida': int(m.group(1)), 'gana': names[me] == win,
            'clave_op': names[opp]}


def shown(games: List[dict]) -> Dict[str, dict]:
    """Lo que el rival mostró en la serie: especie → apodo, movimientos, objeto y habilidad."""
    out: Dict[str, dict] = {}
    for g in games:
        sp_of = {}
        for x in g['log']:
            p = x.split('|')
            if p[1] == 'poke' and p[2] == g['op']:
                out.setdefault(base(p[3]), {'moves': [], 'item': '', 'ability': '', 'nick': '', 'gender': 'F' if ', F' in p[3] else 'M' if ', M' in p[3] else ''})
            if len(p) < 4 or not p[2].startswith(g['op']):
                continue
            nick = p[2].split(':', 1)[-1].strip()
            if p[1] in ('switch', 'drag'):
                sp = base(p[3])
                sp_of[nick] = sp if sp in out else next((s for s in out if s.split('-')[0] == sp.split('-')[0]), sp)
            d = out.get(sp_of.get(nick, ''))
            if d is None:
                continue
            d['nick'] = nick
            if p[1] == 'move' and not any('[from]' in q for q in p[4:]) and p[3] not in d['moves'] and p[3] != 'Struggle' and len(d['moves']) < 4:
                d['moves'].append(p[3])
            if p[1] in ('-item', '-enditem') and not any('Trick' in q or 'Switcheroo' in q for q in p[4:]):
                d['item'] = p[3]
            if p[1] == '-mega' and len(p) > 4:
                d['item'] = p[4]
            if p[1] == '-ability' and '-mega' not in x and not any('[from]' in q for q in p[4:]):
                d['ability'] = d['ability'] or p[3]
            for q in p[3:]:
                if q.startswith('[from] item: ') and not any('[of]' in r for r in p[3:]):
                    d['item'] = q[13:]
    return out


def fill(sp: str, d: dict, library: Dict[str, list], stats: Counter) -> dict:
    """Completa un set con el más parecido de la misma especie."""
    known = {toid(m) for m in d['moves']}
    best = max(library.get(toid(sp), []), default=None,
               key=lambda s: (len(known & {toid(m) for m in s['moves']}) + 1.5 * (toid(d['item']) == toid(s['item'])), s['n']))
    stats['pokemon'] += 1
    stats['mov_vistos'] += len(d['moves'])
    moves = list(d['moves'])
    if best:
        moves += [m for m in best['moves'] if toid(m) not in known][:4 - len(moves)]
    else:
        stats['sin_set'] += 1
    b = best or {'item': '', 'ability': '', 'nature': 'Serious'}
    return {'name': d['nick'] or sp, 'species': sp, 'item': d['item'] or b['item'], 'ability': d['ability'] or b['ability'],
            'moves': moves, 'nature': b['nature'], 'gender': d['gender']}


def packed(role: str, sets: List[dict]) -> str:
    f = []
    for s in sets:
        nick, sp = s['name'], s['species']
        same = toid(nick) == toid(sp) or toid(nick) == toid(sp.split('-')[0])
        f.append('|'.join([sp if same else nick, '' if same else sp, toid(s['item']), toid(s['ability']),
                           ','.join(toid(m) for m in s['moves']), s['nature'], '', s['gender'], '', '', '50', '']))
    return f'|showteam|{role}|' + ']'.join(f)


def load_library(path: str) -> Dict[str, list]:
    c: Dict[str, Counter] = defaultdict(Counter)
    for t in json.loads(Path(path).read_text(encoding='utf-8')):
        for m in t['mons']:
            c[toid(m['species'])][(m['item'], m['ability'], m['nature'], tuple(m['moves']))] += 1
    return {sp: [dict(item=k[0], ability=k[1], nature=k[2], moves=list(k[3]), n=n) for k, n in v.items()] for sp, v in c.items()}


def spread(line: str) -> Dict[str, int]:
    """'32 HP / 2 Def' → {'hp': 32, 'atk': 0, ...}."""
    out = dict.fromkeys(('hp', 'atk', 'def', 'spa', 'spd', 'spe'), 0)
    for part in line.split('/'):
        n, _, k = part.strip().partition(' ')
        if n.isdigit() and k.strip().lower() in out:
            out[k.strip().lower()] = int(n)
    return out


def own_teams(folder: str) -> List[List[dict]]:
    out = []
    for f in sorted(Path(folder).glob('*.txt')):
        t = []
        for chunk in re.split(r'\n\s*\n', f.read_text(encoding='utf-8').replace('\r', '').strip()):
            ls = [x.strip() for x in chunk.split('\n') if x.strip()]
            head, _, item = ls[0].partition(' @ ')
            g = re.search(r'\((M|F)\)$', head.strip())
            get = lambda k: next((x[len(k):].strip() for x in ls if x.startswith(k)), '')  # noqa: E731, B023
            t.append({'species': re.sub(r'\s*\((M|F)\)$', '', head).strip(), 'item': item.strip(), 'ability': get('Ability:'),
                      'nature': next((x.split()[0] for x in ls if x.endswith(' Nature')), 'Serious'),
                      'moves': [x[1:].strip() for x in ls if x.startswith('-')], 'gender': g.group(1) if g else '',
                      'sp': spread(get('EVs:'))})
        out.append(t)
    return out


def deaths(log: List[str]) -> Dict[int, set]:
    """turno → huecos que cayeron en ese turno."""
    t, out = 0, defaultdict(set)
    for x in log:
        p = x.split('|')
        if p[1] == 'turn':
            t = int(p[2])
        elif p[1] == 'faint':
            out[t].add(p[2][:3])
    return out


def convert_series(args) -> dict:
    games, own, library, env = args
    os.environ.update(env)
    from showdown.human_bc import convert as V
    from showdown.rl.team_preview_obs import stats_from_sp
    st: Counter = Counter()
    # Nuestro reparto se conoce; el del rival no. Sin esto los dos usarían el estándar.
    standard, real = V.set_stats, {}
    def known(species, nature, moves=()):
        sp = real.get(toid(species.split('-Mega')[0]))     # la forma Mega conserva el reparto y cambia los base
        return stats_from_sp(species, sp, nature or None) if sp else standard(species, nature, moves)

    V.set_stats = known
    try:
        return _convert(games, own, library, V, st, real)
    finally:
        V.set_stats = standard


def _convert(games, own, library, V, st, real) -> dict:
    foe_sets = [fill(sp, d, library, st) for sp, d in shown(games).items()]
    rows, prev = [], {'yo': [], 'op': []}
    for g in games:
        mine = {base(x.split('|')[3]): x.split('|')[3] for x in g['log'] if x.startswith(f'|poke|{g["yo"]}|')}
        team = next((t for t in own if {toid(s['species']) for s in t} == {toid(k) for k in mine}), None)
        if team is None:
            st['sin_equipo_propio'] += 1
            continue
        team = [{**s, 'name': s['species'], 'gender': next(('F' if ', F' in v else 'M' if ', M' in v else '' for k, v in mine.items()
                                                            if toid(k) == toid(s['species'])), '')} for s in team]
        log = []
        for x in g['log']:
            log.append(x)
            if x.startswith('|teampreview'):
                log += [packed(g['yo'], team), packed(g['op'], foe_sets)]
        dead = deaths(g['log'])
        for who in ('yo', 'op'):
            role = g[who]
            real.clear()
            if who == 'yo':
                real.update({toid(s['species'].split('-Mega')[0]): s['sp'] for s in team if any(s['sp'].values())})
            res = V.convert_perspective({'id': f'{g["serie"]}-{g["partida"]}', 'log': '\n'.join(log), 'jugadores': {}}, role,
                                        memory_records=V.series_records(prev[who]))
            for k, v in (res.get('stats') or {}).items():
                if 'error' in k:
                    st[f'{who}:{k}'] += v
            for s in res['samples']:
                if s.kind != 'turno':
                    continue
                st[f'{who}:ilegal'] += int(not s.legal0) + int(not s.legal1)
                rows.append((s.obs.astype(np.float32), s.mask0 > 0, s.mask1 > 0, s.y0, s.y1,
                             (AGENTS.index(g['agente']), int(who == 'yo'), g['partida'], s.turn, int(g['gana'] == (who == 'yo')),
                              g['nserie'], g['nop'], int(f'{role}a' in dead[s.turn]), int(f'{role}b' in dead[s.turn]))))
            prev[who].append(('\n'.join(g['log']), role, g['gana'] == (who == 'yo')))
    return {'rows': rows, 'st': st}


def switch_prob(ag, obs, m0, m1) -> np.ndarray:
    """P(cambiar) por hueco con la red del agente: hueco 1 directo; hueco 2 promediado sobre la jugada del hueco 1."""
    import torch
    from showdown.rl.ppo.network import apply_mask_logits
    with torch.no_grad():
        x, a, b = (torch.as_tensor(np.asarray(v, dtype=np.float32)) for v in (obs, m0, m1))
        h = ag.net.features(x)
        p1 = torch.softmax(apply_mask_logits(ag.net.policy1(h), a), -1)
        p2 = torch.zeros_like(p1)
        for k in range(p1.shape[1]):
            if float(p1[:, k].max()) < 1e-4:
                continue
            m = b.clone()
            if 32 <= k < 36:
                m[:, k] = 0          # los dos huecos no pueden meter al mismo Pokémon
            z = apply_mask_logits(ag.net.slot2_logits(h, torch.full((len(x),), k)), m)
            p2 += p1[:, k:k + 1] * torch.softmax(z, -1)
    return np.stack([p1[:, 32:36].sum(1).numpy(), p2[:, 32:36].sum(1).numpy()], 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--sets', required=True)
    ap.add_argument('--models', default='', help='carpeta con F/ I/ J/ K/ y pool5/')
    ap.add_argument('--net-obs', action='store_true', help='observación de la red del agente (con la forma Mega en vivo)')
    ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    root, models = Path(os.path.expanduser(a.root)), Path(os.path.expanduser(a.models or a.root + '/models'))
    env = {**ENV, **(ENV_NET if a.net_obs else {})}
    os.environ.update(env)
    series: Dict[tuple, list] = defaultdict(list)
    bad = 0
    for ag in AGENTS:
        for f in sorted((root / ag / 'replays').glob('*.html')):
            g = read_game(f.read_text(encoding='utf-8', errors='replace'), f.name.split(' - ')[0])
            if g is None:
                bad += 1
                continue
            series[(ag, g['serie'])].append({**g, 'agente': ag})
    ops = {k: i for i, k in enumerate(sorted({g['clave_op'] for v in series.values() for g in v}))}
    jobs = []
    lib, own = load_library(a.sets), own_teams(str(models / 'pool5'))
    for i, v in enumerate(series.values()):
        for g in v:
            g['nserie'], g['nop'] = i, ops[g['clave_op']]
        jobs.append((sorted(v, key=lambda g: g['partida']), own, lib, env))
    jobs = jobs[:a.limit] if a.limit else jobs
    st, rows = Counter(sin_final=bad, series=len(jobs), partidas=sum(len(j[0]) for j in jobs)), []
    with ProcessPoolExecutor(a.procs) as ex:
        for r in ex.map(convert_series, jobs, chunksize=2):
            rows += r['rows']
            st.update(r['st'])
    cols = [np.stack([r[k] for r in rows]) for k in range(5)] + [np.array([r[5] for r in rows])]
    prob = np.full((len(rows), 2), np.nan)
    if a.net_obs:
        from showdown.rl.ppo.agent import PPOAgent, PPOConfig
        for i, ag in enumerate(AGENTS):
            net = PPOAgent(PPOConfig(device='cpu'))
            net.load(models / ag / CKPT[ag], map_location='cpu')
            ix = np.flatnonzero((cols[5][:, 0] == i) & (cols[5][:, 1] == 1))
            if len(ix):
                assert cols[0].shape[1] == net.obs_dim, (cols[0].shape, net.obs_dim)
                prob[ix] = switch_prob(net, cols[0][ix], cols[1][ix], cols[2][ix])
    np.savez_compressed(a.out, obs=cols[0].astype(np.float16), m0=cols[1], m1=cols[2], y0=cols[3], y1=cols[4], meta=cols[5], prob=prob)
    print(json.dumps({**st, 'decisiones': len(rows)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
