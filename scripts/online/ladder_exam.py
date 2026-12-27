"""Examen con las partidas guardadas del ladder: qué jugaría una red en cada posición real (descriptivo, solo agregados).

Mide hábitos, no victorias. Pone a cada red en las decisiones de turno que tuvieron F', I', J' y K' en el ladder, con la jugada
más probable (así jugaron) y con la probabilidad que le da la red. Referencia: lo que hicieron los rivales humanos en su lado.

    python scripts/online/ladder_switches.py --root ~/iapsvgc_online/ladder --sets teams_md.json --net-obs --out pos.npz
    python scripts/online/ladder_exam.py --root ~/iapsvgc_online/ladder --pos pos.npz --red F=~/x/final.pt --red F2=... [--out x.md]

Una red con otras entradas necesita sus propias posiciones (``python -m showdown.human_bc.obs_flags --checkpoint`` da las opciones).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ladder_switches as LS  # noqa: E402

from showdown.human_bc import switch_value as V  # noqa: E402

UTIL = V.MOVES                       # bloque de movimientos propios: 8 × 81
U = {'protect': 24, 'fakeout': 25, 'trickroom': 27}
FOE_MOVES, FOE_DIM = V.MOVES + 8 * V.MOVE_DIM, 43
FOE_TR = 25 + 3                      # _FOE_UTIL: fakeout, protect, tailwind, trickroom...
TR_ON = V.FIELD + 12
PROTECT = {'protect', 'detect', 'spikyshield', 'kingsshield', 'banefulbunker', 'silktrap', 'burningbulwark'}


def moves(obs: np.ndarray) -> np.ndarray:
    return np.asarray(obs[:, V.MOVES:V.MOVES + 8 * V.MOVE_DIM], dtype=np.float32).reshape(len(obs), 2, 4, V.MOVE_DIM)


def actions(obs: np.ndarray) -> Dict[str, np.ndarray]:
    """Clase de cada acción [N, 2, 40]: a quién ataca y si ese ataque no puede hacerle nada con lo que se ve."""
    m, n = moves(obs), len(obs)
    foe = np.stack([V.alive(obs, 4), V.alive(obs, 5)], 1)
    out = {k: np.zeros((n, 2, 40), bool) for k in ('ataca_a', 'ataca_b', 'nulo', 'area', 'protect', 'fakeout', 'trickroom', 'cambio')}
    dmg = m[..., 52] + m[..., 53] > 0
    spread = (m[..., [57 + i for i in _spread()]] > 0).any(-1)
    for mi in range(4):
        for t in range(4):
            for b in (0, 16):
                a = b + 4 * mi + t
                for k in ('protect', 'fakeout', 'trickroom'):
                    out[k][:, :, a] = m[:, :, mi, U[k]] > 0
                sp = dmg[:, :, mi] & spread[:, :, mi]
                out['area'][:, :, a] = sp
                zero = [(m[:, :, mi, 65 + i] <= 0) | (m[:, :, mi, 74 + i] > 0) for i in (0, 1)]
                if t < 2:
                    one = dmg[:, :, mi] & ~spread[:, :, mi] & foe[:, None, t]
                    out['ataca_a' if t == 0 else 'ataca_b'][:, :, a] = one
                    out['nulo'][:, :, a] |= one & zero[t]
                out['nulo'][:, :, a] |= sp & (zero[0] | ~foe[:, None, 0]) & (zero[1] | ~foe[:, None, 1])
    out['cambio'][:, :, V.SWITCH:V.SWITCH + V.N_SWITCH] = True
    return out


def _spread() -> List[int]:
    from showdown.rl.observation import _TARGET_CLASSES
    return [i for i, k in enumerate(_TARGET_CLASSES) if k in ('allAdjacent', 'allAdjacentFoes')]


def policy(ag, obs, m0, m1):
    """(p [N, 2, 40] por hueco, jugada más probable [N, 2], valor). El hueco 2 se condiciona a la jugada del 1."""
    import torch

    from showdown.rl.ppo.network import apply_mask_logits
    with torch.no_grad():
        x, a, b = (torch.as_tensor(np.asarray(v, dtype=np.float32)) for v in (obs, m0, m1))
        h = ag.net.features(x)
        p1 = torch.softmax(apply_mask_logits(ag.net.policy1(h), a), -1)
        v = ag.net(x)[2].reshape(-1)
        g1 = p1.argmax(-1)
        p2, g2 = torch.zeros_like(p1), torch.zeros(len(x), dtype=torch.long)
        for k in range(p1.shape[1]):
            sel = g1 == k
            if float(p1[:, k].max()) < 1e-4 and not bool(sel.any()):
                continue
            m = b.clone()
            if 32 <= k < 36:
                m[:, k] = 0              # los dos huecos no pueden meter al mismo Pokémon
            if 16 <= k < 32:
                m[:, 16:32] = 0          # una sola Mega por turno
            q = torch.softmax(apply_mask_logits(ag.net.slot2_logits(h, torch.full((len(x),), k)), m), -1)
            p2 += p1[:, k:k + 1] * q
            g2[sel] = q.argmax(-1)[sel]
    return np.stack([p1.numpy(), p2.numpy()], 1), np.stack([g1.numpy(), g2.numpy()], 1), v.numpy()


def events(games: List[dict]) -> Dict[tuple, dict]:
    """(serie, partida, turno) → huecos que usaron Protect en ese turno, por jugador ('yo'/'op')."""
    out: Dict[tuple, dict] = defaultdict(lambda: {'yo': set(), 'op': set()})
    for g in games:
        t = 0
        for x in g['log']:
            p = x.split('|')
            if p[1] == 'turn':
                t = int(p[2])
            elif p[1] == 'move' and LS.toid(p[3]) in PROTECT and not any('[from]' in q for q in p[4:]):
                out[(g['nserie'], g['partida'], t)]['yo' if p[2][:2] == g['yo'] else 'op'].add('ab'.index(p[2][2]))
    return out


def load_games(root: Path, models: Path) -> List[dict]:
    """Las mismas partidas y numeración que ``ladder_switches.main``."""
    series: Dict[tuple, list] = defaultdict(list)
    for ag in LS.AGENTS:
        for f in sorted((root / ag / 'replays').glob('*.html')):
            g = LS.read_game(f.read_text(encoding='utf-8', errors='replace'), f.name.split(' - ')[0])
            if g is not None:
                series[(ag, g['serie'])].append({**g, 'agente': ag})
    own = {frozenset(LS.toid(s['species']) for s in t): f.stem for t, f in
           zip(LS.own_teams(str(models / 'pool5')), sorted((models / 'pool5').glob('*.txt')))}
    out = []
    for i, v in enumerate(series.values()):
        for g in sorted(v, key=lambda g: g['partida']):
            mine = frozenset(LS.toid(LS.base(x.split('|')[3])) for x in g['log'] if x.startswith(f'|poke|{g["yo"]}|'))
            out.append({**g, 'nserie': i, 'clase': own.get(mine)})
    return out


def situations(d: dict, ev: Dict[tuple, dict], side: str) -> Dict[str, np.ndarray]:
    """Situaciones [N, 2] en las que se pregunta. ``side``: lado que decide ('yo' o 'op')."""
    o, meta = d['obs'], d['meta']
    act = np.stack([V.alive(o, 0), V.alive(o, 1)], 1)
    op = V.options(o, d['m0'], d['m1'])
    other = 'op' if side == 'yo' else 'yo'
    prot = np.zeros((len(o), 2), bool)
    for i, r in enumerate(meta):
        for s in ev[(int(r[5]), int(r[2]), int(r[3]))][other] if (int(r[5]), int(r[2]), int(r[3])) in ev else ():
            prot[i, s] = True
    foe = np.stack([V.alive(o, 4), V.alive(o, 5)], 1)
    kinds = actions(o)
    legal = np.stack([d['m0'], d['m1']], 1) > 0
    has = {k: (kinds[k] & legal).any(-1) & act for k in ('fakeout', 'trickroom', 'protect')}
    fm = np.asarray(o[:, FOE_MOVES:FOE_MOVES + 8 * FOE_DIM]).reshape(len(o), 2, 4, FOE_DIM)
    setter = (fm[..., FOE_TR] > 0).any(-1) & foe & ~(o[:, TR_ON] > 0)[:, None]
    return {'activo': act, 'puede': np.stack([x['puede'] for x in op], 1), 'claro': np.stack([x['claro'] for x in op], 1),
            'prot': prot, 'foe': foe, 'tr_off': ~(o[:, TR_ON] > 0), 't1': meta[:, 3] == 1, 'pone_tr': setter, 'kinds': kinds, 'legal': legal, 'has': has}


def rates(q: np.ndarray, s: dict, games: int) -> Dict[str, tuple]:
    """``q`` [N, 2, 40]: probabilidad (o 0/1) de cada acción. Devuelve {medida: (numerador [N], denominador [N])}."""
    k = s['kinds']
    p = lambda name: (q * k[name]).sum(-1)  # noqa: E731
    seen = q.sum(-1) > 0
    r = {}
    ratio = lambda num, den: ((num * den).sum(1).astype(float), den.sum(1).astype(float))  # noqa: E731
    r['Cambia, en cualquier turno en que puede'] = ratio(p('cambio'), s['puede'] & seen)
    r['Cambia, con un cambio claramente mejor'] = ratio(p('cambio'), s['claro'] & seen)
    r['Usa Protect'] = ratio(p('protect'), s['has']['protect'] & seen)
    tgt = np.stack([p('ataca_a'), p('ataca_b')], -1)                       # [N, 2 propios, 2 rivales]
    two = s['foe'].all(1)
    for name, sel in (('Ataca a un hueco que usa Protect ese turno', s['prot']), ('Ataca a un hueco que no usa Protect', ~s['prot'])):
        den = (s['foe'] & sel & two[:, None])[:, None, :] & (s['activo'] & seen)[:, :, None]
        r[name] = ((tgt * den).sum((1, 2)), den.sum((1, 2)).astype(float))
    atk = p('ataca_a') + p('ataca_b') + p('area')
    r['Ataque que ya se veía sin efecto, % de los ataques'] = ((p('nulo') * s['activo']).sum(1), (atk * s['activo']).sum(1))
    r['Pone Trick Room si puede y no está activo'] = ratio(p('trickroom'), s['has']['trickroom'] & s['tr_off'][:, None] & seen)
    r['Pone Trick Room en el turno 1'] = ratio(p('trickroom'), s['has']['trickroom'] & (s['tr_off'] & s['t1'])[:, None] & seen)
    r['Usa Fake Out en el turno 1 si puede'] = ratio(p('fakeout'), s['has']['fakeout'] & s['t1'][:, None] & seen)
    fo = q * k['fakeout']
    on = np.stack([sum(fo[:, :, 4 * i + t] + fo[:, :, 16 + 4 * i + t] for i in range(4)) for t in (0, 1)], -1)
    can = (s['has']['fakeout'] & s['t1'][:, None] & seen)
    den = can & s['pone_tr'].any(1)[:, None]
    r['Fake Out en el turno 1 al rival que puede poner Trick Room'] = (((on * s['pone_tr'][:, None, :]).sum(-1) * den).sum(1), den.sum(1).astype(float))
    return r


def ci(num, den, group, reps=2000, seed=0) -> tuple:
    g = np.unique(group, return_inverse=True)[1]
    n, d = np.bincount(g, num), np.bincount(g, den)
    if d.sum() == 0:
        return np.nan, np.nan, np.nan, 0
    ix = np.random.default_rng(seed).integers(0, len(n), (reps, len(n)))
    b = n[ix].sum(1) / np.maximum(d[ix].sum(1), 1e-9)
    return 100 * n.sum() / d.sum(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975), int(d.sum())


def one_hot(y: np.ndarray) -> np.ndarray:
    """Etiqueta vista (conjunto de acciones compatibles) → pesos que suman 1; 0 si no se vio."""
    y = (np.asarray(y) > 0).astype(float)
    return y / np.maximum(y.sum(-1, keepdims=True), 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--pos', required=True)
    ap.add_argument('--models', default='', help='carpeta con pool5/')
    ap.add_argument('--red', action='append', default=[], help='nombre=checkpoint')
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    root = Path(os.path.expanduser(a.root))
    games = load_games(root, Path(os.path.expanduser(a.models or a.root + '/models')))
    ev = events(games)
    z = np.load(a.pos)
    data = {side: {k: z[k][z['meta'][:, 1] == yo] for k in ('obs', 'm0', 'm1', 'y0', 'y1', 'meta')} for side, yo in (('yo', 1), ('op', 0))}
    for d in data.values():
        d['obs'] = d['obs'].astype(np.float32)
    n_games = len({(r[5], r[2]) for r in data['yo']['meta'].tolist()})
    sit = {s: situations(d, ev, s) for s, d in data.items()}
    cols: Dict[str, Dict[str, tuple]] = {}
    seen = {s: one_hot(np.stack([d['y0'], d['y1']], 1)) for s, d in data.items()}
    cols['Rivales humanos (jugado)'] = {k: ci(*v, data['op']['meta'][:, 6]) for k, v in rates(seen['op'], sit['op'], n_games).items()}
    cols['Los 4 agentes (jugado)'] = {k: ci(*v, data['yo']['meta'][:, 6]) for k, v in rates(seen['yo'], sit['yo'], n_games).items()}
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    fid, hum = {}, {}
    for r in a.red:
        name, ck = r.split('=', 1)
        net = PPOAgent(PPOConfig(device='cpu'))
        net.load(os.path.expanduser(ck), map_location='cpu')
        if data['yo']['obs'].shape[1] != net.obs_dim:
            raise ValueError(f'{name}: la red espera {net.obs_dim} entradas y las posiciones tienen {data["yo"]["obs"].shape[1]}')
        d = data['yo']
        q, g, _v = policy(net, d['obs'], d['m0'], d['m1'])
        best = np.zeros_like(q)
        np.put_along_axis(best, g[..., None], 1.0, -1)
        cols[f'{name} (jugaría)'] = {k: ci(*v, d['meta'][:, 6]) for k, v in rates(best, sit['yo'], n_games).items()}
        cols[f'{name} (probabilidad)'] = {k: ci(*v, d['meta'][:, 6]) for k, v in rates(q, sit['yo'], n_games).items()}
        y = np.stack([d['y0'], d['y1']], 1) > 0
        hit = np.take_along_axis(y, g[..., None], -1)[..., 0]
        fid[name] = {ag: (100 * hit[(d['meta'][:, 0] == i)][y.any(-1)[d['meta'][:, 0] == i]].mean()) for i, ag in enumerate(LS.AGENTS)}
        o = data['op']
        q, g, _v = policy(net, o['obs'], o['m0'], o['m1'])
        y = np.stack([o['y0'], o['y1']], 1) > 0
        hum[name] = 100 * np.take_along_axis(y, g[..., None], -1)[..., 0][y.any(-1)].mean()
    names = list(cols)
    f = lambda t: '—' if t[3] == 0 else f'{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]'  # noqa: E731
    L = [f'Partidas: {n_games}. Decisiones de turno: {len(data["yo"]["obs"])} por lado. Porcentajes con IC 95 % remuestreando rivales.', '',
         '| Medida | Casos | ' + ' | '.join(names) + ' |', '|---|---|' + '---|' * len(names)]
    for k in cols[names[1]]:
        L.append(f'| {k} | {cols[names[-1]][k][3] or cols[names[1]][k][3]} | ' + ' | '.join(f(cols[n][k]) for n in names) + ' |')
    if fid:
        L += ['', "| Fidelidad: la red repite la jugada vista, % | En partidas de F' | I' | J' | K' | Coincide con la jugada del humano rival |", '|---|---|---|---|---|---|']
        L += [f"| {n} | {' | '.join(f'{v[x]:.1f}' for x in LS.AGENTS)} | {hum[n]:.1f} |" for n, v in fid.items()]
    txt = '\n'.join(L) + '\n'
    if a.out:
        Path(a.out).write_text(txt, encoding='utf-8')
        Path(a.out).with_suffix('.json').write_text(json.dumps({'medidas': cols, 'fidelidad': fid, 'humano': hum}, ensure_ascii=False, indent=1), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
