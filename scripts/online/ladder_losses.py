"""Por qué se pierde en el ladder (protocolo §4.58 B, análisis posterior y descriptivo). Solo cifras agregadas, sin identidades.

Compara, en las mismas partidas, lo que hace el agente y lo que hace el rival, a partir de las repeticiones locales.

    python scripts/online/ladder_losses.py --root ~/iapsvgc_online/ladder [--out informe.md]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

AGENTS = ('F', 'I', 'J', 'K')
PROTECT = {'Protect', 'Detect', 'Spiky Shield', "King's Shield", 'Baneful Bunker', 'Silk Trap', 'Burning Bulwark', 'Wide Guard'}
STATUS_FIELD = {'Tailwind': 'tw', 'Trick Room': 'tr'}
FAKE = 'Fake Out'


def _hp(s: str) -> float:
    s = s.split()[0]
    if s in ('0', '0.0') or not s:
        return 0.0
    a, _, b = s.partition('/')
    try:
        return float(a) / float(b or 100)
    except ValueError:
        return 0.0


def parse(text: str, account: str) -> Optional[dict]:
    lines = [x for x in text.splitlines() if x.startswith('|')]
    names = {}
    for x in lines:
        p = x.split('|')
        if p[1] == 'player' and len(p) > 3 and p[3]:
            names[p[2]] = p[3]
    norm = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())  # noqa: E731
    me = next((k for k, v in names.items() if norm(v) == norm(account)), None)
    if me is None or len(names) != 2:
        return None
    opp = 'p2' if me == 'p1' else 'p1'
    g = {'gano': None, 'turnos': 0, 'rendicion': False, 'partida': 0, 'ko1': None, 'eventos': []}
    st = {s: defaultdict(float) for s in (me, opp)}
    hp: Dict[str, float] = {}
    slot: Dict[str, str] = {}
    turn, last, prot, moved, tw, tr, tr_by = 0, None, set(), {}, {me: 0, opp: 0}, 0, None
    streak: Dict[str, int] = {}
    for x in lines:
        p = x.split('|')
        k = p[1]
        if k == 'uhtml' and 'Game' in x:
            m = re.search(r'Game (\d)', x)
            g['partida'] = int(m.group(1)) if m else 0
        elif k == 'turn':
            turn = int(p[2])
            g['turnos'] = turn
            prot = set()
            last = None
            for s in (me, opp):
                st[s]['turnos_viento'] += tw[s] > 0
            if tr:
                for s in (me, opp):
                    st[s]['turnos_tr'] += tr_by == s
            if turn in (2, 3, 4):
                g[f'vida_t{turn}'] = tuple(4 - st[s]['caidos'] - sum(1 - v for i, v in hp.items() if i.startswith(s) and v > 0)
                                           for s in (me, opp))
        elif k in ('switch', 'drag', 'replace'):
            s, sl = p[2][:2], p[2][:3]
            ident = s + p[2].split(':', 1)[1]
            slot[sl] = ident
            if len(p) > 4:
                hp[ident] = _hp(p[4])
            streak[sl] = 0
            # Voluntario: antes de cualquier movimiento del turno (después solo hay pivotes y relevos por debilitarse).
            if k == 'switch' and turn > 0 and moved.get('_mov') != turn and moved.get('_upkeep') != turn:
                st[s]['cambios'] += 1
            last = None
        elif k == 'move':
            s, sl, mv = p[2][:2], p[2][:3], p[3]
            src = any('[from]' in q for q in p[4:])
            if src:
                last = None
                continue
            st[s]['movs'] += 1
            moved['_mov'] = turn
            last = (s, sl, mv)
            tgt = p[4][:3] if len(p) > 4 else ''
            if mv in PROTECT and mv != 'Wide Guard':
                st[s]['protect'] += 1
                streak[sl] = streak.get(sl, 0) + 1
                st[s]['protect_seguido'] += streak[sl] >= 2
            else:
                streak[sl] = 0
            if mv in STATUS_FIELD:
                st[s][f'pone_{STATUS_FIELD[mv]}'] += 1
            if mv == FAKE:
                st[s]['fake'] += 1
            if tgt[:2] == s and tgt != sl and mv in ('Earthquake',):
                st[s]['a_companero'] += 1
        elif k == '-singleturn' and 'Protect' in x:
            prot.add(p[2][:3])
        elif k == '-activate' and len(p) > 3 and 'Protect' in p[3] and last and p[2][:2] != last[0]:
            st[last[0]]['en_protect'] += 1
        elif k == '-immune' and last and p[2][:2] != last[0]:
            st[last[0]]['inmune'] += 1
        elif k == '-fail' and last and last[0] == p[2][:2]:
            st[last[0]]['falla'] += 1
        elif k == '-resisted' and last and p[2][:2] != last[0]:
            st[last[0]]['resistido'] += 1
        elif k == '-supereffective' and last and p[2][:2] != last[0]:
            st[last[0]]['superef'] += 1
        elif k == '-miss' and last:
            st[last[0]]['falla_punteria'] += 1
        elif k == '-crit' and last and p[2][:2] != last[0]:
            st[last[0]]['critico'] += 1
        elif k == 'cant':
            st[p[2][:2]]['no_actua'] += 1
            if len(p) > 3 and p[3] == 'flinch':
                st[p[2][:2]]['retrocede'] += 1
        elif k == '-mega':
            st[p[2][:2]]['mega_turno'] = turn
        elif k == '-damage' and len(p) > 3:
            s = p[2][:2]
            ident = slot.get(p[2][:3], '')
            new = _hp(p[3])
            d = max(0.0, hp.get(ident, 1.0) - new)
            hp[ident] = new
            if not any('[from]' in q for q in p[4:]) and last and last[0] != s:
                st[last[0]]['dano'] += d
                st[last[0]]['golpes'] += 1
                if turn == 1:
                    st[last[0]]['dano_t1'] += d
            elif last and last[0] == s and not any('[from]' in q for q in p[4:]):
                st[s]['dano_propio'] += d
        elif k == '-heal' and len(p) > 3:
            hp[slot.get(p[2][:3], '')] = _hp(p[3])
        elif k == 'faint':
            s = p[2][:2]
            st[s]['caidos'] += 1
            hp[slot.get(p[2][:3], '')] = 0.0
            if g['ko1'] is None:
                g['ko1'] = 'rival' if s == opp else 'propio'
                g['ko1_turno'] = turn
        elif k == '-sidestart' and 'Tailwind' in x:
            tw[p[2][:2]] = 4
        elif k == '-sideend' and 'Tailwind' in x:
            tw[p[2][:2]] = 0
        elif k == '-fieldstart' and 'Trick Room' in x:
            tr, tr_by = 1, last[0] if last else None
        elif k == '-fieldend' and 'Trick Room' in x:
            tr, tr_by = 0, None
        elif k == 'upkeep':
            moved['_upkeep'] = turn       # las entradas tras el upkeep son relevos forzados
        elif k == '-message' and 'forfeited' in x:
            g['rendicion'] = True
        elif k == 'win':
            g['gano'] = norm(p[2]) == norm(account)
    if g['gano'] is None or g['turnos'] == 0:
        return None
    g['yo'], g['rival'] = dict(st[me]), dict(st[opp])
    g['_op'] = norm(names[opp])            # solo para agrupar en memoria: nunca se imprime
    return g


def load(root: Path) -> List[dict]:
    out, bad = [], 0
    for a in AGENTS:
        for f in sorted((root / a / 'replays').glob('*.html')):
            g = parse(f.read_text(encoding='utf-8', errors='replace'), f.name.split(' - ')[0])
            if g is None:
                bad += 1
                continue
            g['agente'] = a
            out.append(g)
    print(f'partidas leídas: {len(out)}; sin final o sin turnos: {bad}', file=sys.stderr)
    return out


ROWS = (('dano', 'Daño hecho por partida (en Pokémon enteros)'), ('dano_t1', 'Daño hecho en el turno 1'), ('caidos', 'Pokémon propios caídos'),
        ('protect%', 'Protect, % de los movimientos'), ('protect_seguido', 'Protect repetido en turnos seguidos'),
        ('en_protect%', 'Ataques que chocan con Protect, % de los movimientos'), ('inmune', 'Golpes a un rival inmune'),
        ('falla', 'Movimientos que fallan por regla'), ('falla_punteria', 'Fallos de puntería'), ('critico', 'Golpes críticos hechos'),
        ('resistido', 'Golpes resistidos'), ('superef', 'Golpes supereficaces'), ('dano/golpe', 'Daño por golpe'),
        ('cambios', 'Cambios voluntarios'), ('fake', 'Fake Out usados'), ('retrocede', 'Turnos perdidos por retroceso'),
        ('no_actua', 'Turnos sin actuar (total)'), ('pone_tw', 'Tailwind puestos'), ('turnos_viento', 'Turnos con Tailwind propio'),
        ('pone_tr', 'Trick Room usados'), ('turnos_tr', 'Turnos con Trick Room propio'))


def val(s: dict, k: str) -> Optional[float]:
    if k.endswith('%'):
        return 100 * s.get(k[:-1], 0) / s['movs'] if s.get('movs') else None
    if k == 'dano/golpe':
        return s.get('dano', 0) / s['golpes'] if s.get('golpes') else None
    return s.get(k, 0)


def report(gs: List[dict]) -> str:
    rng = np.random.default_rng(0)
    L = ['| Por partida | Agente | Rival | Diferencia [IC 95 %] |', '|---|---|---|---|']
    for k, t in ROWS:
        x = [(val(g['yo'], k), val(g['rival'], k)) for g in gs]
        x = np.array([q for q in x if None not in q], dtype=float)
        d = x[:, 0] - x[:, 1]
        b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
        L.append(f'| {t} | {x[:, 0].mean():.2f} | {x[:, 1].mean():.2f} | {d.mean():+.2f} [{np.quantile(b, .025):+.2f}, {np.quantile(b, .975):+.2f}] |')
    w = lambda s: f'{sum(g["gano"] for g in s)}/{len(s)} = {100 * np.mean([g["gano"] for g in s]):.0f} %' if s else '—'  # noqa: E731
    L += ['', '| Situación | Partidas ganadas |', '|---|---|', f'| Todas | {w(gs)} |',
          f"| El primer KO es del agente | {w([g for g in gs if g['ko1'] == 'rival'])} |",
          f"| El primer KO es del rival | {w([g for g in gs if g['ko1'] == 'propio'])} |"]
    for t in (2, 3, 4):
        s = [g for g in gs if f'vida_t{t}' in g]
        d = [(g[f'vida_t{t}'][0] - g[f'vida_t{t}'][1]) for g in s]
        L.append(f'| Ventaja de vida al empezar el turno {t} (agente − rival, en Pokémon): media {np.mean(d):+.2f}; va por delante '
                 f'{100 * np.mean(np.array(d) > 0.05):.0f} % | por delante {w([g for g, x in zip(s, d) if x > .05])}; '
                 f'por detrás {w([g for g, x in zip(s, d) if x < -.05])} |')
    for t, f in (('El rival puso Tailwind y el agente no', lambda g: g['rival'].get('pone_tw') and not g['yo'].get('pone_tw')),
                 ('El agente puso Tailwind y el rival no', lambda g: g['yo'].get('pone_tw') and not g['rival'].get('pone_tw')),
                 ('Los dos pusieron Tailwind', lambda g: g['yo'].get('pone_tw') and g['rival'].get('pone_tw')),
                 ('El agente usó Trick Room', lambda g: g['yo'].get('pone_tr')), ('El rival usó Trick Room', lambda g: g['rival'].get('pone_tr')),
                 ('El rival se rindió', lambda g: g['rendicion'] and g['gano'])):
        L.append(f'| {t} | {w([g for g in gs if f(g)])} |')
    n_op = Counter(g['_op'] for g in gs)
    top = {o for o, _ in n_op.most_common(3)}
    rest = [g for g in gs if g['_op'] not in top]
    L += ['', f'**Sin los 3 rivales más repetidos** ({len(rest)} partidas; ganadas {w(rest)}):', '',
          '| Por partida | Agente | Rival |', '|---|---|---|']
    for k in ('dano', 'cambios', 'en_protect%', 'inmune', 'superef', 'resistido', 'no_actua'):
        x = np.array([q for q in ((val(g['yo'], k), val(g['rival'], k)) for g in rest) if None not in q], dtype=float)
        L.append(f'| {dict(ROWS)[k]} | {x[:, 0].mean():.2f} | {x[:, 1].mean():.2f} |')
    m = [(g['yo'].get('mega_turno'), g['rival'].get('mega_turno')) for g in gs]
    L += ['', f"- Mega: el agente la usa en el {100 * np.mean([a is not None for a, _ in m]):.0f} % de las partidas y el rival en el "
              f"{100 * np.mean([b is not None for _, b in m]):.0f} %; en el turno 1, {100 * np.mean([a == 1 for a, _ in m]):.0f} % y "
              f"{100 * np.mean([b == 1 for _, b in m]):.0f} %."]
    L += ['', '| Agente | Partidas ganadas | Primer KO del agente | Daño − daño recibido | Protect % |', '|---|---|---|---|---|']
    for a in AGENTS:
        s = [g for g in gs if g['agente'] == a]
        if s:
            L.append(f"| {a}' | {w(s)} | {100 * np.mean([g['ko1'] == 'rival' for g in s]):.0f} % | "
                     f"{np.mean([g['yo'].get('dano', 0) - g['rival'].get('dano', 0) for g in s]):+.2f} | "
                     f"{np.mean([val(g['yo'], 'protect%') or 0 for g in s]):.1f} |")
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--root', required=True)
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    t = report(load(Path(os.path.expanduser(a.root))))
    if a.out:
        Path(a.out).write_text(t, encoding='utf-8')
    print(t)
    return 0


if __name__ == '__main__':
    sys.exit(main())
