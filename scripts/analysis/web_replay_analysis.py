"""Análisis turno a turno de las series de la web BO3 contra personas (logs/online_web/).

Para cada partida extrae, desde el replay HTML:
- leads, Pokémon traídos y quién gana;
- plan de campo de cada lado (clima, terreno, Trick Room, Tailwind) y el turno en que se activa;
- uso del agente: Protect, Protect consecutivo, Fake Out, setup (Nasty Plot / Calm Mind / Swords Dance…), Tailwind
  propio, cambios voluntarios, megaevolución;
- errores medibles del agente: ataques al Protect del rival, movimientos sin efecto (inmunidad o absorción por
  habilidad), ataques redirigidos (Follow Me / Rage Powder / Lightning Rod / Storm Drain), setup en un turno en que
  el compañero o él mismo cae;
- ritmo: diferencia de Pokémon debilitados al final de los turnos 1, 2 y 3.
Luego agrega por agente, por arquetipo del rival y por partida dentro de la serie (adaptación entre partidas).

    python scripts/analysis/web_replay_analysis.py [--desde 20261129] [--out informe.md] [--json datos.json]
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / 'logs' / 'online_web'
BOT = 'teamofabrexuxa'
SETUP = {'Nasty Plot', 'Calm Mind', 'Swords Dance', 'Dragon Dance', 'Belly Drum', 'Bulk Up', 'Quiver Dance',
         'Shell Smash', 'Coil', 'Growth', 'Agility', 'Shift Gear', 'Iron Defense'}
PROTECTS = {'Protect', 'Detect', 'Spiky Shield', "King's Shield", 'Baneful Bunker', 'Silk Trap', 'Burning Bulwark',
            'Obstruct', 'Wide Guard', 'Quick Guard'}
REDIRECT_MOVES = {'Follow Me', 'Rage Powder'}
WEATHER = {'RainDance': 'lluvia', 'SunnyDay': 'sol', 'Sandstorm': 'arena', 'Snowscape': 'nieve', 'Snow': 'nieve',
           'Hail': 'nieve', 'DesolateLand': 'sol', 'PrimordialSea': 'lluvia'}


def _id(x: str) -> str:
    return re.sub(r'[^a-z0-9]', '', x.lower())


@dataclass
class Game:
    room: str
    file: str
    rival: str = ''
    agent: str = ''
    series: str = ''
    game_no: int = 0
    bot_side: str = ''
    won: Optional[bool] = None
    turns: int = 0
    bot_team: List[str] = field(default_factory=list)
    foe_team: List[str] = field(default_factory=list)
    bot_leads: List[str] = field(default_factory=list)
    foe_leads: List[str] = field(default_factory=list)
    bot_brought: List[str] = field(default_factory=list)
    foe_brought: List[str] = field(default_factory=list)
    foe_plans: Dict[str, int] = field(default_factory=dict)     # plan -> primer turno activo
    bot_plans: Dict[str, int] = field(default_factory=dict)
    bot_moves: Counter = field(default_factory=Counter)
    foe_moves: Counter = field(default_factory=Counter)
    bot_actions: int = 0
    bot_protect: int = 0
    bot_protect_consec: int = 0
    bot_setup: int = 0
    bot_setup_bad: int = 0          # setup en un turno en que cae alguien del agente
    bot_fakeout: int = 0
    bot_switches: int = 0           # cambios voluntarios (no tras debilitarse)
    bot_into_protect: int = 0
    bot_no_effect: int = 0
    bot_redirected: int = 0
    foe_protect: int = 0
    foe_switches: int = 0
    faint_diff: Dict[int, int] = field(default_factory=dict)  # turno -> (rival caídos − agente caídos) acumulado
    bot_fainted: int = 0
    foe_fainted: int = 0
    first_ko: str = ''              # 'agente' | 'rival' | ''


def log_lines(path: Path) -> List[str]:
    txt = path.read_text(encoding='utf-8', errors='replace')
    m = re.search(r'class="battle-log-data">(.*?)</script>', txt, re.S)
    body = html.unescape(m.group(1)) if m else txt
    return [ln for ln in body.split('\n') if ln.startswith('|')]


def parse_game(path: Path, room: str) -> Game:
    g = Game(room=room, file=path.name)
    lines = log_lines(path)
    turn = 0
    last_move: Dict[str, str] = {}          # posición -> último movimiento (para Protect consecutivo)
    pending_bot_move: Optional[str] = None  # último movimiento del agente en esta línea de acción
    fainted_this_turn = {'bot': 0, 'foe': 0}
    setup_this_turn = 0
    switched_after_faint = set()
    cum = {'bot': 0, 'foe': 0}

    def side_of(pos: str) -> str:
        return 'bot' if pos[:2] == g.bot_side else 'foe'

    for ln in lines:
        p = ln.split('|')
        tag = p[1] if len(p) > 1 else ''
        if tag == 'player' and len(p) > 3 and _id(p[3]).endswith(_id(BOT)):
            g.bot_side = p[2]
        elif tag == 'player' and len(p) > 3 and p[3] and not g.rival:
            g.rival = p[3] if not _id(p[3]).endswith(_id(BOT)) else g.rival
        elif tag == 'poke' and len(p) > 3:
            sp = p[3].split(',')[0]
            (g.bot_team if p[2] == g.bot_side else g.foe_team).append(sp)
        elif tag == 'turn':
            if turn >= 1:
                if setup_this_turn and fainted_this_turn['bot']:
                    g.bot_setup_bad += setup_this_turn
                g.faint_diff[turn] = cum['foe'] - cum['bot']
            turn = int(p[2])
            fainted_this_turn = {'bot': 0, 'foe': 0}
            setup_this_turn = 0
        elif tag in ('switch', 'drag') and len(p) > 3:
            pos, sp = p[2][:3], p[3].split(',')[0]
            s = side_of(pos)
            brought = g.bot_brought if s == 'bot' else g.foe_brought
            if sp not in brought:
                brought.append(sp)
            if turn == 0:
                (g.bot_leads if s == 'bot' else g.foe_leads).append(sp)
            elif tag == 'switch':
                if pos in switched_after_faint:
                    switched_after_faint.discard(pos)
                else:
                    if s == 'bot':
                        g.bot_switches += 1
                        g.bot_actions += 1
                    else:
                        g.foe_switches += 1
            last_move.pop(pos, None)
        elif tag == 'move' and len(p) > 3:
            pos, mv = p[2][:3], p[3]
            s = side_of(pos)
            still = any(x.startswith('[still]') or x.startswith('[notarget]') for x in p[5:])
            if s == 'bot':
                g.bot_moves[mv] += 1
                g.bot_actions += 1
                pending_bot_move = mv
                if mv in PROTECTS:
                    g.bot_protect += 1
                    if last_move.get(pos) in PROTECTS:
                        g.bot_protect_consec += 1
                if mv in SETUP:
                    g.bot_setup += 1
                    setup_this_turn += 1
                if mv == 'Fake Out':
                    g.bot_fakeout += 1
            else:
                g.foe_moves[mv] += 1
                pending_bot_move = None
                if mv in PROTECTS:
                    g.foe_protect += 1
            last_move[pos] = mv
            del still
        elif tag == '-activate' and len(p) > 3:
            tgt, what = p[2][:3], p[3]
            if what.replace('move: ', '') in PROTECTS and side_of(tgt) == 'foe' and pending_bot_move:
                g.bot_into_protect += 1
        elif tag == '-immune' and len(p) > 2:
            if side_of(p[2][:3]) == 'foe' and pending_bot_move:
                g.bot_no_effect += 1
        elif tag == '-ability' and len(p) > 3 and side_of(p[2][:3]) == 'foe' and pending_bot_move:
            if any(k in p[3] for k in ('Lightning Rod', 'Storm Drain', 'Flash Fire', 'Water Absorb', 'Volt Absorb',
                                       'Sap Sipper', 'Motor Drive', 'Earth Eater', 'Well-Baked Body')):
                g.bot_redirected += 1
        elif tag == '-singleturn' and len(p) > 3 and any(r in p[3] for r in REDIRECT_MOVES):
            pass
        elif tag == '-weather' and len(p) > 2 and p[2] in WEATHER and '[upkeep]' not in ln:
            src = ''
            for x in p[3:]:
                if x.startswith('[of] '):
                    src = x[5:8]
            who = side_of(src) if src else ('bot' if pending_bot_move else 'foe')
            plans = g.bot_plans if who == 'bot' else g.foe_plans
            plans.setdefault(WEATHER[p[2]], turn)
        elif tag == '-fieldstart' and len(p) > 2:
            name = p[2].replace('move: ', '')
            key = {'Trick Room': 'trick_room', 'Grassy Terrain': 'campo_hierba', 'Psychic Terrain': 'campo_psiquico',
                   'Electric Terrain': 'campo_electrico', 'Misty Terrain': 'campo_niebla'}.get(name)
            if key:
                src = ''
                for x in p[3:]:
                    if x.startswith('[of] '):
                        src = x[5:8]
                who = side_of(src) if src else ('bot' if pending_bot_move else 'foe')
                (g.bot_plans if who == 'bot' else g.foe_plans).setdefault(key, turn)
        elif tag == '-sidestart' and len(p) > 3 and 'Tailwind' in p[3]:
            who = 'bot' if p[2][:2] == g.bot_side else 'foe'
            (g.bot_plans if who == 'bot' else g.foe_plans).setdefault('tailwind', turn)
        elif tag == 'faint' and len(p) > 2:
            pos = p[2][:3]
            s = side_of(pos)
            cum[s] += 1
            fainted_this_turn[s] += 1
            switched_after_faint.add(pos)
            if not g.first_ko:
                g.first_ko = 'rival' if s == 'bot' else 'agente'
        elif tag == 'win' and len(p) > 2:
            g.won = _id(p[2]).endswith(_id(BOT))
    if setup_this_turn and fainted_this_turn['bot']:
        g.bot_setup_bad += setup_this_turn
    g.faint_diff[turn] = cum['foe'] - cum['bot']
    g.turns = turn
    g.bot_fainted, g.foe_fainted = cum['bot'], cum['foe']
    return g


def archetype(g: Game) -> str:
    """Arquetipo observado del rival en la partida (lo que activó)."""
    pl = set(g.foe_plans)
    w = pl & {'lluvia', 'sol', 'arena', 'nieve'}
    parts = []
    if len(w) >= 2:
        parts.append('doble clima')
    elif w:
        parts.append(next(iter(w)))
    if 'trick_room' in pl:
        parts.append('trick_room')
    if 'tailwind' in pl:
        parts.append('tailwind')
    if pl & {'campo_hierba', 'campo_psiquico', 'campo_electrico', 'campo_niebla'}:
        parts.append('terreno')
    return ' + '.join(parts) if parts else 'sin plan activado'


def load_games(desde: str = '20261129') -> List[Game]:
    games = []
    for p in sorted(WEB.glob('bo3_*.json')):
        d = json.loads(p.read_text(encoding='utf-8'))
        stamp = re.search(r'_(\d{8})_(\d{6})\.json$', p.name)
        if not stamp or stamp.group(1) < desde[:8] and desde:
            continue
        if _id(d.get('rival', '')) == 'deep1oddqn':
            continue                                    # pruebas técnicas
        for k, part in enumerate(d.get('partidas') or [], start=1):
            room = part.get('sala', '')
            files = list((WEB / 'replays').glob(f'*{room}*.html'))
            if not files:
                continue
            g = parse_game(files[0], room)
            g.agent, g.series, g.game_no = d.get('agente', ''), p.stem, k
            g.rival = d.get('rival', g.rival)
            games.append(g)
    return games


def _pct(a: float, b: float) -> str:
    return f'{100 * a / b:.0f} %' if b else '—'


def report(games: List[Game]) -> str:
    out = ['# Partidas de la web contra personas: análisis turno a turno', '',
           f'{len(games)} partidas de {len({g.series for g in games})} series, '
           f'{len({g.rival for g in games})} rivales.', '']
    out += ['## Partida por partida', '',
            '| Serie | P | Agente | Rival | Arquetipo observado | Gana | Turnos | Leads agente | Leads rival | '
            'Plan rival (turno) | Caídos ag./riv. | 1.er KO |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g in games:
        plans = ', '.join(f'{k} (t{v})' for k, v in g.foe_plans.items()) or '—'
        out.append(f"| {g.series.split('_', 1)[1][:22]} | {g.game_no} | {g.agent} | {g.rival} | {archetype(g)} | "
                   f"{'✅' if g.won else '❌'} | {g.turns} | {' + '.join(g.bot_leads)} | {' + '.join(g.foe_leads)} | "
                   f"{plans} | {g.bot_fainted}/{g.foe_fainted} | {g.first_ko or '—'} |")
    out += ['', '## Por agente', '',
            '| Agente | Partidas | Gana | Acciones | Protect | Protect consecutivo | Setup | Setup mientras cae alguien | '
            'Ataques al Protect | Sin efecto / absorbidos | Cambios voluntarios | Fake Out |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|']
    by = defaultdict(list)
    for g in games:
        by[g.agent].append(g)
    for a, gs in sorted(by.items()):
        n = sum(g.bot_actions for g in gs)
        out.append(f"| {a} | {len(gs)} | {sum(1 for g in gs if g.won)} | {n} | {_pct(sum(g.bot_protect for g in gs), n)} | "
                   f"{sum(g.bot_protect_consec for g in gs)} | {sum(g.bot_setup for g in gs)} | "
                   f"{sum(g.bot_setup_bad for g in gs)} | {sum(g.bot_into_protect for g in gs)} | "
                   f"{sum(g.bot_no_effect + g.bot_redirected for g in gs)} | {sum(g.bot_switches for g in gs)} | "
                   f"{sum(g.bot_fakeout for g in gs)} |")
    out += ['', '## Por arquetipo observado del rival', '',
            '| Arquetipo | Partidas | Gana el agente | Turno medio en que el rival activa su plan | Turnos medios |',
            '|---|---|---|---|---|']
    ba = defaultdict(list)
    for g in games:
        ba[archetype(g)].append(g)
    for a, gs in sorted(ba.items(), key=lambda t: -len(t[1])):
        ts = [min(g.foe_plans.values()) for g in gs if g.foe_plans]
        out.append(f"| {a} | {len(gs)} | {sum(1 for g in gs if g.won)} | "
                   f"{(sum(ts) / len(ts)) if ts else float('nan'):.1f} | {sum(g.turns for g in gs) / len(gs):.1f} |")
    out += ['', '## Ritmo: diferencia de caídos (rival − agente) al final de cada turno', '',
            '| Resultado | Partidas | Turno 1 | Turno 2 | Turno 3 |', '|---|---|---|---|---|']
    for res in (True, False):
        gs = [g for g in games if g.won is res]
        if not gs:
            continue
        cols = []
        for t in (1, 2, 3):
            v = [g.faint_diff.get(t, g.faint_diff.get(max(g.faint_diff), 0)) for g in gs]
            cols.append(f'{sum(v) / len(v):+.2f}')
        out.append(f"| {'gana el agente' if res else 'gana el rival'} | {len(gs)} | " + ' | '.join(cols) + ' |')
    out += ['', '## Leads del agente (preview)', '']
    lc = Counter(' + '.join(sorted(g.bot_leads)) for g in games)
    out += [f'- {k}: {v} partidas' for k, v in lc.most_common()]
    bc = Counter(sp for g in games for sp in g.bot_brought)
    out += ['', 'Traídos por el agente: ' + ', '.join(f'{k} {v}' for k, v in bc.most_common()) + '.']
    out += ['', '## Adaptación dentro de la serie (partidas 2–3 frente a la 1)', '',
            '| Serie | Agente | Rival | ¿Agente cambió leads? | ¿Rival cambió leads? | Resultado P1 → P2(→P3) |',
            '|---|---|---|---|---|---|']
    bs = defaultdict(list)
    for g in games:
        bs[g.series].append(g)
    for s, gs in bs.items():
        gs.sort(key=lambda g: g.game_no)
        if len(gs) < 2:
            continue
        ch_b = any(set(x.bot_leads) != set(gs[0].bot_leads) for x in gs[1:])
        ch_f = any(set(x.foe_leads) != set(gs[0].foe_leads) for x in gs[1:])
        out.append(f"| {s.split('_', 1)[1][:22]} | {gs[0].agent} | {gs[0].rival} | {'sí' if ch_b else 'no'} | "
                   f"{'sí' if ch_f else 'no'} | {' → '.join('G' if x.won else 'P' for x in gs)} |")
    out += ['', '## Movimientos más usados por el agente', '']
    for a, gs in sorted(by.items()):
        c = Counter()
        for g in gs:
            c.update(g.bot_moves)
        out.append(f'- **{a}:** ' + ', '.join(f'{k} {v}' for k, v in c.most_common(14)))
    return '\n'.join(out) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--desde', default='20261127')
    ap.add_argument('--out', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    games = load_games(a.desde)
    txt = report(games)
    if a.out:
        Path(a.out).write_text(txt, encoding='utf-8')
    if a.json:
        Path(a.json).write_text(json.dumps([{**asdict(g), 'bot_moves': dict(g.bot_moves),
                                             'foe_moves': dict(g.foe_moves)} for g in games],
                                           ensure_ascii=False, indent=1), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
