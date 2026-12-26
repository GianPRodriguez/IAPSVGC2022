"""Lector de repeticiones guardadas (HTML de poke-env) para la página Partidas: tablero, acciones y recompensa por turno.

La recompensa es la del entrenamiento (``showdown.rl.reward``, candidata 2, ×100 como en Jugar) aplicada al cambio entre
el inicio y el final de cada turno. Solo usa lo que muestra el registro público: vida, debilitados y resultado.
El lector nunca devuelve nombres de cuentas: los lados son ``yo`` (el agente) y ``rival``.
"""
from __future__ import annotations

import copy
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from showdown.rl.reward import RewardCandidate, compute_reward
from showdown.rl.snapshot import TeamMaterial

SCALE = 100.0
AGENTS = ('F', 'I', 'J', 'K')
WEATHER = {'RainDance': ('Lluvia', 'Rain'), 'SunnyDay': ('Sol', 'Sun'), 'Sandstorm': ('Tormenta de arena', 'Sandstorm'),
           'Snowscape': ('Nieve', 'Snow'), 'Snow': ('Nieve', 'Snow')}
SIDE_FX = ('Tailwind', 'Aurora Veil', 'Light Screen', 'Reflect')


def data_root() -> Path:
    """Carpeta de partidas guardadas (fuera del repositorio); se cambia con ``IAPSVGC_LADDER_DIR``."""
    return Path(os.environ.get('IAPSVGC_LADDER_DIR') or Path.home() / 'iapsvgc_online' / 'ladder')


def _norm(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', (s or '').lower())


def _hp(s: str) -> float:
    a, _, b = (s.split() or ['0'])[0].partition('/')
    try:
        return max(0.0, min(1.0, float(a) / float(b or 100)))
    except ValueError:
        return 0.0


@dataclass
class Mon:
    species: str
    hp: float = 1.0
    fainted: bool = False


@dataclass
class State:
    mons: Dict[str, Dict[str, Mon]] = field(default_factory=lambda: {'yo': {}, 'rival': {}})
    active: Dict[str, List[Optional[str]]] = field(default_factory=lambda: {'yo': [None, None], 'rival': [None, None]})
    weather: str = ''
    fields: List[str] = field(default_factory=list)
    side: Dict[str, List[str]] = field(default_factory=lambda: {'yo': [], 'rival': []})

    def material(self, who: str) -> TeamMaterial:
        """Los Pokémon que aún no salieron cuentan con la vida completa (no cambia las diferencias)."""
        ms = self.mons[who].values()
        return TeamMaterial(faint_count=sum(m.fainted for m in ms), hp_pct_total=100 * sum(m.hp - 1 for m in ms))

    def left(self, who: str, brought: int) -> float:
        """Vida total que queda, en Pokémon enteros."""
        return brought + sum(m.hp - 1 for m in self.mons[who].values())


@dataclass
class Hit:
    who: str
    species: str
    loss: float = 0.0
    ko: bool = False
    tags: List[str] = field(default_factory=list)


@dataclass
class Action:
    who: str
    species: str
    kind: str                      # move | switch | mega | cant
    name: str = ''
    hits: List[Hit] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)


@dataclass
class Turn:
    n: int
    start: State
    actions: List[Action] = field(default_factory=list)
    end: Optional[State] = None
    reward: float = 0.0
    total: float = 0.0


@dataclass
class Game:
    series: str
    game: int
    won: Optional[bool]
    turns: List[Turn]
    team: Dict[str, List[str]]
    brought: Dict[str, int]
    forfeit: bool = False


def parse_game(text: str, account: str) -> Optional[Game]:
    """Repetición → partida por turnos vista desde ``account``; None si no terminó o no se reconoce la cuenta."""
    lines = [x.split('|') for x in text.splitlines() if x.startswith('|') and len(x) > 1]
    names = {p[2]: p[3] for p in lines if p[1] == 'player' and len(p) > 3 and p[3]}
    me = next((k for k, v in names.items() if _norm(v) == _norm(account)), None)
    if me is None or len(names) != 2:
        return None
    m = re.search(r'/game-bestof3-[a-z0-9]+-(\d+)[^>]*>', text)
    g = re.search(r'<strong>Game (\d)</strong>', text)
    out = Game(series=m.group(1) if m else '', game=int(g.group(1)) if g else 1, won=None, turns=[],
               team={'yo': [], 'rival': []}, brought={'yo': 4, 'rival': 4})
    st = State()
    alias: Dict[Tuple[str, str], str] = {}        # (lado, apodo) -> clave del Pokémon
    cur: Optional[Turn] = None
    act: Optional[Action] = None
    pending: Dict[str, List[str]] = defaultdict(list)

    def who(ref: str) -> str:
        return 'yo' if ref[:2] == me else 'rival'

    def key(ref: str) -> str:
        return ref.split(':', 1)[1].strip() if ':' in ref else ref

    def mon(ref: str) -> Mon:
        w, k = who(ref), key(ref)
        return st.mons[w].setdefault(k, Mon(species=alias.get((w, k), k)))

    def add(a: Action) -> Action:
        if cur is not None:
            cur.actions.append(a)
        return a

    def hit(ref: str) -> Optional[Hit]:
        if act is None:
            return None
        w, sp = who(ref), mon(ref).species
        h = next((h for h in act.hits if h.who == w and h.species == sp), None)
        if h is None:
            h = Hit(w, sp)
            act.hits.append(h)
        return h

    def close(final: bool) -> None:
        nonlocal cur
        if cur is None:
            return
        cur.end = copy.deepcopy(st)
        tied = final and out.won is None
        r = compute_reward(candidate=RewardCandidate.DENSE, prev_our=cur.start.material('yo'),
                           prev_foe=cur.start.material('rival'), cur_our=st.material('yo'),
                           cur_foe=st.material('rival'), finished=final, won=out.won if final else None, tied=tied)
        cur.reward = SCALE * float(r.reward)
        cur.total = (out.turns[-1].total if out.turns else 0.0) + cur.reward
        out.turns.append(cur)
        cur = None

    for p in lines:
        k = p[1]
        frm = next((q for q in p[3:] if q.startswith('[from]')), '')
        if k == 'poke':
            out.team[who(p[2])].append(p[3].split(',')[0].replace('-*', ''))
        elif k == 'teamsize':
            out.brought[who(p[2])] = min(4, int(p[3]))
        elif k == 'turn':
            close(False)
            cur, act = Turn(int(p[2]), copy.deepcopy(st)), None
        elif k in ('switch', 'drag', 'replace') and len(p) > 4:
            w, nick, sp = who(p[2]), key(p[2]), p[3].split(',')[0]
            alias[(w, nick)] = sp
            mo = st.mons[w].setdefault(nick, Mon(species=sp))
            mo.species, mo.hp = sp, _hp(p[4])
            st.active[w]['ab'.index(p[2][2])] = nick
            act = add(Action(w, sp, 'switch'))
            act = None
        elif k in ('detailschange', '-formechange') and len(p) > 3:
            mon(p[2]).species = p[3].split(',')[0]
        elif k == '-mega':
            add(Action(who(p[2]), mon(p[2]).species, 'mega'))
        elif k == 'move':
            act = add(Action(who(p[2]), mon(p[2]).species, 'move', p[3]))
        elif k == 'cant':
            act = None
            add(Action(who(p[2]), mon(p[2]).species, 'cant', p[3] if len(p) > 3 else ''))
        elif k in ('-damage', '-heal', '-sethp') and len(p) > 3:
            mo, new = mon(p[2]), _hp(p[3])
            if k == '-damage' and not frm and act is not None:
                h = hit(p[2])
                h.loss += max(0.0, mo.hp - new)
            mo.hp = new
        elif k == 'faint':
            mo = mon(p[2])
            mo.hp, mo.fainted = 0.0, True
            h = next((h for h in (act.hits if act else []) if h.who == who(p[2]) and h.species == mo.species), None)
            if h is not None:
                h.ko = True
            else:
                add(Action(who(p[2]), mo.species, 'faint'))
        elif k in ('-supereffective', '-resisted', '-crit', '-immune') and act is not None:
            h = hit(p[2])
            if k[1:] not in h.tags:
                h.tags.append(k[1:])
        elif k == '-miss' and act is not None:
            if len(p) > 3 and p[3]:
                hit(p[3]).tags.append('miss')
            else:
                act.tags.append('miss')
        elif k == '-fail' and act is not None:
            act.tags.append('fail')
        elif k == '-activate' and act is not None and len(p) > 3 and re.search(r'Protect|Wide Guard|Detect', p[3]):
            hit(p[2]).tags.append('protected')
        elif k == '-weather':
            st.weather = '' if p[2] == 'none' else p[2]
        elif k in ('-fieldstart', '-fieldend'):
            nm = p[2].replace('move: ', '')
            st.fields = [f for f in st.fields if f != nm and not (nm.endswith('Terrain') and f.endswith('Terrain'))]
            if k == '-fieldstart':
                st.fields.append(nm)
        elif k in ('-sidestart', '-sideend'):
            nm, w = p[3].replace('move: ', ''), who(p[2])
            st.side[w] = [f for f in st.side[w] if f != nm]
            if k == '-sidestart' and nm in SIDE_FX:
                st.side[w].append(nm)
        elif k == 'upkeep' or k == '':
            act = None
        elif k == '-message' and 'forfeited' in '|'.join(p):
            out.forfeit = True
        elif k == 'win':
            out.won = _norm(p[2]) == _norm(account)
            close(True)
        elif k == 'tie':
            close(True)
    if cur is not None or not out.turns:
        return None
    return out


def load_games(root: Path, agent: str) -> List[Game]:
    """Partidas terminadas de un agente, en el orden en que se jugaron."""
    out = []
    for f in (root / agent / 'replays').glob('*.html'):
        account, _, rest = f.name.partition(' - ')
        g = parse_game(f.read_text(encoding='utf-8', errors='replace'), account)
        if g is not None:
            num = re.search(r'-(\d+)', rest[rest.rfind('bo3'):])
            out.append((int(num.group(1)) if num else 0, g))
    return [g for _, g in sorted(out, key=lambda x: x[0])]


def by_series(games: List[Game]) -> List[List[Game]]:
    """Agrupa por serie BO3 y conserva el orden."""
    d: Dict[str, List[Game]] = {}
    for i, g in enumerate(games):
        d.setdefault(g.series or f'_{i}', []).append(g)
    return [sorted(v, key=lambda g: g.game) for v in d.values()]


def series_rows(root: Path, agent: str) -> List[dict]:
    """Resumen anotado al jugar (``series.jsonl``): resultado, arquetipos y rating."""
    f = root / agent / 'series.jsonl'
    if not f.is_file():
        return []
    rows = [json.loads(x) for x in f.read_text(encoding='utf-8').splitlines() if x.strip()]
    return [r for r in rows if not r.get('contra_propia')]


def summary(rows: List[dict]) -> dict:
    """Series decididas y ganadas, en total y por arquetipo rival."""
    dec = [r for r in rows if r['resultado'] in ('ganada', 'perdida')]
    cls: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for r in dec:
        c = cls[r.get('clase_rival') or '?']
        c[0] += r['resultado'] == 'ganada'
        c[1] += 1
    ratings = [r['rating_despues'] for r in rows if r.get('rating_despues')]
    return {'decididas': len(dec), 'ganadas': sum(r['resultado'] == 'ganada' for r in dec),
            'clases': {k: tuple(v) for k, v in cls.items()}, 'rating': ratings[-1] if ratings else None}
