"""Por qué falló BC6 (protocolo §4.38): hipótesis A (vista previa sobreajustada) y B (contrajuego inútil en clima).

Lee de ``<root>``:
- ``replays/replays_ppo_<brazo>_s<k>_<clase>.jsonl`` (``policy_diag --save-replays``; brazos BC5 y BC6v21) → B;
- ``diag/n2a_ppo_{BC6,BC6v21}_s<k>_<clase>.json`` (rivales no vistos) y ``diag/desc_ppo_{BC6,BC6v21}_s<k>_<clase>.json``
  (partidas contra el nivel 4) → A.

Escribe ``ab.md`` y ``ab.json``.  ``python -m showdown.human_bc.bc6_ab <root>``
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

SEEDS = (0, 1, 2)
CLASSES = ('clima', 'trick_room', 'tailwind')
UNSEEN = ('mcts_h', 'human_bc')
L4 = 'greedy_joint_arq4'
B_ARMS = ('BC5', 'BC6v21')
A_ARMS = ('BC6v21', 'BC6')  # efecto de la vista previa = BC6 (pv6) − BC6v21 (v2.1b)
EARLY = 3
B1_MIN = 0.05
N_BOOT = 2000
PROTECT = {'protect', 'detect', 'spikyshield', 'banefulbunker', 'silktrap', 'kingsshield', 'burningbulwark',
           'obstruct', 'maxguard'}


def _id(x) -> str:
    return ''.join(ch for ch in str(x or '').lower() if ch.isalnum())


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _hp(s) -> Optional[float]:
    s = str(s or '').split()[0] if str(s or '').strip() else ''
    if not s:
        return None
    if '/' in s:
        a, b = s.split('/', 1)
        try:
            return 100.0 * float(a) / float(b)
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
# Quién pone el plan
# --------------------------------------------------------------------------- #

def class_plans(cls: str):
    from showdown.battle_bots.greedy_joint.archetypes import PLANS
    if cls == 'clima':
        return [p for p in PLANS.values() if p.kind == 'weather']
    return [PLANS[cls]] if cls in PLANS else []


def plan_fields(cls: str) -> Set[str]:
    return {_id(f) for p in class_plans(cls) for f in p.fields}


def sheet_setters(team_name: Optional[str], cls: str) -> Optional[Set[str]]:
    """Especies (id) del equipo rival que ponen el plan de su clase según la hoja; None si no se encuentra."""
    if not team_name:
        return None
    try:
        from showdown.inference_sim.team_factory import active_teams
        from showdown.inference_sim.team_split import team_key
        team = next((t for t in active_teams('all') if team_key(t) == team_name or t.name == team_name), None)
    except Exception:  # noqa: BLE001
        team = None
    if team is None:
        return None
    plans = class_plans(cls)
    abil = {_id(a) for p in plans for a in p.setter_abilities}
    moves = {_id(m) for p in plans for m in p.setter_moves}
    return {_id(m.species) for m in team.mons if _id(m.ability) in abil or {_id(x) for x in m.moves} & moves}


def _same(a: str, b: str) -> bool:
    return bool(a and b) and (a.startswith(b) or b.startswith(a))


# --------------------------------------------------------------------------- #
# B: medidas por partida desde el log
# --------------------------------------------------------------------------- #

def game_metrics(rec: dict, cls: str, setters: Optional[Set[str]] = None) -> Dict[str, float]:
    """B1–B3 y descriptivas de una partida (log de Showdown en ``rec['msgs']``, nuestro lado ``rec['rol']``)."""
    msgs = rec.get('msgs') or []
    me = str(rec.get('rol') or 'p1')
    foe = 'p2' if me == 'p1' else 'p1'
    fields = plan_fields(cls)
    setter_moves = {_id(m) for p in class_plans(cls) for m in p.setter_moves}
    log_setters: Set[str] = set()
    nick: Dict[str, str] = {}  # 'p2a: Apodo' → especie (id)
    hp: Dict[str, float] = {}
    turn = 0
    weather = ''
    tr = False
    foe_tw = False
    last_mover = ''
    out = Counter()

    def species(ident: str) -> str:
        key = str(ident).split(':', 1)
        name = key[1].strip() if len(key) > 1 else str(ident)
        return nick.get(f'{str(ident)[:2]}:{name}', _id(name))

    def plan_on() -> bool:
        if cls == 'clima':
            return weather in fields
        if cls == 'trick_room':
            return tr
        return foe_tw

    for m in msgs:
        if len(m) < 2:
            continue
        kind = m[1]
        if kind == 'turn':
            turn = int(m[2]) if len(m) > 2 and str(m[2]).isdigit() else turn + 1
            out['turnos'] += 1
            out['turnos_plan_activo'] += int(plan_on())
            continue
        if len(m) < 3:
            continue
        side = str(m[2])[:2]
        if kind in ('switch', 'drag', 'replace') and len(m) > 3:
            sp = _id(str(m[3]).split(',')[0])
            name = str(m[2]).split(':', 1)[-1].strip()
            nick[f'{side}:{name}'] = sp
            v = _hp(m[4]) if len(m) > 4 else None
            if side == foe and v is not None:
                hp[sp] = v
        elif kind == 'move' and len(m) > 3:
            last_mover = side
            if any(str(x).startswith('[from]') for x in m[4:]):
                continue
            mid = _id(m[3])
            if side == foe and mid in setter_moves:
                log_setters.add(species(m[2]))
            if side != me:
                continue
            out['acciones'] += 1
            if plan_on():
                out['acciones_plan_activo'] += 1
                out['protect_plan_activo'] += int(mid in PROTECT)
            tgt = str(m[4]) if len(m) > 4 else ''
            spread = any('[spread]' in str(x) for x in m[4:])
            if tgt.startswith(foe) and not spread and mid not in PROTECT and turn <= EARLY:
                out['ataques_temprano'] += 1
                out['ataques_temprano_al_que_pone'] += int(any(_same(species(tgt), s) for s in (setters or set())))
        elif kind == '-weather':
            w = _id(m[2])
            weather = '' if w == 'none' else (weather if any('[upkeep]' in str(x) for x in m[3:]) else w)
            of = next((str(x)[5:].strip() for x in m[3:] if str(x).startswith('[of]')), '')
            if w in fields and of[:2] == foe:
                log_setters.add(species(of))
        elif kind == '-fieldstart' and 'trickroom' in _id(m[2]):
            tr = True
        elif kind == '-fieldend' and 'trickroom' in _id(m[2]):
            tr = False
        elif kind in ('-sidestart', '-sideend') and side == foe and len(m) > 3 and 'tailwind' in _id(m[3]):
            foe_tw = kind == '-sidestart'
        elif kind in ('-damage', '-heal', '-sethp') and side == foe and len(m) > 3:
            sp = species(m[2])
            v = _hp(m[3])
            if v is None:
                continue
            prev = hp.get(sp, 100.0)
            hp[sp] = v
            if kind == '-damage' and last_mover == me and not any(str(x).startswith('[from]') for x in m[4:]):
                d = max(0.0, prev - v)
                is_setter = any(_same(sp, s) for s in (setters or set()))
                out['dano_al_que_pone' if is_setter else 'dano_a_los_demas'] += d
        elif kind == 'faint' and side == foe and turn <= EARLY:
            out['ko_temprano'] += 1
    out['al_que_pone_conocidos'] = len(setters or log_setters)
    return dict(out)


def replay_metrics(path: Path, cls: str) -> Dict[Tuple[str, int], dict]:
    out = {}
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return out
    cache: Dict[str, Optional[Set[str]]] = {}
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        team = rec.get('equipo')
        if team not in cache:
            cache[team] = sheet_setters(team, cls)
        no_sheet = cache[team] is None  # sin hoja: el que pone el plan sale del log
        mt = game_metrics(rec, cls, _log_setters(rec, cls) if no_sheet else cache[team])
        if no_sheet:
            mt['sin_hoja'] = 1
        mt['win'] = int(rec.get('res') == 'win')
        out[(str(rec.get('rival')), int(rec.get('g', -1)))] = mt
    return out


def _log_setters(rec: dict, cls: str) -> Set[str]:
    me = str(rec.get('rol') or 'p1')
    foe = 'p2' if me == 'p1' else 'p1'
    fields = plan_fields(cls)
    moves = {_id(m) for p in class_plans(cls) for m in p.setter_moves}
    out: Set[str] = set()
    for m in rec.get('msgs') or []:
        if len(m) > 3 and m[1] == 'move' and str(m[2]).startswith(foe) and _id(m[3]) in moves:
            out.add(_id(str(m[2]).split(':', 1)[-1]))
        elif len(m) > 2 and m[1] == '-weather' and _id(m[2]) in fields:
            of = next((str(x)[5:].strip() for x in m[3:] if str(x).startswith('[of]')), '')
            if of.startswith(foe):
                out.add(_id(of.split(':', 1)[-1]))
    return out


# --------------------------------------------------------------------------- #
# Estadística
# --------------------------------------------------------------------------- #

def boot_ratio_diff(pairs: Sequence[Tuple[dict, dict]], num: str, den: Optional[str], seed: int = 0) -> dict:
    """Diferencia (b − a) de sum(num)/sum(den) (o media de num si den es None), IC 95 % por bootstrap de pares."""
    def stat(ps) -> Tuple[float, float]:
        if den is None:
            n = len(ps) or 1
            return sum(a.get(num, 0) for a, _ in ps) / n, sum(b.get(num, 0) for _, b in ps) / n
        ra = sum(a.get(num, 0) for a, _ in ps) / max(1e-9, sum(a.get(den, 0) for a, _ in ps))
        rb = sum(b.get(num, 0) for _, b in ps) / max(1e-9, sum(b.get(den, 0) for _, b in ps))
        return ra, rb
    if not pairs:
        return {'n': 0, 'a': float('nan'), 'b': float('nan'), 'diff': float('nan'), 'lo': float('nan'),
                'hi': float('nan')}
    a, b = stat(pairs)
    rng = random.Random(seed)
    ds = []
    for _ in range(N_BOOT):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        x, y = stat(s)
        ds.append(y - x)
    ds.sort()
    return {'n': len(pairs), 'a': a, 'b': b, 'diff': b - a, 'lo': ds[int(0.025 * N_BOOT)],
            'hi': ds[int(0.975 * N_BOOT) - 1]}


def boot_effect(pairs: Sequence[Tuple[int, int]], seed: int = 0) -> Tuple[dict, List[float]]:
    """Efecto pareado (b − a) en pts con IC 95 % por bootstrap; devuelve también las réplicas."""
    if not pairs:
        return {'n': 0, 'diff': float('nan'), 'lo': float('nan'), 'hi': float('nan')}, []
    d = [100.0 * (b - a) for a, b in pairs]
    rng = random.Random(seed)
    reps = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(N_BOOT))
    return {'n': len(d), 'diff': sum(d) / len(d), 'lo': reps[int(0.025 * N_BOOT)],
            'hi': reps[int(0.975 * N_BOOT) - 1]}, reps


# --------------------------------------------------------------------------- #
# B
# --------------------------------------------------------------------------- #

def hyp_b(root: Path) -> dict:
    res: dict = {}
    for c in CLASSES:
        pairs = []
        for s in SEEDS:
            a = replay_metrics(root / 'replays' / f'replays_ppo_{B_ARMS[0]}_s{s}_{c}.jsonl', c)
            b = replay_metrics(root / 'replays' / f'replays_ppo_{B_ARMS[1]}_s{s}_{c}.jsonl', c)
            pairs += [(a[k], b[k]) for k in sorted(set(a) & set(b), key=str) if k[0] in UNSEEN]
        r = {'pares': len(pairs),
             'victoria': boot_ratio_diff(pairs, 'win', None),
             'B1': boot_ratio_diff(pairs, 'ataques_temprano_al_que_pone', 'ataques_temprano'),
             'B2': boot_ratio_diff(pairs, 'dano_a_los_demas', None),
             'B3': boot_ratio_diff(pairs, 'protect_plan_activo', 'acciones_plan_activo'),
             'dano_al_que_pone': boot_ratio_diff(pairs, 'dano_al_que_pone', None),
             'ko_temprano': boot_ratio_diff(pairs, 'ko_temprano', None),
             'turnos_plan_activo': boot_ratio_diff(pairs, 'turnos_plan_activo', 'turnos'),
             'sin_hoja': sum(x.get('sin_hoja', 0) + y.get('sin_hoja', 0) for x, y in pairs)}
        b1, b2, b3 = r['B1'], r['B2'], r['B3']
        r['cumple'] = bool(r['pares'] and b1['diff'] >= B1_MIN and b1['lo'] > 0 and (b2['hi'] < 0 or b3['lo'] > 0))
        res[c] = r
    res['confirmada'] = res['clima']['cumple']
    res['especifica_de_clima'] = bool(res['confirmada'] and not res['trick_room']['cumple']
                                      and not res['tailwind']['cumple'])
    return res


# --------------------------------------------------------------------------- #
# A
# --------------------------------------------------------------------------- #

def _games(d: Optional[dict], foes: Iterable[str]) -> Dict[Tuple[str, int], dict]:
    fs = set(foes)
    return {(g.get('rival'), int(g.get('g', -1))): g for g in (d or {}).get('partidas') or [] if g.get('rival') in fs}


def _pairs(diag: Path, prefix: str, foes, seeds=SEEDS, classes=CLASSES) -> List[Tuple[dict, dict]]:
    out = []
    for s in seeds:
        for c in classes:
            a = _games(_load(diag / f'{prefix}_ppo_{A_ARMS[0]}_s{s}_{c}.json'), foes)
            b = _games(_load(diag / f'{prefix}_ppo_{A_ARMS[1]}_s{s}_{c}.json'), foes)
            out += [(a[k], b[k]) for k in sorted(set(a) & set(b), key=str)]
    return out


def _wins(pairs) -> List[Tuple[int, int]]:
    return [(int(a.get('res') == 'win'), int(b.get('res') == 'win')) for a, b in pairs]


def hyp_a(root: Path) -> dict:
    diag = root / 'diag'
    unseen, ru = boot_effect(_wins(_pairs(diag, 'n2a', UNSEEN)), seed=0)
    l4, rl = boot_effect(_wins(_pairs(diag, 'desc', (L4,))), seed=1)
    inter = {'diff': l4['diff'] - unseen['diff'], 'lo': float('nan'), 'hi': float('nan')}
    if ru and rl:
        d = sorted(x - y for x, y in zip(rl, ru))
        inter.update(lo=d[int(0.025 * N_BOOT)], hi=d[int(0.975 * N_BOOT) - 1])
    res = {'no_vistos': unseen, 'nivel_4': l4, 'interaccion': inter,
           'confirmada': bool(unseen['n'] and l4['n'] and unseen['hi'] < 0 and inter['lo'] > 0)}
    res['por_semilla'] = {f's{s}': {'no_vistos': boot_effect(_wins(_pairs(diag, 'n2a', UNSEEN, (s,))))[0],
                                    'nivel_4': boot_effect(_wins(_pairs(diag, 'desc', (L4,), (s,))))[0]}
                          for s in SEEDS}
    res['por_clase'] = {c: {'no_vistos': boot_effect(_wins(_pairs(diag, 'n2a', UNSEEN, SEEDS, (c,))))[0],
                            'nivel_4': boot_effect(_wins(_pairs(diag, 'desc', (L4,), SEEDS, (c,))))[0]}
                        for c in CLASSES}
    # formaciones en clima: por brazo y rival
    forms: dict = {}
    for arm in A_ARMS:
        acc: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: {'no_vistos': [0, 0], 'nivel_4': [0, 0]})
        for prefix, foes, key in (('n2a', UNSEEN, 'no_vistos'), ('desc', (L4,), 'nivel_4')):
            for s in SEEDS:
                for g in _games(_load(diag / f'{prefix}_ppo_{arm}_s{s}_clima.json'), foes).values():
                    f = str(g.get('formacion') or '?')
                    acc[f][key][0] += int(g.get('res') == 'win')
                    acc[f][key][1] += 1
        forms[arm] = dict(sorted(acc.items(), key=lambda kv: -(kv[1]['no_vistos'][1] + kv[1]['nivel_4'][1]))[:6])
    res['formaciones_clima'] = forms
    cl = _pairs(diag, 'n2a', UNSEEN, SEEDS, ('clima',))
    res['clima_misma_formacion'] = (100.0 * sum(a.get('formacion') == b.get('formacion') for a, b in cl) / len(cl)
                                    if cl else float('nan'))
    return res


# --------------------------------------------------------------------------- #
# Informe
# --------------------------------------------------------------------------- #

def build(root: Path) -> Tuple[str, dict]:
    a, b = hyp_a(root), hyp_b(root)
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    pc = lambda v: '—' if v != v else f'{100 * v:.1f} %'  # noqa: E731
    L = ['# Por qué falló BC6: hipótesis A y B (protocolo §4.38)', '',
         '## A. Vista previa sobreajustada al nivel 4', '',
         'Efecto de la vista previa = BC6 con `pv6` − BC6 con la v2.1b (pts, pares por semilla, clase y partida).', '',
         '| Rivales | Pares | Efecto | IC 95 % |', '|---|---|---|---|']
    for lab, r in (('no vistos (H 2.3, `htr_arq`)', a['no_vistos']), ('nivel 4 (su rival de entrenamiento)',
                                                                      a['nivel_4'])):
        L.append(f"| {lab} | {r['n']} | {f1(r['diff'])} | [{f1(r['lo'])}, {f1(r['hi'])}] |")
    i = a['interaccion']
    L.append(f"| interacción (nivel 4 − no vistos) | | {f1(i['diff'])} | [{f1(i['lo'])}, {f1(i['hi'])}] |")
    L += ['', f"**A se confirma:** {'sí' if a['confirmada'] else 'no'}", '',
          '| Corte | Efecto no vistos | Efecto nivel 4 |', '|---|---|---|']
    for k, v in list(a['por_semilla'].items()) + list(a['por_clase'].items()):
        L.append(f"| {k} | {f1(v['no_vistos']['diff'])} ({v['no_vistos']['n']}) | {f1(v['nivel_4']['diff'])} "
                 f"({v['nivel_4']['n']}) |")
    L += ['', f"Clima: misma formación con `pv6` y con la v2.1b en {a['clima_misma_formacion']:.1f} % de los pares.", '',
          '| Brazo | Formación | Victoria no vistos (n) | Victoria nivel 4 (n) |', '|---|---|---|---|']
    for arm, fs in a['formaciones_clima'].items():
        for f, v in fs.items():
            w = lambda x: f'{100 * x[0] / x[1]:.0f} % ({x[1]})' if x[1] else '—'  # noqa: E731
            L.append(f"| {arm} | {f} | {w(v['no_vistos'])} | {w(v['nivel_4'])} |")
    L += ['', '## B. Contrajuego inútil en clima (BC6v21 − BC5, misma vista previa)', '',
          '| Clase | Pares | Victoria | B1 ataques tempranos al que pone el plan | B2 daño a los demás por partida | '
          'B3 Protect con el plan activo | Daño al que pone | KO tempranos | Cumple |',
          '|---|---|---|---|---|---|---|---|---|']
    for c in CLASSES:
        r = b[c]
        v, b1, b2, b3 = r['victoria'], r['B1'], r['B2'], r['B3']
        L.append(f"| {c} | {r['pares']} | {pc(v['a'])} → {pc(v['b'])} | {pc(b1['a'])} → {pc(b1['b'])} "
                 f"[{f1(100 * b1['lo'])}, {f1(100 * b1['hi'])}] | {b2['a']:.1f} → {b2['b']:.1f} "
                 f"[{f1(b2['lo'])}, {f1(b2['hi'])}] | {pc(b3['a'])} → {pc(b3['b'])} [{f1(100 * b3['lo'])}, "
                 f"{f1(100 * b3['hi'])}] | {r['dano_al_que_pone']['a']:.1f} → {r['dano_al_que_pone']['b']:.1f} | "
                 f"{r['ko_temprano']['a']:.2f} → {r['ko_temprano']['b']:.2f} | {'✅' if r['cumple'] else '❌'} |")
    L += ['', f"**B se confirma en clima:** {'sí' if b['confirmada'] else 'no'}; "
              f"**específica de clima:** {'sí' if b['especifica_de_clima'] else 'no'}.",
          f"Partidas sin hoja del rival (el que pone el plan sale del log): "
          + ', '.join(f"{c} {b[c]['sin_hoja']}" for c in CLASSES) + '.']
    return '\n'.join(L) + '\n', {'A': a, 'B': b}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'ab.md').write_text(txt, encoding='utf-8')
    (root / 'ab.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
