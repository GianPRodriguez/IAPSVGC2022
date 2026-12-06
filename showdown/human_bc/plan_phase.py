"""Conducta frente a tailwind y clima por fase del plan rival (descriptivo; sigue al anexo de trick room de §5.40).

Por partida (log de ``policy_diag --save-replays``, clases ``tailwind`` y ``clima``):
- rol de cada rival según su hoja (``detect_plans``): ``pone`` (setter), ``aprovecha`` (abuser) u ``otro``;
- fases de nuestras acciones respecto del plan rival: ``antes`` (aún no activo), ``durante`` (activo, no su último
  turno), ``final`` (último turno activo) y ``despues`` (terminado; si se reactiva vuelve a ``durante``);
- por fase: ataques y a quién, daño por rol, Protect, cambios voluntarios, prioridad, Tailwind propio, KOs dados y
  recibidos, parálisis infligida;
- clima: movimientos propios debilitados (Fuego con lluvia, Agua con sol) o potenciados por el clima rival;
- tailwind: Fake Out al que pone en el turno 1, Tailwind propio como respuesta (velocidades igualadas);
- asociaciones con la victoria (descriptivas).

``python -m showdown.human_bc.plan_phase <root> <clase> [brazos...]`` → stdout y ``<root>/plan_phase_<clase>.md``
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from showdown.human_bc import bc6_ab as AB

PHASES = ('antes', 'durante', 'final', 'despues')
SEEDS = (0, 1, 2)
PRIORITY = {'grassyglide', 'extremespeed', 'suckerpunch', 'aquajet', 'machpunch', 'bulletpunch', 'iceshard',
            'shadowsneak', 'quickattack', 'vacuumwave', 'firstimpression', 'jetpunch'}
# Tipo efectivo de los movimientos del equipo del agente (ddqn_team.txt); Hyper Voice es Agua por Liquid Voice.
OUR_MOVE_TYPE = {'flareblitz': 'fire', 'hypervoice': 'water', 'moonblast': 'fairy', 'makeitrain': 'steel',
                 'shadowball': 'ghost', 'woodhammer': 'grass', 'grassyglide': 'grass', 'highhorsepower': 'ground',
                 'zapcannon': 'electric', 'focusblast': 'fighting', 'headsmash': 'rock', 'extremespeed': 'normal',
                 'closecombat': 'fighting', 'bravebird': 'flying', 'fakeout': 'normal'}
WEATHER_KIND = {'raindance': 'lluvia', 'primordialsea': 'lluvia', 'sunnyday': 'sol', 'desolateland': 'sol',
                'sandstorm': 'arena', 'snow': 'nieve', 'snowscape': 'nieve', 'hail': 'nieve'}
WEAKENED = {'lluvia': {'fire'}, 'sol': {'water'}}
BOOSTED = {'lluvia': {'water'}, 'sol': {'fire'}}


# --------------------------------------------------------------------------- #
# Roles desde la hoja
# --------------------------------------------------------------------------- #

_ROLE_CACHE: Dict[Tuple[str, str], Optional[Tuple[Set[str], Set[str]]]] = {}


def sheet_roles(team_name: Optional[str], cls: str) -> Optional[Tuple[Set[str], Set[str]]]:
    """(quienes ponen, quienes aprovechan) el plan de la clase según la hoja del rival; None sin hoja."""
    key = (str(team_name), cls)
    if key in _ROLE_CACHE:
        return _ROLE_CACHE[key]
    out = None
    try:
        from showdown.battle_bots.greedy_joint import archetypes as A
        from showdown.inference_sim.team_factory import active_teams
        from showdown.inference_sim.team_split import team_key
        team = next((t for t in active_teams('all') if team_key(t) == team_name or t.name == team_name), None)
        if team is not None:
            infos = [A.mon_info(i + 1, m.species, m.ability or '', m.item or '', m.moves or ())
                     for i, m in enumerate(team.mons)]
            ok = (lambda p: p.kind == 'weather') if cls == 'clima' else (lambda p: p.name == cls)
            fits = [f for f in A.detect_plans(infos) if ok(f.plan)]
            if fits:
                f = fits[0]
                by_idx = {i.index: AB._id(i.species) for i in infos}
                out = ({by_idx[i] for i in f.setters}, {by_idx[i] for i, _ in f.abusers} - {by_idx[i] for i in f.setters})
            else:
                out = (set(), set())
    except Exception:  # noqa: BLE001
        out = None
    _ROLE_CACHE[key] = out
    return out


# --------------------------------------------------------------------------- #
# Una partida
# --------------------------------------------------------------------------- #

def game(rec: dict, cls: str, setters: Set[str], abusers: Set[str]) -> Dict[str, float]:
    msgs = rec.get('msgs') or []
    me = str(rec.get('rol') or 'p1')
    foe = 'p2' if me == 'p1' else 'p1'
    nick: Dict[str, str] = {}
    hp: Dict[str, float] = {}
    turn, last_mover = 0, ''
    weather, weather_kind = '', ''
    foe_tw = my_tw = False
    turn_plan: Dict[int, bool] = {}
    turn_mytw: Dict[int, bool] = {}
    turn_wkind: Dict[int, str] = {}
    starts: List[int] = []
    ends: List[int] = []
    events: List[Tuple[int, str, dict]] = []
    foe_active: Dict[str, str] = {}
    my_active: Dict[str, str] = {}
    lead: Set[str] = set()
    my_lead: Set[str] = set()
    moved_this_turn = False
    first_kind = ''

    def species(ident: str) -> str:
        k = str(ident).split(':', 1)
        name = k[1].strip() if len(k) > 1 else str(ident)
        return nick.get(f'{str(ident)[:2]}:{name}', AB._id(name))

    def role(sp: str) -> str:
        if any(AB._same(sp, s) for s in setters):
            return 'pone'
        if any(AB._same(sp, s) for s in abusers):
            return 'aprovecha'
        return 'otro'

    def plan_on() -> bool:
        return bool(weather) if cls == 'clima' else foe_tw

    def set_plan(on: bool):
        was = turn_plan.get(turn, None)
        if on and not (starts and (len(ends) < len(starts))):
            starts.append(turn)
        if not on and starts and len(ends) < len(starts):
            ends.append(turn)
        del was

    for m in msgs:
        if len(m) < 2:
            continue
        k = m[1]
        if k == 'turn':
            if turn == 0:
                lead = set(foe_active.values())
                my_lead = set(my_active.values())
            turn = int(m[2]) if len(m) > 2 and str(m[2]).isdigit() else turn + 1
            turn_plan[turn] = plan_on()
            turn_mytw[turn] = my_tw
            turn_wkind[turn] = weather_kind if weather else ''
            moved_this_turn = False
            continue
        if len(m) < 3:
            continue
        side = str(m[2])[:2]
        if k in ('switch', 'drag', 'replace') and len(m) > 3:
            sp = AB._id(str(m[3]).split(',')[0])
            nick[f"{side}:{str(m[2]).split(':', 1)[-1].strip()}"] = sp
            if side == foe:
                foe_active[str(m[2])[:3]] = sp
                v = AB._hp(m[4]) if len(m) > 4 else None
                if v is not None:
                    hp[sp] = v
            else:
                my_active[str(m[2])[:3]] = sp
                if turn >= 1 and k == 'switch' and not moved_this_turn:
                    events.append((turn, 'cambio', {}))
        elif k == 'move' and len(m) > 3:
            last_mover = side
            moved_this_turn = True
            if any(str(x).startswith('[from]') for x in m[4:]):
                continue
            if side != me:
                continue
            mid = AB._id(m[3])
            tgt = str(m[4]) if len(m) > 4 else ''
            spread = any('[spread]' in str(x) for x in m[4:])
            events.append((turn, 'move', {'mid': mid, 'foe_tgt': tgt.startswith(foe) and not spread,
                                          'rol': role(species(tgt)) if tgt.startswith(foe) else '',
                                          'wk': weather_kind if weather else ''}))
        elif k == '-weather':
            w = AB._id(m[2])
            if any('[upkeep]' in str(x) for x in m[3:]):
                continue
            was = bool(weather)
            if w == 'none':
                weather, weather_kind = '', ''
            else:
                of = next((str(x)[5:].strip() for x in m[3:] if str(x).startswith('[of]')), '')
                weather = w if (of[:2] == foe or w in WEATHER_KIND) else ''
                weather_kind = WEATHER_KIND.get(w, w)
                first_kind = first_kind or weather_kind
            if cls == 'clima' and bool(weather) != was:
                set_plan(bool(weather))
        elif k in ('-sidestart', '-sideend') and len(m) > 3 and 'tailwind' in AB._id(m[3]):
            on = k == '-sidestart'
            if side == foe:
                foe_tw = on
                if cls == 'tailwind':
                    set_plan(on)
            else:
                my_tw = on
                if on:
                    events.append((turn, 'mi_tw', {'foe_tw': foe_tw}))
        elif k == '-damage' and side == foe and len(m) > 3:
            sp = species(m[2])
            v = AB._hp(m[3])
            if v is None:
                continue
            prev = hp.get(sp, 100.0)
            hp[sp] = v
            if last_mover == me and not any(str(x).startswith('[from]') for x in m[4:]):
                events.append((turn, 'dmg', {'d': max(0.0, prev - v), 'rol': role(sp)}))
        elif k in ('-heal', '-sethp') and side == foe and len(m) > 3:
            v = AB._hp(m[3])
            if v is not None:
                hp[species(m[2])] = v
        elif k == 'faint':
            events.append((turn, 'ko_dado' if side == foe else 'ko_recibido',
                           {'rol': role(species(m[2])) if side == foe else ''}))
        elif k == '-status' and side == foe and len(m) > 3 and AB._id(m[3]) == 'par':
            events.append((turn, 'par', {}))

    def phase(t: int) -> str:
        for i, ts in enumerate(starts):
            te = ends[i] if i < len(ends) else None
            lo = ts if (cls == 'clima' and ts == 0) else ts + 1  # clima de entrada: activo desde el turno 1
            if lo <= t and (te is None or t <= te):
                return 'final' if te is not None and t == te else 'durante'
        if not starts or t <= starts[0]:
            return 'antes'
        return 'despues'

    out = Counter()
    out['plan_activado'] = int(bool(starts))
    out['activaciones'] = len(starts)
    out['plan_turno_0_1'] = int(bool(starts) and starts[0] <= 1)
    out['turnos'] = turn
    out['turnos_plan'] = sum(1 for t in range(1, turn + 1) if phase(t) in ('durante', 'final'))
    out['pone_de_entrada'] = int(any(any(AB._same(s, x) for x in setters) for s in lead))
    out['fakeout_de_entrada'] = int(any(AB._same(s, x) for s in my_lead for x in ('raichu', 'rillaboom')))
    out['staraptor_de_entrada'] = int(any(AB._same(s, 'staraptor') for s in my_lead))
    if first_kind:
        out['clima_' + first_kind] = 1
    setter_ko_turn = None
    for t, kind, d in events:
        ph = phase(t)
        if kind == 'move':
            mid = d['mid']
            out[f'acciones_{ph}'] += 1
            out[f'protect_{ph}'] += int(mid in AB.PROTECT)
            out[f'prioridad_{ph}'] += int(mid in PRIORITY)
            out[f'tailwind_propio_uso_{ph}'] += int(mid == 'tailwind')
            if d['foe_tgt'] and mid not in AB.PROTECT and mid != 'fakeout':
                out[f'ataques_{ph}'] += 1
                out[f"ataques_{d['rol']}_{ph}"] += 1
            wk, ty = d['wk'], OUR_MOVE_TYPE.get(mid)
            if ty and wk:
                out['ataques_con_clima'] += 1
                out['debilitado_por_clima'] += int(ty in WEAKENED.get(wk, set()))
                out['potenciado_por_clima'] += int(ty in BOOSTED.get(wk, set()))
                out[f'debilitado_{wk}'] += int(ty in WEAKENED.get(wk, set()))
                out[f'ataques_con_{wk}'] += 1
            if t == 1 and mid == 'fakeout':
                out['fakeout_t1'] += 1
                out['fakeout_t1_al_que_pone'] = max(out['fakeout_t1_al_que_pone'], int(d['rol'] == 'pone'))
        elif kind == 'cambio':
            out[f'cambios_{ph}'] += 1
        elif kind == 'dmg':
            out[f"dano_{d['rol']}_{ph}"] += d['d']
        elif kind == 'ko_dado':
            out[f'ko_dado_{ph}'] += 1
            if d['rol'] == 'pone' and setter_ko_turn is None:
                setter_ko_turn = t
        elif kind == 'ko_recibido':
            out[f'ko_recibido_{ph}'] += 1
        elif kind == 'par':
            out[f'paralisis_{ph}'] += 1
        elif kind == 'mi_tw':
            out['mi_tw'] += 1
            out['mi_tw_contra'] += int(d['foe_tw'])
    out['tw_igualado_turnos'] = sum(1 for t in range(1, turn + 1) if turn_plan.get(t) and turn_mytw.get(t)) \
        if cls == 'tailwind' else 0
    out['pone_ko'] = int(setter_ko_turn is not None)
    out['pone_ko_temprano'] = int(setter_ko_turn is not None and setter_ko_turn <= 2)
    out['win'] = int(rec.get('res') == 'win')
    out['rol_conocido'] = int(bool(setters))
    return dict(out)


def load(path: Path, cls: str) -> List[dict]:
    out = []
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return out
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        roles = sheet_roles(rec.get('equipo'), cls)
        if roles is None or not roles[0]:
            roles = (AB._log_setters(rec, cls), set() if roles is None else roles[1])
        out.append(dict(game(rec, cls, *roles), rival=str(rec.get('rival'))))
    return out


# --------------------------------------------------------------------------- #
# Resumen
# --------------------------------------------------------------------------- #

def _rate(a, b) -> float:
    return 100.0 * a / b if b else float('nan')


def _sum(gs, k) -> float:
    return sum(g.get(k, 0) for g in gs)


def _mean(gs, k) -> float:
    return _sum(gs, k) / len(gs) if gs else float('nan')


def _split(gs, key) -> Tuple[float, int, float, int]:
    a = [g for g in gs if g.get(key)]
    b = [g for g in gs if not g.get(key)]
    return _rate(_sum(a, 'win'), len(a)), len(a), _rate(_sum(b, 'win'), len(b)), len(b)


def summarize(gs: List[dict]) -> dict:
    n = len(gs)
    fo = [g for g in gs if g.get('fakeout_de_entrada') and g.get('pone_de_entrada')]
    s = {'n': n, 'win': _rate(_sum(gs, 'win'), n), 'turnos': _mean(gs, 'turnos'),
         'plan_activado': _rate(_sum(gs, 'plan_activado'), n), 'plan_t01': _rate(_sum(gs, 'plan_turno_0_1'), n),
         'activaciones': _mean(gs, 'activaciones'),
         'frac_turnos_plan': _rate(_sum(gs, 'turnos_plan'), _sum(gs, 'turnos')),
         'pone_de_entrada': _rate(_sum(gs, 'pone_de_entrada'), n),
         'rol_conocido': _rate(_sum(gs, 'rol_conocido'), n),
         'fakeout_t1_al_que_pone_si_puede': _rate(sum(min(1, g.get('fakeout_t1_al_que_pone', 0)) for g in fo), len(fo)),
         'n_fo': len(fo),
         'mi_tw_partidas': _rate(sum(1 for g in gs if g.get('mi_tw')), n),
         'mi_tw_contra_partidas': _rate(sum(1 for g in gs if g.get('mi_tw_contra')), n),
         'staraptor_de_entrada': _rate(_sum(gs, 'staraptor_de_entrada'), n),
         'tw_igualado': _rate(_sum(gs, 'tw_igualado_turnos'), _sum(gs, 'turnos_plan')),
         'pone_ko': _rate(_sum(gs, 'pone_ko'), n), 'pone_ko_temprano': _rate(_sum(gs, 'pone_ko_temprano'), n),
         'debilitado': _rate(_sum(gs, 'debilitado_por_clima'), _sum(gs, 'ataques_con_clima')),
         'potenciado': _rate(_sum(gs, 'potenciado_por_clima'), _sum(gs, 'ataques_con_clima')),
         'win_si': {k: _split(gs, k) for k in ('plan_activado', 'pone_ko_temprano', 'mi_tw_contra', 'pone_de_entrada')}}
    for wk in ('lluvia', 'sol', 'arena', 'nieve'):
        sub = [g for g in gs if g.get('clima_' + wk)]
        s['clima_' + wk] = {'n': len(sub), 'win': _rate(_sum(sub, 'win'), len(sub)),
                            'debilitado': _rate(_sum(gs, f'debilitado_{wk}'), _sum(gs, f'ataques_con_{wk}'))}
    for ph in PHASES:
        att, act = _sum(gs, f'ataques_{ph}'), _sum(gs, f'acciones_{ph}')
        s[ph] = {'acciones': _mean(gs, f'acciones_{ph}'),
                 'pct_pone': _rate(_sum(gs, f'ataques_pone_{ph}'), att),
                 'pct_aprovecha': _rate(_sum(gs, f'ataques_aprovecha_{ph}'), att),
                 'pct_protect': _rate(_sum(gs, f'protect_{ph}'), act),
                 'pct_prioridad': _rate(_sum(gs, f'prioridad_{ph}'), act),
                 'cambios': _mean(gs, f'cambios_{ph}'),
                 'tw_propio': _mean(gs, f'tailwind_propio_uso_{ph}'),
                 'dano_pone': _mean(gs, f'dano_pone_{ph}'), 'dano_aprovecha': _mean(gs, f'dano_aprovecha_{ph}'),
                 'dano_otro': _mean(gs, f'dano_otro_{ph}'),
                 'ko_dado': _mean(gs, f'ko_dado_{ph}'), 'ko_recibido': _mean(gs, f'ko_recibido_{ph}'),
                 'paralisis': _mean(gs, f'paralisis_{ph}')}
    return s


def build(root: Path, cls: str, arms) -> Tuple[str, dict]:
    data = defaultdict(list)
    for arm in arms:
        for s in SEEDS:
            for g in load(root / 'replays' / f'replays_ppo_{arm}_s{s}_{cls}.jsonl', cls):
                data[(arm, g['rival'])].append(g)
    S = {k: summarize(v) for k, v in data.items()}
    order = sorted(S, key=lambda x: (x[1], list(arms).index(x[0])))
    f0 = lambda v: '—' if v != v else f'{v:.0f}'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:.1f}'  # noqa: E731
    f2 = lambda v: '—' if v != v else f'{v:.2f}'  # noqa: E731
    L = [f'# Conducta frente a {cls} por fase del plan rival (descriptivo)', '',
         f'Fuente: `{root.name}/replays`, clase {cls}, semillas {SEEDS}.', '', '## Resumen por partida', '',
         '| Brazo | Rival | n | Victoria | Turnos | Plan activado | Activo en t0–1 | Activaciones | % turnos con plan | '
         'Pone de entrada | KO al que pone | KO al que pone (t ≤ 2) | Hoja con rol |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k in order:
        s = S[k]
        L.append(f"| {k[0]} | {k[1]} | {s['n']} | {f0(s['win'])} % | {f1(s['turnos'])} | {f0(s['plan_activado'])} % | "
                 f"{f0(s['plan_t01'])} % | {f2(s['activaciones'])} | {f0(s['frac_turnos_plan'])} % | "
                 f"{f0(s['pone_de_entrada'])} % | {f0(s['pone_ko'])} % | {f0(s['pone_ko_temprano'])} % | "
                 f"{f0(s['rol_conocido'])} % |")
    if cls == 'tailwind':
        L += ['', '## Respuestas al tailwind rival', '',
              '| Brazo | Rival | Fake Out t1 al que pone (si puede) | Staraptor de entrada | Tailwind propio (partidas) | '
              'Tailwind propio con el rival activo | % turnos de TW rival con velocidades igualadas |',
              '|---|---|---|---|---|---|---|']
        for k in order:
            s = S[k]
            L.append(f"| {k[0]} | {k[1]} | {f0(s['fakeout_t1_al_que_pone_si_puede'])} % ({s['n_fo']}) | "
                     f"{f0(s['staraptor_de_entrada'])} % | {f0(s['mi_tw_partidas'])} % | {f0(s['mi_tw_contra_partidas'])} % | "
                     f"{f0(s['tw_igualado'])} % |")
    else:
        L += ['', '## Clima: tipo y movimientos propios afectados', '',
              '| Brazo | Rival | Lluvia (n, victoria) | Sol (n, victoria) | Arena (n, victoria) | Nieve (n, victoria) | '
              '% ataques debilitados (Fuego en lluvia / Agua en sol) | % debilitados en lluvia | % debilitados en sol | '
              '% potenciados |', '|---|---|---|---|---|---|---|---|---|---|']
        for k in order:
            s = S[k]
            cw = lambda w: f"{s['clima_' + w]['n']}, {f0(s['clima_' + w]['win'])} %"  # noqa: E731
            L.append(f"| {k[0]} | {k[1]} | {cw('lluvia')} | {cw('sol')} | {cw('arena')} | {cw('nieve')} | "
                     f"{f1(s['debilitado'])} % | {f1(s['clima_lluvia']['debilitado'])} % | "
                     f"{f1(s['clima_sol']['debilitado'])} % | {f1(s['potenciado'])} % |")
    L += ['', '## Por fase del plan rival', '',
          '| Brazo | Rival | Fase | Acciones / partida | % ataques al que pone | % ataques al que aprovecha | % Protect | '
          '% prioridad | Cambios / partida | Tailwind propio / partida | Daño al que pone | Daño al que aprovecha | '
          'Daño a otros | KO dados | KO recibidos | Parálisis |', '|' + '---|' * 16]
    for k in order:
        for ph in PHASES:
            p = S[k][ph]
            L.append(f"| {k[0]} | {k[1]} | {ph} | {f2(p['acciones'])} | {f0(p['pct_pone'])} % | {f0(p['pct_aprovecha'])} % | "
                     f"{f0(p['pct_protect'])} % | {f0(p['pct_prioridad'])} % | {f2(p['cambios'])} | {f2(p['tw_propio'])} | "
                     f"{f0(p['dano_pone'])} | {f0(p['dano_aprovecha'])} | {f0(p['dano_otro'])} | {f2(p['ko_dado'])} | "
                     f"{f2(p['ko_recibido'])} | {f2(p['paralisis'])} |")
    L += ['', '## Victoria según condición (asociación, no causa)', '',
          '| Brazo | Rival | Plan activado: sí / no | KO temprano al que pone: sí / no | TW propio contra el rival: sí / no | '
          'Pone de entrada: sí / no |', '|---|---|---|---|---|---|']
    for k in order:
        w = S[k]['win_si']
        cell = lambda t: f"{f0(t[0])} % ({t[1]}) / {f0(t[2])} % ({t[3]})"  # noqa: E731
        L.append(f"| {k[0]} | {k[1]} | {cell(w['plan_activado'])} | {cell(w['pone_ko_temprano'])} | "
                 f"{cell(w['mi_tw_contra'])} | {cell(w['pone_de_entrada'])} |")
    return '\n'.join(L) + '\n', {f'{a}|{f}': v for (a, f), v in S.items()}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root, cls = Path(argv[0]).expanduser(), argv[1]
    txt, res = build(root, cls, argv[2:] or ['C5', 'BC5', 'BC6T'])
    (root / f'plan_phase_{cls}.md').write_text(txt, encoding='utf-8')
    (root / f'plan_phase_{cls}.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                                 encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
