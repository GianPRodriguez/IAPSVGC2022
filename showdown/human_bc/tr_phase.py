"""Conducta frente a trick room por fase (descriptivo, previo a la opción D; sigue a A3 de §4.40).

Por partida de la clase ``trick_room`` (log de ``policy_diag --save-replays``):
- fases de nuestras acciones: ``antes`` (TR aún no activado), ``durante`` (TR activo, no su último turno), ``final``
  (último turno del TR, cuando termina) y ``despues`` (TR terminado);
- ataques de un objetivo al rival, cuántos al que pone el TR, daño al que lo pone / a los demás, Protect, prioridad;
- turno 1: si el que pone el TR sale de entrada, si le hacemos Fake Out, y si el TR se activa en el turno 1.
- v2 (06-12-2026, nota de §5.42): bloqueo de prioridad al empezar el turno 1 (Armor Tail / Queenly Majesty / Dazzling en
  el bando rival, o Psychic Terrain activo; la observación ya lo marca), ataques al que pone en el turno 1 (uno o los
  dos huecos), KO al que pone antes del TR, cambios voluntarios y turnos de TR "gastados" (Protect o cambio), todo
  separado por bloqueo.

``python -m showdown.human_bc.tr_phase <root> <brazo> [<brazo> ...]`` (lee ``<root>/replays``) → stdout / ``tr_phase.md``
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

from showdown.human_bc import bc6_ab as AB

PHASES = ('antes', 'durante', 'final', 'despues')
PRIORITY = {'grassyglide', 'extremespeed', 'fakeout', 'suckerpunch', 'aquajet', 'machpunch', 'bulletpunch',
            'iceshard', 'shadowsneak', 'quickattack', 'vacuumwave', 'firstimpression', 'jetpunch'}
SEEDS = (0, 1, 2)
FAKEOUT_USERS = ('raichu', 'rillaboom')
PRIORITY_USERS = ('rillaboom', 'arcaninehisui')
PRIORITY_BLOCK = {'armortail', 'queenlymajesty', 'dazzling'}  # = team_preview_obs._PRIORITY_BLOCK


def sheet_abilities(team_name: Optional[str]) -> Optional[Dict[str, str]]:
    """Habilidad (id) de cada especie (id) del equipo rival según la hoja; None si no se encuentra."""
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
    return {AB._id(m.species): AB._id(m.ability) for m in team.mons}


def game(rec: dict, setters: Set[str], abilities: Optional[Dict[str, str]] = None) -> Dict[str, float]:
    msgs = rec.get('msgs') or []
    me = str(rec.get('rol') or 'p1')
    foe = 'p2' if me == 'p1' else 'p1'
    nick: Dict[str, str] = {}
    hp: Dict[str, float] = {}
    turn, last_mover = 0, ''
    tr_start: List[int] = []
    tr_end: List[int] = []
    events = []  # (turno, tipo, datos)
    foe_active: Dict[str, str] = {}
    my_active: Dict[str, str] = {}
    lead: Set[str] = set()
    my_lead: Set[str] = set()
    brought: Set[str] = set()
    tr_mine: List[Set[str]] = []
    abil: Dict[str, str] = dict(abilities or {})
    psychic = False
    blocked_t1: Optional[bool] = None
    fainted_slots: Set[str] = set()
    setter_faint: List[int] = []

    def species(ident: str) -> str:
        key = str(ident).split(':', 1)
        name = key[1].strip() if len(key) > 1 else str(ident)
        return nick.get(f'{str(ident)[:2]}:{name}', AB._id(name))

    def is_setter(sp: str) -> bool:
        return any(AB._same(sp, s) for s in setters)

    for m in msgs:
        if len(m) < 2:
            continue
        k = m[1]
        if k == 'turn':
            if turn == 0:
                lead = set(foe_active.values())
                my_lead = set(my_active.values())
                blocked_t1 = psychic or any(abil.get(sp, '') in PRIORITY_BLOCK
                                            or any(AB._same(sp, a) and v in PRIORITY_BLOCK for a, v in abil.items())
                                            for sp in foe_active.values())
            if tr_start and (len(tr_end) < len(tr_start)):
                tr_mine.append(set(my_active.values()))
            turn = int(m[2]) if len(m) > 2 and str(m[2]).isdigit() else turn + 1
            continue
        if len(m) < 3:
            continue
        side = str(m[2])[:2]
        if k in ('switch', 'drag', 'replace') and len(m) > 3:
            sp = AB._id(str(m[3]).split(',')[0])
            nick[f"{side}:{str(m[2]).split(':', 1)[-1].strip()}"] = sp
            if side == me:
                slot = str(m[2])[:3]
                if turn > 0 and k == 'switch':
                    if slot in fainted_slots:
                        fainted_slots.discard(slot)
                    else:
                        events.append((turn, 'cambio', {}))
                my_active[slot] = sp
                brought.add(sp)
            if side == foe:
                foe_active[str(m[2])[:3]] = sp
                v = AB._hp(m[4]) if len(m) > 4 else None
                if v is not None:
                    hp[sp] = v
        elif k == 'move' and len(m) > 3:
            last_mover = side
            if side != me or any(str(x).startswith('[from]') for x in m[4:]):
                continue
            mid = AB._id(m[3])
            tgt = str(m[4]) if len(m) > 4 else ''
            spread = any('[spread]' in str(x) for x in m[4:])
            events.append((turn, 'move', {'mid': mid, 'foe_tgt': tgt.startswith(foe) and not spread,
                                          'setter': tgt.startswith(foe) and is_setter(species(tgt))}))
        elif k == '-fieldstart' and 'psychicterrain' in AB._id(m[2]):
            psychic = True
        elif k == '-fieldend' and 'psychicterrain' in AB._id(m[2]):
            psychic = False
        elif k == '-ability' and side == foe and len(m) > 3:
            abil[species(m[2])] = AB._id(m[3])
        elif k == 'faint':
            if side == me:
                fainted_slots.add(str(m[2])[:3])
            elif side == foe and is_setter(species(m[2])):
                setter_faint.append(turn)
        elif k == '-fieldstart' and 'trickroom' in AB._id(m[2]):
            tr_start.append(turn)
        elif k == '-fieldend' and 'trickroom' in AB._id(m[2]):
            tr_end.append(turn)
        elif k == '-damage' and side == foe and len(m) > 3:
            sp = species(m[2])
            v = AB._hp(m[3])
            if v is None:
                continue
            prev = hp.get(sp, 100.0)
            hp[sp] = v
            if last_mover == me and not any(str(x).startswith('[from]') for x in m[4:]):
                events.append((turn, 'dmg', {'d': max(0.0, prev - v), 'setter': is_setter(sp)}))
        elif k in ('-heal', '-sethp') and side == foe and len(m) > 3:
            v = AB._hp(m[3])
            if v is not None:
                hp[species(m[2])] = v

    def phase(t: int) -> str:
        for i, ts in enumerate(tr_start):
            te = tr_end[i] if i < len(tr_end) else None
            if t > ts and (te is None or t <= te):
                return 'final' if te is not None and t == te else 'durante'
        if not tr_start or t <= tr_start[0]:
            return 'antes'
        return 'despues'

    out = Counter()
    out['tr_activado'] = int(bool(tr_start))
    out['tr_turno1'] = int(bool(tr_start) and tr_start[0] == 1)
    out['setter_de_entrada'] = int(any(is_setter(s) for s in lead))
    out['fakeout_de_entrada'] = int(any(AB._same(s, x) for s in my_lead for x in FAKEOUT_USERS))
    out['lideres'] = '+'.join(sorted(my_lead))
    for sp in brought:
        out[f'trae_{sp}'] = 1
    out['turnos_tr_con_prioridad'] = sum(1 for a in tr_mine if any(AB._same(s, x) for s in a for x in PRIORITY_USERS))
    out['turnos_tr'] = len(tr_mine)
    out['bloqueo_t1'] = int(bool(blocked_t1))
    out['pone_ko_antes_tr'] = int(any(not tr_start or t <= tr_start[0] for t in setter_faint))
    out['pone_ko_t1'] = int(1 in setter_faint)
    for t, kind, d in events:
        ph = phase(t)
        if kind == 'cambio':
            out[f'cambios_{ph}'] += 1
            continue
        if kind == 'move':
            if t == 1 and d['setter'] and d['foe_tgt'] and d['mid'] not in AB.PROTECT:
                out['ataques_t1_al_que_pone'] += 1
            mid = d['mid']
            out[f'acciones_{ph}'] += 1
            out[f'protect_{ph}'] += int(mid in AB.PROTECT)
            out[f'prioridad_{ph}'] += int(mid in PRIORITY and mid != 'fakeout')
            if d['foe_tgt'] and mid not in AB.PROTECT:
                out[f'ataques_{ph}'] += 1
                out[f'ataques_al_que_pone_{ph}'] += int(d['setter'])
            if t == 1 and mid == 'fakeout':
                out['fakeout_t1'] += 1
                out['fakeout_t1_al_que_pone'] += int(d['setter'])
        else:
            out[f"dano_{'al_que_pone' if d['setter'] else 'a_los_demas'}_{ph}"] += d['d']
    out['fakeout_t1_al_que_pone'] = min(1, out['fakeout_t1_al_que_pone'])
    out['doble_al_que_pone_t1'] = int(out['ataques_t1_al_que_pone'] >= 2)
    out['win'] = int(rec.get('res') == 'win')
    return dict(out)


def load(path: Path) -> List[dict]:
    out, cache, acache = [], {}, {}
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except OSError:
        return out
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        team = rec.get('equipo')
        if team not in cache:
            cache[team] = AB.sheet_setters(team, 'trick_room')
        setters = cache[team] if cache[team] is not None else AB._log_setters(rec, 'trick_room')
        if team not in acache:
            acache[team] = sheet_abilities(team)
        out.append(dict(game(rec, setters, acache[team]), rival=str(rec.get('rival'))))
    return out


def _mean(gs, k) -> float:
    return sum(g.get(k, 0) for g in gs) / len(gs) if gs else float('nan')


def _rate(num, den) -> float:
    return 100.0 * num / den if den else float('nan')


def summarize(games: List[dict]) -> dict:
    n = len(games)
    lead = [g for g in games if g.get('setter_de_entrada')]
    fo = [g for g in lead if g.get('fakeout_t1_al_que_pone')]
    nofo = [g for g in lead if not g.get('fakeout_t1_al_que_pone')]
    s = {'n': n, 'win': _rate(sum(g['win'] for g in games), n),
         'tr_activado': _rate(sum(g.get('tr_activado', 0) for g in games), n),
         'tr_turno1': _rate(sum(g.get('tr_turno1', 0) for g in games), n),
         'setter_de_entrada': _rate(len(lead), n),
         'fakeout_t1': _rate(sum(min(1, g.get('fakeout_t1', 0)) for g in games), n),
         'fakeout_t1_al_que_pone_si_entra': _rate(len(fo), len(lead)),
         'tr_t1_con_fakeout': _rate(sum(g.get('tr_turno1', 0) for g in fo), len(fo)),
         'tr_t1_sin_fakeout': _rate(sum(g.get('tr_turno1', 0) for g in nofo), len(nofo)),
         'win_con_fakeout': _rate(sum(g['win'] for g in fo), len(fo)),
         'win_sin_fakeout': _rate(sum(g['win'] for g in nofo), len(nofo)), 'n_fo': len(fo), 'n_nofo': len(nofo)}
    fo_av = [g for g in lead if g.get('fakeout_de_entrada')]
    s['fakeout_de_entrada'] = _rate(sum(g.get('fakeout_de_entrada', 0) for g in games), n)
    s['fakeout_al_que_pone_si_puede'] = _rate(sum(g.get('fakeout_t1_al_que_pone', 0) for g in fo_av), len(fo_av))
    s['fakeout_t1_si_puede'] = _rate(sum(min(1, g.get('fakeout_t1', 0)) for g in fo_av), len(fo_av))
    s['n_puede'] = len(fo_av)
    s['tr_con_prioridad_en_campo'] = _rate(sum(g.get('turnos_tr_con_prioridad', 0) for g in games),
                                           sum(g.get('turnos_tr', 0) for g in games))
    s['lideres'] = Counter(g.get('lideres', '') for g in games).most_common(4)
    s['trae'] = {k[5:]: _rate(sum(g.get(k, 0) for g in games), n)
                 for k in sorted({k for g in games for k in g if k.startswith('trae_')})}
    s.update(blocker_summary(games))
    for ph in PHASES:
        att = sum(g.get(f'ataques_{ph}', 0) for g in games)
        act = sum(g.get(f'acciones_{ph}', 0) for g in games)
        s[ph] = {'acciones_por_partida': _mean(games, f'acciones_{ph}'),
                 'pct_ataques_al_que_pone': _rate(sum(g.get(f'ataques_al_que_pone_{ph}', 0) for g in games), att),
                 'pct_protect': _rate(sum(g.get(f'protect_{ph}', 0) for g in games), act),
                 'pct_prioridad': _rate(sum(g.get(f'prioridad_{ph}', 0) for g in games), act),
                 'dano_al_que_pone': _mean(games, f'dano_al_que_pone_{ph}'),
                 'dano_a_los_demas': _mean(games, f'dano_a_los_demas_{ph}'),
                 'cambios_por_partida': _mean(games, f'cambios_{ph}'),
                 'pct_gasta': _rate(sum(g.get(f'protect_{ph}', 0) + g.get(f'cambios_{ph}', 0) for g in games),
                                    act + sum(g.get(f'cambios_{ph}', 0) for g in games))}
    return s


def blocker_summary(games: List[dict]) -> dict:
    """v2: medidas del turno 1 separadas por bloqueo de prioridad (con / sin)."""
    out = {'bloqueo_t1': _rate(sum(g.get('bloqueo_t1', 0) for g in games), len(games))}
    for tag, sub in (('con', [g for g in games if g.get('bloqueo_t1')]), ('sin', [g for g in games if not g.get('bloqueo_t1')])):
        lead = [g for g in sub if g.get('setter_de_entrada')]
        fo_av = [g for g in lead if g.get('fakeout_de_entrada')]
        out[f'bloqueo_{tag}'] = {
            'n': len(sub), 'win': _rate(sum(g['win'] for g in sub), len(sub)),
            'tr_activado': _rate(sum(g.get('tr_activado', 0) for g in sub), len(sub)),
            'tr_turno1': _rate(sum(g.get('tr_turno1', 0) for g in sub), len(sub)),
            'n_puede': len(fo_av),
            'fakeout_al_que_pone_si_puede': _rate(sum(g.get('fakeout_t1_al_que_pone', 0) for g in fo_av), len(fo_av)),
            'fakeout_t1_si_puede': _rate(sum(min(1, g.get('fakeout_t1', 0)) for g in fo_av), len(fo_av)),
            'n_entra': len(lead),
            'ataca_al_que_pone_t1': _rate(sum(1 for g in lead if g.get('ataques_t1_al_que_pone')), len(lead)),
            'doble_al_que_pone_t1': _rate(sum(g.get('doble_al_que_pone_t1', 0) for g in lead), len(lead)),
            'pone_ko_t1': _rate(sum(g.get('pone_ko_t1', 0) for g in lead), len(lead)),
            'pone_ko_antes_tr': _rate(sum(g.get('pone_ko_antes_tr', 0) for g in lead), len(lead)),
            'win_si_ko_antes_tr': _rate(sum(g['win'] for g in lead if g.get('pone_ko_antes_tr')),
                                        sum(1 for g in lead if g.get('pone_ko_antes_tr'))),
            'win_si_no_ko': _rate(sum(g['win'] for g in lead if not g.get('pone_ko_antes_tr')),
                                  sum(1 for g in lead if not g.get('pone_ko_antes_tr')))}
    return out


def build(root: Path, arms, seeds=SEEDS) -> str:
    data = defaultdict(list)
    for arm in arms:
        for s in seeds:
            for g in load(root / 'replays' / f'replays_ppo_{arm}_s{s}_trick_room.jsonl'):
                data[(arm, g['rival'])].append(g)
    f1 = lambda v: '—' if v != v else f'{v:.0f}'  # noqa: E731
    L = ['# Conducta frente a trick room por fase (descriptivo)', '', f'Fuente: `{root.name}/replays`, clase trick_room.',
         '', '## Turno 1', '',
         '| Brazo | Rival | n | Victoria | TR activado | TR en turno 1 | Pone TR de entrada | Fake Out t1 (algún objetivo) | '
         'Fake Out t1 al que pone (si entra) | TR t1 con / sin ese Fake Out | Victoria con / sin |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    S = {k: summarize(v) for k, v in data.items()}
    for (arm, foe), s in sorted(S.items(), key=lambda x: (x[0][1], arms.index(x[0][0]))):
        L.append(f"| {arm} | {foe} | {s['n']} | {f1(s['win'])} % | {f1(s['tr_activado'])} % | {f1(s['tr_turno1'])} % | "
                 f"{f1(s['setter_de_entrada'])} % | {f1(s['fakeout_t1'])} % | {f1(s['fakeout_t1_al_que_pone_si_entra'])} % "
                 f"({s['n_fo']}) | {f1(s['tr_t1_con_fakeout'])} / {f1(s['tr_t1_sin_fakeout'])} % | "
                 f"{f1(s['win_con_fakeout'])} / {f1(s['win_sin_fakeout'])} % |")
    L += ['', '## Oportunidad: Fake Out y prioridad', '',
          '| Brazo | Rival | Raichu o Rillaboom de entrada | Fake Out t1 si puede (algún objetivo / al que pone) | '
          'Turnos de TR con Rillaboom o Arcanine en campo | Líderes más usados |', '|---|---|---|---|---|---|']
    for (arm, foe), s in sorted(S.items(), key=lambda x: (x[0][1], arms.index(x[0][0]))):
        L.append(f"| {arm} | {foe} | {f1(s['fakeout_de_entrada'])} % | {f1(s['fakeout_t1_si_puede'])} / "
                 f"{f1(s['fakeout_al_que_pone_si_puede'])} % ({s['n_puede']}) | {f1(s['tr_con_prioridad_en_campo'])} % | "
                 + ', '.join(f'{k} ({v})' for k, v in s['lideres']) + ' |')
    L += ['', 'Traídos (% de partidas): ' + '; '.join(
        f"{arm}/{foe}: " + ', '.join(f'{k} {f1(v)}' for k, v in s['trae'].items()) for (arm, foe), s in S.items())]
    L += ['', '## v2: turno 1 según el bloqueo de prioridad (Armor Tail / Queenly Majesty / Dazzling / Psychic Terrain)', '',
          '| Brazo | Rival | Bloqueo | n | Victoria | TR activado | TR en t1 | Fake Out t1 si puede (algún objetivo / al que pone) | '
          'Ataca al que pone en t1 (si entra) | Los dos huecos al que pone | KO al que pone en t1 / antes del TR | '
          'Victoria con / sin ese KO |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for (arm, foe), s in sorted(S.items(), key=lambda x: (x[0][1], arms.index(x[0][0]))):
        for tag in ('con', 'sin'):
            b = s[f'bloqueo_{tag}']
            L.append(f"| {arm} | {foe} | {tag} | {b['n']} | {f1(b['win'])} % | {f1(b['tr_activado'])} % | "
                     f"{f1(b['tr_turno1'])} % | {f1(b['fakeout_t1_si_puede'])} / {f1(b['fakeout_al_que_pone_si_puede'])} % "
                     f"({b['n_puede']}) | {f1(b['ataca_al_que_pone_t1'])} % ({b['n_entra']}) | "
                     f"{f1(b['doble_al_que_pone_t1'])} % | {f1(b['pone_ko_t1'])} / {f1(b['pone_ko_antes_tr'])} % | "
                     f"{f1(b['win_si_ko_antes_tr'])} / {f1(b['win_si_no_ko'])} % |")
    L += ['', '## Por fase del TR', '',
          '| Brazo | Rival | Fase | Acciones / partida | % ataques al que pone | % Protect | % prioridad | '
          'Daño al que pone / partida | Daño a los demás / partida | Cambios / partida | % gasta turno (Protect o cambio) |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for (arm, foe), s in sorted(S.items(), key=lambda x: (x[0][1], arms.index(x[0][0]))):
        for ph in PHASES:
            p = s[ph]
            L.append(f"| {arm} | {foe} | {ph} | {p['acciones_por_partida']:.2f} | {f1(p['pct_ataques_al_que_pone'])} % | "
                     f"{f1(p['pct_protect'])} % | {f1(p['pct_prioridad'])} % | {p['dano_al_que_pone']:.0f} | "
                     f"{p['dano_a_los_demas']:.0f} | {p['cambios_por_partida']:.2f} | {f1(p['pct_gasta'])} % |")
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    seeds = SEEDS
    if '--seeds' in argv:
        i = argv.index('--seeds')
        seeds = tuple(int(x) for x in argv[i + 1].split(','))
        del argv[i:i + 2]
    out = 'tr_phase.md'
    if '--out' in argv:
        i = argv.index('--out')
        out = argv[i + 1]
        del argv[i:i + 2]
    txt = build(root, argv[1:] or ['C5', 'BC5', 'BC6T'], seeds)
    (root / out).write_text(txt, encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
