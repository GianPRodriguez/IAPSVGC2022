"""Informe de la etapa E / F en Reg M-D (protocolo §4.53): F (PPO, equipo B) y E (DDQN, equipo A), por arquetipo.

Archivos (``<root>/diag``): ``<prefijo>_<fam>_<brazo>_s<k>[_<clase>].json``; replays en ``<root>/replays`` como
``replays_<prefijo>_<fam>_<brazo>_s<k>_<clase>.jsonl``.

- prefijos: ``n2amd`` (``eval_md``, por clase), ``n2a`` (100 ``eval``, por clase), ``n2b`` (``eval``, heurísticas),
  ``n2c`` (series), ``descmd`` (clases sin regla, ``eval_md``);
- comparaciones de agentes completos (equipo, vista previa y combate): ``ppo`` (``BCMD`` → ``Fmd``) y ``ddqn``
  (``L4`` → ``Emd``). Brazo extra ``<anterior>eq``: el combate anterior con el equipo y la vista previa nuevos, sin
  reentrenar (solo ``n2amd``; mide cuánto aporta el entrenamiento).

Reglas: R-FM1 / R-EM1 = mejora en ``n2amd`` (McNemar de un lado, Holm m = 2); R-FM2 / R-EM2 = sin retroceso en ``n2a``
y ``n2b`` (cota > −1,5).

``python -m showdown.human_bc.ef_report <root>``                → ``ef.md`` / ``ef.json`` (informe completo)
``python -m showdown.human_bc.ef_report <root> --pick <dir> <fam> <pv1|pv1,pv2>`` → vista previa y semilla elegidas por
``val`` (archivos ``ev_<fam>_<pv>_s<k>.json``)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import level2_report as L2
from showdown.human_bc import plan_phase as PP
from showdown.human_bc import tr_phase as TP
from showdown.human_bc.bc11_report import holm
from showdown.human_bc.bc12_diag import lineup, pct
from showdown.human_bc.level2_report import MARGIN, NI_FOES, mcnemar_better, paired_lower

UNSEEN = ('mcts_h', 'human_bc')
CLASSES = ('clima', 'trick_room', 'tailwind')
EXTRA = ('sin plan', 'terreno')
ALL_CLASSES = CLASSES + EXTRA
HEUR = ('greedy_solo', 'greedy_joint', 'expectimax_bayesian')
L3 = 'greedy_joint_arq3'
STRONG = ('greedy_joint_arq3', 'greedy_joint_arq4', 'expectimax_bayesian')
BLOCKS = {  # comparación: (título, brazo anterior, brazo nuevo, semillas, prefijo de regla)
    'ppo': ('F (PPO, equipo B)', 'BCMD', 'Fmd', (0, 1, 2), 'FM'),
    'ddqn': ('E (DDQN, equipo A)', 'L4', 'Emd', (0, 1, 2), 'EM'),
}
NAN = float('nan')
BINS = 5


def slug(cls: str) -> str:
    return cls.replace(' ', '_')


def _file(prefix: str, fam: str, arm: str, s, cls: str = '') -> str:
    return f'{prefix}_{fam}_{arm}_s{s}' + (f'_{slug(cls)}' if cls else '')


def records(diag: Path, prefix: str, fam: str, arm: str, s, cls: str = '') -> Dict[Tuple[str, int], dict]:
    d = L2._load(diag / (_file(prefix, fam, arm, s, cls) + '.json')) or {}
    return {(str(g.get('rival')), int(g.get('g', -1))): g for g in d.get('partidas') or []}


def rec_pairs(diag: Path, prefix: str, fam: str, foes=UNSEEN, classes: Sequence[str] = CLASSES, seeds=None,
              old: str = '') -> List[tuple]:
    """[(registro anterior, registro nuevo, semilla, clase)] de las mismas partidas (``old``: otro brazo anterior)."""
    _t, a, b, all_seeds, _r = BLOCKS[fam]
    a = old or a
    out = []
    for s in (all_seeds if seeds is None else seeds):
        for c in classes:
            ga, gb = records(diag, prefix, fam, a, s, c), records(diag, prefix, fam, b, s, c)
            out += [(ga[k], gb[k], s, c) for k in sorted(set(ga) & set(gb), key=str) if k[0] in foes]
    return out


def wins(pairs) -> List[Tuple[int, int]]:
    return [(int(p[0].get('res') == 'win'), int(p[1].get('res') == 'win')) for p in pairs]


def series_pairs(diag: Path, fam: str) -> List[Tuple[int, int]]:
    _t, a, b, seeds, _r = BLOCKS[fam]
    out = []
    for s in seeds:
        for c in CLASSES:
            ga, gb = (L2.series(L2._load(diag / (_file('n2c', fam, x, s, c) + '.json'))) for x in (a, b))
            out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str)]
    return out


def _test(pr) -> dict:
    m = mcnemar_better(pr)
    return {**m, 'efecto': AB.boot_effect(pr)[0]}


def _bound(pr) -> dict:
    lo = paired_lower(pr)
    return {**lo, 'cumple': bool(lo['pares'] and lo['cota'] > MARGIN)}


def rules(diag: Path, fam: str) -> dict:
    """Reglas de una comparación; ``r1`` lleva p sin corregir (Holm se aplica en ``build`` para E y F)."""
    r1 = _test(wins(rec_pairs(diag, 'n2amd', fam)))
    a = _bound(wins(rec_pairs(diag, 'n2a', fam)))
    b = _bound(wins(rec_pairs(diag, 'n2b', fam, NI_FOES, ('',))))
    return {'r1': r1, 'r2': {'N2a': a, 'N2b': b, 'cumple': bool(a['cumple'] and b['cumple'])}}


# --------------------------------------------------------------------------- #
# Cortes por arquetipo
# --------------------------------------------------------------------------- #

def cell(pr) -> dict:
    w = wins(pr)
    return {'n': len(w), 'antes': pct(sum(x for x, _ in w), len(w)), 'nuevo': pct(sum(y for _, y in w), len(w)),
            'efecto': AB.boot_effect(w)[0]}


def by_archetype(diag: Path, fam: str) -> dict:
    seeds = BLOCKS[fam][3]
    out: dict = {}
    for prefix, classes in (('n2amd', CLASSES), ('n2a', CLASSES), ('descmd', EXTRA)):
        for c in classes:
            pr = rec_pairs(diag, prefix, fam, classes=(c,))
            if not pr:
                continue
            out[f'{prefix}|{c}'] = {
                **cell(pr),
                'por_rival': {f: cell([p for p in pr if p[0].get('rival') == f]) for f in UNSEEN},
                'por_semilla': {str(s): cell([p for p in pr if p[2] == s]) for s in seeds}}
    nb = rec_pairs(diag, 'n2b', fam, NI_FOES, ('',))
    for c in ALL_CLASSES:  # n2b sortea el equipo rival: la clase sale del registro de la partida
        pr = [p for p in nb if p[0].get('clase_equipo') == c]
        if pr:
            out[f'n2b|{c}'] = {**cell(pr), 'por_rival': {f: cell([p for p in pr if p[0].get('rival') == f]) for f in NI_FOES}}
    return out


def by_team(diag: Path, fam: str) -> List[dict]:
    """Victoria por equipo rival (n2amd, n2a y descmd), de peor a mejor con el brazo nuevo."""
    acc = defaultdict(list)
    for prefix, classes in (('n2amd', CLASSES), ('n2a', CLASSES), ('descmd', EXTRA)):
        for p in rec_pairs(diag, prefix, fam, classes=classes):
            acc[(prefix, p[3], str(p[0].get('equipo')))].append(p)
    rows = [{'grupo': k[0], 'clase': k[1], 'equipo': k[2], 'n': len(v),
             'antes': pct(sum(w[0] for w in wins(v)), len(v)), 'nuevo': pct(sum(w[1] for w in wins(v)), len(v))}
            for k, v in acc.items()]
    return sorted(rows, key=lambda r: (r['nuevo'], r['equipo']))


def by_own_class(diag: Path, fam: str) -> dict:
    """Pool de equipos propios (§4.54): victoria del brazo nuevo por clase propia × clase rival (todas las evaluaciones
    pareadas con clase). Clave ``propia|rival`` → {n, victoria}; ``propia|*`` = total de la clase propia."""
    acc = defaultdict(list)
    for prefix, classes in (('n2amd', CLASSES), ('n2a', CLASSES), ('descmd', EXTRA)):
        for p in rec_pairs(diag, prefix, fam, classes=classes):
            own = p[1].get('clase_propia')
            if own:
                win = int(p[1].get('res') == 'win')
                acc[(own, p[3])].append(win)
                acc[(own, '*')].append(win)
    return {f'{o}|{c}': {'n': len(v), 'victoria': pct(sum(v), len(v))} for (o, c), v in sorted(acc.items())}


def species_of(team: str) -> str:
    try:
        from showdown.rl.vec_env import team_by_key
        return ', '.join(str(m.species) for m in team_by_key(team).mons)
    except Exception:  # noqa: BLE001 - informe sin el pool a mano
        return '?'


def habits(diag: Path, fam: str) -> dict:
    """% de decisiones por clase (Protect, cambio voluntario, Mega) de cada brazo; turnos por partida."""
    _t, a, b, seeds, _r = BLOCKS[fam]
    out = {}
    for prefix, classes in (('n2amd', CLASSES), ('n2a', CLASSES), ('descmd', EXTRA)):
        for c in classes:
            for arm in (a, b):
                tot, turns, n = Counter(), 0, 0
                for s in seeds:
                    d = L2._load(diag / (_file(prefix, fam, arm, s, c) + '.json')) or {}
                    tot.update({k: int(v) for k, v in (d.get('total') or {}).items()})
                    for g in d.get('partidas') or []:
                        turns, n = turns + int(g.get('turnos') or 0), n + 1
                dec = tot.get('decisiones', 0)
                if dec:
                    out[f'{prefix}|{c}|{arm}'] = {
                        'protect': pct(tot['protect'], dec), 'cambio': pct(tot['cambio_voluntario'], dec),
                        'ataque_un_rival': pct(tot['ataque_rival'], dec), 'area': pct(tot['area_rivales'] + tot['area_con_aliado'], dec),
                        'mega_por_partida': tot['mega'] / n if n else NAN, 'turnos': turns / n if n else NAN}
    return out


def _replays(root: Path, prefix: str, fam: str, arm: str, s, c: str) -> Path:
    return root / 'replays' / f'replays_{_file(prefix, fam, arm, s, c)}.jsonl'


def lineups(root: Path, fam: str) -> dict:
    """Pokémon propios traídos y de entrada por clase, y % de partidas con otra formación."""
    _t, a, b, seeds, _r = BLOCKS[fam]
    out = {}
    for prefix, classes in (('n2amd', CLASSES), ('n2a', CLASSES), ('descmd', EXTRA)):
        for c in classes:
            for arm in (a, b):
                br, lead, n = Counter(), Counter(), 0
                for s in seeds:
                    try:
                        lines = _replays(root, prefix, fam, arm, s, c).read_text(encoding='utf-8').splitlines()
                    except OSError:
                        continue
                    for ln in lines:
                        try:
                            ld, tr = lineup(json.loads(ln))
                        except ValueError:
                            continue
                        br.update(tr)
                        lead.update(['+'.join(ld)])
                        n += 1
                if n:
                    out[f'{prefix}|{c}|{arm}'] = {'n': n, 'trae': {k: pct(v, n) for k, v in br.most_common(8)},
                                                  'entrada': {k: pct(v, n) for k, v in lead.most_common(3)}}
            pr = [p for p in rec_pairs(root / 'diag', prefix, fam, classes=(c,))]
            if pr:
                d = sum(str(p[0].get('formacion')) != str(p[1].get('formacion')) for p in pr)
                out[f'{prefix}|{c}|otra_formacion'] = pct(d, len(pr))
    return out


def mechanism(root: Path, fam: str) -> dict:
    """Plan rival por clase (``plan_phase`` / ``tr_phase``), por brazo, rival y grupo."""
    _t, a, b, seeds, _r = BLOCKS[fam]
    out = {}
    for prefix in ('n2amd', 'n2a'):
        for c in CLASSES:
            for arm in (a, b):
                games = []
                for s in seeds:
                    p = _replays(root, prefix, fam, arm, s, c)
                    games += TP.load(p) if c == 'trick_room' else PP.load(p, c)
                for foe in UNSEEN:
                    gs = [g for g in games if g['rival'] == foe]
                    if not gs:
                        continue
                    key = 'tr_activado' if c == 'trick_room' else 'plan_activado'
                    on, off = [g for g in gs if g.get(key)], [g for g in gs if not g.get(key)]
                    sm = TP.summarize(gs) if c == 'trick_room' else PP.summarize(gs)
                    out[f'{prefix}|{c}|{arm}|{foe}'] = {
                        'n': len(gs), 'win': sm['win'], 'plan_activado': sm[key],
                        'win_con_plan': pct(sum(g['win'] for g in on), len(on)),
                        'win_sin_plan': pct(sum(g['win'] for g in off), len(off)),
                        'fakeout_al_que_pone': sm.get('fakeout_al_que_pone_si_puede', sm.get('fakeout_t1_al_que_pone_si_puede', NAN)),
                        'ko_al_que_pone': sm['bloqueo_sin']['pone_ko_antes_tr'] if c == 'trick_room' else sm['pone_ko_temprano'],
                        'protect_con_plan': sm['durante']['pct_protect'], 'detalle': sm}
    return out


# --------------------------------------------------------------------------- #
# Curvas de entrenamiento (RL_EPISODE_LOG / PREVIEW_EPISODE_LOG)
# --------------------------------------------------------------------------- #

def episodes(root: Path, name: str) -> List[dict]:
    out = []
    for p in sorted((root / 'episodios').glob(f'{name}.*.jsonl')):
        for ln in p.read_text(encoding='utf-8').splitlines():
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
    return sorted(out, key=lambda r: r.get('t', 0.0))


def _ep_win(r: dict):
    v = r.get('resultado', r.get('premio'))
    return None if v is None or r.get('trunc') == 'crash' else int(float(v) > 0)


def curve(eps: List[dict], key: str) -> Dict[str, List[Tuple[int, float]]]:
    """{valor de ``key``: [(n, % victoria)] en ``BINS`` tramos iguales del entrenamiento}."""
    out: Dict[str, List[Tuple[int, float]]] = {}
    n = len(eps)
    if not n:
        return out
    acc = defaultdict(lambda: [[0, 0] for _ in range(BINS)])
    for i, r in enumerate(eps):
        w = _ep_win(r)
        if w is None:
            continue
        t = acc[str(r.get(key))][min(BINS - 1, i * BINS // n)]
        t[0] += 1
        t[1] += w
    return {k: [(x[0], pct(x[1], x[0])) for x in v] for k, v in sorted(acc.items())}


def learning(root: Path) -> dict:
    out = {}
    runs = [(f'preview_{fam}_{pv}', 'pv') for fam in ('ppo', 'ddqn') for pv in ('pv1', 'pv2')] + \
           [(f'{fam}_{arm}_s{s}', fam) for fam, arm in (('ppo', 'Fmd'), ('ddqn', 'Emd')) for s in (0, 1, 2)]
    for name, kind in runs:
        eps = episodes(root, name)
        train = [r for r in eps if (r.get('formacion') is not None if kind == 'pv' else r.get('grupo') == 'entrenamiento')]
        if not train:
            continue
        d = {'partidas': len(train), 'por_regulacion': curve(train, 'regulacion_equipo')}
        if kind == 'pv':
            d['por_clase'] = curve(train, 'clase_equipo')
        else:
            d['por_rival'] = curve(train, 'rival')
            d['por_clase_fuertes'] = curve([r for r in train if r.get('rival') in STRONG], 'clase_equipo')
            d['por_clase_bc'] = curve([r for r in train if r.get('rival') == 'human_bc'], 'clase_equipo')
        if any(r.get('clase_propia') for r in train):  # pool de equipos propios (§4.54)
            d['por_clase_propia'] = curve(train, 'clase_propia')
        out[name] = d
    return out


# --------------------------------------------------------------------------- #
# Elección de semilla por val
# --------------------------------------------------------------------------- #

def pick(val: Path, fam: str, pvs: Sequence[str], seeds: Sequence[int] = (0, 1, 2)) -> dict:
    """Vista previa y semilla por ``val``: media de las 3 heurísticas; desempate por el nivel 3 (criterio de §5.26).

    La vista previa se elige con la media de las 3 semillas (empate: la primera de la lista); la semilla, dentro de ella.
    """
    rows: Dict[str, dict] = {}
    for pv in pvs:
        rows[pv] = {}
        for k in seeds:
            res = (L2._load(val / f'ev_{fam}_{pv}_s{k}.json') or {}).get('resultados') or {}

            def rate(foes):
                rs = [res.get(f) for f in foes]
                if not all(rs):
                    raise SystemExit(f'ERROR: falta la evaluación en val de {fam} {pv} s{k}')
                return 100.0 * sum(r.get('win', 0) for r in rs) / max(1, sum(sum(r.values()) for r in rs))
            rows[pv][k] = {'heur': rate(HEUR), 'l3': rate((L3,))}
    mean = lambda pv, m: sum(r[m] for r in rows[pv].values()) / len(seeds)  # noqa: E731
    pv = max(pvs, key=lambda p: (mean(p, 'heur'), mean(p, 'l3'), -list(pvs).index(p)))
    k = max(seeds, key=lambda x: (rows[pv][x]['heur'], rows[pv][x]['l3'], -x))
    return {'vista_previa': pv, 'semilla': k, 'val': rows}


# --------------------------------------------------------------------------- #
# Informe
# --------------------------------------------------------------------------- #

pc = lambda v: '—' if v is None or v != v else f'{v:.1f} %'  # noqa: E731
f1 = lambda v: '—' if v is None or v != v else f'{v:+.1f}'  # noqa: E731
mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
ci = lambda e: f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]"  # noqa: E731
GROUP = {'n2amd': 'eval_md', 'n2a': 'eval (M-C)', 'descmd': 'eval_md', 'n2b': 'eval (heurísticas)'}


def _rules_md(fam: str, r: dict) -> List[str]:
    title, a, b, _s, tag = BLOCKS[fam]
    r1, r2 = r['r1'], r['r2']
    rows = [f'| Regla | Pares | {a} | {b} | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
            f"| **R-{tag}1: mejora en `eval_md`** | {r1['pares']} | {pc(r1['wr_c5'])} | {pc(r1['wr_bc5'])} | {ci(r1['efecto'])} | "
            f"b/c = {r1['b']}/{r1['c']}, p = {r1['p']:.4f} | {mk(r1['cumple'])} |"]
    for lab, m in (('N2a', r2['N2a']), ('N2b', r2['N2b'])):
        rows.append(f"| **R-{tag}2: {lab} en `eval` sin retroceso** | {m['pares']} | {pc(m.get('wr_c5', NAN))} | "
                    f"{pc(m.get('wr_bc5', NAN))} | {f1(m['diff'])} | cota {f1(m['cota'])} > −1,5 | {mk(m['cumple'])} |")
    return rows + ['', f"**{title}: {'cumple' if r['adoptar'] else 'no cumple'} las reglas de adopción de §4.53** (en el corte §4.54 son solo análisis).", '']


def _curve_md(name: str, d: dict) -> List[str]:
    L = [f"**`{name}`** ({d['partidas']} partidas)", '',
         '| Corte | Valor | ' + ' | '.join(f'Tramo {i + 1}' for i in range(BINS)) + ' |', '|---|---|' + '---|' * BINS]
    labels = {'por_clase': 'Clase', 'por_clase_fuertes': 'Clase (nivel 3, 4 y expectimax)', 'por_clase_bc': 'Clase (BC compañero)',
              'por_regulacion': 'Regulación', 'por_rival': 'Rival', 'por_clase_propia': 'Clase propia'}
    for cut, lab in labels.items():
        for v, xs in (d.get(cut) or {}).items():
            L.append(f'| {lab} | {v} | ' + ' | '.join('—' if not n else f'{w:.0f} % ({n})' for n, w in xs) + ' |')
    return L + ['']


def has_data(diag: Path, fam: str) -> bool:
    return bool(rec_pairs(diag, 'n2amd', fam))


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    fams = [f for f in BLOCKS if has_data(diag, f)]
    R = {f: rules(diag, f) for f in fams}
    # Holm m = 2 (F y E). Con una sola familia medida se exige su umbral más estricto (0,025): así un informe parcial
    # nunca aprueba algo que el informe completo rechazaría.
    ps = {f: R[f]['r1']['p'] if f in R else NAN for f in ('ppo', 'ddqn')}
    hm = holm(ps)
    for f in fams:
        r = R[f]
        r['r1']['cumple'] = bool(r['r1']['pares'] and hm[f])
        r['adoptar'] = bool(r['r1']['cumple'] and r['r2']['cumple'])
    res = {'reglas': R, 'arquetipo': {}, 'equipos': {}, 'habitos': {}, 'formaciones': {}, 'mecanismo': {}, 'N2c': {}, 'reentrenar': {},
           'aprendizaje': learning(root), 'seleccion': {}}
    L = ['# E y F en Reg M-D (protocolo §4.53)', '',
         'Compara agentes completos: el anterior juega con su equipo y su vista previa; el nuevo, con los suyos. Las '
         'partidas son las mismas en los dos brazos (misma semilla, equipo rival, rival e índice).', '']
    if len(fams) < len(BLOCKS):
        L += [f"**Informe parcial: faltan {', '.join(BLOCKS[f][0] for f in BLOCKS if f not in fams)}.**", '']
    for f in fams:
        title, a, b, seeds, _tag = BLOCKS[f]
        arq, teams = by_archetype(diag, f), by_team(diag, f)
        hab, lin, mech = habits(diag, f), lineups(root, f), mechanism(root, f)
        n2c = _bound(series_pairs(diag, f))
        res['arquetipo'][f], res['equipos'][f], res['habitos'][f] = arq, teams, hab
        res['formaciones'][f], res['mecanismo'][f], res['N2c'][f] = lin, mech, n2c
        L += [f'## {title}: {a} → {b}', ''] + _rules_md(f, R[f])
        if n2c['pares']:
            L += [f"Series BO3 (descriptivo): {n2c['pares']} pares, {pc(n2c['wr_c5'])} → {pc(n2c['wr_bc5'])}, "
                  f"cota {f1(n2c['cota'])}.", '']
        fit = cell(rec_pairs(diag, 'n2amd', f, old=a + 'eq'))
        res['reentrenar'][f] = {'total': fit, 'por_clase': {c: cell(rec_pairs(diag, 'n2amd', f, classes=(c,), old=a + 'eq'))
                                                            for c in CLASSES}}
        if fit['n']:
            L += [f"Aporte del entrenamiento (descriptivo, `eval_md`): {a} con el equipo y la vista previa nuevos, sin reentrenar, "
                  f"{pc(fit['antes'])} → {b} {pc(fit['nuevo'])}, {ci(fit['efecto'])} ({fit['n']} pares). Por clase: "
                  + '; '.join(f"{c} {ci(v['efecto'])}" for c, v in res['reentrenar'][f]['por_clase'].items()) + '.', '']
        L += ['### Por arquetipo del equipo rival', '',
              f'| Grupo | Clase | Pares | {a} | {b} | Diferencia (IC 95 %) | Por rival | Por semilla |',
              '|---|---|---|---|---|---|---|---|']
        for k, c in arq.items():
            g, cls = k.split('|')
            L.append(f"| {GROUP[g]} | {cls} | {c['n']} | {pc(c['antes'])} | {pc(c['nuevo'])} | {ci(c['efecto'])} | "
                     + ', '.join(f"{x} {f1(v['efecto']['diff'])}" for x, v in c['por_rival'].items()) + ' | '
                     + (', '.join(f"s{x} {f1(v['efecto']['diff'])}" for x, v in c.get('por_semilla', {}).items()) or '—') + ' |')
        if mech:
            L += ['', '### Qué pasa con el plan del rival (descriptivo)', '',
                  '| Grupo | Clase | Rival | Brazo | n | Victoria | El plan se activa | Victoria si se activa / si no | '
                  'Fake Out en t1 al que lo pone (si puede) | KO temprano al que lo pone | Protect con el plan activo |',
                  '|' + '---|' * 11]
            for k, m in sorted(mech.items(), key=lambda t: (t[0].split('|')[0], t[0].split('|')[1], t[0].split('|')[3])):
                g, cls, arm, foe = k.split('|')
                L.append(f"| {GROUP[g]} | {cls} | {foe} | {arm} | {m['n']} | {pc(m['win'])} | {pc(m['plan_activado'])} | "
                         f"{pc(m['win_con_plan'])} / {pc(m['win_sin_plan'])} | {pc(m['fakeout_al_que_pone'])} | "
                         f"{pc(m['ko_al_que_pone'])} | {pc(m['protect_con_plan'])} |")
        if hab:
            L += ['', '### Hábitos por clase (descriptivo)', '',
                  '| Grupo | Clase | Brazo | Protect | Cambio voluntario | Ataque a un rival | Ataque de área | Megas / partida | '
                  'Turnos / partida |', '|---|---|---|---|---|---|---|---|---|']
            for k, h in hab.items():
                g, cls, arm = k.split('|')
                L.append(f"| {GROUP[g]} | {cls} | {arm} | {pc(h['protect'])} | {pc(h['cambio'])} | {pc(h['ataque_un_rival'])} | "
                         f"{pc(h['area'])} | {h['mega_por_partida']:.2f} | {h['turnos']:.1f} |")
        if lin:
            L += ['', '### Formaciones por clase (descriptivo)', '', '| Grupo | Clase | Brazo | Trae (% de partidas) | '
                  'Parejas de entrada más usadas |', '|---|---|---|---|---|']
            for k, v in lin.items():
                g, cls, arm = k.split('|')
                if arm == 'otra_formacion':
                    L.append(f'| {GROUP[g]} | {cls} | los dos | formación distinta en {pc(v)} de los pares | |')
                    continue
                L.append(f'| {GROUP[g]} | {cls} | {arm} | ' + ', '.join(f'{s} {x:.0f}' for s, x in v['trae'].items()) + ' | '
                         + ', '.join(f'{s} {x:.0f} %' for s, x in v['entrada'].items()) + ' |')
        own = by_own_class(diag, f)
        res.setdefault('propia', {})[f] = own
        if own:
            cols = [c for c in ALL_CLASSES if any(k.endswith('|' + c) for k in own)]
            L += ['', f'### {b} por arquetipo propio (fila) y del rival (columna), descriptivo', '',
                  '| Propio | Total | ' + ' | '.join(cols) + ' |', '|---|---|' + '---|' * len(cols)]
            for o in sorted({k.split('|')[0] for k in own}):
                t = own[f'{o}|*']
                L.append(f"| {o} | {pc(t['victoria'])} ({t['n']}) | " + ' | '.join(
                    (f"{pc(own[f'{o}|{c}']['victoria'])} ({own[f'{o}|{c}']['n']})" if f'{o}|{c}' in own else '—')
                    for c in cols) + ' |')
        if teams:
            L += ['', f'### Los 15 equipos rivales más difíciles para {b}', '',
                  f'| Grupo | Clase | Equipo | Pares | {a} | {b} |', '|---|---|---|---|---|---|']
            L += [f"| {GROUP[t['grupo']]} | {t['clase']} | {species_of(t['equipo'])} | {t['n']} | {pc(t['antes'])} | "
                  f"{pc(t['nuevo'])} |" for t in teams[:15]]
        L.append('')
    if res['aprendizaje']:
        L += ['## Aprendizaje por arquetipo durante el entrenamiento (descriptivo)', '',
              f'Cada tramo es un {100 // BINS} % de las partidas de entrenamiento: % de victoria (partidas). Los rivales fuertes '
              'entran después, así que la comparación entre tramos solo vale dentro del mismo rival.', '']
        for name, d in res['aprendizaje'].items():
            L += _curve_md(name, d)
    for f in fams:
        d = L2._load(root / 'val' / f'pick_{f}.json')
        if d:
            res['seleccion'][f] = d
            L += [f"**{BLOCKS[f][0]}, elegido por `val`:** vista previa {d['vista_previa']}, semilla s{d['semilla']}.", '',
                  '| Vista previa | Semilla | 3 heurísticas | Nivel 3 |', '|---|---|---|---|']
            L += [f"| {pv} | s{k} | {pc(r['heur'])} | {pc(r['l3'])} |" for pv, ks in d['val'].items() for k, r in ks.items()] + ['']
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    if '--pick' in argv:
        i = argv.index('--pick')
        print(json.dumps(pick(Path(argv[i + 1]).expanduser(), argv[i + 2], argv[i + 3].split(','))))
        return 0
    txt, res = build(root)
    (root / 'ef.md').write_text(txt, encoding='utf-8')
    (root / 'ef.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
