"""Equipos nuevos (protocolo §4.57): ¿la ventaja de F e I sobre G viene de pilotar equipos ya entrenados?

F e I entrenaron con el pool de 5 (``pool5``) como equipos propios; G no entrena. Se repiten los cruces F–G, I–G (y F–I,
descriptivo) en dos condiciones con el mismo programa de la Conclusión 2.0 (``v2_run``):

- ``p5``: el pool de 5 de siempre;
- ``n5``: 5 equipos que F e I nunca vieron (ni como propios ni como rivales): uno por arquetipo, del grupo ``eval_md`` del
  pool v3 con el que entrenaron, elegidos con una regla fija (``select_novel5``).

Regla de elección (fijada antes de medir; equivalente a la del pool de 5, §4.54, con los datos que guarda el pool v3):
por clase, en orden fijo ``CLASSES``, el equipo de ``eval_md`` cuya clase (columna del pool y detector) es esa clase, con
la mayor suma de frecuencias de sus 6 especies entre todos los equipos M-D de esa clase del pool v3, con a lo sumo 3
especies compartidas con cada equipo del pool de 5 y con cada equipo nuevo ya elegido, y hoja distinta de las del pool
de 5. Empates: hash fijo de la clave. Si una clase no tiene candidato en ``eval_md``, se busca en ``reserva.json`` (equipos
que no entraron al pool, así que tampoco se vieron), y se declara.

    python -m showdown.inference_sim.conclusion_eval.novel5 --select --pool5 DIR --out DIR_N5
    python -m showdown.inference_sim.conclusion_eval.novel5 --analyze --p5 OUT_P5 --n5 OUT_N5 --dest DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

CLASSES = ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')
MAX_SHARED = 3
FILE_OF = {'clima': 'clima', 'sin plan': 'sin_plan', 'tailwind': 'tailwind', 'terreno': 'terreno',
           'trick_room': 'trick_room'}
BOOT = 2000


def _sid(x) -> str:
    return ''.join(ch for ch in str(x or '').lower() if ch.isalnum())


def species(team) -> List[str]:
    return [_sid(getattr(m, 'species', '')) for m in getattr(team, 'mons', ())]


def _h(key: str) -> str:
    return hashlib.sha256(('novel5|' + key).encode('utf-8')).hexdigest()


def select_novel5(cands: Sequence[Tuple[Any, str, str]], freq_teams: Sequence[Tuple[Any, str]], pool5: Sequence[Any],
                  reserve: Sequence[Tuple[Any, str, str]] = (), *, cls_of: Callable[[Any], str],
                  sig: Callable[[Any], str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Un equipo por clase. ``cands``/``reserve`` = [(equipo, clase del pool, clave)]; ``freq_teams`` = [(equipo, clase)].

    Devuelve ({clase: equipo}, informe)."""
    freq: Dict[str, Counter] = defaultdict(Counter)
    for t, c in freq_teams:
        freq[c].update(set(species(t)))
    pool_sigs = {sig(t) for t in pool5}
    pool_sp = [set(species(t)) for t in pool5]
    chosen: Dict[str, Any] = {}
    info: Dict[str, Any] = {'por_clase': {}}
    for c in CLASSES:
        pick = None
        for src_name, src in (('eval_md', cands), ('reserva', reserve)):
            ok = []
            for t, tc, key in src:
                sp = set(species(t))
                if tc != c or cls_of(t) != c or len(sp) != 6 or sig(t) in pool_sigs:
                    continue
                if any(len(sp & p) > MAX_SHARED for p in pool_sp):
                    continue
                if any(len(sp & set(species(x))) > MAX_SHARED for x in chosen.values()):
                    continue
                score = sum(freq[c][s] for s in sp)
                ok.append((-score, _h(key), key, t, score))
            if ok:
                ok.sort(key=lambda x: (x[0], x[1]))
                _neg, _hh, key, t, score = ok[0]
                pick = t
                info['por_clase'][c] = {'origen': src_name, 'candidatos': len(ok), 'puntaje': score,
                                        'clave': key[-16:]}
                break
        if pick is None:
            info['por_clase'][c] = {'origen': None, 'candidatos': 0}
        else:
            chosen[c] = pick
    info['completo'] = len(chosen) == len(CLASSES)
    return chosen, info


# --------------------------------------------------------------------------- análisis


def _rates(recs: Sequence[dict], hi: str, lo: str):
    """Series de un cruce desde el punto de vista de ``hi``: lista de (cluster, ganó)."""
    out = []
    for r in recs:
        ids = {r['id_i'], r['id_j']}
        if ids != {hi, lo} or r.get('status') != 'ok' or not r.get('winner'):
            continue
        out.append(((r['a'], r['b'], r['r'] // 4) if r['id_i'] == hi else (r['b'], r['a'], r['r'] // 4),
                    1 if r['winner'] == hi else 0))
    return out


def _boot_mean(xs, rnd, B=BOOT):
    """Bootstrap por grupos (combinación × bloque de 4 repeticiones), como v2_report."""
    groups: Dict[Any, List[int]] = defaultdict(list)
    for k, w in xs:
        groups[k].append(w)
    gs = list(groups.values())
    out = []
    for _ in range(B):
        s = n = 0
        for _g in gs:
            g = gs[rnd.randrange(len(gs))]
            s += sum(g)
            n += len(g)
        out.append(s / n)
    return out


def _ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def holm(ps: Dict[str, float]) -> Dict[str, float]:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for k, (name, p) in enumerate(items):
        run = max(run, min(1.0, (m - k) * p))
        out[name] = run
    return out


def own_rows(recs: Sequence[dict], who: str, classes: Sequence[str]) -> Dict[str, float]:
    tot, win = Counter(), Counter()
    for r in recs:
        if r.get('status') != 'ok' or not r.get('winner') or who not in (r['id_i'], r['id_j']):
            continue
        c = r['class_i'] if r['id_i'] == who else r['class_j']
        tot[c] += 1
        win[c] += r['winner'] == who
    return {c: round(100 * win[c] / tot[c], 1) for c in classes if tot[c]}


def analyze(p5: Path, n5: Path, seed: int = 20261222) -> Dict[str, Any]:
    from showdown.inference_sim.conclusion_eval.v2_run import load_done
    rec = {'p5': [r for r in load_done(Path(p5)).values() if r['stage'] == 'stage1'],
           'n5': [r for r in load_done(Path(n5)).values() if r['stage'] == 'stage1']}
    rnd = random.Random(seed)
    cells: Dict[str, Any] = {}
    boots: Dict[Tuple[str, str], List[float]] = {}
    for cond in ('p5', 'n5'):
        for hi, lo in (('F', 'G'), ('I', 'G'), ('F', 'I')):
            xs = _rates(rec[cond], hi, lo)
            if not xs:
                continue
            b = _boot_mean(xs, rnd)
            boots[(cond, hi + lo)] = b
            lo95, hi95 = _ci(b)
            cells[f'{cond}|{hi}>{lo}'] = {'series': len(xs), 'win': round(100 * sum(w for _k, w in xs) / len(xs), 2),
                                          'lo': round(100 * lo95, 1), 'hi': round(100 * hi95, 1)}
    tests: Dict[str, Any] = {}
    raw_p: Dict[str, float] = {}
    for name, who in (('R-NV1', 'F'), ('R-NV2', 'I')):
        a, b = boots.get(('p5', who + 'G')), boots.get(('n5', who + 'G'))
        if not a or not b:
            continue
        d_boot = [x - y for x, y in zip(a, b)]
        d = cells[f'p5|{who}>G']['win'] - cells[f'n5|{who}>G']['win']
        se = (sum((v - sum(d_boot) / len(d_boot)) ** 2 for v in d_boot) / (len(d_boot) - 1)) ** 0.5 * 100
        p = _norm_sf(d / se) if se > 0 else (0.0 if d > 0 else 1.0)
        lo95, hi95 = _ci(d_boot)
        tests[name] = {'agente': who, 'ventaja_propia_pts': round(d, 2), 'lo': round(100 * lo95, 1),
                       'hi': round(100 * hi95, 1), 'se': round(se, 2), 'p': p}
        raw_p[name] = p
    for name, ph in holm(raw_p).items():
        tests[name]['p_holm'] = ph
        tests[name]['confirmada'] = ph < 0.05
    rows = {cond: {who: own_rows(rec[cond], who, CLASSES) for who in ('F', 'I', 'G')} for cond in rec}
    secs = {cond: {who: round(sum(r['sec'] for r in rec[cond] if who in (r['id_i'], r['id_j']) and r.get('status') == 'ok')
                              / max(1, sum(1 for r in rec[cond] if who in (r['id_i'], r['id_j'])
                                           and r.get('status') == 'ok')), 1) for who in ('F', 'I', 'G')}
            for cond in rec}
    fails = {cond: sum(1 for r in rec[cond] if r.get('status') != 'ok') for cond in rec}
    return {'celdas': cells, 'pruebas': tests, 'filas_propias': rows, 'seg_por_serie': secs, 'fallidas': fails,
            'series': {c: len(v) for c, v in rec.items()}}


def report_md(res: Dict[str, Any]) -> str:
    L = ['# Equipos nuevos (§4.57): F e I frente a G con el pool de 5 y con 5 equipos nunca vistos', '',
         f"Series válidas: p5 {res['series']['p5']}, n5 {res['series']['n5']}; fallidas: {res['fallidas']}.", '',
         '| Condición | Cruce | Series | Victoria del primero | IC 95 % |', '|---|---|---|---|---|']
    for k, v in res['celdas'].items():
        cond, cross = k.split('|')
        L.append(f"| {cond} | {cross} | {v['series']} | {v['win']:.1f} % | [{v['lo']}, {v['hi']}] |")
    L += ['', '| Prueba | Agente | Ventaja propia (p5 − n5, pts) | IC 95 % | p | p Holm | Resultado |',
          '|---|---|---|---|---|---|---|']
    for k, v in res['pruebas'].items():
        L.append(f"| {k} | {v['agente']} | {v['ventaja_propia_pts']:+.2f} | [{v['lo']}, {v['hi']}] | {v['p']:.4f} | "
                 f"{v.get('p_holm', float('nan')):.4f} | {'✅' if v.get('confirmada') else '❌'} |")
    L += ['', '| Condición | Agente | ' + ' | '.join(CLASSES) + ' |', '|---|---|' + '---|' * len(CLASSES)]
    for cond, d in res['filas_propias'].items():
        for who, row in d.items():
            L.append(f'| {cond} | {who} | ' + ' | '.join(str(row.get(c, '')) for c in CLASSES) + ' |')
    L += ['', f"Segundos por serie (media): {res['seg_por_serie']}", '']
    return '\n'.join(L)


# --------------------------------------------------------------------------- línea de comandos


def _cmd_select(pool5_dir: Path, out_dir: Path) -> Dict[str, Any]:
    from showdown.inference_sim import pool_v3 as P3
    from showdown.inference_sim.team_factory import load_agent_team, load_scraped_teams, to_showdown_export
    from showdown.inference_sim.team_split import team_key
    from showdown.rl.foe_pool import _plan_class
    split = json.loads(P3.split_v3_path().read_text(encoding='utf-8'))
    rows = json.loads(P3.teams_json().read_text(encoding='utf-8'))
    cls_by_key = {team_key(r): r.get('clase', '') for r in rows}
    by_key = {team_key(t): (t, cls_by_key.get(team_key(t), '')) for t in load_scraped_teams(P3.teams_json())}
    ev = set(split['eval_md'])
    cands = [(t, c, k) for k, (t, c) in by_key.items() if k in ev]
    res_path = P3.data_dir() / 'reserva.json'
    reserve = []
    if res_path.is_file():
        rcls = {team_key(r): r.get('clase', '') for r in json.loads(res_path.read_text(encoding='utf-8'))}
        reserve = [(t, rcls.get(team_key(t), ''), team_key(t)) for t in load_scraped_teams(res_path)]
    pool5 = load_agent_team(pool5_dir)
    chosen, info = select_novel5(cands, [(t, c) for t, c in by_key.values()], pool5, reserve,
                                 cls_of=_plan_class, sig=P3.content_sig)
    if not info['completo']:
        raise SystemExit(f'faltan clases: {info}')
    out_dir.mkdir(parents=True, exist_ok=True)
    for c, t in chosen.items():
        (out_dir / f'{FILE_OF[c]}.txt').write_text(to_showdown_export(t) + '\n', encoding='utf-8')
    info['eval_md'] = len(cands)
    info['reserva'] = len(reserve)
    (out_dir / 'seleccion.json').write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding='utf-8')
    return info


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--select', action='store_true')
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--pool5', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--p5', default='')
    ap.add_argument('--n5', default='')
    ap.add_argument('--dest', default='')
    a = ap.parse_args(argv)
    if a.select:
        print(json.dumps(_cmd_select(Path(a.pool5), Path(a.out)), ensure_ascii=False))
    if a.analyze:
        res = analyze(Path(a.p5), Path(a.n5))
        dest = Path(a.dest)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / 'novel5.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
        (dest / 'novel5.md').write_text(report_md(res), encoding='utf-8')
        print(report_md(res))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
