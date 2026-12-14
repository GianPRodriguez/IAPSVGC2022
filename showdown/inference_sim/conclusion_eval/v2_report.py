"""Informe de la Conclusión 2.0 (docs/conclusion_eval_protocol.md §9): ``report.md`` y ``results.json``.

Datos: ``series/w*.jsonl`` (una línea por serie) y ``blocks.jsonl`` (tiempos y contadores de los jugadores).
Etapa 1 = piloto (repetición 0) + ``stage1``; la etapa 2 usa solo sus bloques nuevos.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from showdown.inference_sim.conclusion_eval import v2_stats as S

STAGE1 = ('pilot', 'stage1')
CLASSES = ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')
DQ_RATE = 0.02
PRACTICAL = 0.55


def _records(out: Path) -> List[dict]:
    from showdown.inference_sim.conclusion_eval.v2_run import load_done
    return list(load_done(out).values())


def _ok(recs, stages) -> List[dict]:
    return [r for r in recs if r.get('stage') in stages and r.get('status') == 'ok' and r.get('winner')]


def _series(recs, idx) -> List[S.Series]:
    out = []
    for r in recs:
        w = idx[r['winner']]
        l = r['j'] if w == r['i'] else r['i']
        out.append((w, l))
    return out


def _clusters(recs, idx) -> Dict[tuple, List[S.Series]]:
    cl: Dict[tuple, List[S.Series]] = defaultdict(list)
    for r, s in zip(recs, _series(recs, idx)):
        cl[(r['stage'] == 'stage2', r['i'], r['j'], r['a'], r['b'], r['r'] // 4)].append(s)
    return cl


def stage1_ranking(out: Path, parts: Sequence[Dict[str, Any]], *, boot: int = 0) -> Dict[str, Any]:
    ids = [p['id'] for p in parts]
    idx = {x: k for k, x in enumerate(ids)}
    recs = _ok(_records(out), STAGE1)
    theta = S.bradley_terry(len(ids), _series(recs, idx), ref=0)
    order = sorted(range(len(ids)), key=lambda k: -theta[k])
    res = {'ids': ids, 'theta': theta, 'order': order, 'n_series': len(recs)}
    if boot:
        res['ci'] = S.bootstrap_bt(len(ids), _clusters(recs, idx), reps=boot, ref=0)
    return res


def _pct(k, n) -> str:
    return f'{100.0 * k / n:.1f} %' if n else '—'


def build(out: Path, parts: Sequence[Dict[str, Any]], *, boot: int = 1000) -> tuple:
    ids = [p['id'] for p in parts]
    names = {p['id']: p.get('name', p['id']) for p in parts}
    idx = {x: k for k, x in enumerate(ids)}
    allrec = _records(out)
    s1 = _ok(allrec, STAGE1)
    rk = stage1_ranking(out, parts, boot=boot)
    theta, order, ci = rk['theta'], rk['order'], rk.get('ci')
    L = ['# Conclusión 2.0: todos contra todos en Reg M-D (BO3)', '',
         f'Etapa 1: {len(s1)} series válidas. Pool común de 5 equipos; 25 combinaciones por cruce; asientos alternados.', '']

    # Ranking
    L += ['## Ranking (Bradley-Terry, etapa 1)', '',
          '| Puesto | Participante | θ | IC 95 % de θ | Elo (A = 0) | IC del puesto | Victoria global |', '|---|---|---|---|---|---|---|']
    tot = defaultdict(lambda: [0, 0])
    for r in s1:
        for x in (r['id_i'], r['id_j']):
            tot[x][1] += 1
        tot[r['winner']][0] += 1
    table = []
    for pos, k in enumerate(order, 1):
        x = ids[k]
        c = ci['theta'][k] if ci else (float('nan'), float('nan'))
        cr = ci['rank'][k] if ci else (float('nan'), float('nan'))
        row = {'puesto': pos, 'id': x, 'theta': theta[k], 'ci': c, 'elo': S.ELO_PER_THETA * theta[k], 'ci_puesto': cr,
               'victoria': tot[x][0] / tot[x][1] if tot[x][1] else float('nan')}
        table.append(row)
        L.append(f"| {pos} | {names[x]} | {theta[k]:+.2f} | [{c[0]:+.2f}, {c[1]:+.2f}] | {row['elo']:+.0f} | "
                 f"{cr[0]:.0f}–{cr[1]:.0f} | {_pct(*tot[x])} |")

    # Matriz de cruces
    cross = defaultdict(lambda: [0, 0])
    for r in s1:
        a, b = r['id_i'], r['id_j']
        cross[(a, b)][1] += 1
        cross[(b, a)][1] += 1
        cross[(r['winner'], b if r['winner'] == a else a)][0] += 1
    L += ['', '## Victoria por cruce (fila contra columna, series de la etapa 1)', '',
          '| | ' + ' | '.join(names[ids[k]] for k in order) + ' |', '|---|' + '---|' * len(order)]
    for k in order:
        row = []
        for m in order:
            if k == m:
                row.append('—')
            else:
                w, n = cross[(ids[k], ids[m])]
                row.append(f'{100.0 * w / n:.0f}' if n else '·')
        L.append(f'| {names[ids[k]]} | ' + ' | '.join(row) + ' |')

    # Arquetipos
    arch = defaultdict(lambda: [0, 0])
    own = defaultdict(lambda: [0, 0])
    for r in s1:
        for side, other in (('i', 'j'), ('j', 'i')):
            x, cl, co = r[f'id_{side}'], r[f'class_{side}'], r[f'class_{other}']
            won = int(r['winner'] == x)
            arch[(x, cl, co)][0] += won
            arch[(x, cl, co)][1] += 1
            own[(x, cl)][0] += won
            own[(x, cl)][1] += 1
    L += ['', '## Victoria por equipo propio (contra todos los rivales)', '',
          '| Participante | ' + ' | '.join(CLASSES) + ' | Dispersión |', '|---|' + '---|' * (len(CLASSES) + 1)]
    spread = {}
    for k in order:
        x = ids[k]
        vals = [own[(x, c)][0] / own[(x, c)][1] for c in CLASSES if own[(x, c)][1]]
        spread[x] = (max(vals) - min(vals)) if vals else float('nan')
        L.append(f'| {names[x]} | ' + ' | '.join(_pct(*own[(x, c)]) for c in CLASSES)
                 + f' | {100 * spread[x]:.1f} |')
    L += ['', '## Matriz por arquetipo (equipo propio en fila, rival en columna), por participante', '']
    for k in order:
        x = ids[k]
        L += [f'**{names[x]}**', '', '| Propio \\ rival | ' + ' | '.join(CLASSES) + ' |', '|---|' + '---|' * len(CLASSES)]
        for cl in CLASSES:
            L.append(f'| {cl} | ' + ' | '.join(_pct(*arch[(x, cl, co)]) for co in CLASSES) + ' |')
        L.append('')

    # Partidas 1, 2 y 3
    gn = defaultdict(lambda: [0, 0])
    for r in s1:
        for g, game in enumerate(r.get('games') or [], 1):
            for x in (r['id_i'], r['id_j']):
                gn[(x, g)][1] += 1
                gn[(x, g)][0] += int(game['winner'] == x)
    L += ['## Victoria por partida de la serie', '', '| Participante | Partida 1 | Partida 2 | Partida 3 |', '|---|---|---|---|']
    for k in order:
        x = ids[k]
        L.append(f'| {names[x]} | ' + ' | '.join(_pct(*gn[(x, g)]) for g in (1, 2, 3)) + ' |')

    # Tiempos, fallos, contadores
    secs = defaultdict(list)
    fails = defaultdict(lambda: [0, 0])
    for r in allrec:
        if r.get('stage') == 'smoke':
            continue
        for x in (r['id_i'], r['id_j']):
            fails[x][1] += 1
            fails[x][0] += int(r.get('status') != 'ok')
            if r.get('status') == 'ok':
                secs[x].append(float(r.get('sec') or 0))
    exc = defaultdict(lambda: [0, 0, 0])
    bf = out / 'blocks.jsonl'
    if bf.is_file():
        for line in bf.read_text(encoding='utf-8').splitlines():
            try:
                b = json.loads(line)
            except ValueError:
                continue
            for x, st in (b.get('stats') or {}).items():
                exc[x][0] += int(st.get('excepciones') or 0)
                exc[x][1] += int(st.get('decisiones') or 0)
                exc[x][2] += int(st.get('tiempos_agotados') or 0)
    L += ['', '## Costo y fallos', '',
          '| Participante | Segundos por serie (media) | Series fallidas | DQ (> 2 %) | Excepciones al decidir | Tiempo agotado (D) |', '|---|---|---|---|---|---|']
    dq = {}
    for k in order:
        x = ids[k]
        f, n = fails[x]
        dq[x] = bool(n and f / n > DQ_RATE)
        m = sum(secs[x]) / len(secs[x]) if secs[x] else float('nan')
        L.append(f'| {names[x]} | {m:.0f} | {f} de {n} | {"**sí**" if dq[x] else "no"} | {exc[x][0]} de {exc[x][1]} | {exc[x][2]} |')

    # Etapa 2
    data: Dict[str, Any] = {'ranking': table, 'spread': spread, 'dq': dq, 'n_stage1': len(s1)}
    s2 = _ok(allrec, ('stage2',))
    pf = out / 'stage2_pairs.json'
    if s2 and pf.is_file():
        sp = json.loads(pf.read_text(encoding='utf-8'))
        order2 = sp['order']
        rows, pv = [], []
        for hi, lo in S.contiguous_pairs(order2):
            key = tuple(sorted((hi, lo)))
            recs = [r for r in s2 if (r['i'], r['j']) == key]
            wins_hi = sum(1 for r in recs if r['winner'] == ids[hi])
            cl: Dict[tuple, List[int]] = defaultdict(list)
            for r in recs:
                cl[(r['a'], r['b'], r['r'] // 4)].append(int(r['winner'] == ids[hi]))
            c = S.confirm_pair(wins_hi, len(recs), cl, threshold=PRACTICAL)
            rows.append({'hi': ids[hi], 'lo': ids[lo], **c})
            pv.append(c['p'])
        rej = S.holm(pv)
        L += ['', '## Etapa 2: puestos contiguos (Holm m = %d)' % len(rows), '',
              '| Par | Series | Victoria del de arriba | IC 95 % (grupos) | p | Confirmado | Superioridad práctica |',
              '|---|---|---|---|---|---|---|']
        shared = []
        for row, ok in zip(rows, rej):
            confirmed = bool(ok and row['ci_lo'] > 0.5)
            row['confirmado'] = confirmed
            shared.append(not confirmed)
            L.append(f"| {names[row['hi']]} > {names[row['lo']]} | {row['n']} | {100 * row['rate']:.1f} % | "
                     f"[{100 * row['ci_lo']:.1f}, {100 * row['ci_hi']:.1f}] | {row['p']:.4f} | "
                     f"{'sí' if confirmed else 'no'} | {'sí' if confirmed and row['practical'] else 'no'} |")
        final, place = [], 1
        for k, x in enumerate(order2):
            if k > 0 and not shared[k - 1]:
                place = k + 1
            final.append({'puesto': place, 'id': ids[x]})
        L += ['', '## Tabla final (puestos que no se confirman se comparten)', '', '| Puesto | Participante |', '|---|---|']
        L += [f"| {f['puesto']} | {names[f['id']]} |" for f in final]
        data.update({'stage2': rows, 'final': final, 'stage1_order': [ids[k] for k in order2]})
    else:
        L += ['', 'Etapa 2: no corrió (o sin datos).']
    L.append('')
    return '\n'.join(L), data


def write_report(out: Path, parts: Sequence[Dict[str, Any]], classes: Optional[Sequence[str]] = None) -> None:
    text, data = build(out, parts)
    (out / 'report.md').write_text(text, encoding='utf-8')
    (out / 'results.json').write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    print(text)
