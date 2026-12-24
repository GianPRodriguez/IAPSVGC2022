"""Informe y decisión de §4.62: BC con memoria por turnos y vista previa con contexto de la serie.

Los brazos salen del mismo BC (el que dejó §4.60) y reciben el mismo ajuste extra con M-D; 3 semillas cada uno:

| Pieza | Control | Brazo |
|---|---|---|
| combate | ``cont`` | ``tmem``: ve las últimas decisiones de la partida |
| vista previa | ``pv_cont`` | ``pv_ctx``: ve qué trajo cada uno antes y cómo va la serie |

- **R-AV1 (combate)** y **R-AV2 (vista previa)**: menor NLL en jugadores M-D de prueba (un lado, por jugador, Holm m = 2,
  α = 0,05, al menos 2 de 3 semillas a favor).
- **Combate:** queda ``tmem`` si R-AV1 ✅ y F' no le gana más series (el IC 95 % pareado no queda entero sobre 0).
- **R-AV3 (vista previa desplegada):** la vista previa con contexto reemplaza a la regla ``arq`` si R-AV2 ✅ y F' le gana
  menos series (IC 95 % pareado entero bajo 0). Si no, sigue ``arq``.

    python -m showdown.human_bc.bc_adv_report nll --data DIR --root DIR
    python -m showdown.human_bc.bc_adv_report combate --root DIR      # combate.json
    python -m showdown.human_bc.bc_adv_report decide --root DIR       # adv.md / adv.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

from showdown.human_bc.bc_pretrain_report import CLASSES, SEEDS, _pair, holm, improves, paired_ci


def compare(name: str, d: dict, fn, path, arms, device: str) -> dict:
    if not (d['reg'] == 1).all():
        raise ValueError(f'{name}: el conjunto de comparación debe ser solo M-D')
    va, te = (np.flatnonzero(d['split'] == i) for i in (1, 2))
    val, sums, n = {}, {}, None
    for a in arms:
        for s in SEEDS:
            sv, nv = fn(path(a, s), d, va, device)
            val[f'{a}_s{s}'] = float(sv.sum() / max(1.0, nv.sum()))
            sums[(a, s)], n = fn(path(a, s), d, te, device)
    pl, cls = d['jugador'][te], d['clase'][te]
    r = {'val': val, 'semilla': {a: min(SEEDS, key=lambda s: val[f'{a}_s{s}']) for a in arms}}
    c, x = arms
    r['total'] = _pair(sums, c, x, n, pl, np.ones(len(te), dtype=bool))
    # Donde la pieza nueva tiene algo que ver: turnos con historia / partidas 2 y 3 de la serie.
    late = d['turno'][te] >= 2 if 'turno' in d else d['partida'][te] >= 2
    r['con_historia'] = _pair(sums, c, x, n, pl, late)
    r['clase'] = {k: _pair(sums, c, x, n, pl, cls == k) for k in CLASSES if (cls == k).any()}
    return r


def cmd_nll(data: Path, root: Path, device: str) -> dict:
    from showdown.human_bc.bc_compare import combat_nll, preview_nll
    from showdown.human_bc.preview_bc import load_rows
    from showdown.human_bc.train_bc import load_dataset
    res = {'combate': compare('combate', load_dataset(data), combat_nll, lambda a, s: root / f'{a}_s{s}' / 'bc.pt',
                              ('cont', 'tmem'), device),
           'vista previa': compare('vista previa', load_rows(data, ctx=True)[0], preview_nll,
                                   lambda a, s: root / f'{a}_s{s}' / 'preview_bc.pt', ('pv_cont', 'pv_ctx'), device)}
    h = holm({'R-AV1': res['combate']['total']['p'], 'R-AV2': res['vista previa']['total']['p']})
    out = {'piezas': res, 'holm': h, 'R-AV1': improves(res['combate']['total'], h['R-AV1']),
           'R-AV2': improves(res['vista previa']['total'], h['R-AV2'])}
    (root / 'nll.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    return out


def series_wins(diag: Path, arms) -> Dict[str, List[int]]:
    """Series que gana F' a cada brazo (1 = gana F'), emparejadas por clase rival y número de serie. Una serie cortada
    (sin nadie con 2 victorias) saca el par entero."""
    won: Dict[str, Dict[tuple, int]] = {}
    for a in arms:
        won[a] = {}
        for c in CLASSES:
            d = json.loads((diag / f'fuerza_{a}_{c.replace(" ", "_")}.json').read_text(encoding='utf-8'))
            tally: Dict[int, List[int]] = {}
            for g in d['partidas']:
                t = tally.setdefault(int(g['serie']), [0, 0])
                if g.get('res') in ('win', 'loss'):
                    t[g['res'] == 'loss'] += 1
            won[a].update({(c, k): int(w >= 2) for k, (w, x) in tally.items() if max(w, x) >= 2})
    keys = sorted(set.intersection(*(set(won[a]) for a in arms)))
    return {a: [won[a][k] for k in keys] for a in arms}


def pick_combat(nll: dict, wins: Dict[str, List[int]]) -> dict:
    f = paired_ci(wins['cont'], wins['tmem'])
    if not f['pares']:
        raise ValueError('sin series pareadas de combate')
    arm = 'tmem' if nll['R-AV1'] and f['lo'] <= 0 else 'cont'
    return {'fuerza': f, 'combate': arm, 'semilla_combate': nll['piezas']['combate']['semilla'][arm],
            'semilla_ctx': nll['piezas']['vista previa']['semilla']['pv_ctx']}


def decide(nll: dict, combat: dict, wins: Dict[str, List[int]]) -> dict:
    f = paired_ci(wins[combat['combate']], wins['ctx'])
    if not f['pares']:
        raise ValueError('sin series pareadas de vista previa')
    r3 = bool(nll['R-AV2'] and f['hi'] < 0)
    pv = 'pv_ctx' if nll['R-AV2'] else 'pv_cont'
    return {**combat, 'fuerza_vista_previa': f, 'R-AV1': nll['R-AV1'], 'R-AV2': nll['R-AV2'], 'R-AV3': r3,
            'modo_vista_previa': 'bc' if r3 else 'arq', 'vista_previa': pv,
            'semilla_vista_previa': nll['piezas']['vista previa']['semilla'][pv]}


def markdown(nll: dict, r: dict) -> str:
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L = ['# BC avanzado: memoria por turnos y contexto de la serie (protocolo §4.62)', '',
         '| Pieza | Filas | Decisiones | Jugadores | NLL control | NLL brazo | Diferencia [IC 95 %] | Por semilla |',
         '|---|---|---|---|---|---|---|---|']
    for p, x in nll['piezas'].items():
        late = 'turno 2 en adelante' if p == 'combate' else 'partidas 2 y 3'
        for k, t in (('total', 'todas'), ('con_historia', late)):
            y = x[k]
            if y.get('n'):
                L.append(f"| {p} | {t} | {y['n']} | {y['jugadores']} | {y['nll_viejo']:.3f} | {y['nll_nuevo']:.3f} | "
                         f"{y['dif']:+.3f} [{y['lo']:+.3f}, {y['hi']:+.3f}] | {', '.join(f'{z:+.3f}' for z in y['por_semilla'])} |")
    L += ['', "| Fuerza (series que gana F'; menos = BC más fuerte) | Pares | Antes | Después | Diferencia [IC 95 %] |",
          '|---|---|---|---|---|']
    for k, t in (('fuerza', 'tmem − cont'), ('fuerza_vista_previa', 'vista previa con contexto − arq')):
        y = r[k]
        L.append(f"| {t} | {y['pares']} | {y['x']:.1f} % | {y['y']:.1f} % | {y['dif']:+.1f} [{y['lo']:+.1f}, {y['hi']:+.1f}] |")
    L += ['', '## Por arquetipo (descriptivo)', '', '| Pieza | Clase | Decisiones | Jugadores | Diferencia |', '|---|---|---|---|---|']
    for p, x in nll['piezas'].items():
        for c, y in x['clase'].items():
            if y.get('n'):
                L.append(f"| {p} | {c} | {y['n']} | {y['jugadores']} | {y['dif']:+.3f} |")
    L += ['', '## Decisión', '', f"- R-AV1 (combate): {ok(r['R-AV1'])}, p Holm = {nll['holm']['R-AV1']['p_holm']:.4f}",
          f"- R-AV2 (vista previa): {ok(r['R-AV2'])}, p Holm = {nll['holm']['R-AV2']['p_holm']:.4f}",
          f"- R-AV3 (vista previa desplegada): {ok(r['R-AV3'])}",
          f"- Queda: combate `{r['combate']}` s{r['semilla_combate']}; vista previa en modo `{r['modo_vista_previa']}` "
          f"(`{r['vista_previa']}` s{r['semilla_vista_previa']})."]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=('nll', 'combate', 'decide'))
    ap.add_argument('--data')
    ap.add_argument('--root', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    root = Path(os.path.expanduser(a.root))
    if a.cmd == 'nll':
        import torch
        cmd_nll(Path(os.path.expanduser(a.data)), root, a.device if torch.cuda.is_available() else 'cpu')
        return 0
    nll = json.loads((root / 'nll.json').read_text(encoding='utf-8'))
    if a.cmd == 'combate':
        r = pick_combat(nll, series_wins(root / 'diag', ('cont', 'tmem')))
        (root / 'combate.json').write_text(json.dumps(r, indent=1), encoding='utf-8')
        return 0
    c = json.loads((root / 'combate.json').read_text(encoding='utf-8'))
    r = decide(nll, c, series_wins(root / 'diag', (c['combate'], 'ctx')))
    (root / 'adv.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8')
    (root / 'adv.md').write_text(markdown(nll, r), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
