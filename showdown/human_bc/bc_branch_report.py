"""Informe y decisión de §4.67 (exploratorio): el BC de §4.60 queda fijo y solo se entrena la rama nueva.

| Pieza | Control | Brazo | Atribución |
|---|---|---|---|
| combate | ``base``: el BC sin cambios | ``tm8``: rama con las últimas 8 decisiones | ``tm1``: la misma rama, solo con la actual |
| vista previa | ``pv_base`` | ``pv_ctx``: rama con el contexto de la serie | partida 1 frente a partidas 2 y 3 |

- La tasa de cada brazo se elige por la NLL media de validación de sus 3 semillas (``lr``).
- **R-RC1 (combate)** y **R-RC2 (vista previa)**: criterio de R-AV1/R-AV2 frente al BC sin cambios (Holm m = 2).
- **R-RC3 (combate, historia):** ``tm8`` < ``tm1`` con IC 95 % entero bajo 0. Sin esto la mejora puede ser solo capacidad.
- **Se adopta de forma provisional** el combate si R-RC1 y R-RC3 ✅ y F' no le gana más series; la vista previa si R-RC2 ✅
  y F' le gana menos series que a la regla ``arq``. Los jugadores de prueba ya se miraron en §4.60 y §4.62.

    python -m showdown.human_bc.bc_branch_report lr --root DIR                                   # lr.json
    python -m showdown.human_bc.bc_branch_report nll --root DIR --data DIR --base F --pv-base F  # nll.json
    python -m showdown.human_bc.bc_branch_report decide --root DIR                               # rama.md / rama.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict

import numpy as np

from showdown.human_bc.bc_adv_report import compare, series_wins
from showdown.human_bc.bc_pretrain_report import SEEDS, holm, improves, paired_ci

ARMS = {'tm8': 'bc_result.json', 'tm1': 'bc_result.json', 'pv_ctx': 'preview_bc_result.json'}


def _read(p: Path) -> dict:
    return json.loads(p.read_text(encoding='utf-8'))


def pick_lr(root: Path) -> dict:
    out: Dict[str, dict] = {}
    for arm, res in ARMS.items():
        lrs = sorted({f.parent.name[len(arm) + 3:].rsplit('_s', 1)[0] for f in root.glob(f'{arm}_lr*_s*/{res}')}, key=float)
        if not lrs:
            raise ValueError(f'{arm}: sin entrenamientos')
        runs = {lr: [_read(root / f'{arm}_lr{lr}_s{s}' / res) for s in SEEDS] for lr in lrs}
        val = {lr: float(np.mean([r['val']['nll'] for r in rs])) for lr, rs in runs.items()}
        best = min(lrs, key=val.get)
        out[arm] = {'lr': best, 'nll_val': val, 'mejor_epoca': {lr: [r['mejor_epoca'] for r in rs] for lr, rs in runs.items()}}
    (root / 'lr.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    return out


def cmd_nll(data: Path, root: Path, base: Path, pv_base: Path, device: str) -> dict:
    from showdown.human_bc.bc_compare import combat_nll, preview_nll
    from showdown.human_bc.preview_bc import load_rows
    from showdown.human_bc.train_bc import load_dataset
    lr = _read(root / 'lr.json')

    def path(a, s):
        return {'base': base, 'pv_base': pv_base}.get(a) or \
            root / f"{a}_lr{lr[a]['lr']}_s{s}" / ('preview_bc.pt' if a == 'pv_ctx' else 'bc.pt')
    d = load_dataset(data)
    res = {'combate': compare('combate', d, combat_nll, path, ('base', 'tm8'), device),
           'historia': compare('historia', d, combat_nll, path, ('tm1', 'tm8'), device),
           'vista previa': compare('vista previa', load_rows(data, ctx=True)[0], preview_nll, path, ('pv_base', 'pv_ctx'), device)}
    h = holm({'R-RC1': res['combate']['total']['p'], 'R-RC2': res['vista previa']['total']['p']})
    out = {'piezas': res, 'holm': h, 'lr': lr, 'R-RC1': improves(res['combate']['total'], h['R-RC1']),
           'R-RC2': improves(res['vista previa']['total'], h['R-RC2']), 'R-RC3': bool(res['historia']['total']['hi'] < 0),
           'semilla': {'tm8': res['combate']['semilla']['tm8'], 'pv_ctx': res['vista previa']['semilla']['pv_ctx']}}
    # Solo se mide la fuerza de lo que todavía puede adoptarse.
    out['medir'] = [a for a, ok in (('tm8', out['R-RC1'] and out['R-RC3']), ('ctx', out['R-RC2'])) if ok]
    (root / 'nll.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    return out


def decide(root: Path) -> dict:
    n = _read(root / 'nll.json')
    f = {}
    for a in n['medir']:
        w = series_wins(root / 'diag', ('base', a))
        f[a] = paired_ci(w['base'], w[a])
        if not f[a]['pares']:
            raise ValueError(f'sin series pareadas de {a}')
    r = {'fuerza': f, 'combate': 'tm8' if 'tm8' in f and f['tm8']['lo'] <= 0 else 'base',
         'vista_previa': 'pv_ctx' if 'ctx' in f and f['ctx']['hi'] < 0 else 'pv_base'}
    r['cambia'] = r['combate'] != 'base' or r['vista_previa'] != 'pv_base'
    (root / 'rama.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8')
    (root / 'rama.md').write_text(markdown(n, r), encoding='utf-8')
    return r


def markdown(n: dict, r: dict) -> str:
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L = ['# BC fijo con solo la rama nueva entrenada (protocolo §4.67, exploratorio)', '',
         '| Brazo | Tasa elegida | NLL val por tasa | Mejor época por semilla (0 = queda el BC sin cambios) |', '|---|---|---|---|']
    for a, x in n['lr'].items():
        L.append(f"| {a} | {x['lr']} | {', '.join(f'{k}: {v:.4f}' for k, v in x['nll_val'].items())} | {x['mejor_epoca'][x['lr']]} |")
    L += ['', '| Comparación | Filas | Decisiones | Jugadores | NLL antes | NLL después | Diferencia [IC 95 %] | Por semilla |',
          '|---|---|---|---|---|---|---|---|']
    for p, t in (('combate', 'combate: tm8 − base'), ('historia', 'combate: tm8 − tm1'), ('vista previa', 'vista previa: pv_ctx − pv_base')):
        late = 'partidas 2 y 3' if p == 'vista previa' else 'turno 2 en adelante'
        for k, q in (('total', 'todas'), ('con_historia', late)):
            y = n['piezas'][p][k]
            if y.get('n'):
                L.append(f"| {t} | {q} | {y['n']} | {y['jugadores']} | {y['nll_viejo']:.4f} | {y['nll_nuevo']:.4f} | "
                         f"{y['dif']:+.4f} [{y['lo']:+.4f}, {y['hi']:+.4f}] | {', '.join(f'{z:+.4f}' for z in y['por_semilla'])} |")
    if r['fuerza']:
        L += ['', "| Fuerza (series que gana F'; menos = BC más fuerte) | Pares | Antes | Después | Diferencia [IC 95 %] |", '|---|---|---|---|---|']
        L += [f"| {a} − base | {y['pares']} | {y['x']:.1f} % | {y['y']:.1f} % | {y['dif']:+.1f} [{y['lo']:+.1f}, {y['hi']:+.1f}] |"
              for a, y in r['fuerza'].items()]
    else:
        L += ['', 'Fuerza no medida: ninguna rama pasó la prueba de imitación.']
    L += ['', '## Por arquetipo (descriptivo)', '', '| Comparación | Clase | Decisiones | Jugadores | Diferencia |', '|---|---|---|---|---|']
    L += [f"| {p} | {c} | {y['n']} | {y['jugadores']} | {y['dif']:+.4f} |"
          for p, x in n['piezas'].items() for c, y in x['clase'].items() if y.get('n')]
    L += ['', '## Decisión (provisional)', '',
          f"- R-RC1 (combate): {ok(n['R-RC1'])}, p Holm = {n['holm']['R-RC1']['p_holm']:.4f}",
          f"- R-RC2 (vista previa): {ok(n['R-RC2'])}, p Holm = {n['holm']['R-RC2']['p_holm']:.4f}",
          f"- R-RC3 (la mejora viene de la historia): {ok(n['R-RC3'])}",
          f"- Queda: combate `{r['combate']}`; vista previa `{r['vista_previa']}`."]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=('lr', 'nll', 'decide'))
    ap.add_argument('--root', required=True)
    ap.add_argument('--data')
    ap.add_argument('--base')
    ap.add_argument('--pv-base')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    ex = lambda p: Path(os.path.expanduser(p))  # noqa: E731
    root = ex(a.root)
    if a.cmd == 'lr':
        pick_lr(root)
    elif a.cmd == 'nll':
        import torch
        cmd_nll(ex(a.data), root, ex(a.base), ex(a.pv_base), a.device if torch.cuda.is_available() else 'cpu')
    else:
        decide(root)
    return 0


if __name__ == '__main__':
    sys.exit(main())
