"""Copias del BC afinadas por arquetipo (protocolo §4.26, criterio 3; docs/human_bc_spec.md §4).

Criterio 3 de la fase A: en cada clase con al menos ``MIN_SLOTS`` slots en prueba, top-1 ≥ 0,8 × el top-1 global del
BC elegido. Si una clase falla, se afina una copia del BC elegido solo con las decisiones de esa clase y se repite el
criterio para la copia: top-1 de la copia en esa clase (prueba) ≥ 0,8 × el top-1 global del BC elegido.

- La copia que pasa se publica en ``<runs>/elegido/clases/<clase>/bc.pt``. El rival ``human_bc`` la usa cuando su
  equipo es de esa clase (``HUMAN_BC_CLASS_DIR``). Una copia que no pasa no se usa y la clase queda registrada como
  fallo del criterio 3 (H-BC0 no se cumple).
- Sin clases que fallen no se entrena nada.

    python -m showdown.human_bc.class_finetune --runs ~/iapsvgc_runs/human_bc --data ~/iapsvgc_data/human_bc_dataset
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
MIN_SLOTS = 300
RATIO = 0.8


def slug(c: str) -> str:
    return c.replace(' ', '_')


def failing_classes(test: dict) -> Dict[str, dict]:
    """{clase: {'n', 'top1', 'umbral'}} de las clases con ≥ MIN_SLOTS slots que no llegan a 0,8 × top-1 global."""
    thr = RATIO * float(test['top1'])
    out = {}
    for c in CLASSES:
        g = test.get(f'clase={c}')
        if g and g['n'] >= MIN_SLOTS and g['top1'] < thr:
            out[c] = {'n': g['n'], 'top1': g['top1'], 'umbral': thr}
    return out


def criterion_table(test: dict) -> List[str]:
    thr = RATIO * float(test['top1'])
    L = [f"Top-1 global del BC elegido en prueba: {100 * test['top1']:.1f} %; umbral por clase: {100 * thr:.1f} %.", '',
         '| Clase | Slots en prueba | Top-1 | Cumple |', '|---|---|---|---|']
    for c in CLASSES:
        g = test.get(f'clase={c}')
        if not g:
            L.append(f'| {c} | 0 | — | sin datos |')
            continue
        if g['n'] < MIN_SLOTS:
            L.append(f"| {c} | {g['n']:.0f} | {100 * g['top1']:.1f} % | no aplica (< {MIN_SLOTS} slots) |")
            continue
        L.append(f"| {c} | {g['n']:.0f} | {100 * g['top1']:.1f} % | {'✅' if g['top1'] >= thr else '❌'} |")
    return L


def run(args) -> dict:
    from showdown.human_bc import train_bc as T
    runs = Path(os.path.expanduser(args.runs))
    el = runs / 'elegido'
    base = json.loads((el / 'bc_result.json').read_text(encoding='utf-8'))
    test = base['test']
    fails = failing_classes(test)
    L = ['# Criterio 3 de la fase A y copias por arquetipo (§4.26)', ''] + criterion_table(test) + ['']
    res = {'fallan': fails, 'copias': {}}
    if not fails:
        L.append('**Todas las clases cumplen el criterio 3: no se afina ninguna copia.**')
    for c, info in fails.items():
        out = runs / f'clase_{slug(c)}'
        if not (out / 'bc_result.json').exists():
            a = argparse.Namespace(data=args.data, out=str(out), name=f'clase_{slug(c)}', init=str(el / 'bc.pt'),
                                   compare=None, min_rating=0, min_rating_q=None, epochs=args.epochs,
                                   patience=args.patience, batch=args.batch, lr=args.lr,
                                   weight_decay=args.weight_decay, device=args.device, seed=args.seed, only_class=c)
            T.train(a)
        r = json.loads((out / 'bc_result.json').read_text(encoding='utf-8'))
        g = r['test'].get(f'clase={c}') or {'top1': 0.0, 'n': 0, 'nll': float('nan')}
        ok = g['top1'] >= info['umbral']
        res['copias'][c] = {'top1_antes': info['top1'], 'top1_copia': g['top1'], 'umbral': info['umbral'],
                            'nll_copia': g.get('nll'), 'cumple': ok, 'mejor_epoca': r.get('mejor_epoca')}
        if ok:
            dst = el / 'clases' / slug(c)
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out / 'bc.pt', dst / 'bc.pt')
    if fails:
        L += ['## Copias afinadas (prueba, solo la clase)', '',
              '| Clase | Top-1 del BC general | Top-1 de la copia | Umbral | Cumple | Se usa en el rival |',
              '|---|---|---|---|---|---|']
        for c, v in res['copias'].items():
            L.append(f"| {c} | {100 * v['top1_antes']:.1f} % | {100 * v['top1_copia']:.1f} % | "
                     f"{100 * v['umbral']:.1f} % | {'✅' if v['cumple'] else '❌'} | {'sí' if v['cumple'] else 'no'} |")
        bad = [c for c, v in res['copias'].items() if not v['cumple']]
        L += ['', ('**Criterio 3 cumplido con copias por clase.**' if not bad else
                   f"**Criterio 3 no se cumple en: {', '.join(bad)}** (la copia tampoco llega al umbral; no se usa).")]
    res['criterio_3'] = all(v['cumple'] for v in res['copias'].values())
    txt = '\n'.join(L) + '\n'
    (runs / 'clases_report.md').write_text(txt, encoding='utf-8')
    (runs / 'clases_result.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float),
                                             encoding='utf-8')
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    res = run(a)
    sys.stdout.reconfigure(encoding='utf-8')
    print((Path(os.path.expanduser(a.runs)) / 'clases_report.md').read_text(encoding='utf-8'))
    return 0 if res is not None else 1


if __name__ == '__main__':
    sys.exit(main())
