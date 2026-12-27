"""Informe y decisión de §4.72, parte A: una copia del BC afinada por arquetipo frente al BC global.

Cada copia arranca del BC de combate vigente (``base_v7.env``) y se afina solo con las decisiones M-D de su clase, con 3
semillas. La vista previa no cambia.

- **R-CA1 (imita mejor):** NLL menor que la del global en las decisiones de esa clase, de jugadores que ninguno usó para
  entrenar. Un lado, remuestreo por jugador, Holm (m = 5), 2 de 3 semillas a favor y al menos 10 jugadores.
- **R-CA2 (no juega peor):** F' no gana más contra la copia que contra el global en las mismas partidas (diferencia ≤ 0).
  Solo se juega con las clases que pasan R-CA1.
- Se adopta la copia que pasa las dos. «Más fuerte demostrado» (IC 95 % bajo 0) se informa aparte.

    python -m showdown.human_bc.bc_class_report nll --data DIR --base bc.pt --root DIR   # nll.json y clases_cand/
    python -m showdown.human_bc.bc_class_report decide --root DIR                        # clases.md / clases.json y clases/
    python -m showdown.human_bc.bc_class_report uso informe.json clase                   # falla si la copia no jugó
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from showdown.human_bc.bc_pretrain_report import CLASSES, SEEDS, _pair, holm, improves, paired_ci
from showdown.human_bc.class_finetune import slug


def summarize(rows: Dict[str, dict]) -> Dict[str, dict]:
    h = holm({c: r.get('p', 1.0) for c, r in rows.items()})   # una clase sin datos también cuenta en m = 5
    for c, r in rows.items():
        r['p_holm'] = h[c]['p_holm']
        r['R-CA1'] = bool(r.get('n') and improves(r, h[c]))
    return rows


def publish(root: Path, dest: str, chosen: Dict[str, int]) -> None:
    """Deja en ``root/dest`` solo las copias elegidas ({clase: semilla})."""
    d = root / dest
    d.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        f = d / slug(c) / 'bc.pt'
        if c in chosen:
            f.parent.mkdir(exist_ok=True)
            shutil.copy2(root / f'{slug(c)}_s{chosen[c]}' / 'bc.pt', f)
        elif f.exists():   # resto de un intento anterior: no debe jugar
            f.unlink()


def cmd_nll(data: Path, base: Path, root: Path, device: str) -> dict:
    from showdown.human_bc.bc_compare import combat_nll
    from showdown.human_bc.train_bc import load_dataset
    d = load_dataset(data)
    if not (d['reg'] == 1).all():
        raise ValueError('el conjunto de comparación debe ser solo M-D')
    rows: Dict[str, dict] = {}
    for c in CLASSES:
        ix = {k: np.flatnonzero((d['split'] == i) & (d['clase'] == c)) for i, k in ((0, 'train'), (1, 'val'), (2, 'test'))}
        if not len(ix['test']) or not len(ix['val']):
            rows[c] = {'n': 0, 'jugadores': 0}
            continue
        g, n = combat_nll(base, d, ix['test'], device)
        gv, nv = combat_nll(base, d, ix['val'], device)
        sums, val = {('global', s): g for s in SEEDS}, {}
        for s in SEEDS:
            ck = root / f'{slug(c)}_s{s}' / 'bc.pt'
            sums[('copia', s)], _ = combat_nll(ck, d, ix['test'], device)
            val[s] = float(combat_nll(ck, d, ix['val'], device)[0].sum() / max(1.0, nv.sum()))
        r = _pair(sums, 'global', 'copia', n, d['jugador'][ix['test']], np.ones(len(ix['test']), dtype=bool))
        r.update(train=int(len(ix['train'])), val=val, val_global=float(gv.sum() / max(1.0, nv.sum())),
                 semilla=min(SEEDS, key=lambda s: val[s]))
        rows[c] = r
    summarize(rows)
    publish(root, 'clases_cand', {c: r['semilla'] for c, r in rows.items() if r['R-CA1']})
    (root / 'nll.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    return rows


def copies_used(report: dict, c: str) -> int:
    """Partidas que el rival jugó con la copia de la clase; error si alguna la jugó el BC general."""
    used: Dict[str, int] = {}

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == 'copias' and isinstance(v, dict):
                    for a, b in v.items():
                        used[a.replace(' ', '_')] = used.get(a.replace(' ', '_'), 0) + int(b)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(report)
    n = used.get(slug(c), 0)
    if not n or set(used) != {slug(c)}:
        raise ValueError(f'la copia de {c} no jugó todas sus partidas: {used}')
    return n


def strength(diag: Path, c: str) -> Dict[str, List[int]]:
    out = {}
    for a in ('global', 'copia'):
        rep = json.loads((diag / f'fuerza_{a}_{slug(c)}.json').read_text(encoding='utf-8'))
        if a == 'copia':
            copies_used(rep, c)
        out[a] = {int(g['g']): int(g['res'] == 'win') for g in rep['partidas'] if g.get('res') in ('win', 'loss')}
    keys = sorted(set(out['global']) & set(out['copia']))
    return {a: [out[a][k] for k in keys] for a in out}


def decide(rows: Dict[str, dict], wins: Dict[str, Dict[str, List[int]]]) -> dict:
    res: Dict[str, dict] = {}
    for c, r in rows.items():
        f: Optional[dict] = paired_ci(wins[c]['global'], wins[c]['copia']) if r['R-CA1'] else None
        ok2 = bool(f and f['pares'] and f['dif'] <= 0)
        res[c] = {'R-CA1': r['R-CA1'], 'R-CA2': ok2 if f else None, 'fuerza': f, 'adopta': bool(r['R-CA1'] and ok2),
                  'mas_fuerte_demostrado': bool(f and f['pares'] and f['hi'] < 0), 'semilla': r.get('semilla')}
    return {'clases': res, 'adoptadas': [c for c in res if res[c]['adopta']]}


def markdown(rows: Dict[str, dict], r: dict) -> str:
    ok = lambda b: '—' if b is None else '✅' if b else '❌'  # noqa: E731
    L = ['# Un BC por arquetipo frente al BC global (protocolo §4.72, parte A)', '',
         '| Clase | Decisiones de entrenamiento | Decisiones de prueba | Jugadores | NLL global | NLL copia | Diferencia [IC 95 %] | p Holm | R-CA1 |',
         '|---|---|---|---|---|---|---|---|---|']
    for c, x in rows.items():
        if not x['n']:
            L.append(f'| {c} | — | 0 | 0 | — | — | — | — | ❌ |')
            continue
        L.append(f"| {c} | {x['train']} | {x['n']} | {x['jugadores']} | {x['nll_viejo']:.3f} | {x['nll_nuevo']:.3f} | {x['dif']:+.3f} "
                 f"[{x['lo']:+.3f}, {x['hi']:+.3f}] | {x['p_holm']:.4f} | {ok(x['R-CA1'])} |")
    L += ['', "| Victorias de F' (menos = BC más fuerte) | Pares | Contra el global | Contra la copia | Diferencia [IC 95 %] | R-CA2 | ¿Más fuerte demostrado? |",
          '|---|---|---|---|---|---|---|']
    for c, x in r['clases'].items():
        f = x['fuerza']
        L.append(f'| {c} | — | — | — | no se jugó | — | — |' if not f or not f['pares'] else
                 f"| {c} | {f['pares']} | {f['x']:.1f} % | {f['y']:.1f} % | {f['dif']:+.1f} [{f['lo']:+.1f}, {f['hi']:+.1f}] | {ok(x['R-CA2'])} | "
                 f"{'sí' if x['mas_fuerte_demostrado'] else 'no'} |")
    L += ['', 'Copias adoptadas: ' + (', '.join(r['adoptadas']) or 'ninguna; sigue el BC global en todas las clases') + '.']
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=('nll', 'decide', 'uso'))
    ap.add_argument('rest', nargs='*')
    ap.add_argument('--data')
    ap.add_argument('--base')
    ap.add_argument('--root')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    x = lambda p: Path(os.path.expanduser(p))  # noqa: E731
    if a.cmd == 'uso':
        print('copia', a.rest[1], copies_used(json.loads(x(a.rest[0]).read_text(encoding='utf-8')), a.rest[1]), 'partidas')
        return 0
    root = x(a.root)
    if a.cmd == 'nll':
        import torch
        rows = cmd_nll(x(a.data), x(a.base), root, a.device if torch.cuda.is_available() else 'cpu')
        print(' '.join(slug(c) for c in CLASSES if rows[c]['R-CA1']))
        return 0
    rows = json.loads((root / 'nll.json').read_text(encoding='utf-8'))
    r = decide(rows, {c: strength(root / 'diag', c) for c in rows if rows[c]['R-CA1']})
    publish(root, 'clases', {c: r['clases'][c]['semilla'] for c in r['adoptadas']})
    (root / 'clases.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8')
    (root / 'clases.md').write_text(markdown(rows, r), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
