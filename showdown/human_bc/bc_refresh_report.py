"""Informe y decisión de §4.70: el BC vigente frente al reajustado con todas las partidas M-D que hay hoy.

Misma receta que ganó en §4.60, 3 semillas por pieza: combate = etapa M-C ya entrenada y ajuste con M-D (``pre``); vista
previa = v2.1b y ajuste con M-D (``pv_md``). Los dos se miden en las mismas decisiones de jugadores que ninguno vio.

- **R-AC1 (combate)** y **R-AC2 (vista previa)**: la pieza nueva se adopta si no es peor, con margen: el límite superior
  del 95 % (un lado, por jugador) de la diferencia de NLL queda por debajo de +0,01, con al menos 10 jugadores.
  «Mejora demostrada» es otra cosa, y se informa aparte: p con Holm (m = 2) y 2 de 3 semillas a favor.
- **R-AC3 (juego)**: si F' le gana más al BC nuevo que al vigente (IC 95 % pareado que excluye 0), sigue el vigente entero.

    python -m showdown.human_bc.bc_refresh_report nll --data DIR --old DIR --root DIR     # nll.json, con la decisión por pieza
    python -m showdown.human_bc.bc_refresh_report decide --root DIR                       # refresh.md / refresh.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

from showdown.human_bc.bc_pretrain_report import CLASSES, MIN_PLAYERS, SEEDS, _pair, holm, improves, paired_ci

MARGIN = 0.01
PIECES = {'combate': ('pre', 'new', 'bc.pt'), 'vista previa': ('pv_md', 'pv_new', 'preview_bc.pt')}


def rule(row: dict) -> bool:
    return bool(row.get('jugadores', 0) >= MIN_PLAYERS and row['lim_sup_95'] < MARGIN)


def cmd_nll(data: Path, old: Path, root: Path, device: str) -> dict:
    from showdown.human_bc.bc_compare import combat_nll, preview_nll
    from showdown.human_bc.preview_bc import load_rows
    from showdown.human_bc.train_bc import load_dataset
    sets = {'combate': (load_dataset(data), combat_nll), 'vista previa': (load_rows(data)[0], preview_nll)}
    res: Dict[str, dict] = {}
    for p, (d, fn) in sets.items():
        if not (d['reg'] == 1).all():
            raise ValueError(f'{p}: el conjunto de comparación debe ser solo M-D')
        o, n_, f = PIECES[p]
        va, te = (np.flatnonzero(d['split'] == i) for i in (1, 2))
        sums, val, n = {}, {}, None
        for s in SEEDS:
            sums[('vigente', s)], n = fn(old / f'{o}_s{s}' / f, d, te, device)
            sums[('nuevo', s)], n = fn(root / f'{n_}_s{s}' / f, d, te, device)
            sv, nv = fn(root / f'{n_}_s{s}' / f, d, va, device)
            val[s] = float(sv.sum() / max(1.0, nv.sum()))
        pl, cls = d['jugador'][te], d['clase'][te]
        r = _pair(sums, 'vigente', 'nuevo', n, pl, np.ones(len(te), dtype=bool))
        r['clases'] = {c: _pair(sums, 'vigente', 'nuevo', n, pl, cls == c)['dif'] for c in CLASSES if (cls == c).any()}
        r.update(val=val, semilla=min(SEEDS, key=lambda s: val[s]), adopta=rule(r))
        res[p] = r
    h = holm({p: r['p'] for p, r in res.items()})
    for p, r in res.items():
        r['p_holm'], r['mejora'] = h[p]['p_holm'], improves(r, h[p])
    (root / 'nll.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    return res


def strength(diag: Path) -> Dict[str, List[int]]:
    """Partidas de F' contra cada BC, emparejadas por clase y número de partida (1 = gana F')."""
    out: Dict[str, Dict[tuple, int]] = {}
    for a in ('vigente', 'nuevo'):
        out[a] = {(c, int(g['g'])): int(g['res'] == 'win') for c in CLASSES
                  for g in json.loads((diag / f'fuerza_{a}_{c.replace(" ", "_")}.json').read_text(encoding='utf-8'))['partidas']
                  if g.get('res') in ('win', 'loss')}
    keys = sorted(set(out['vigente']) & set(out['nuevo']))
    return {a: [out[a][k] for k in keys] for a in out}


def decide(nll: dict, wins: Dict[str, List[int]]) -> dict:
    f = paired_ci(wins['vigente'], wins['nuevo'])
    ok = not (f.get('pares') and f['lo'] > 0)
    use = {p: bool(nll[p]['adopta'] and ok) for p in PIECES}
    return {'R-AC1': nll['combate']['adopta'], 'R-AC2': nll['vista previa']['adopta'], 'R-AC3': ok, 'fuerza': f,
            'combate_nuevo': use['combate'], 'vista_previa_nueva': use['vista previa']}


def markdown(nll: dict, r: dict) -> str:
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L = ['# BC reajustado con las partidas M-D nuevas (protocolo §4.70)', '',
         '| Pieza | Decisiones | Jugadores | NLL vigente | NLL nuevo | Diferencia [IC 95 %] | Por semilla | ¿Mejora demostrada? | No es peor |',
         '|---|---|---|---|---|---|---|---|---|']
    for p, k in (('combate', 'R-AC1'), ('vista previa', 'R-AC2')):
        x = nll[p]
        L.append(f"| {p} | {x['n']} | {x['jugadores']} | {x['nll_viejo']:.3f} | {x['nll_nuevo']:.3f} | {x['dif']:+.3f} "
                 f"[{x['lo']:+.3f}, {x['hi']:+.3f}] | {', '.join(f'{y:+.3f}' for y in x['por_semilla'])} | "
                 f"{'sí' if x['mejora'] else 'no'} (p Holm {x['p_holm']:.4f}) | {k} {ok(r[k])} |")
    f = r['fuerza']
    L += ['', "| Victorias de F' (menos = BC más fuerte) | Pares | Contra el vigente | Contra el nuevo | Diferencia [IC 95 %] | R-AC3 |",
          '|---|---|---|---|---|---|',
          f"| 5 clases | {f['pares']} | {f['x']:.1f} % | {f['y']:.1f} % | {f['dif']:+.1f} [{f['lo']:+.1f}, {f['hi']:+.1f}] | {ok(r['R-AC3'])} |",
          '', f"Queda: combate {'nuevo' if r['combate_nuevo'] else 'vigente'}; vista previa "
          f"{'nueva' if r['vista_previa_nueva'] else 'vigente'}."]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=('nll', 'decide'))
    ap.add_argument('--data')
    ap.add_argument('--old')
    ap.add_argument('--root', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    x = lambda p: Path(os.path.expanduser(p))  # noqa: E731
    root = x(a.root)
    if a.cmd == 'nll':
        import torch
        cmd_nll(x(a.data), x(a.old), root, a.device if torch.cuda.is_available() else 'cpu')
        return 0
    nll = json.loads((root / 'nll.json').read_text(encoding='utf-8'))
    r = decide(nll, strength(root / 'diag'))
    (root / 'refresh.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8')
    (root / 'refresh.md').write_text(markdown(nll, r), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
