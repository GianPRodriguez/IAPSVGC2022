"""Informe y decisión de §4.60: BC solo M-D frente a preentrenar con M-C y ajustar con M-D.

Brazos (3 semillas cada uno): ``md`` = desde cero solo con M-D; ``pre`` = M-C y después ajuste con M-D; ``gana`` = como
``pre``, pero en el ajuste las decisiones de partidas perdidas pesan la mitad.

- **R-BC1 (combate)** y **R-BC2 (vista previa)**: la NLL en jugadores M-D de prueba de ``pre`` es menor que la de ``md``.
  Por fila se promedian las 3 semillas; un lado, remuestreo por jugador, Holm (m = 2, α = 0,05) y al menos 2 de 3
  semillas a favor.
- **R-BC3 (partidas ganadas)**: solo si R-BC1 ✅. ``gana`` reemplaza a ``pre`` si F' le gana menos (IC 95 % pareado que
  excluye 0) y su NLL en las decisiones de partidas **ganadas** no empeora más del 1 %.
- **Fuerza de ``pre`` frente a ``md``** contra F': descriptiva.

- **Curva de datos (R-BC4, informativa):** el ganador de cada pieza con el 25, 50 y 100 % de las series M-D de
  entrenamiento. «Faltan datos» si el 100 % baja la NLL frente al 50 % (mismo criterio y Holm, m = 2).

    python -m showdown.human_bc.bc_pretrain_report curva --data DIR --root DIR    # curva.md / curva.json (tras decide)
    python -m showdown.human_bc.bc_pretrain_report nll --data DIR --root DIR      # nll.json y semilla de cada brazo
    python -m showdown.human_bc.bc_pretrain_report decide --root DIR              # pretrain.md / pretrain.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ARMS = ('md', 'pre', 'gana')
SEEDS = (0, 1, 2)
ALPHA, NI, MIN_PLAYERS = 0.05, 0.01, 10
CLASSES = ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')


def boot(old: np.ndarray, new: np.ndarray, n: np.ndarray, players: np.ndarray, boots: int = 10000, seed: int = 460) -> dict:
    """Diferencia de NLL (nuevo − viejo) por jugador, con p de un lado para «nuevo < viejo»."""
    if n.sum() == 0:
        return {'n': 0, 'jugadores': 0}
    _u, g = np.unique(players, return_inverse=True)
    k = int(g.max()) + 1
    dd = np.bincount(g, weights=new - old, minlength=k)
    c = np.bincount(g, weights=n, minlength=k)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(0, boots, 1000):
        ix = rng.integers(0, k, size=(1000, k))
        out.append(dd[ix].sum(1) / np.maximum(c[ix].sum(1), 1e-9))
    b = np.concatenate(out)
    return {'n': int(n.sum()), 'jugadores': k, 'nll_viejo': float(old.sum() / n.sum()),
            'nll_nuevo': float(new.sum() / n.sum()), 'dif': float((new - old).sum() / n.sum()),
            'lo': float(np.quantile(b, 0.025)), 'hi': float(np.quantile(b, 0.975)),
            'lim_sup_95': float(np.quantile(b, 0.95)), 'p': float((1 + (b >= 0).sum()) / (1 + len(b)))}


def holm(ps: Dict[str, float], alpha: float = ALPHA) -> Dict[str, dict]:
    out, prev, m = {}, 0.0, len(ps)
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        prev = max(prev, min(1.0, (m - i) * p))
        out[k] = {'p': p, 'p_holm': prev, 'pasa': prev < alpha}
    return out


def improves(row: dict, h: dict) -> bool:
    return bool(h['pasa'] and row['dif'] < 0 and row['jugadores'] >= MIN_PLAYERS
                and sum(x < 0 for x in row['por_semilla']) >= 2)


def _pair(sums: Dict[tuple, np.ndarray], a, b, n, players, m) -> dict:
    mean = lambda x: np.mean([sums[(x, s)] for s in SEEDS], axis=0)  # noqa: E731
    r = boot(mean(a)[m], mean(b)[m], n[m], players[m])
    if r['n']:
        r['por_semilla'] = [float((sums[(b, s)] - sums[(a, s)])[m].sum() / n[m].sum()) for s in SEEDS]
    return r


def cmd_nll(data: Path, root: Path, device: str) -> dict:
    from showdown.human_bc.bc_compare import combat_nll, preview_nll
    from showdown.human_bc.preview_bc import load_rows
    from showdown.human_bc.train_bc import load_dataset
    res: Dict[str, dict] = {}
    pieces = (('combate', load_dataset(data), combat_nll, lambda a, s: root / f'{a}_s{s}' / 'bc.pt', ARMS),
              ('vista previa', load_rows(data)[0], preview_nll, lambda a, s: root / f'pv_{a}_s{s}' / 'preview_bc.pt', ARMS[:2]))
    for name, d, fn, path, arms in pieces:
        if not (d['reg'] == 1).all():
            raise ValueError(f'{name}: el conjunto de comparación debe ser solo M-D')
        va, te = (np.flatnonzero(d['split'] == i) for i in (1, 2))
        val, sums, n = {}, {}, None
        for a in arms:
            for s in SEEDS:
                sv, nv = fn(path(a, s), d, va, device)
                val[f'{a}_s{s}'] = float(sv.sum() / max(1.0, nv.sum()))
                sums[(a, s)], n = fn(path(a, s), d, te, device)
        pl, cls, won = d['jugador'][te], d['clase'][te], d['gano'][te]
        r = {'val': val, 'semilla': {a: min(SEEDS, key=lambda s: val[f'{a}_s{s}']) for a in arms}}
        every = np.ones(len(te), dtype=bool)
        r['pre_md'] = _pair(sums, 'md', 'pre', n, pl, every)
        r['pre_md_clase'] = {c: _pair(sums, 'md', 'pre', n, pl, cls == c) for c in CLASSES if (cls == c).any()}
        if 'gana' in arms:
            r['gana_pre'] = _pair(sums, 'pre', 'gana', n, pl, every)
            r['gana_pre_ganadas'] = _pair(sums, 'pre', 'gana', n, pl, won == 1)
        res[name] = r
        print(f'[bc_pretrain] {name}: {json.dumps(r["pre_md"])}', flush=True)
    (root / 'nll.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    return res


def curve(sums: Dict[str, dict], n: Dict[str, np.ndarray], pl: Dict[str, np.ndarray]) -> dict:
    """``sums[pieza][(parte, semilla)]`` con partes 25, 50 y 100. Dice si el 100 % todavía mejora al 50 %."""
    out: Dict[str, dict] = {}
    for p, s in sums.items():
        every = np.ones(len(n[p]), dtype=bool)
        out[p] = {'50-25': _pair(s, 25, 50, n[p], pl[p], every), '100-50': _pair(s, 50, 100, n[p], pl[p], every)}
    h = holm({p: out[p]['100-50']['p'] for p in out})
    for p in out:
        out[p]['p_holm'] = h[p]['p_holm']
        out[p]['faltan_datos'] = improves(out[p]['100-50'], h[p])
    return out


def cmd_curve(data: Path, root: Path, device: str) -> dict:
    from showdown.human_bc.bc_compare import combat_nll, preview_nll
    from showdown.human_bc.preview_bc import load_rows
    from showdown.human_bc.train_bc import load_dataset
    dec = json.loads((root / 'pretrain.json').read_text(encoding='utf-8'))
    sums, n, pl = {}, {}, {}
    for name, d, fn, pre, f, arm in (('combate', load_dataset(data), combat_nll, '', 'bc.pt', dec['combate']),
                                     ('vista previa', load_rows(data)[0], preview_nll, 'pv_', 'preview_bc.pt', dec['vista_previa'])):
        te = np.flatnonzero(d['split'] == 2)
        sums[name], pl[name] = {}, d['jugador'][te]
        for part, a in ((25, 'c25'), (50, 'c50'), (100, arm)):
            for s in SEEDS:
                sums[name][(part, s)], n[name] = fn(root / f'{pre}{a}_s{s}' / f, d, te, device)
    r = curve(sums, n, pl)
    (root / 'curva.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8')
    (root / 'curva.md').write_text(curve_md(r), encoding='utf-8')
    return r


def curve_md(r: dict) -> str:
    L = ['# Curva de datos del BC (protocolo §4.60, R-BC4)', '',
         '| Pieza | NLL 25 % | NLL 50 % | NLL 100 % | 50 → 100 % [IC 95 %] | p Holm | Lectura |', '|---|---|---|---|---|---|---|']
    for p, x in r.items():
        a, b = x['50-25'], x['100-50']
        L.append(f"| {p} | {a['nll_viejo']:.3f} | {a['nll_nuevo']:.3f} | {b['nll_nuevo']:.3f} | {b['dif']:+.3f} "
                 f"[{b['lo']:+.3f}, {b['hi']:+.3f}] | {x['p_holm']:.4f} | "
                 f"{'faltan datos' if x['faltan_datos'] else 'sin mejora demostrada con más datos'} |")
    return '\n'.join(L) + '\n'


def strength(diag: Path) -> Dict[str, List[int]]:
    """Resultados de F' contra cada brazo, emparejados por número de partida (1 = gana F')."""
    out: Dict[str, Dict[tuple, int]] = {}
    for a in ARMS:
        out[a] = {}
        for c in CLASSES:
            d = json.loads((diag / f'fuerza_{a}_{c.replace(" ", "_")}.json').read_text(encoding='utf-8'))
            for g in d['partidas']:
                out[a][(c, int(g['g']))] = -1 if g.get('res') not in ('win', 'loss') else int(g['res'] == 'win')
    keys = [k for k in out['md'] if all(out[a].get(k, -1) >= 0 for a in ARMS)]
    return {a: [out[a][k] for k in sorted(keys)] for a in ARMS}


def paired_ci(x: List[int], y: List[int], boots: int = 10000, seed: int = 461) -> dict:
    d = np.asarray(y, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    if not len(d):
        return {'pares': 0}
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(boots)])
    return {'pares': len(d), 'x': 100 * float(np.mean(x)), 'y': 100 * float(np.mean(y)), 'dif': 100 * float(d.mean()),
            'lo': 100 * float(np.quantile(b, 0.025)), 'hi': 100 * float(np.quantile(b, 0.975))}


def decide(nll: dict, wins: Dict[str, List[int]]) -> dict:
    c, v = nll['combate'], nll['vista previa']
    h = holm({'R-BC1': c['pre_md']['p'], 'R-BC2': v['pre_md']['p']})
    r1, r2 = improves(c['pre_md'], h['R-BC1']), improves(v['pre_md'], h['R-BC2'])
    f_pre, f_gana = paired_ci(wins['md'], wins['pre']), paired_ci(wins['pre'], wins['gana'])
    gw = c['gana_pre_ganadas']
    r3 = bool(r1 and f_gana.get('hi', 1) < 0 and gw.get('n') and gw['lim_sup_95'] <= NI * gw['nll_viejo'])
    arm = 'gana' if r3 else 'pre' if r1 else 'md'
    pv = 'pre' if r2 else 'md'
    return {'holm': h, 'R-BC1': r1, 'R-BC2': r2, 'R-BC3': r3, 'fuerza_pre_md': f_pre, 'fuerza_gana_pre': f_gana,
            'combate': arm, 'semilla_combate': c['semilla'][arm], 'vista_previa': pv,
            'semilla_vista_previa': v['semilla'][pv]}


def markdown(nll: dict, r: dict) -> str:
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L = ['# BC: solo M-D frente a M-C con ajuste M-D (protocolo §4.60)', '',
         '| Pieza | Comparación | Decisiones | Jugadores | NLL antes | NLL después | Diferencia [IC 95 %] | Por semilla |',
         '|---|---|---|---|---|---|---|---|']
    for p, k, t in (('combate', 'pre_md', 'pre − md'), ('vista previa', 'pre_md', 'pre − md'),
                    ('combate', 'gana_pre', 'gana − pre'), ('combate', 'gana_pre_ganadas', 'gana − pre, solo ganadas')):
        x = nll[p][k]
        if x.get('n'):
            L.append(f"| {p} | {t} | {x['n']} | {x['jugadores']} | {x['nll_viejo']:.3f} | {x['nll_nuevo']:.3f} | "
                     f"{x['dif']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] | {', '.join(f'{y:+.3f}' for y in x['por_semilla'])} |")
    L += ['', "| Fuerza (victorias de F'; menos = BC más fuerte) | Pares | Antes | Después | Diferencia [IC 95 %] |",
          '|---|---|---|---|---|']
    for k, t in (('fuerza_pre_md', 'pre − md'), ('fuerza_gana_pre', 'gana − pre')):
        x = r[k]
        if x['pares']:
            L.append(f"| {t} | {x['pares']} | {x['x']:.1f} % | {x['y']:.1f} % | {x['dif']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}] |")
    L += ['', '## Por arquetipo (descriptivo, pre − md)', '', '| Pieza | Clase | Decisiones | Jugadores | Diferencia |',
          '|---|---|---|---|---|']
    for p in nll:
        for c, x in nll[p]['pre_md_clase'].items():
            if x.get('n'):
                L.append(f"| {p} | {c} | {x['n']} | {x['jugadores']} | {x['dif']:+.3f} |")
    L += ['', '## Decisión', '', f"- R-BC1 (combate): {ok(r['R-BC1'])}, p Holm = {r['holm']['R-BC1']['p_holm']:.4f}",
          f"- R-BC2 (vista previa): {ok(r['R-BC2'])}, p Holm = {r['holm']['R-BC2']['p_holm']:.4f}",
          f"- R-BC3 (partidas ganadas): {ok(r['R-BC3'])}",
          f"- Queda: combate `{r['combate']}` s{r['semilla_combate']}, vista previa `{r['vista_previa']}` s{r['semilla_vista_previa']}."]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('cmd', choices=('nll', 'decide', 'curva'))
    ap.add_argument('--data')
    ap.add_argument('--root', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    root = Path(os.path.expanduser(a.root))
    if a.cmd in ('nll', 'curva'):
        import torch
        (cmd_nll if a.cmd == 'nll' else cmd_curve)(Path(os.path.expanduser(a.data)), root, a.device if torch.cuda.is_available() else 'cpu')
        return 0
    nll = json.loads((root / 'nll.json').read_text(encoding='utf-8'))
    r = decide(nll, strength(root / 'diag'))
    (root / 'pretrain.json').write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding='utf-8')
    (root / 'pretrain.md').write_text(markdown(nll, r), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
