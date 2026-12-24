"""Compara el BC vigente (md1) con el reentrenado con más datos M-D (docs/human_bc_spec.md §27; protocolo §4.51).

Los dos modelos se miden sobre las **mismas decisiones** de jugadores que ninguno vio (la división por jugador es un hash
estable, así que los jugadores de prueba del conjunto nuevo tampoco estaban en el entrenamiento de md1), por separado en
M-D y M-C. El intervalo es por jugador (remuestreo de jugadores), de un solo lado al 95 %.

- **Elección de la cuota M-D** (0,10, 0,25 o 0,50): menor NLL M-D en **validación**; la prueba no interviene.
- **R-B (adopción)**: el nuevo reemplaza al vigente si en prueba M-D la diferencia de NLL es < 0 con su límite superior
  < 0, y en M-C el límite superior no pasa del ``NI`` = 1 % de la NLL vigente. Con menos de ``MIN_PLAYERS`` = 10
  jugadores M-D de prueba no se adopta (sin potencia).
- Combate (m3, el compañero de entrenamiento) y vista previa se deciden por separado.

    python -m showdown.human_bc.bc_compare --data DIR --old ~/iapsvgc_runs/md1/bc \
        --new s10=DIR s25=DIR s50=DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

MIN_PLAYERS, NI = 10, 0.01
REGS = {'md': 1, 'mc': 0}
MODELS = ('m1', 'm2', 'm3')


def paired(old: np.ndarray, new: np.ndarray, n: np.ndarray, players: np.ndarray, boots: int = 4000,
           seed: int = 451) -> dict:
    """Diferencia de NLL media (nuevo − vigente) con límite de un lado al 95 % remuestreando jugadores.

    ``old`` / ``new``: suma de NLL por fila; ``n``: decisiones por fila."""
    if n.sum() == 0:
        return {'n': 0, 'jugadores': 0}
    _u, g = np.unique(players, return_inverse=True)
    k = int(g.max()) + 1
    so, sn, sc = (np.bincount(g, weights=x, minlength=k) for x in (old, new, n))
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, k, size=(boots, k))
    c = np.maximum(sc[ix].sum(1), 1e-9)
    d = (sn - so)[ix].sum(1) / c
    return {'n': int(n.sum()), 'jugadores': k, 'nll_vigente': float(so.sum() / sc.sum()),
            'nll_nuevo': float(sn.sum() / sc.sum()), 'dif': float((sn - so).sum() / sc.sum()),
            'lim_sup_95': float(np.quantile(d, 0.95)), 'lim_inf_95': float(np.quantile(d, 0.05))}


def decide(md: dict, mc: dict) -> Tuple[bool, str]:
    if md.get('jugadores', 0) < MIN_PLAYERS:
        return False, f"sin potencia: {md.get('jugadores', 0)} jugadores M-D de prueba (mínimo {MIN_PLAYERS})"
    better = md['dif'] < 0 and md['lim_sup_95'] < 0
    keeps = not mc.get('n') or mc['lim_sup_95'] <= NI * mc['nll_vigente']
    return better and keeps, (f"M-D {'mejora' if better else 'no mejora'} ({md['dif']:+.3f}, límite {md['lim_sup_95']:+.3f}); "
                              f"M-C {'se mantiene' if keeps else 'empeora'}"
                              + (f" ({mc['dif']:+.3f}, límite {mc['lim_sup_95']:+.3f})" if mc.get('n') else ' (sin datos)'))


# --------------------------------------------------------------------------- NLL por fila


def combat_nll(path: Path, d: dict, idx: np.ndarray, device: str, batch: int = 2048) -> Tuple[np.ndarray, np.ndarray]:
    """(suma de NLL de los dos slots, decisiones) por fila."""
    import torch

    from showdown.human_bc.plan_obs import normalize_rating, rating_column
    from showdown.human_bc.train_bc import build_agent, gather_obs, history_index, set_nll, teacher_a1
    from showdown.rl.constants import obs_dim_for
    agent, _ = build_agent(str(path), device)
    net, dim = agent.net, agent.obs_dim
    net.eval()
    col = rating_column(obs_dim_for(True)) if getattr(agent.cfg, 'rating_cond', False) else None
    k = int(getattr(agent.cfg, 'turn_memory', 0) or 0)   # §4.62
    hist = history_index(d, k) if k else None
    nll, cnt = np.zeros(len(idx)), np.zeros(len(idx))
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            ob = gather_obs(d['obs'], b, hist, dim)
            if col is not None:
                rt = np.array([normalize_rating(float(r), agent.cfg.rating_min, agent.cfg.rating_max)
                               for r in d['rating'][b]], dtype=np.float32)
                if hist is None:
                    ob[:, col] = rt
                else:  # mismo jugador y partida: mismo rating en toda la historia
                    ob.reshape(len(b), k, -1)[:, :, col] = np.where(hist[b] >= 0, rt[:, None], 0.0)
            T = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
            a1 = T(teacher_a1(d['y0'][b], np.random.default_rng(0)))
            z1, z2, _v = net(T(ob), a1=a1)
            for z, m, y in ((z1, d['mask0'][b], d['y0'][b]), (z2, d['mask1'][b], d['y1'][b])):
                v, has = set_nll(z, T(m), T(y), torch)
                nll[s:s + len(b)] += v.double().cpu().numpy()
                cnt[s:s + len(b)] += has.double().cpu().numpy()
    return nll, cnt


def preview_nll(path: Path, d: dict, idx: np.ndarray, device: str, batch: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    from showdown.human_bc.preview_bc import build_agent, obs_cols, set_nll
    agent, _ = build_agent(str(path), device)
    torch = agent._torch
    agent.net.eval()
    out = np.zeros(len(idx))
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            j = idx[s:s + batch]
            z = agent._masked_logits(agent.net(torch.as_tensor(d['obs'][j][:, :obs_cols(agent)], device=agent.device))[0],
                                     torch.as_tensor(d['mask'][j].astype(np.float32), device=agent.device))
            out[s:s + len(j)] = set_nll(z, torch.as_tensor(d['y'][j], device=agent.device), torch).cpu().numpy()
    return out, np.ones(len(idx))


def compare(kind: str, fn, d: dict, old: Path, new: Dict[str, Path], device: str) -> dict:
    """Elige la cuota con validación M-D y compara en prueba contra el vigente."""
    va = np.flatnonzero((d['split'] == 1) & (d['reg'] == 1))
    val = {}
    for k, p in new.items():
        s, n = fn(p, d, va, device)
        val[k] = float(s.sum() / max(1.0, n.sum()))
    pick = min(val, key=lambda k: (val[k], k))
    te = np.flatnonzero(d['split'] == 2)
    so, n = fn(old, d, te, device)
    sn, _ = fn(new[pick], d, te, device)
    res = {'val_md': val, 'elegido': pick, 'ruta': str(new[pick]), 'vigente': str(old)}
    for r, code in REGS.items():
        m = d['reg'][te] == code
        res[r] = paired(so[m], sn[m], n[m], d['jugador'][te][m])
        res[r]['por_clase'] = {str(c): paired(so[m & (d['clase'][te] == c)], sn[m & (d['clase'][te] == c)],
                                              n[m & (d['clase'][te] == c)], d['jugador'][te][m & (d['clase'][te] == c)])
                               for c in np.unique(d['clase'][te][m])}
    res['adoptar'], res['motivo'] = decide(res['md'], res['mc'])
    print(f"[bc_compare] {kind}: {pick}; {res['motivo']}", flush=True)
    return res


def markdown(res: dict) -> str:
    L = ['# BC con los datos M-D nuevos frente al de md1', '',
         '| Pieza | Regulación | Decisiones | Jugadores | NLL md1 | NLL nuevo | Diferencia | Límite sup. 95 % |',
         '|---|---|---|---|---|---|---|---|']
    for k, r in res.items():
        for g in REGS:
            x = r[g]
            if x.get('n'):
                L.append(f"| {k} ({r['elegido']}) | {g.upper()} | {x['n']} | {x['jugadores']} | {x['nll_vigente']:.3f} | "
                         f"{x['nll_nuevo']:.3f} | {x['dif']:+.3f} | {x['lim_sup_95']:+.3f} |")
    L += ['', '## M-D por arquetipo (descriptivo)', '', '| Pieza | Clase | Decisiones | Jugadores | Diferencia |',
          '|---|---|---|---|---|']
    for k, r in res.items():
        for c, x in r['md'].get('por_clase', {}).items():
            if x.get('n'):
                L.append(f"| {k} | {c} | {x['n']} | {x['jugadores']} | {x['dif']:+.3f} |")
    L += ['', '## Decisión (R-B)', ''] + [f"- **{k}**: {'se adopta' if r['adoptar'] else 'se queda el de md1'}. {r['motivo']}."
                                           for k, r in res.items()]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--old', required=True, help='carpeta bc de md1 (m1, m2, m3, preview)')
    ap.add_argument('--new', nargs='+', required=True, help='nombre=carpeta')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    import torch

    from showdown.human_bc.preview_bc import load_rows
    from showdown.human_bc.train_bc import load_dataset
    dev = a.device if torch.cuda.is_available() else 'cpu'
    x = lambda p: Path(os.path.expanduser(p))  # noqa: E731
    new = {k: x(p) for k, p in (s.split('=', 1) for s in a.new)}
    d = load_dataset(x(a.data))
    res = {m: compare(m, combat_nll, d, x(a.old) / m / 'bc.pt', {k: p / m / 'bc.pt' for k, p in new.items()}, dev)
           for m in MODELS}
    pv, _st = load_rows(x(a.data))
    res['vista previa'] = compare('vista previa', preview_nll, pv, x(a.old) / 'preview' / 'preview_bc.pt',
                                  {k: p / 'preview' / 'preview_bc.pt' for k, p in new.items()}, dev)
    out = x(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bc_compare.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    (out / 'bc_compare.md').write_text(markdown(res), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
