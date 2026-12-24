"""Cabeza de vista previa del BC (baseline 5, docs/human_bc_spec.md §4, protocolo §4.26).

Imita qué 4 trae el jugador humano y quiénes abren, con la red de la vista previa de PPO
(``PreviewActorCritic`` sobre la obs de vista previa v2.1) y se guarda con ``PreviewPPOAgent.save``: el rival
``human_bc`` la carga con ``HUMAN_BC_PREVIEW`` como cualquier vista previa congelada.

- **Datos:** ``preview.jsonl.gz`` del conversor (hoja propia completa con reparto estándar de stat points, hoja
  rival pública, abridores y llevados vistos en el log). El orden de la hoja propia es el del equipo, el mismo que
  indexa ``/team``.
- **Etiqueta = conjunto:** las formaciones cuyo par de abridores es el observado y cuya reserva contiene a los
  llevados vistos (si la partida terminó antes de que entraran los 4, la reserva queda abierta). Pérdida
  −log Σ p(a), como en combate. Con la máscara canónica (90 formaciones) hay una sola formación compatible si se
  vieron los 4.
- **Pesos:** los del combate (rating, tope del 3 % por jugador, balance de arquetipos).
- **Variantes:** desde cero y desde la vista previa de PPO v4 (``--init``); se elige la de menor NLL de
  validación. Comparación descriptiva con la vista previa de PPO v4 sobre la prueba (jugadores no vistos).

    python -m showdown.human_bc.preview_bc --data ~/iapsvgc_data/human_bc_dataset \
        --out ~/iapsvgc_runs/human_bc/preview --init ~/iapsvgc_runs/preview_v21b/preview_s0/best.pt
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SPLIT_NAMES = ('train', 'val', 'test')


# --------------------------------------------------------------------------- etiquetas


def own_index(sheet: Sequence[dict], nick: str) -> Optional[int]:
    """Posición en la hoja propia del Pokémon que entró con el apodo ``nick`` (o None)."""
    from showdown.human_bc.convert import battle_name
    from showdown.rl.series_memory import species_key
    for i, m in enumerate(sheet):
        if nick and (nick == battle_name(m) or nick == (m.get('name') or '')):
            return i
    k = species_key(nick)
    for i, m in enumerate(sheet):
        if k and k in (species_key(m.get('species')), species_key(m.get('name'))):
            return i
    return None


_DECODED: Optional[List[Tuple[int, int, int, int]]] = None


def _decoded() -> List[Tuple[int, int, int, int]]:
    global _DECODED
    if _DECODED is None:
        from showdown.rl.team_preview_action import N_ACTIONS, decode_preview_action
        _DECODED = [tuple(decode_preview_action(a)) for a in range(N_ACTIONS)]
    return _DECODED


def label_set(sheet: Sequence[dict], abre: Sequence[str], llevados: Sequence[str]) -> Optional[np.ndarray]:
    """Multi-hot de 360 formaciones compatibles con lo observado; None si no se pudo ubicar a los abridores."""
    idx_leads = [own_index(sheet, n) for n in list(abre)[:2]]
    idx_back = [own_index(sheet, n) for n in list(llevados)[2:4]]
    if len(idx_leads) < 2 or any(i is None for i in idx_leads) or any(i is None for i in idx_back):
        return None
    leads, back = set(idx_leads), set(idx_back)
    if len(leads) < 2 or len(sheet) < 4 or max(leads | back) >= 6:
        return None
    y = np.zeros(len(_decoded()), dtype=np.uint8)
    for a, (l1, l2, b1, b2) in enumerate(_decoded()):
        if {l1, l2} == leads and back <= {b1, b2} and max(l1, l2, b1, b2) < len(sheet):
            y[a] = 1
    return y if y.any() else None


# --------------------------------------------------------------------------- datos


def encode_row(row: dict, obs_abilities: bool = True, past=None) -> Tuple[np.ndarray, np.ndarray]:
    """(obs de vista previa, máscara legal) para una fila de ``preview.jsonl.gz``. Con ``past`` (partidas anteriores de
    la serie, ``preview_ctx.Past``) la obs lleva al final el contexto de §4.62."""
    from showdown.human_bc.teams import monset_from_sheet
    from showdown.rl.frozen_preview import _pad6
    from showdown.rl.team_preview_action import legal_mask
    from showdown.rl.team_preview_obs import (
        PreviewObsBundle,
        encode_preview_obs,
        mon_feat_from_monset,
        obs_abilities_scope,
    )
    own = [mon_feat_from_monset(monset_from_sheet(m), public_only=False) for m in row['propios'][:6]]
    foe = [mon_feat_from_monset(monset_from_sheet(m), public_only=True) for m in (row.get('rival') or [])[:6]]
    own, foe = _pad6(own), _pad6(foe)
    with obs_abilities_scope(obs_abilities):
        obs = encode_preview_obs(PreviewObsBundle(our=own, foe=foe))
    if past is not None:
        from showdown.human_bc.preview_ctx import ctx_vector
        obs = np.concatenate([obs, ctx_vector(own, foe, past, game=int(row.get('partida') or 0))])
    return obs.astype(np.float32), np.asarray(legal_mask(min(6, len(row['propios']))), dtype=np.uint8)


def load_rows(data: Path, limit: Optional[int] = None, ctx: bool = False) -> Tuple[Dict[str, np.ndarray], dict]:
    """``ctx`` (§4.62): añade a cada obs el contexto de la serie. Los modelos sin contexto leen solo la obs de siempre."""
    obs, masks, ys, meta = [], [], [], []
    st = {'filas': 0, 'sin_etiqueta': 0, 'error': 0}
    hist = None
    if ctx:
        from showdown.human_bc.preview_ctx import dataset_past, series_index
        with gzip.open(data / 'preview.jsonl.gz', 'rt', encoding='utf-8') as f:
            hist = series_index([json.loads(line) for line in f])
        st['con_historia'] = 0
    with gzip.open(data / 'preview.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            if limit and st['filas'] >= limit:
                break
            st['filas'] += 1
            row = json.loads(line)
            y = label_set(row['propios'], row.get('abre') or [], row.get('llevados') or [])
            if y is None:
                st['sin_etiqueta'] += 1
                continue
            try:
                past = dataset_past(row, *hist) if hist is not None else None
                o, m = encode_row(row, past=past)
            except Exception:  # noqa: BLE001 - especie fuera del dex
                st['error'] += 1
                continue
            if past:
                st['con_historia'] += 1
            obs.append(o)
            masks.append(m)
            ys.append(y)
            meta.append((row.get('jugador') or '?', int(row.get('rating') or 0), int(row.get('split') or 0),
                         row.get('clase') or '?', int(len(row.get('llevados') or []) >= 4), int(row.get('reg') or 0),
                         int(row.get('gano', -1)), float(row.get('serie_u', -1.0)), int(row.get('partida') or 0)))
    d = {'obs': np.stack(obs), 'mask': np.stack(masks), 'y': np.stack(ys),
         'jugador': np.array([m[0] for m in meta]), 'rating': np.array([m[1] for m in meta], dtype=np.int16),
         'split': np.array([m[2] for m in meta], dtype=np.int8), 'clase': np.array([m[3] for m in meta]),
         'completo': np.array([m[4] for m in meta], dtype=bool), 'reg': np.array([m[5] for m in meta], dtype=np.int8),
         'gano': np.array([m[6] for m in meta], dtype=np.int8), 'partida': np.array([m[8] for m in meta], dtype=np.int8),
         'serie_u': np.array([m[7] for m in meta], dtype=np.float64)}
    st['ejemplos'] = int(len(obs))
    from showdown.human_bc.train_bc import map_md_ratings
    map_md_ratings(d)  # rating M-D en escala M-C por percentil (como el combate)
    return d, st


# --------------------------------------------------------------------------- modelo


def build_agent(init: Optional[str], device: str):
    from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent, PreviewPPOConfig
    agent = PreviewPPOAgent(PreviewPPOConfig(device=device, canonical=True, obs_abilities=True))
    info = {'init': 'cero'}
    if init:
        agent.load(init, widen=True)  # vista previa M-C bajo PREVIEW_VOCAB=md: pesos ensanchados
        agent.cfg.device = device
        agent.net.to(agent.device)
        if not agent.cfg.obs_abilities:
            raise ValueError(f'{init}: vista previa anterior a v2.1 (sin habilidades); no es compatible')
        info = {'init': str(init), 'canonical': bool(agent.cfg.canonical)}
    return agent, info


def _save(agent, path: Path) -> None:
    """Guarda con ``device='cpu'`` en la config: el rival la carga en CPU."""
    dev = agent.cfg.device
    agent.cfg.device = 'cpu'
    try:
        agent.save(path)
    finally:
        agent.cfg.device = dev


def obs_cols(agent) -> int:
    """Columnas de la obs que lee este modelo (el conjunto puede llevar el contexto al final)."""
    from showdown.rl.team_preview_obs import OBS_DIM
    return OBS_DIM + int(agent.cfg.ctx_dim)


def set_nll(z, y, torch):
    """−log Σ_{a∈y} p(a) con logits ya enmascarados ``z``."""
    logp = torch.log_softmax(z, dim=-1)
    yb = y > 0
    lse = torch.logsumexp(logp.masked_fill(~yb, -1e9), dim=-1)
    return -lse


def evaluate(agent, d: Dict[str, np.ndarray], idx: np.ndarray, batch: int = 1024) -> dict:
    torch = agent._torch
    if len(idx) == 0:
        return {'n': 0}
    nll, top1, leads1, azar = [], [], [], []
    agent.net.eval()
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            j = idx[s:s + batch]
            o = torch.as_tensor(d['obs'][j][:, :obs_cols(agent)], device=agent.device)
            m = torch.as_tensor(d['mask'][j].astype(np.float32), device=agent.device)
            y = torch.as_tensor(d['y'][j], device=agent.device)
            logits, _v = agent.net(o)
            z = agent._masked_logits(logits, m)
            nll.append(set_nll(z, y, torch).cpu().numpy())
            a = torch.argmax(z, dim=-1)
            top1.append(y.gather(1, a[:, None]).squeeze(1).cpu().numpy() > 0)
            dec = np.array(_decoded())
            pred = dec[a.cpu().numpy()][:, :2]
            for r, row_y in enumerate(d['y'][j]):
                ok = np.nonzero(row_y)[0]
                leads1.append(set(pred[r].tolist()) == set(dec[ok[0]][:2].tolist()))
            legal = (z > -1e8).float()
            azar.append(((y > 0).float() * legal).sum(-1).cpu().numpy() / legal.sum(-1).clamp(min=1).cpu().numpy())
    agent.net.train()
    nll, top1, leads1, azar = map(np.concatenate, (nll, top1, [np.array(leads1)], azar))
    out = {'n': int(len(idx)), 'nll': float(nll.mean()), 'top1': float(top1.mean()),
           'abridores_top1': float(leads1.mean()), 'azar': float(azar.mean())}
    cls = d['clase'][idx]
    out['por_clase'] = {str(c): {'n': int((cls == c).sum()), 'top1': float(top1[cls == c].mean()),
                                 'nll': float(nll[cls == c].mean())} for c in np.unique(cls)}
    return out


def train(args) -> dict:
    import torch
    from showdown.human_bc.train_bc import sample_weights, val_groups
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    data = Path(os.path.expanduser(args.data))
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    agent, info = build_agent(args.init, args.device)
    if getattr(args, 'ctx', False):  # §4.62
        from showdown.human_bc.preview_ctx import CTX_DIM
        agent.add_ctx(CTX_DIM)
    d, st = load_rows(data, limit=getattr(args, 'limit', None), ctx=bool(agent.cfg.ctx_dim))
    idx = {s: np.nonzero(d['split'] == i)[0] for i, s in enumerate(SPLIT_NAMES)}
    from showdown.human_bc.train_bc import keep_frac
    idx[SPLIT_NAMES[0]] = keep_frac(d, idx[SPLIT_NAMES[0]])   # §4.60, curva de datos
    frozen = bool(getattr(args, 'freeze_base', False))   # §4.67: solo se entrena la rama de contexto
    params, mode = list(agent.net.parameters()), None
    if frozen:
        from showdown.human_bc.train_bc import freeze_base
        params, mode = freeze_base(agent.net, agent.net.ctx if agent.cfg.ctx_dim else None)
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    w = sample_weights(d, idx['train'])
    p = w / w.sum()
    steps = max(1, len(idx['train']) // args.batch)
    best, best_ep, bad = float('inf'), 0, 0
    groups = val_groups(d, idx['val'], 50)
    log = open(out / 'progress.jsonl', 'w', encoding='utf-8')
    t0 = time.time()
    if frozen:  # época 0: la red de origen también compite
        best = (sum(q * evaluate(agent, d, ix)['nll'] for q, ix in groups.values()) if groups
                else evaluate(agent, d, idx['val'])['nll'])
        _save(agent, out / 'preview_bc.pt')
    for ep in range(1, args.epochs + 1):
        if mode is not None:
            mode()
        tot = 0.0
        for _ in range(steps):
            j = rng.choice(idx['train'], size=args.batch, replace=True, p=p)
            o = torch.as_tensor(d['obs'][j], device=agent.device)
            m = torch.as_tensor(d['mask'][j].astype(np.float32), device=agent.device)
            y = torch.as_tensor(d['y'][j], device=agent.device)
            logits, _v = agent.net(o)   # sin rama de contexto el conjunto tampoco lo lleva
            loss = set_nll(agent._masked_logits(logits, m), y, torch).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tot += float(loss.item())
        val = evaluate(agent, d, idx['val'])
        if groups:
            val['nll'] = sum(q * evaluate(agent, d, ix)['nll'] for q, ix in groups.values())
        rec = {'epoca': ep, 'loss': tot / steps, 'val_nll': val.get('nll'), 'val_top1': val.get('top1'),
               'min': (time.time() - t0) / 60}
        log.write(json.dumps(rec) + '\n')
        log.flush()
        print(f'[preview_bc {args.name}] época {ep}: loss {rec["loss"]:.4f} val nll {val.get("nll", 0):.4f} '
              f'top1 {val.get("top1", 0):.3f}', flush=True)
        if val.get('n') and val['nll'] < best - 1e-4:
            best, best_ep, bad = val['nll'], ep, 0
            _save(agent, out / 'preview_bc.pt')
        else:
            bad += 1
            if bad >= args.patience:
                break
    log.close()
    if not (out / 'preview_bc.pt').exists():
        _save(agent, out / 'preview_bc.pt')
    agent.load(out / 'preview_bc.pt')
    agent.cfg.device = args.device
    agent.net.to(agent.device)
    res = {'nombre': args.name, **info, 'datos': st, 'n': {s: int(len(v)) for s, v in idx.items()},
           'mejor_epoca': best_ep, 'base_congelada': frozen, 'lr': args.lr, 'val': evaluate(agent, d, idx['val']), 'test': evaluate(agent, d, idx['test'])}
    if args.compare:
        ref, _ = build_agent(args.compare, args.device)
        res['test_ppo_v4'] = evaluate(ref, d, idx['test'])
    (out / 'preview_bc_result.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    return res


def report(runs: Path, names: Sequence[str]) -> str:
    """Elige la variante de menor NLL de validación y la copia a ``<runs>/elegido/preview_bc.pt``."""
    import shutil
    res = {}
    for n in names:
        f = runs / n / 'preview_bc_result.json'
        if f.is_file():
            res[n] = json.loads(f.read_text(encoding='utf-8'))
    if not res:
        return 'sin resultados'
    win = min(res, key=lambda n: res[n]['val']['nll'])
    L = ['# Vista previa del BC (baseline 5)', '',
         '| Variante | Arranque | NLL val | NLL prueba | Top-1 prueba | Abridores top-1 | Azar |', '|---|---|---|---|---|---|---|']
    for n, r in res.items():
        t = r['test']
        L.append(f"| {n} | {Path(str(r.get('init'))).name} | {r['val']['nll']:.3f} | {t['nll']:.3f} | "
                 f"{t['top1']:.3f} | {t['abridores_top1']:.3f} | {t['azar']:.3f} |")
    ref = res[win].get('test_ppo_v4')
    if ref:
        L.append(f"| PPO v4 (referencia) | — | — | {ref['nll']:.3f} | {ref['top1']:.3f} | "
                 f"{ref['abridores_top1']:.3f} | {ref['azar']:.3f} |")
    L += ['', f'**Elegida: {win}.**', '', '## Por clase (prueba, elegida)', '', '| Clase | n | Top-1 | NLL |',
          '|---|---|---|---|']
    for c, v in sorted(res[win]['test'].get('por_clase', {}).items()):
        L.append(f"| {c} | {v['n']} | {v['top1']:.3f} | {v['nll']:.3f} |")
    d = res[win].get('datos') or {}
    L += ['', f"- Filas: {d.get('filas')}; sin etiqueta (abridores no ubicados): {d.get('sin_etiqueta')}; "
              f"errores: {d.get('error')}."]
    txt = '\n'.join(L) + '\n'
    el = runs / 'elegido'
    el.mkdir(parents=True, exist_ok=True)
    shutil.copy2(runs / win / 'preview_bc.pt', el / 'preview_bc.pt')
    (el / 'ELEGIDO.txt').write_text(win + '\n', encoding='utf-8')
    (runs / 'preview_bc_report.md').write_text(txt, encoding='utf-8')
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='preview')
    ap.add_argument('--init', default=None)
    ap.add_argument('--compare', default=None)
    ap.add_argument('--ctx', action='store_true', help='contexto de la serie y de los planes en la entrada (§4.62)')
    ap.add_argument('--freeze-base', action='store_true', help='entrena solo la rama de contexto (§4.67; requiere --ctx)')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--report', nargs='*', default=None, help='solo el informe: nombres de las variantes en --out')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    if a.report is not None:
        print(report(Path(os.path.expanduser(a.out)), a.report))
        return 0
    res = train(a)
    print(json.dumps({k: res[k] for k in ('nombre', 'mejor_epoca', 'n')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
