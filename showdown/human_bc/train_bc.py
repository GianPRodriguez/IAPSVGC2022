"""Entrenamiento del baseline 5 (BC, imitador humano), docs/human_bc_spec.md §4 y protocolo §4.26.

Red: la **misma** ``ActorCritic`` de PPO (obs de PPO v4: memoria de serie + corrección de habilidades); la cabeza de
valor no se entrena. El checkpoint se guarda con ``PPOAgent.save``, así el BC entra como rival congelado por el
mecanismo existente de rivales PPO (``PPO_FOE_CHECKPOINTS``) sin código nuevo.

Pérdida por slot (etiquetas por conjunto, §3): ``−log Σ_{a ∈ Y} softmax(z ⊙ máscara)[a]``; el slot 2 se condiciona en
la acción del slot 1 (forzado del maestro: la etiqueta si es única, una del conjunto si hay varias, PASS si se
desconoce). Pesos por muestra (§2.1):
- **rating:** 1 + (rating − mín) / (máx − mín) ∈ [1, 2];
- **tope por jugador:** ningún jugador pasa del 3 % del peso total (se reescala);
- **balance de arquetipos:** inverso de la raíz de la frecuencia de la clase del equipo propio, normalizado.

Selección: menor NLL en validación (jugadores no vistos), con parada temprana. Reporte en prueba (otros jugadores
no vistos): acierto top-1 / top-3 por slot, por arquetipo y por tipo (turno / cambio forzado), frente a elegir al
azar entre las legales y, opcionalmente, frente a PPO v4.

    python -m showdown.human_bc.train_bc --data ~/iapsvgc_data/human_bc_dataset --out ~/iapsvgc_runs/human_bc/scratch
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
PLAYER_CAP = 0.03


# --------------------------------------------------------------------------- datos


def load_dataset(data: Path) -> Dict[str, np.ndarray]:
    parts = defaultdict(list)
    for f in sorted(glob.glob(str(data / 'turnos_*.npz'))):
        z = np.load(f, allow_pickle=False)
        names = z['jugadores']
        keep = np.ones(len(z['rating']), dtype=bool)
        parts['obs'].append(z['obs'][keep])
        for k in ('mask0', 'mask1'):
            parts[k].append(np.unpackbits(z[k][keep], axis=1)[:, :40])
        for k in ('y0', 'y1', 'rating', 'split', 'tipo', 'turno', 'clase', 'partida_serie'):
            parts[k].append(z[k][keep])
        parts['jugador'].append(names[z['jugador'][keep]])
        parts['reg'].append(z['reg'][keep] if 'reg' in z.files else np.zeros(int(keep.sum()), dtype=np.int8))
        parts['gano'].append(z['gano'][keep] if 'gano' in z.files else np.full(int(keep.sum()), -1, dtype=np.int8))
        if 'partida_id' in z.files:  # §4.62: partida y jugador identifican la historia de turnos
            parts['partida_id'].append(z['partida_id'][keep])
        parts['serie_u'].append(z['serie_u'][keep] if 'serie_u' in z.files else np.full(int(keep.sum()), -1.0))
    if not parts:
        raise FileNotFoundError(f'sin fragmentos turnos_*.npz en {data}')
    d = {k: np.concatenate(v) for k, v in parts.items()}
    map_md_ratings(d)
    return d


def history_index(d: Dict[str, np.ndarray], k: int) -> np.ndarray:
    """[n, k] filas de las últimas ``k`` decisiones del mismo jugador en la misma partida, la actual al final; −1 = no hay.

    El conversor guarda las decisiones de una perspectiva seguidas y en orden, también entre fragmentos."""
    if 'partida_id' not in d or len(d['partida_id']) != len(d['jugador']):
        raise ValueError('la memoria por turnos pide un conjunto con partida_id')
    n = len(d['jugador'])
    new = np.ones(n, dtype=bool)
    new[1:] = (d['partida_id'][1:] != d['partida_id'][:-1]) | (d['jugador'][1:] != d['jugador'][:-1])
    start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    ix = np.arange(n)[:, None] - np.arange(k - 1, -1, -1)[None, :]
    return np.where(ix >= start[:, None], ix, -1)


def gather_obs(obs, b: np.ndarray, hist: Optional[np.ndarray] = None, cols: Optional[int] = None) -> np.ndarray:
    """Entrada de la red para las filas ``b`` (float32): la obs, o las ``k`` obs de ``hist`` pegadas (ceros si no hay)."""
    o = obs if cols is None else obs[:, :cols]
    if hist is None:
        return o[b].astype(np.float32)
    h = hist[b]
    x = o[np.maximum(h, 0).ravel()].astype(np.float32).reshape(len(b), h.shape[1], -1)
    x[h < 0] = 0.0
    return x.reshape(len(b), -1)


def md_rating_mode() -> str:
    """``HUMAN_BC_MD_RATING`` = ``percentil`` (por defecto, decisión del usuario 06-12-2026) o ``crudo``."""
    v = os.environ.get('HUMAN_BC_MD_RATING', 'percentil').strip().lower() or 'percentil'
    if v not in ('percentil', 'crudo'):
        raise ValueError(f'HUMAN_BC_MD_RATING debe ser percentil o crudo: {v}')
    return v


def map_md_ratings(d: Dict[str, np.ndarray]) -> None:
    """Lleva el rating de Reg M-D a la escala de M-C por percentil (en sitio; el original queda en ``rating_crudo``).

    La escalera M-D es joven y sus ratings son más bajos: un 1250 de M-D no equivale a un 1250 de M-C. Para el
    rating como entrada (``--rating-cond``) y el umbral ``--min-rating``, cada rating M-D se reemplaza por el cuantil de
    los ratings M-C de entrenamiento en su percentil (rango medio) dentro de los ratings M-D de entrenamiento. Las
    referencias son las del split de entrenamiento (0), así validación y prueba no influyen. Sin M-D o con
    ``HUMAN_BC_MD_RATING=crudo`` no cambia nada."""
    reg = d.get('reg')
    if reg is None or md_rating_mode() == 'crudo':
        return
    md = reg == 1
    if not md.any():
        return
    r = d['rating'].astype(np.float64)
    tr = d['split'] == 0
    ref_md = np.sort(r[md & tr]) if (md & tr).any() else np.sort(r[md])
    ref_mc = r[~md & tr] if (~md & tr).any() else r[~md]
    if not len(ref_mc):
        return
    lo = np.searchsorted(ref_md, r[md], side='left')
    hi = np.searchsorted(ref_md, r[md], side='right')
    p = np.clip((lo + hi) / (2.0 * len(ref_md)), 0.0, 1.0)
    d['rating_crudo'] = d['rating'].copy()
    d['rating'] = d['rating'].copy()
    d['rating'][md] = np.round(np.quantile(ref_mc, p)).astype(d['rating'].dtype)


def md_share() -> float:
    """Cuota de peso de Reg M-D en el entrenamiento del BC (env ``HUMAN_BC_MD_SHARE``; 0 = peso natural)."""
    v = float(os.environ.get('HUMAN_BC_MD_SHARE', '0') or 0)
    if not 0.0 <= v < 1.0:
        raise ValueError(f'HUMAN_BC_MD_SHARE debe estar en [0, 1): {v}')
    return v


def val_groups(d: Dict[str, np.ndarray], va: np.ndarray, min_md: int) -> Optional[Dict[str, Tuple[float, np.ndarray]]]:
    """``HUMAN_BC_VAL=cuota`` (§4.51): la parada temprana usa la NLL de validación de cada regulación ponderada por su
    cuota de entrenamiento. Con la validación conjunta M-C tapa a M-D y no se ve si el BC memoriza las partidas M-D
    (md1: NLL M-D 0,15 en entrenamiento y 3,0 en validación). ``None`` = validación conjunta, como siempre; también si
    no hay cuota o hay menos de ``min_md`` filas M-D de validación."""
    v = os.environ.get('HUMAN_BC_VAL', 'conjunta').strip().lower() or 'conjunta'
    if v not in ('conjunta', 'cuota'):
        raise ValueError(f'HUMAN_BC_VAL debe ser conjunta o cuota: {v}')
    s = md_share()
    md, mc = va[d['reg'][va] == 1], va[d['reg'][va] == 0]
    if v == 'conjunta' or s <= 0.0 or len(md) < min_md or not len(mc):
        return None
    return {'md': (s, md), 'mc': (1.0 - s, mc)}


def _apply_share(w: np.ndarray, reg: np.ndarray, share: float) -> None:
    md = reg == 1
    s_md, s_mc = float(w[md].sum()), float(w[~md].sum())
    if share > 0.0 and s_md > 0.0 and s_mc > 0.0:
        tot = s_md + s_mc
        w[md] *= share * tot / s_md
        w[~md] *= (1.0 - share) * tot / s_mc


CLASS_FLOOR = 0.15


def class_balance() -> str:
    """``HUMAN_BC_CLASS_BALANCE``: ``global`` (por defecto, como siempre: inverso de la raíz de la frecuencia sobre todo
    el conjunto) o ``por_reg`` (§4.51: cada regulación queda balanceada por arquetipo por separado, con un piso de
    ``CLASS_FLOOR`` = 15 % del peso de la regulación para cada clase presente)."""
    v = os.environ.get('HUMAN_BC_CLASS_BALANCE', 'global').strip().lower() or 'global'
    if v not in ('global', 'por_reg'):
        raise ValueError(f'HUMAN_BC_CLASS_BALANCE debe ser global o por_reg: {v}')
    return v


def class_targets(cls: np.ndarray, floor: float = CLASS_FLOOR) -> Dict[str, float]:
    """Parte del peso de cada clase: proporcional a la raíz de su frecuencia, con piso."""
    names, n = np.unique(cls, return_counts=True)
    floor = min(floor, 1.0 / len(names))
    q = np.sqrt(n.astype(np.float64))
    q /= q.sum()
    low = np.zeros(len(names), dtype=bool)
    while True:
        new = (q < floor - 1e-12) & ~low
        if not new.any():
            break
        low |= new
        q[low] = floor
        if (~low).any():
            q[~low] *= (1.0 - floor * low.sum()) / q[~low].sum()
    return {str(c): float(x) for c, x in zip(names, q)}


def _apply_classes(w: np.ndarray, reg: np.ndarray, cls: np.ndarray, targets: Dict[int, Dict[str, float]]) -> None:
    for g, tg in targets.items():
        sel = reg == g
        tot = float(w[sel].sum())
        for c, q in tg.items():
            m = sel & (cls == c)
            w[m] *= q * tot / float(w[m].sum())


def weight_shares(w: np.ndarray, reg: np.ndarray, cls: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Parte del peso por regulación y, dentro de cada una, por arquetipo (para el informe)."""
    out = {}
    for g in np.unique(reg):
        sel = reg == g
        tot = float(w[sel].sum())
        out['md' if g == 1 else 'mc'] = {'total': tot / float(w.sum()),
                                         **{str(c): float(w[sel & (cls == c)].sum()) / tot for c in np.unique(cls[sel])}}
    return out


def data_frac() -> float:
    """``HUMAN_BC_DATA_FRAC`` (§4.60): parte de las series de entrenamiento que se usa; 1 (por defecto) = todas."""
    v = float(os.environ.get('HUMAN_BC_DATA_FRAC', '1') or 1)
    if not 0.0 < v <= 1.0:
        raise ValueError(f'HUMAN_BC_DATA_FRAC debe estar en (0, 1]: {v}')
    return v


def keep_frac(d: Dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    """Filas de ``idx`` cuyas series entran en el recorte. Recortes anidados: el 25 % está dentro del 50 %."""
    f = data_frac()
    if f >= 1.0:
        return idx
    if 'serie_u' not in d or (d['serie_u'][idx] < 0).any():
        raise ValueError('HUMAN_BC_DATA_FRAC < 1 pide un conjunto con serie_u (reconstruir con build_dataset)')
    return idx[d['serie_u'][idx] < f]


def loss_weight() -> float:
    """``HUMAN_BC_LOSS_WEIGHT`` (§4.60): peso de las decisiones de partidas perdidas; 1 (por defecto) = como siempre."""
    v = float(os.environ.get('HUMAN_BC_LOSS_WEIGHT', '1') or 1)
    if not 0.0 < v <= 1.0:
        raise ValueError(f'HUMAN_BC_LOSS_WEIGHT debe estar en (0, 1]: {v}')
    return v


def sample_weights(d: Dict[str, np.ndarray], idx: np.ndarray, cap: float = PLAYER_CAP) -> np.ndarray:
    """Peso por rating × balance de arquetipos, con tope de peso por jugador (solo sobre ``idx``).

    Con ``reg`` (0 = M-C, 1 = M-D) el peso por rating se normaliza dentro de cada regulación (la escalera M-D es más
    joven y tiene ratings más bajos) y, con ``HUMAN_BC_MD_SHARE`` = s, M-D suma la fracción s del peso total
    (human_bc_spec 0.43). Sin M-D en ``idx`` el resultado es el de antes."""
    r = d['rating'][idx].astype(np.float64)
    reg = d['reg'][idx] if 'reg' in d else np.zeros(len(idx), dtype=np.int8)
    w = np.ones(len(idx), dtype=np.float64)
    for g in np.unique(reg):
        sel = reg == g
        lo, hi = float(r[sel].min()), float(r[sel].max())
        w[sel] = 1.0 + (r[sel] - lo) / max(1.0, hi - lo)
    lw = loss_weight()
    if lw < 1.0:
        won = d['gano'][idx] if 'gano' in d else np.full(len(idx), -1, dtype=np.int8)
        if not (won >= 0).any():
            raise ValueError('HUMAN_BC_LOSS_WEIGHT < 1 pide un conjunto con la columna gano (reconstruir con build_dataset)')
        w[won == 0] *= lw
    cls = d['clase'][idx]
    freq = {c: max(1, int((cls == c).sum())) for c in np.unique(cls)}
    cw = np.array([1.0 / math.sqrt(freq[c]) for c in cls])
    by_reg = class_balance() == 'por_reg'
    targets = {int(g): class_targets(cls[reg == g]) for g in np.unique(reg)} if by_reg else {}
    if not by_reg:
        w *= cw / cw.mean()
    players = d['jugador'][idx]
    mds = md_share()
    for _ in range(20 if by_reg else 8 if mds > 0 else 5):  # el reescalado de uno cambia el total: unas pocas pasadas bastan
        _apply_classes(w, reg, cls, targets)
        _apply_share(w, reg, mds)
        tot = w.sum()
        share = defaultdict(float)
        for p, x in zip(players, w):
            share[p] += x
        over = {p: s for p, s in share.items() if s > cap * tot}
        if not over:
            break
        for p, s in over.items():
            w[players == p] *= cap * tot / s
    return (w / w.mean()).astype(np.float32)


# --------------------------------------------------------------------------- pérdida y métricas


def set_nll(logits, mask, y, torch):
    """−log Σ_{a∈Y} p(a) con p = softmax de los logits enmascarados; 0 donde Y es vacío."""
    from showdown.rl.ppo.network import apply_mask_logits
    z = apply_mask_logits(logits, mask)
    logp = torch.log_softmax(z, dim=-1)
    yb = y > 0
    has = yb.any(dim=-1)
    lse = torch.logsumexp(logp.masked_fill(~yb, -1e9), dim=-1)
    return torch.where(has, -lse, torch.zeros_like(lse)), has


def teacher_a1(y0: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from showdown.rl.constants import PASS_ID
    out = np.full(len(y0), PASS_ID, dtype=np.int64)
    for i in range(len(y0)):
        nz = np.flatnonzero(y0[i])
        if len(nz):
            out[i] = nz[0] if len(nz) == 1 else rng.choice(nz)
    return out


def topk_hits(logits, mask, y, k, torch):
    from showdown.rl.ppo.network import apply_mask_logits
    z = apply_mask_logits(logits, mask)
    kk = min(k, z.shape[-1])
    top = torch.topk(z, kk, dim=-1).indices
    return (torch.gather(y > 0, 1, top)).any(dim=-1)


# --------------------------------------------------------------------------- entrenamiento


def build_agent(init: Optional[str], device: str, plan_obs: bool = False, like: Optional[str] = None):
    """``like`` (§4.63): red desde cero que lee la misma obs que ese checkpoint."""
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    cfg = PPOConfig(device=device, series_memory=True, obs_abilities=True, aux_coef=0.0,
                    mask_protect_streak=False, lr=3e-4, plan_obs=plan_obs)
    if like:
        if init or plan_obs:
            raise ValueError('--like no se combina con --init ni con --plan-obs')
        from showdown.human_bc.obs_flags import of_cfg
        ref = PPOAgent(PPOConfig(device='cpu'))
        ref.load(like)
        for k, v in of_cfg(ref.cfg).items():
            setattr(cfg, k, v)
    agent = PPOAgent(cfg)
    info = {'init': 'cero', **({'obs_de': str(like)} if like else {})}
    if init:
        agent.load(init)
        agent.cfg.mask_protect_streak = False  # las personas pueden repetir Protect: sin filtro de racha
        info = {'init': str(init)}
    return agent, info


def evaluate(net, d, idx, device, torch, batch=2048, obs_cols: Optional[int] = None) -> Dict[str, float]:
    """``obs_cols``: usa solo las primeras columnas de la obs (PPO v4 frente a un BC con bloque de plan)."""
    net.eval()
    k = int(getattr(net, 'turn_memory', 0) or 0)
    hist = history_index(d, k) if k else None
    tot = defaultdict(float)
    per = defaultdict(lambda: defaultdict(float))
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]
            obs = torch.as_tensor(gather_obs(d['obs'], b, hist, obs_cols), device=device)
            m0 = torch.as_tensor(d['mask0'][b], device=device)
            m1 = torch.as_tensor(d['mask1'][b], device=device)
            y0 = torch.as_tensor(d['y0'][b], device=device)
            y1 = torch.as_tensor(d['y1'][b], device=device)
            a1 = torch.as_tensor(teacher_a1(d['y0'][b], np.random.default_rng(0)), device=device)
            z1, z2, _v = net(obs, a1=a1)
            for slot, (z, m, y) in enumerate(((z1, m0, y0), (z2, m1, y1))):
                nll, has = set_nll(z, m, y, torch)
                t1 = topk_hits(z, m, y, 1, torch) & has
                t3 = topk_hits(z, m, y, 3, torch) & has
                legal = m.float().sum(-1).clamp(min=1)
                rnd = ((y > 0) & (m > 0)).float().sum(-1) / legal
                hasn = has.cpu().numpy()
                for name, arr in (('n', has.float()), ('nll', nll), ('top1', t1.float()), ('top3', t3.float()),
                                  ('azar', torch.where(has, rnd, torch.zeros_like(rnd)))):
                    a = arr.cpu().numpy()
                    tot[f'{name}_s{slot}'] += float(a.sum())
                    cls = d['clase'][b]
                    tipo = d['tipo'][b]
                    for c in np.unique(cls):
                        sel = (cls == c) & hasn
                        per[f'clase={c}'][name] += float(a[sel].sum()) if name != 'n' else float(sel.sum())
                    for t, tn in ((0, 'turno'), (1, 'forzado')):
                        sel = (tipo == t) & hasn
                        per[f'tipo={tn}'][name] += float(a[sel].sum()) if name != 'n' else float(sel.sum())
    out = {}
    for slot in (0, 1):
        n = max(1.0, tot[f'n_s{slot}'])
        for name in ('nll', 'top1', 'top3', 'azar'):
            out[f'{name}_s{slot}'] = tot[f'{name}_s{slot}'] / n
        out[f'n_s{slot}'] = tot[f'n_s{slot}']
    n_all = max(1.0, tot['n_s0'] + tot['n_s1'])
    out['nll'] = (tot['nll_s0'] + tot['nll_s1']) / n_all
    out['top1'] = (tot['top1_s0'] + tot['top1_s1']) / n_all
    out['top3'] = (tot['top3_s0'] + tot['top3_s1']) / n_all
    out['azar'] = (tot['azar_s0'] + tot['azar_s1']) / n_all
    for g, dd in per.items():
        n = max(1.0, dd['n'])
        out[g] = {k: dd[k] / n for k in ('nll', 'top1', 'top3', 'azar')} | {'n': dd['n']}
    net.train()
    return out


def freeze_base(net, branch):
    """§4.67: solo ``branch`` se entrena; el resto de ``net`` queda fijo y sin dropout. Devuelve ``(parámetros, modo)``;
    ``modo()`` se llama antes de cada época (``evaluate`` deja toda la red en modo de entrenamiento)."""
    if branch is None:
        raise ValueError('--freeze-base necesita una rama nueva (--turn-memory o --ctx)')
    for p in net.parameters():
        p.requires_grad_(False)
    for p in branch.parameters():
        p.requires_grad_(True)

    def mode():
        net.eval()
        branch.train()
    return list(branch.parameters()), mode


def train(args) -> dict:
    import torch
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    d = load_dataset(Path(os.path.expanduser(args.data)))
    # El umbral de rating filtra solo el entrenamiento: validación y prueba son las mismas para todas las variantes.
    if args.min_rating_q is not None:
        args.min_rating = int(np.quantile(d['rating'][d['split'] == 0], args.min_rating_q))
    tr = keep_frac(d, np.flatnonzero((d['split'] == 0) & (d['rating'] >= args.min_rating)))
    va = np.flatnonzero(d['split'] == 1)
    te = np.flatnonzero(d['split'] == 2)
    only = getattr(args, 'only_class', None)
    va_all = va
    if only:  # copia afinada por arquetipo (§4.26 criterio 3; §4.32 M3: varias clases separadas por comas)
        cl = [c.strip() for c in only.split(',') if c.strip()]
        tr = tr[np.isin(d['clase'][tr], cl)]
        va = va[np.isin(d['clase'][va], cl)]
        if len(tr) == 0 or len(va) == 0:
            raise ValueError(f'--only-class {only!r}: sin muestras de entrenamiento o validación')
    plan = bool(getattr(args, 'plan_obs', False))
    agent, info = build_agent(args.init, device, plan_obs=plan, like=getattr(args, 'like', None))
    from showdown.human_bc import obs_flags
    obs_flags.check(Path(os.path.expanduser(args.data)), agent.cfg)
    plan = plan or bool(getattr(agent.cfg, 'plan_obs', False))  # M3 hereda el bloque de M2
    if int(getattr(args, 'turn_memory', 0) or 0) > 0:  # §4.62
        agent.add_turn_memory(int(args.turn_memory))
    k_mem = int(agent.cfg.turn_memory)
    hist = history_index(d, k_mem) if k_mem else None
    from showdown.human_bc.plan_obs import normalize_rating, rating_column
    from showdown.rl.constants import obs_dim_for
    base = obs_dim_for(True)
    if plan and d['obs'].shape[1] != agent.obs_dim:
        raise ValueError(f'--plan-obs: el conjunto tiene obs de {d["obs"].shape[1]} y la red espera {agent.obs_dim} '
                         f'(¿conjunto armado con RL_OBS_PLAN=1?)')
    if not plan and d['obs'].shape[1] < agent.obs_dim:
        raise ValueError(f'el conjunto tiene obs de {d["obs"].shape[1]} y la red espera {agent.obs_dim}')
    if not plan and d['obs'].shape[1] > agent.obs_dim:
        d['obs'] = d['obs'][:, :agent.obs_dim]  # conjunto con bloque de plan, modelo sin él
    rc = bool(getattr(args, 'rating_cond', False)) or bool(getattr(agent.cfg, 'rating_cond', False))
    if rc:  # §4.32 M2 / M3: rating como entrada; normalización y rating de juego con el entrenamiento
        if not plan:
            raise ValueError('--rating-cond requiere el bloque de plan (--plan-obs)')
        rtr = d['rating'][np.flatnonzero(d['split'] == 0)].astype(np.float64)
        rmin, rmax = float(rtr.min()), float(rtr.max())
        d['obs'][:, rating_column(base)] = np.array([normalize_rating(r, rmin, rmax) for r in d['rating']],
                                                    dtype=d['obs'].dtype)
        agent.cfg.rating_cond, agent.cfg.rating_min, agent.cfg.rating_max = True, rmin, rmax
        agent.cfg.rating_play = normalize_rating(float(np.quantile(rtr, 0.9)), rmin, rmax)
    w = sample_weights(d, tr)
    net = agent.net
    frozen = bool(getattr(args, 'freeze_base', False))
    params, mode = freeze_base(net, net.tmem) if frozen else (list(net.parameters()), None)
    opt = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    groups = val_groups(d, va, 200)
    curve, best, bad = [], (float('inf'), -1), 0
    obs_all = torch.as_tensor(d['obs'], device=device)  # float16 en la GPU (~1 GB)
    hist_t = torch.as_tensor(hist, device=device) if hist is not None else None
    t0 = time.time()
    if frozen:  # época 0: la red de origen también compite; si la rama no la mejora en validación, queda igual
        if groups:
            v0 = sum(q * evaluate(net, d, ix, device, torch)['nll'] for q, ix in groups.values())
        else:
            v0 = evaluate(net, d, va, device, torch)['nll']
        best = (v0, 0)
        curve.append({'epoca': 0, 'nll_val': v0})
        agent.save(out / 'bc.pt')
    for ep in range(1, args.epochs + 1):
        if mode is not None:
            mode()
        perm = rng.choice(tr, size=len(tr), replace=True, p=w / w.sum())  # muestreo ponderado
        tl, nb = 0.0, 0
        for s in range(0, len(perm), args.batch):
            b = perm[s:s + args.batch]
            bt = torch.as_tensor(b, device=device)
            if hist_t is None:
                obs = obs_all[bt].float()
            else:
                h = hist_t[bt]
                obs = (obs_all[h.clamp(min=0)].float() * (h >= 0).unsqueeze(-1)).reshape(len(b), -1)
            m0 = torch.as_tensor(d['mask0'][b], device=device)
            m1 = torch.as_tensor(d['mask1'][b], device=device)
            y0 = torch.as_tensor(d['y0'][b], device=device)
            y1 = torch.as_tensor(d['y1'][b], device=device)
            a1 = torch.as_tensor(teacher_a1(d['y0'][b], rng), device=device)
            z1, z2, _v = net(obs, a1=a1)
            l0, h0 = set_nll(z1, m0, y0, torch)
            l1, h1 = set_nll(z2, m1, y1, torch)
            loss = (l0.sum() + l1.sum()) / max(1.0, float((h0.sum() + h1.sum()).item()))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tl += float(loss.item())
            nb += 1
        ev = evaluate(net, d, va, device, torch)
        rec = {'epoca': ep, 'loss_train': tl / max(1, nb), 'nll_val': ev['nll'], 'top1_val': ev['top1'],
               'top3_val': ev['top3'], 'seg': round(time.time() - t0, 1)}
        if groups:
            by = {g: evaluate(net, d, ix, device, torch)['nll'] for g, (_q, ix) in groups.items()}
            ev['nll'] = sum(q * by[g] for g, (q, _ix) in groups.items())
            rec.update({'nll_val_cuota': ev['nll'], **{f'nll_val_{g}': x for g, x in by.items()}})
        curve.append(rec)
        print(f'[bc] {rec}', flush=True)
        with (out / 'progress.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(rec) + '\n')
        if ev['nll'] < best[0] - 1e-4:
            best, bad = (ev['nll'], ep), 0
            agent.save(out / 'bc.pt')
        else:
            bad += 1
            if bad >= args.patience:
                break
    agent.load(out / 'bc.pt')
    res = {'variante': args.name, 'mejor_epoca': best[1], 'init': info['init'], 'min_rating': args.min_rating,
           'solo_clase': only,
           'n': {'train': int(len(tr)), 'val': int(len(va)), 'test': int(len(te))},
           'jugadores': {k: int(len(np.unique(d['jugador'][ix]))) for k, ix in
                         (('train', tr), ('val', va), ('test', te))},
           'val': evaluate(agent.net, d, va, device, torch), 'test': evaluate(agent.net, d, te, device, torch),
           'historial': curve, 'device': device, 'memoria_turnos': k_mem, 'base_congelada': frozen, 'lr': args.lr}
    if only:  # §4.32: el desempate del paso 3 compara la NLL de validación de todas las clases
        res['val_todo'] = evaluate(agent.net, d, va_all, device, torch)
    res['plan_obs'] = plan
    res['pesos'] = weight_shares(w, d['reg'][tr], d['clase'][tr])
    res['balance_clases'] = class_balance()
    res['peso_perdidas'] = loss_weight()
    res['parte_datos'] = data_frac()
    res['validacion'] = 'cuota' if groups else 'conjunta'
    res['rating_cond'] = rc
    if rc:
        res['rating'] = {'min': agent.cfg.rating_min, 'max': agent.cfg.rating_max, 'juego': agent.cfg.rating_play}
    if args.compare:
        ref, _ = build_agent(args.compare, device)
        res['test_ppo_v4'] = evaluate(ref.net, d, te, device, torch, obs_cols=ref.obs_dim)
    (out / 'bc_result.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    meta = {'baseline': 'human_bc', 'spec': 'docs/human_bc_spec.md', 'variante': args.name,
            'obs': 'PPO v4 (RL_OBS_SERIES_MEMORY=1, RL_OBS_ABILITIES=1)', 'datos': str(args.data),
            'mejor_epoca': best[1], 'nll_val': best[0]}
    (out / 'train_meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='bc')
    ap.add_argument('--init', default=None, help='checkpoint PPO para arrancar (p. ej. PPO v4); por defecto desde cero')
    ap.add_argument('--compare', default=None, help='checkpoint PPO v4 para comparar en prueba')
    ap.add_argument('--min-rating', type=int, default=0, help='entrenar solo con decisiones de rating >= este')
    ap.add_argument('--min-rating-q', type=float, default=None,
                    help='umbral de rating como cuantil del rating de entrenamiento (0.5 = mitad superior)')
    ap.add_argument('--only-class', default=None,
                    help='afinar solo con decisiones de estas clases de arquetipo (separadas por comas)')
    ap.add_argument('--plan-obs', action='store_true', help='bloque de plan en la obs (§4.32; conjunto con RL_OBS_PLAN=1)')
    ap.add_argument('--rating-cond', action='store_true', help='rating como entrada (§4.32 M2; requiere --plan-obs)')
    ap.add_argument('--like', default=None, help='red desde cero con la misma obs que este checkpoint (§4.63, ancla de F)')
    ap.add_argument('--turn-memory', type=int, default=0,
                    help='decisiones de la partida que ve la red, la actual incluida (§4.62; 0 = solo la actual)')
    ap.add_argument('--freeze-base', action='store_true', help='entrena solo la memoria de turnos; el resto queda fijo (§4.67)')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--weight-decay', type=float, default=1e-5)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args(argv)
    res = train(a)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps({k: res[k] for k in ('variante', 'mejor_epoca', 'n')}, ensure_ascii=False), flush=True)
    print(json.dumps({k: res['test'][k] for k in ('nll', 'top1', 'top3', 'azar')}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
