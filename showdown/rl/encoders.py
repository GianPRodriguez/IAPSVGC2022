"""Codificadores estructurados de la observación (rl_env_spec v1.20 §3.c).

La obs es una concatenación de bloques del mismo tipo (10 Pokémon de combate,
8 movimientos propios, 8 movimientos rivales; 12 Pokémon en el Team Preview).
Un MLP plano aprende pesos distintos para "el mismo Pokémon en el bloque 1" y
"en el bloque 3". ``StructuredEncoder`` aplica **el mismo** sub-MLP a cada bloque
de un grupo y concatena los embeddings **en orden** (la posición se conserva:
las acciones son posicionales), más los segmentos crudos (matrices, campo).

``RL_OBS_ENCODER=flat`` restaura el MLP plano (ablación para la tesis). Los
checkpoints de una arquitectura no cargan en la otra.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

ENCODER_ENV = 'RL_OBS_ENCODER'
ENCODER_KINDS = ('shared', 'flat')


def encoder_kind(kind: Optional[str] = None) -> str:
    k = str(kind or os.environ.get(ENCODER_ENV, '') or 'shared').strip().lower()
    if k not in ENCODER_KINDS:
        raise ValueError(f'{ENCODER_ENV}={k!r}: use one of {ENCODER_KINDS}')
    return k


@dataclass(frozen=True)
class BlockGroup:
    """``n`` bloques contiguos de ``dim`` features desde ``offset``; cada uno pasa por
    el MLP compartido ``dim → hidden → out`` (ReLU)."""
    name: str
    offset: int
    n: int
    dim: int
    hidden: int
    out: int


class FlatEncoder(nn.Module):
    """Identidad (MLP plano clásico: la primera capa del torso ve la obs entera)."""

    def __init__(self, obs_dim: int):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.out_dim = int(obs_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return obs


class StructuredEncoder(nn.Module):
    def __init__(self, obs_dim: int, groups: Sequence[BlockGroup],
                 raw: Sequence[Tuple[int, int]], names: Optional[Tuple[str, int, int, Sequence[int]]] = None):
        """``names`` = (grupo, offset, índices por bloque, tamaños de tabla [especie, objeto, habilidad]): enteros al final
        de la obs que suman a la primera capa del sub-MLP de ese grupo (``showdown/rl/combat_names.py``)."""
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.groups = tuple(groups)
        self.raw = tuple((int(a), int(b)) for a, b in raw)
        covered = []
        for g in self.groups:
            covered.append((g.offset, g.offset + g.n * g.dim))
        covered.extend(self.raw)
        self.names = names
        if names is not None:
            n_blocks = next(g.n for g in self.groups if g.name == names[0])
            covered.append((names[1], names[1] + n_blocks * names[2]))
        covered.sort()
        pos = 0
        for a, b in covered:
            if a != pos or b < a:
                raise ValueError(f'encoder layout gap/overlap at {pos} (segment {a}:{b})')
            pos = b
        if pos != self.obs_dim:
            raise ValueError(f'encoder layout covers {pos} != obs_dim {self.obs_dim}')
        self.mlps = nn.ModuleDict({
            g.name: nn.Sequential(
                nn.Linear(g.dim, g.hidden), nn.ReLU(),
                nn.Linear(g.hidden, g.out), nn.ReLU(),
            )
            for g in self.groups
        })
        self.out_dim = int(sum(g.n * g.out for g in self.groups)
                           + sum(b - a for a, b in self.raw))
        if names is not None:
            width = next(g.hidden for g in self.groups if g.name == names[0])
            self.name_emb = nn.ParameterDict({  # en 0: no cambian nada hasta que el entrenamiento las mueva
                k: nn.Parameter(torch.zeros(int(n), width)) for k, n in zip(('especie', 'objeto', 'habilidad'), names[3])})

    def _names_delta(self, x: torch.Tensor, n: int) -> torch.Tensor:
        _g, off, per, _s = self.names
        idx = x[:, off:off + n * per].reshape(x.shape[0], n, per).round().long()
        e = self.name_emb
        # padding_idx=0: el índice 0 (nada nuevo) vale siempre 0 y no recibe gradiente.
        return (nn.functional.embedding(idx[..., 0], e['especie'], padding_idx=0)
                + nn.functional.embedding(idx[..., 1], e['objeto'], padding_idx=0)
                + nn.functional.embedding(idx[..., 2:], e['habilidad'], padding_idx=0).sum(dim=-2))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        lead = obs.shape[:-1]
        x = obs.reshape(-1, self.obs_dim)
        bsz = x.shape[0]
        parts = []
        for g in self.groups:
            seg = x[:, g.offset:g.offset + g.n * g.dim].reshape(bsz, g.n, g.dim)
            mlp = self.mlps[g.name]
            if self.names is not None and g.name == self.names[0]:
                z = mlp[1:](mlp[0](seg) + self._names_delta(x, g.n))
            else:
                z = mlp(seg)
            parts.append(z.reshape(bsz, g.n * g.out))
        for a, b in self.raw:
            parts.append(x[:, a:b])
        return torch.cat(parts, dim=-1).reshape(*lead, self.out_dim)


def combat_encoder(obs_dim: Optional[int] = None, kind: Optional[str] = None) -> nn.Module:
    """ObsSpec v2: 10 Pokémon (522) · 8 movimientos propios (81) · 8 rivales (43) · crudo.

    Con memoria de serie (``OBS_DIM_MEMORY``, rl_env_spec v1.35) el bloque de memoria va al final como
    segmento crudo: los sub-MLP compartidos no cambian y solo crece la entrada de la primera capa del torso.
    """
    from showdown.rl.constants import (
        FOE_MOVE_DIM, MON_BLOCK_DIM, MOVE_SLOT_DIM, N_FOE_MONS, N_OUR_MONS, NAMES_DIM, NAMES_PER_MON, OBS_DIM,
        OBS_DIM_MEMORY, PLAN_DIM, has_names,
    )
    d = int(OBS_DIM if obs_dim is None else obs_dim)
    names = has_names(d)
    if names and encoder_kind(kind) == 'flat':
        raise ValueError(f'combat_vocab=md2 necesita el codificador estructurado ({ENCODER_ENV}=shared): son índices')
    base = d - NAMES_DIM if names else d
    # El bloque de plan del BC (protocolo §4.32) también va al final, dentro del segmento crudo.
    from showdown.rl.constants import _bases  # §4.56: también con el bloque de potencial Mega (crudo, antes de los nombres)
    if encoder_kind(kind) == 'flat' or base not in _bases():
        return FlatEncoder(d)
    n_mon = N_OUR_MONS + N_FOE_MONS
    o_moves = n_mon * MON_BLOCK_DIM
    o_foe = o_moves + 8 * MOVE_SLOT_DIM
    o_raw = o_foe + 8 * FOE_MOVE_DIM
    nm = None
    if names:
        from showdown.rl.combat_names import table_sizes
        nm = ('mon', base, NAMES_PER_MON, table_sizes())
    return StructuredEncoder(d, [
        BlockGroup('mon', 0, n_mon, MON_BLOCK_DIM, 128, 64),
        BlockGroup('move', o_moves, 8, MOVE_SLOT_DIM, 64, 32),
        BlockGroup('foe_move', o_foe, 8, FOE_MOVE_DIM, 64, 32),
    ], raw=[(o_raw, base)], names=nm)


def preview_encoder(obs_dim: Optional[int] = None, kind: Optional[str] = None) -> nn.Module:
    """Team Preview v2: 12 Pokémon (OTS 464, propios y rivales) · matrices crudas."""
    from showdown.rl.team_preview_obs import MON_DIM, N_POOL, OBS_DIM, OLDER_OBS_DIMS, adapt_obs, mon_dim_of
    d = int(OBS_DIM if obs_dim is None else obs_dim)
    mon = MON_DIM if d == OBS_DIM else (mon_dim_of(d) if d in OLDER_OBS_DIMS else None)
    if encoder_kind(kind) == 'flat' or mon is None:
        enc = FlatEncoder(d)
    else:
        o_raw = 2 * N_POOL * mon
        enc = StructuredEncoder(d, [
            BlockGroup('mon', 0, 2 * N_POOL, mon, 128, 64),
        ], raw=[(o_raw, d)])
    if d in OLDER_OBS_DIMS:
        # Modelo con un vocabulario anterior (mc bajo md; mc o md bajo md2): adapta la obs al entrar (no cambia el state_dict).
        enc.register_forward_pre_hook(lambda _m, inp: (adapt_obs(inp[0], d),) + tuple(inp[1:]))
    return enc
