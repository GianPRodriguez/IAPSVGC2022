"""Actor–critic MLP — auto-regressive Slot1→Slot2 (docs/ppo_spec.md)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from showdown.rl.constants import ILLEGAL_LOGIT, OBS_DIM, SLOT_ACTION_N
from showdown.rl.encoders import combat_encoder


class TurnMemory(nn.Module):
    """Memoria de los turnos de la partida (§4.62): atención sobre las últimas ``k`` decisiones, la actual al final.

    Entra el vector de cada decisión tras ``fc1`` y sale una corrección que se suma al de la decisión actual. La capa de
    salida empieza en cero: una red ampliada calcula lo mismo que la de origen hasta que el entrenamiento la mueva."""

    def __init__(self, k: int, dim: int = 512, d: int = 128, heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.k = int(k)
        self.inp = nn.Linear(dim, d)
        self.pos = nn.Parameter(torch.zeros(self.k, d))     # 0 = decisión actual, 1 = la anterior…
        nn.init.normal_(self.pos, std=0.02)
        self.body = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True),
            layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """``h`` [B, T, dim] con T ≤ k; ``valid`` [B, T] (False = relleno)."""
        x = self.inp(h) + self.pos[:h.shape[1]].flip(0)
        return self.out(self.body(x, src_key_padding_mask=~valid)[:, -1])


class ActorCritic(nn.Module):
    """
    Codificador estructurado → torso 512→512, Slot1 head 40,
    Slot2 head on [h; onehot(a1)], V(s).
    """

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = SLOT_ACTION_N,
                 encoder: str | None = None, aux_dim: int = 0, turn_memory: int = 0):
        super().__init__()
        self.n_actions = int(n_actions)
        self.encoder = combat_encoder(obs_dim, encoder)
        self.fc1 = nn.Linear(self.encoder.out_dim, 512)
        self.fc2 = nn.Linear(512, 512)
        self.policy1 = nn.Linear(512, n_actions)
        self.policy2 = nn.Linear(512 + n_actions, n_actions)
        self.value = nn.Linear(512, 1)
        # Fase 3 (§4.24): cabeza auxiliar de modelado del rival (traído / abrió por bloque rival), solo si aux_dim > 0.
        self.aux = nn.Linear(512, int(aux_dim)) if int(aux_dim) > 0 else None
        # §4.62: con memoria por turnos la entrada puede ser [B, k·D] (k decisiones pegadas, la actual al final, ceros
        # donde no hay) o [B, D] (solo la actual).
        self.obs_dim = int(obs_dim)
        self.tmem = TurnMemory(turn_memory) if int(turn_memory) > 0 else None

    @property
    def turn_memory(self) -> int:
        return self.tmem.k if self.tmem is not None else 0

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        if self.tmem is None:
            return F.relu(self.fc2(F.relu(self.fc1(self.encoder(obs)))))
        seq = obs.reshape(obs.shape[0], -1, self.obs_dim)
        valid = seq.abs().sum(-1) > 0
        valid[:, -1] = True
        h1 = F.relu(self.fc1(self.encoder(seq)))
        return F.relu(self.fc2(h1[:, -1] + self.tmem(h1, valid)))

    def forward(
        self,
        obs: torch.Tensor,
        a1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        h = self.features(obs)
        z1 = self.policy1(h)
        v = self.value(h).squeeze(-1)
        z2 = None
        if a1 is not None:
            oh = F.one_hot(a1.long(), num_classes=self.n_actions).float()
            z2 = self.policy2(torch.cat([h, oh], dim=-1))
        return z1, z2, v

    def slot2_logits(self, h: torch.Tensor, a1: torch.Tensor) -> torch.Tensor:
        oh = F.one_hot(a1.long(), num_classes=self.n_actions).float()
        return self.policy2(torch.cat([h, oh], dim=-1))


def apply_mask_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """z + (1-M)*(-1e9); mask 1=legal."""
    m = mask.to(dtype=logits.dtype)
    return logits + (1.0 - m) * float(ILLEGAL_LOGIT)


def masked_categorical_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax over legal actions only (batch,)."""
    z = apply_mask_logits(logits, mask)
    log_p = F.log_softmax(z, dim=-1)
    p = log_p.exp()
    # Zero contribution from illegal (numerically ~0 after mask)
    m = (mask > 0.5).to(dtype=p.dtype)
    ent = -(p * log_p * m).sum(dim=-1)
    return ent
