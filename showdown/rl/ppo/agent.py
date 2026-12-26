"""Masked PPO agent — AR policy + GAE (docs/ppo_spec.md)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from showdown.rl.constants import PASS_ID, SLOT_ACTION_N, obs_dim_for


@dataclass
class PPOConfig:
    gamma: float = 0.95
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    lr_post_bc: float = 1e-4
    rollout_steps: int = 2048
    num_envs: int = 8
    minibatch_size: int = 256
    epochs: int = 4
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    # Corrección de habilidades en la observación (P5, rl_env_spec v1.32). Checkpoints anteriores
    # (PPO v1) no la tienen: al cargarlos queda en False.
    obs_abilities: bool = True
    grad_clip: float = 0.5
    device: str = 'cpu'
    seed: int = 0
    # Consistencia por simetría (showdown/rl/symmetry.py, estilo DrAC): en cada
    # minibatch se permuta la obs y la acción con un elemento aleatorio del grupo
    # y se agrega sym_coef·(logπ(g·a|g·s) − logπ(a|s)ᵀ)² (ᵀ = sin gradiente) y la
    # pérdida de valor sobre g·s con el mismo retorno. PPO no puede usar las
    # muestras permutadas como datos on-policy (la acción no se muestreó de π(·|g·s)).
    sym_coef: float = 0.1
    sym_value: bool = True
    # PPO v3 (ppo_spec 1.18, protocolo §4.16). series_memory: bloque de memoria de serie BO3 al final de la
    # obs (rl_env_spec v1.35; la red recibe OBS_DIM + MEM_DIM). mask_protect_streak: la máscara quita los
    # movimientos tipo Protect cuando el Pokémon viene de usar uno con éxito (RL_MASK_PROTECT_STREAK).
    # Checkpoints anteriores (v1, v2) no los tienen: al cargarlos quedan en False.
    series_memory: bool = False
    # Fase 3 (§4.24): peso de la tarea auxiliar de modelado del rival (0 = sin cabeza auxiliar; red igual que antes).
    aux_coef: float = 0.0
    mask_protect_streak: bool = False
    # BC, paso 3 (protocolo §4.32): bloque de plan al final de la obs (PLAN_DIM) y rating como entrada. rating_play =
    # rating normalizado con el que juega el rival (percentil 90 de entrenamiento). Anteriores: False / 0.
    plan_obs: bool = False
    rating_cond: bool = False
    rating_min: float = 0.0
    rating_max: float = 1.0
    rating_play: float = 0.0
    # §4.37 (BC6): turnos del campo en vivo y bloque de plan del rival (PLAN_DIM al final). Anteriores: False.
    obs_field_turns: bool = False
    obs_foe_plan: bool = False
    # §4.53: 'md2' = la obs lleva los nombres que el vocabulario M-C no tiene (combat_names.py). Anteriores: 'mc'.
    combat_vocab: str = 'mc'
    # §4.56: perfil con la forma actual (no la Mega antes de megaevolucionar) + potencial Mega en paralelo (MEGA_DIM).
    # Anteriores: False.
    obs_mega_live: bool = False
    # §4.69: bloque táctico (TACTIC_DIM; ``tactic_obs.py``). Anteriores: False.
    obs_tactic: bool = False
    # §4.62: memoria por turnos (solo BC): cuántas decisiones ve la red, la actual incluida; 0 = solo la actual, como
    # siempre. El entrenamiento por refuerzo no la usa (sus buffers guardan una decisión suelta).
    turn_memory: int = 0


class PPOAgent:
    def __init__(self, cfg: Optional[PPOConfig] = None):
        self.cfg = cfg or PPOConfig()
        self._torch = None
        self.net = None
        self.optim = None
        self.buffer = None
        self._rng = np.random.default_rng(int(self.cfg.seed))
        self.env_steps = 0
        self.update_steps = 0
        self._anchor = None  # §4.63: imitador humano congelado que frena el desvío de la política
        self._ensure_torch()

    def _ensure_torch(self) -> None:
        if self.net is not None:
            return
        try:
            import torch
            import torch.nn.functional as F
            from showdown.rl.ppo.buffer import RolloutBuffer
            from showdown.rl.ppo.network import (
                ActorCritic,
                apply_mask_logits,
                masked_categorical_entropy,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'PPO requires PyTorch. Install: pip install -r requirements-rl.txt'
            ) from exc
        self._torch = torch
        self._F = F
        self._apply_mask = apply_mask_logits
        self._masked_ent = masked_categorical_entropy
        device = torch.device(self.cfg.device)
        self.device = device
        self.net = ActorCritic(obs_dim=self.obs_dim, aux_dim=self.aux_dim,
                               turn_memory=int(self.cfg.turn_memory)).to(device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.buffer = RolloutBuffer(capacity=self.cfg.rollout_steps, obs_dim=self.obs_dim)

    @property
    def aux_dim(self) -> int:
        from showdown.rl.aux_targets import AUX_DIM
        return AUX_DIM if float(getattr(self.cfg, 'aux_coef', 0.0) or 0.0) > 0 else 0

    @property
    def obs_dim(self) -> int:
        """OBS_DIM, u OBS_DIM + MEM_DIM con memoria de serie (PPO v3)."""
        names = str(getattr(self.cfg, 'combat_vocab', 'mc') or 'mc') != 'mc'
        if names and getattr(self.cfg, 'plan_obs', False):
            raise ValueError('combat_vocab y plan_obs (BC) no se combinan: los dos van al final de la obs')
        return obs_dim_for(bool(getattr(self.cfg, 'series_memory', False)),
                           bool(getattr(self.cfg, 'plan_obs', False)) or bool(getattr(self.cfg, 'obs_foe_plan', False)),
                           names, mega=bool(getattr(self.cfg, 'obs_mega_live', False)),
                           tactic=bool(getattr(self.cfg, 'obs_tactic', False)))

    def set_lr(self, lr: float) -> None:
        self._ensure_torch()
        for pg in self.optim.param_groups:
            pg['lr'] = float(lr)

    def use_post_bc_lr(self) -> None:
        self.set_lr(self.cfg.lr_post_bc)

    def _slot_masks(
        self,
        env,
        *,
        slot1_action_id: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        from showdown.rl.action_space import build_autoregressive_masks

        live = env.backend.action_masks(slot1_action_id=slot1_action_id)
        if live is not None:
            if slot1_action_id is None:
                return (
                    np.asarray(live[0], dtype=np.float32),
                    np.asarray(live[1], dtype=np.float32),
                )
            return (
                np.asarray(live[0], dtype=np.float32),
                np.asarray(live[1], dtype=np.float32),
            )
        assert env._snap is not None
        return build_autoregressive_masks(env._snap, slot1_action_id=slot1_action_id)

    def act(
        self,
        obs: np.ndarray,
        m1: np.ndarray,
        m2_fn,
        *,
        greedy: bool = False,
        temperature: float = 1.0,
    ) -> Tuple[int, int, float, float]:
        """
        Sample (or greedy) (a1, a2).

        ``temperature`` (solo al muestrear, PPO v2 P1): divide los logits enmascarados; 1.0 = la
        política tal cual (entrenamiento), < 1 la concentra. logπ se devuelve siempre con T = 1.

        ``m2_fn(a1) -> mask24`` for conditioned Slot2 mask.
        Returns a1, a2, logπ, V(s).
        """
        self._ensure_torch()
        torch = self._torch
        self.net.eval()
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, -1)
            m1_t = torch.as_tensor(m1, dtype=torch.float32, device=self.device).view(1, -1)
            z1, _, v = self.net(x)
            z1m = self._apply_mask(z1, m1_t)
            if greedy:
                a1 = int(z1m.argmax(dim=-1).item())
            else:
                t = max(1e-3, float(temperature))
                dist1 = torch.distributions.Categorical(logits=z1m / t)
                a1 = int(dist1.sample().item())
            # Ensure legal
            legal1 = np.flatnonzero(np.asarray(m1).reshape(-1) > 0.5)
            if legal1.size == 0:
                a1 = PASS_ID
            elif np.asarray(m1).reshape(-1)[a1] <= 0.5:
                a1 = int(legal1[0])

            m2 = np.asarray(m2_fn(a1), dtype=np.float32).reshape(SLOT_ACTION_N)
            m2_t = torch.as_tensor(m2, dtype=torch.float32, device=self.device).view(1, -1)
            a1_t = torch.tensor([a1], dtype=torch.long, device=self.device)
            h = self.net.features(x)
            z2 = self.net.slot2_logits(h, a1_t)
            z2m = self._apply_mask(z2, m2_t)
            if greedy:
                a2 = int(z2m.argmax(dim=-1).item())
            else:
                dist2 = torch.distributions.Categorical(logits=z2m / max(1e-3, float(temperature)))
                a2 = int(dist2.sample().item())
            legal2 = np.flatnonzero(m2 > 0.5)
            if legal2.size == 0:
                a2 = PASS_ID
            elif m2[a2] <= 0.5:
                a2 = int(legal2[0])

            # log-prob under masked categoricals (recompute for chosen actions)
            logp1 = torch.distributions.Categorical(logits=z1m).log_prob(
                torch.tensor([a1], device=self.device)
            )
            a2_t = torch.tensor([a2], dtype=torch.long, device=self.device)
            z2 = self.net.slot2_logits(h, torch.tensor([a1], device=self.device))
            z2m = self._apply_mask(z2, m2_t)
            logp2 = torch.distributions.Categorical(logits=z2m).log_prob(a2_t)
            logp = float((logp1 + logp2).item())
            value = float(v.item())
        return a1, a2, logp, value

    def evaluate_actions(
        self,
        obs: 'torch.Tensor',
        a1: 'torch.Tensor',
        a2: 'torch.Tensor',
        m1: 'torch.Tensor',
        m2: 'torch.Tensor',
    ) -> Tuple['torch.Tensor', 'torch.Tensor', 'torch.Tensor', 'torch.Tensor']:
        """Return logπ, entropy, values, (unused)."""
        self._ensure_torch()
        torch = self._torch
        z1, z2, v = self.net(obs, a1=a1)
        assert z2 is not None
        z1m = self._apply_mask(z1, m1)
        z2m = self._apply_mask(z2, m2)
        self._last_logits = (z1m, z2m) if self._anchor is not None else None
        dist1 = torch.distributions.Categorical(logits=z1m)
        dist2 = torch.distributions.Categorical(logits=z2m)
        logp = dist1.log_prob(a1) + dist2.log_prob(a2)
        ent = self._masked_ent(z1, m1) + self._masked_ent(z2, m2)
        return logp, ent, v, z1m

    # --- ancla humana (§4.63) ---------------------------------------------

    ANCHOR_EPS = 0.01  # parte uniforme sobre las legales: acota el castigo por jugadas que el imitador no conoce

    def set_anchor(self, path: Path | str, coef: float, coef_end: float, total_steps: int) -> None:
        """Suma a la pérdida ``coef · KL(π ‖ π_humano)`` con el imitador ``path`` congelado; ``coef`` baja en línea recta
        hasta ``coef_end`` en ``total_steps`` pasos. El imitador debe leer exactamente la misma obs que este agente; la única
        diferencia admitida es que no tenga el bloque táctico (§4.69): entonces lee la obs sin esas columnas."""
        if not 0.0 <= float(coef_end) <= float(coef):
            raise ValueError(f'ancla: se espera 0 <= coef_end <= coef ({coef_end}, {coef})')
        ref = PPOAgent(PPOConfig(device=str(self.cfg.device)))
        ref.load(path)
        flags = ('obs_abilities', 'series_memory', 'plan_obs', 'obs_field_turns', 'obs_foe_plan', 'combat_vocab',
                 'obs_mega_live', 'turn_memory')
        diff = {k: (getattr(ref.cfg, k), getattr(self.cfg, k)) for k in flags if getattr(ref.cfg, k) != getattr(self.cfg, k)}
        keep = None
        if self.cfg.obs_tactic and not ref.cfg.obs_tactic:
            from showdown.rl.constants import NAMES_DIM, TACTIC_DIM, has_names
            end = self.obs_dim - (NAMES_DIM if has_names(self.obs_dim) else 0)
            keep = [i for i in range(self.obs_dim) if not end - TACTIC_DIM <= i < end]
        width = len(keep) if keep is not None else self.obs_dim
        if diff or ref.cfg.rating_cond or ref.cfg.obs_tactic and not self.cfg.obs_tactic or ref.obs_dim != width:
            raise ValueError(f'ancla: {path} lee otra obs que el agente: {diff}')
        ref.net.eval()
        for p in ref.net.parameters():
            p.requires_grad_(False)
        self._anchor = {'keep': self._torch.tensor(keep, device=self.device) if keep is not None else None, 'net': ref.net,
                        'coef': float(coef), 'coef_end': float(coef_end),
                        'total': max(1, int(total_steps)), 't0': int(self.env_steps)}

    def anchor_coef(self) -> float:
        a = self._anchor
        if a is None:
            return 0.0
        t = min(1.0, max(0, self.env_steps - a['t0']) / a['total'])
        return a['coef'] + t * (a['coef_end'] - a['coef'])

    def anchor_kl(self, obs, a1, m1, m2):
        """KL(π ‖ π_humano) media del último ``evaluate_actions``: hueco 1 + hueco 2 dado el a1 jugado."""
        torch = self._torch
        with torch.no_grad():
            keep = self._anchor['keep']
            r1, r2, _v = self._anchor['net'](obs if keep is None else obs.index_select(1, keep), a1=a1)
        total = 0.0
        for z, r, m in zip(self._last_logits, (r1, r2), (m1, m2)):
            lp = torch.log_softmax(z, dim=-1)
            legal = (m > 0.5).float()
            q = torch.softmax(self._apply_mask(r, m), dim=-1) * (1 - self.ANCHOR_EPS)
            q = q + self.ANCHOR_EPS * legal / legal.sum(-1, keepdim=True).clamp(min=1.0)
            kl = (lp.exp() * (lp - q.clamp(min=1e-8).log()) * legal).sum(-1)
            total = total + kl.mean()
        return total

    def symmetry_terms(self, batch: Dict[str, np.ndarray], logp: 'torch.Tensor',
                       ret: Optional['torch.Tensor'] = None):
        """Pérdidas de consistencia (política, valor) sobre el minibatch permutado.

        Devuelve ``(pi_loss, v_loss, stats)``; ``(None, None, {})`` si está apagado.
        """
        from showdown.rl import symmetry as SYM

        obs_np = np.asarray(batch['obs'])
        if (self.cfg.sym_coef <= 0.0 and not self.cfg.sym_value) or \
                not SYM.trainable_dim(obs_np.shape[-1]) or \
                not SYM.sym_aug_enabled(True, default=True):
            return None, None, {}
        torch = self._torch
        aug = SYM.ppo_symmetry_batch(obs_np, batch['a1'], batch['a2'], batch['m1'],
                                     batch['m2'], self._rng)
        dev = self.device
        o = torch.as_tensor(aug['obs'], dtype=torch.float32, device=dev)
        a1 = torch.as_tensor(aug['a1'], dtype=torch.long, device=dev)
        a2 = torch.as_tensor(aug['a2'], dtype=torch.long, device=dev)
        m1 = torch.as_tensor(aug['m1'], dtype=torch.float32, device=dev)
        m2 = torch.as_tensor(aug['m2'], dtype=torch.float32, device=dev)
        logp_g, _ent, v_g, _ = self.evaluate_actions(o, a1, a2, m1, m2)
        pi_loss = ((logp_g - logp.detach()) ** 2).mean()
        v_loss = None
        if self.cfg.sym_value and ret is not None:
            v_loss = self._F.mse_loss(v_g, ret)
        stats = SYM.element_stats(aug['g'])
        stats['sym_pi_loss'] = float(pi_loss.item())
        if v_loss is not None:
            stats['sym_v_loss'] = float(v_loss.item())
        return pi_loss, v_loss, stats

    def observe(
        self,
        *,
        obs: np.ndarray,
        a1: int,
        a2: int,
        logp: float,
        reward: float,
        value: float,
        terminated: bool,
        m1: np.ndarray,
        m2: np.ndarray,
        skip_buffer: bool = False,
        trunc_reason: Optional[str] = None,
        bootstrap_value: float = 0.0,
        env_index: Optional[int] = None,
        aux_species=None,
        aux_labels=None,
    ) -> bool:
        self._ensure_torch()
        self.env_steps += 1
        kwargs = dict(
            obs=obs, a1=a1, a2=a2, logp=logp, reward=reward, value=value,
            terminated=terminated, m1=m1, m2=m2,
            skip_buffer=skip_buffer, trunc_reason=trunc_reason,
            bootstrap_value=bootstrap_value, aux_species=aux_species, aux_labels=aux_labels,
        )
        if env_index is not None and hasattr(self.buffer, 'buffers'):
            return self.buffer.add(env_index=int(env_index), **kwargs)
        return self.buffer.add(**kwargs)

    def is_rollout_full(self) -> bool:
        if len(self.buffer) >= self.cfg.rollout_steps:
            return True
        any_full = getattr(self.buffer, 'any_full', None)
        return bool(any_full()) if callable(any_full) else False

    # --- entrenamiento vectorizado ----------------------------------------

    def use_vec_buffer(self, num_envs: int) -> None:
        """Un sub-buffer por entorno (GAE por entorno). ``rollout_steps`` es el total."""
        from showdown.rl.ppo.buffer import VecRolloutBuffer

        self._ensure_torch()
        self._no_turn_memory()
        n = max(1, int(num_envs))
        self.cfg.num_envs = n
        per_env = max(1, -(-int(self.cfg.rollout_steps) // n))  # ceil
        self.buffer = VecRolloutBuffer(n, capacity=per_env, obs_dim=self.obs_dim)

    def _no_turn_memory(self) -> None:
        if int(self.cfg.turn_memory) > 0:
            raise ValueError('turn_memory (§4.62) es solo del BC: el entrenamiento por refuerzo no guarda la historia')

    def values_batch(self, obs: np.ndarray) -> np.ndarray:
        """V(s) para un lote ``[N, OBS_DIM]``."""
        self._ensure_torch()
        torch = self._torch
        obs = np.asarray(obs, dtype=np.float32).reshape(-1, self.obs_dim)
        if obs.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        self.net.eval()
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            _z1, _z2, v = self.net(x)
        return v.detach().float().cpu().numpy().reshape(-1)

    def act_batch(
        self,
        obs: np.ndarray,
        m1: np.ndarray,
        mask2_fn,
        *,
        greedy: bool = False,
    ):
        """Versión en lote de :meth:`act` para N entornos.

        ``mask2_fn(a1s) -> [N, 24]`` devuelve la máscara Slot2 condicionada a
        cada a1 (un viaje de ida y vuelta a los workers por paso).
        Devuelve ``(a1, a2, logp, value, m2)`` como arrays de longitud N.
        """
        self._ensure_torch()
        torch = self._torch
        obs = np.asarray(obs, dtype=np.float32).reshape(-1, self.obs_dim)
        m1 = np.asarray(m1, dtype=np.float32).reshape(-1, SLOT_ACTION_N)
        n = obs.shape[0]
        self.net.eval()
        with torch.no_grad():
            x = torch.as_tensor(obs, device=self.device)
            m1_t = torch.as_tensor(m1, device=self.device)
            h = self.net.features(x)
            z1, _, v = self.net(x)
            z1m = self._apply_mask(z1, m1_t)
            if greedy:
                a1_t = z1m.argmax(dim=-1)
            else:
                a1_t = torch.distributions.Categorical(logits=z1m).sample()
            a1 = a1_t.cpu().numpy().astype(np.int64)
            # Legalidad (filas sin acciones legales -> PASS), igual que act().
            for i in range(n):
                legal = np.flatnonzero(m1[i] > 0.5)
                if legal.size == 0:
                    a1[i] = PASS_ID
                elif m1[i, a1[i]] <= 0.5:
                    a1[i] = int(legal[0])
            m2 = np.asarray(mask2_fn(a1), dtype=np.float32).reshape(n, SLOT_ACTION_N)
            a1_t = torch.as_tensor(a1, dtype=torch.long, device=self.device)
            m2_t = torch.as_tensor(m2, device=self.device)
            z2 = self.net.slot2_logits(h, a1_t)
            z2m = self._apply_mask(z2, m2_t)
            if greedy:
                a2_t = z2m.argmax(dim=-1)
            else:
                a2_t = torch.distributions.Categorical(logits=z2m).sample()
            a2 = a2_t.cpu().numpy().astype(np.int64)
            for i in range(n):
                legal = np.flatnonzero(m2[i] > 0.5)
                if legal.size == 0:
                    a2[i] = PASS_ID
                elif m2[i, a2[i]] <= 0.5:
                    a2[i] = int(legal[0])
            a2_t = torch.as_tensor(a2, dtype=torch.long, device=self.device)
            logp1 = torch.distributions.Categorical(logits=z1m).log_prob(a1_t)
            logp2 = torch.distributions.Categorical(logits=z2m).log_prob(a2_t)
            logp = (logp1 + logp2).float().cpu().numpy().reshape(-1)
            value = v.float().cpu().numpy().reshape(-1)
        return a1, a2, logp, value, m2

    def update(self, *, last_value: float = 0.0) -> Dict[str, float]:
        """GAE + K epochs of clipped PPO. Clears buffer afterward."""
        self._ensure_torch()
        torch = self._torch
        F = self._F
        self._no_turn_memory()
        if len(self.buffer) == 0:
            return {}
        self.buffer.compute_gae(
            last_value=last_value,
            gamma=self.cfg.gamma,
            lam=self.cfg.gae_lambda,
            normalize_adv=True,
        )
        clip_fracs = []
        approx_kls = []
        entropies = []
        losses = []
        sym_acc: Dict[str, list] = {}
        self.net.train()
        for _ in range(int(self.cfg.epochs)):
            for batch in self.buffer.minibatches(self.cfg.minibatch_size, self._rng):
                obs = torch.as_tensor(batch['obs'], dtype=torch.float32, device=self.device)
                a1 = torch.as_tensor(batch['a1'], dtype=torch.long, device=self.device)
                a2 = torch.as_tensor(batch['a2'], dtype=torch.long, device=self.device)
                old_logp = torch.as_tensor(batch['logp'], dtype=torch.float32, device=self.device)
                adv = torch.as_tensor(batch['adv'], dtype=torch.float32, device=self.device)
                ret = torch.as_tensor(batch['ret'], dtype=torch.float32, device=self.device)
                m1 = torch.as_tensor(batch['m1'], dtype=torch.float32, device=self.device)
                m2 = torch.as_tensor(batch['m2'], dtype=torch.float32, device=self.device)

                logp, ent, v, _ = self.evaluate_actions(obs, a1, a2, m1, m2)
                ratio = torch.exp(logp - old_logp)
                surr1 = ratio * adv
                surr2 = torch.clamp(
                    ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps,
                ) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(v, ret)
                entropy = ent.mean()
                loss = (
                    policy_loss
                    + self.cfg.vf_coef * value_loss
                    - self.cfg.ent_coef * entropy
                )
                if self.net.aux is not None and 'aux_m' in batch:
                    am = torch.as_tensor(batch['aux_m'], dtype=torch.float32, device=self.device)
                    if float(am.sum().item()) > 0:
                        at = torch.as_tensor(batch['aux_t'], dtype=torch.float32, device=self.device)
                        z = self.net.aux(self.net.features(obs))
                        bce = F.binary_cross_entropy_with_logits(z, at, reduction='none')
                        aux_loss = (bce * am).sum() / am.sum()
                        loss = loss + float(self.cfg.aux_coef) * aux_loss
                        with torch.no_grad():
                            acc = (((z > 0).float() == at).float() * am).sum() / am.sum()
                        sym_acc.setdefault('aux_loss', []).append(float(aux_loss.item()))
                        sym_acc.setdefault('aux_acc', []).append(float(acc.item()))
                if self._anchor is not None:  # antes de la simetría, que vuelve a evaluar la política
                    kl = self.anchor_kl(obs, a1, m1, m2)
                    loss = loss + self.anchor_coef() * kl
                    sym_acc.setdefault('ancla_kl', []).append(float(kl.item()))
                    sym_acc.setdefault('ancla_coef', []).append(self.anchor_coef())
                sym_pi, sym_v, s_stats = self.symmetry_terms(batch, logp, ret)
                if sym_pi is not None:
                    loss = loss + float(self.cfg.sym_coef) * sym_pi
                if sym_v is not None:
                    loss = loss + self.cfg.vf_coef * sym_v
                for k, val in s_stats.items():
                    sym_acc.setdefault(k, []).append(val)
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
                self.optim.step()

                with torch.no_grad():
                    clip_fracs.append(
                        float(((ratio - 1.0).abs() > self.cfg.clip_eps).float().mean().item())
                    )
                    approx_kls.append(float((old_logp - logp).mean().item()))
                    entropies.append(float(entropy.item()))
                    losses.append(float(loss.item()))

        self.update_steps += 1
        # Explained variance
        data = self.buffer.get()
        y_true = data['ret']
        y_pred = data['val']
        var_y = float(np.var(y_true))
        expl = (
            float('nan') if var_y < 1e-8
            else float(1.0 - np.var(y_true - y_pred) / var_y)
        )
        self.buffer.clear()
        out = {
            'loss': float(np.mean(losses)) if losses else float('nan'),
            'clip_fraction': float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            'approx_kl': float(np.mean(approx_kls)) if approx_kls else 0.0,
            'entropy': float(np.mean(entropies)) if entropies else 0.0,
            'explained_variance': expl,
        }
        out.update({k: float(np.mean(v)) for k, v in sym_acc.items() if v})
        return out

    def save(self, path: Path | str) -> Path:
        self._ensure_torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'config': asdict(self.cfg),
            'net': self.net.state_dict(),
            'env_steps': self.env_steps,
            'update_steps': self.update_steps,
            'optim': self.optim.state_dict() if self.optim is not None else None,
        }
        self._torch.save(payload, path)
        return path

    def load(self, path: Path | str, *, map_location: Optional[str] = None) -> None:
        self._ensure_torch()
        torch = self._torch
        loc = map_location or self.cfg.device
        try:
            payload = torch.load(path, map_location=loc, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=loc)
        if 'config' in payload and isinstance(payload['config'], dict):
            self.cfg.obs_abilities = False  # anteriores a P5: observación sin la corrección
            self.cfg.series_memory = False  # anteriores a PPO v3
            self.cfg.aux_coef = 0.0  # anteriores a la fase 3 (§4.24): sin cabeza auxiliar
            self.cfg.mask_protect_streak = False
            self.cfg.plan_obs = False  # anteriores al paso 3 del BC (§4.32)
            self.cfg.rating_cond = False
            self.cfg.obs_field_turns = False  # anteriores a BC6 (§4.37)
            self.cfg.obs_foe_plan = False
            self.cfg.combat_vocab = 'mc'  # anteriores a §4.53
            self.cfg.obs_mega_live = False  # anteriores a §4.56
            self.cfg.obs_tactic = False  # anteriores a §4.69
            self.cfg.turn_memory = 0  # anteriores a §4.62
            for k, v in payload['config'].items():
                if hasattr(self.cfg, k):
                    setattr(self.cfg, k, v)
        if (int(self.net.encoder.obs_dim) != self.obs_dim or (self.net.aux is not None) != (self.aux_dim > 0)
                or self.net.turn_memory != int(self.cfg.turn_memory)):
            self._rebuild_net()  # el checkpoint usa otra obs (con/sin memoria de serie), cabeza auxiliar o de turnos
        key = 'net' if 'net' in payload else 'online'
        self.net.load_state_dict(payload[key])
        self.env_steps = int(payload.get('env_steps', 0))
        self.update_steps = int(payload.get('update_steps', 0))
        if payload.get('optim') and self.optim is not None:
            try:
                self.optim.load_state_dict(payload['optim'])
            except (ValueError, KeyError):
                pass

    def _rebuild_net(self) -> None:
        """Red, optimizador y buffer nuevos para la dimensión de obs actual (``cfg.series_memory``)."""
        from showdown.rl.ppo.buffer import RolloutBuffer
        from showdown.rl.ppo.network import ActorCritic
        torch = self._torch
        self.net = ActorCritic(obs_dim=self.obs_dim, aux_dim=self.aux_dim,
                               turn_memory=int(self.cfg.turn_memory)).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.buffer = RolloutBuffer(capacity=self.cfg.rollout_steps, obs_dim=self.obs_dim)

    def add_turn_memory(self, k: int) -> None:
        """Añade la memoria por turnos conservando los pesos (la salida inicial no cambia)."""
        if int(self.cfg.turn_memory) == int(k):
            return
        if int(self.cfg.turn_memory) > 0:
            raise ValueError(f'el checkpoint ya tiene memoria de {self.cfg.turn_memory} decisiones, no {k}')
        old = {n: v.detach().clone() for n, v in self.net.state_dict().items()}
        self.cfg.turn_memory = int(k)
        self._rebuild_net()
        new = self.net.state_dict()
        new.update(old)
        self.net.load_state_dict(new)

    def init_from_previous(self, path: Path | str) -> Dict[str, object]:
        """Arranque en caliente de PPO v3 desde un checkpoint sin memoria (PPO v2).

        Copia todos los pesos; la primera capa del torso (``fc1``) recibe columnas nuevas para el bloque de
        memoria, inicializadas en CERO: con esos pesos la red calcula exactamente lo mismo que el
        checkpoint de origen (la memoria no influye hasta que el entrenamiento lo decida). No copia el
        optimizador ni los contadores. Devuelve un resumen para el registro.
        """
        from showdown.rl.warm_start import expand_state_dict
        self._ensure_torch()
        torch = self._torch
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=self.device)
        src_cfg = dict(payload.get('config') or {})
        src = payload['net'] if 'net' in payload else payload['online']
        new_sd, info = expand_state_dict(src, self.net.state_dict(), first_layers=('fc1.weight',),
                                         new_prefixes=('aux.', 'encoder.name_emb.'))
        self.net.load_state_dict(new_sd)
        info.update({'origen': str(path), 'obs_abilities_origen': bool(src_cfg.get('obs_abilities', False)),
                     'turnos_origen': bool(src_cfg.get('obs_field_turns', False))})
        return info

    def load_bc_weights(self, path: Path | str) -> None:
        """Load actor–critic from BC checkpoint; switch to post-BC LR."""
        self.load(path)
        self.use_post_bc_lr()
