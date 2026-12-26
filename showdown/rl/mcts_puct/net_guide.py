"""G guiado por la red de F (protocolo §4.64, mcts_puct_spec v9). Apagado por defecto.

G reparte sus simulaciones con un prior hecho a mano (daño estimado + una parte uniforme). Con ``MCTS_NET=<checkpoint de
PPO>`` la raíz mezcla ese prior con la política de F: ``P = (1 − w)·P_daño + w·P_F``, ``w = MCTS_NET_PRIOR_W`` (0,5). La
búsqueda sigue decidiendo por visitas, así que la red orienta dónde mirar y no elige sola.

Es una sola pasada de red por decisión. El valor de F en las hojas no se usa: cada hoja pediría armar la observación con la
calculadora, unas 200 veces por decisión.

La red lee la misma observación que en su entrenamiento, también la memoria de la serie: ``player.series_games`` dice
cuántas partidas van y los registros salen de las batallas ya terminadas del jugador.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import numpy as np

from showdown.rl.action_space import decode_joint_action


def net_path() -> str:
    return os.path.expanduser(os.environ.get('MCTS_NET', '').strip())


def prior_weight() -> float:
    w = float(os.environ.get('MCTS_NET_PRIOR_W', '0.5') or 0.0)
    if not 0.0 <= w <= 1.0:
        raise ValueError(f'MCTS_NET_PRIOR_W debe estar en [0, 1]: {w}')
    return w


def mix_prior(joints: Sequence[int], prior: np.ndarray, net: Dict[int, float], w: float) -> np.ndarray:
    """(1 − w)·prior + w·red sobre los joints de la raíz; sin masa de la red en ellos queda el prior de siempre."""
    q = np.array([max(0.0, float(net.get(int(j), 0.0))) for j in joints], dtype=np.float64)
    if q.sum() <= 0:
        return prior
    return (1.0 - w) * np.asarray(prior, dtype=np.float64) + w * q / q.sum()


class NetGuide:
    """Política de F sobre los joints legales. Se crea una vez por jugador."""

    def __init__(self, path: str, w: Optional[float] = None):
        from showdown.rl.ppo.agent import PPOAgent, PPOConfig
        if not os.path.isfile(path):
            raise FileNotFoundError(f'MCTS_NET: falta {path}')
        self.w = prior_weight() if w is None else float(w)
        self.agent = PPOAgent(PPOConfig(device='cpu'))
        self.agent.load(path, map_location='cpu')
        self.agent.net.eval()
        if self.agent.cfg.plan_obs or self.agent.cfg.turn_memory:
            raise ValueError(f'MCTS_NET pide un checkpoint de F, no del BC: {path}')

    def _memory(self, player, battle):
        from showdown.rl.series_memory import GameRecord, SeriesMemory
        n = len(getattr(player, 'series_games', None) or [])
        done = [b for b in (getattr(player, 'battles', None) or {}).values()
                if b is not battle and getattr(b, 'finished', False)]
        return SeriesMemory(records=[GameRecord.from_battle(b) for b in (done[-n:] if n else [])])

    def obs(self, player, battle) -> np.ndarray:
        from showdown.rl.observation import build_observation_ppo
        from showdown.rl.pe_adapter import player_stat_beliefs, snapshot_from_battle
        c = self.agent.cfg
        prev = getattr(battle, '_series_memory', None)
        battle._series_memory = self._memory(player, battle) if c.series_memory else None
        try:
            snap = snapshot_from_battle(battle, stat_beliefs=player_stat_beliefs(player))
        finally:
            battle._series_memory = prev
        return build_observation_ppo(snap, abilities=bool(c.obs_abilities), memory=bool(c.series_memory),
                                     field_turns=bool(c.obs_field_turns), foe_plan=bool(c.obs_foe_plan),
                                     vocab=str(c.combat_vocab or 'mc'), mega_live=bool(c.obs_mega_live),
                                     tactic=bool(getattr(c, 'obs_tactic', False)))

    def joint_probs(self, obs: np.ndarray, joints: Sequence[int]) -> Dict[int, float]:
        """p(a1)·p(a2 | a1) de cada joint legal; las máscaras por hueco salen de los propios joints."""
        import torch
        ag = self.agent
        pairs = [decode_joint_action(int(j)) for j in joints]
        firsts = sorted({a for a, _ in pairs})
        n = ag.net.n_actions
        m1 = torch.zeros(1, n)
        m1[0, firsts] = 1.0
        m2 = torch.zeros(len(firsts), n)
        row = {a: i for i, a in enumerate(firsts)}
        for a, b in pairs:
            m2[row[a], b] = 1.0
        with torch.no_grad():
            h = ag.net.features(torch.as_tensor(obs, dtype=torch.float32).view(1, -1))
            p1 = torch.softmax(ag._apply_mask(ag.net.policy1(h), m1), -1)[0].numpy()
            z2 = ag.net.slot2_logits(h.expand(len(firsts), -1), torch.tensor(firsts))
            p2 = torch.softmax(ag._apply_mask(z2, m2), -1).numpy()
        return {int(j): float(p1[a]) * float(p2[row[a], b]) for j, (a, b) in zip(joints, pairs)}

    def prior(self, player, battle, joints: Sequence[int]) -> Dict[int, float]:
        return self.joint_probs(self.obs(player, battle), joints) if joints else {}
