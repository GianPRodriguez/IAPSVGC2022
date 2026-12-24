"""Static heuristic foe mosaic 25/25/50 (docs/qd_ppo_spec.md)."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

MOSAIC_FOES: Tuple[str, ...] = ('random', 'greedy_solo', 'greedy_joint')
MOSAIC_PROBS: Tuple[float, ...] = (0.25, 0.25, 0.50)


def sample_mosaic_foe(rng: np.random.Generator) -> str:
    idx = int(rng.choice(len(MOSAIC_FOES), p=np.asarray(MOSAIC_PROBS, dtype=np.float64)))
    return MOSAIC_FOES[idx]


def mosaic_weights() -> dict:
    return {f: float(p) for f, p in zip(MOSAIC_FOES, MOSAIC_PROBS)}


# I 2.0 (25-11-2026): mosaico con las proporciones de las fases de PPO v2 (random 150k, solo 250k,
# joint 300k, expectimax 300k de 1M), para que continuar desde PPO v2 no olvide a expectimax.
MOSAICS = {
    'v1': (MOSAIC_FOES, MOSAIC_PROBS),
    'ppo_v2': (('random', 'greedy_solo', 'greedy_joint', 'expectimax_bayesian'), (0.15, 0.25, 0.30, 0.30)),
    # Selección del desplegado y validación: los tres heurísticos por igual (como el val de PPO v2).
    'heur': (('greedy_solo', 'greedy_joint', 'expectimax_bayesian'), (1 / 3, 1 / 3, 1 / 3)),
    # F4b (26-11-2026): el archivo como pool de rivales. ppo_v1 = rival PPO congelado en espejo con un
    # checkpoint al azar de PPO_FOE_CHECKPOINTS por partida (aquí, élites de K 2.0).
    'pool': (('random', 'greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'ppo_v1'),
             (0.10, 0.20, 0.25, 0.25, 0.20)),
    # Reg M-D (protocolo §4.50): rivales de BCMD. BC al 25 % (su cuota en BCMD) y el resto en las proporciones de la
    # última fase de BCMD (todos los rivales abiertos, expectimax ≈ 1/3 del peso de los demás).
    'bcmd': (('human_bc', 'random', 'greedy_solo', 'greedy_joint', 'greedy_joint_arq3', 'greedy_joint_arq4',
              'expectimax_bayesian'), (0.25, 0.14, 0.14, 0.14, 0.14, 0.14, 0.05)),
    # F con más BC (§4.61): el imitador humano pasa del 25 al 50 %; dentro del resto pesan más los que juegan planes.
    # Sin autojuego ni copias propias (§4.61; el autojuego va aparte, en ``liga``).
    'humano': (('human_bc', 'random', 'greedy_solo', 'greedy_joint', 'greedy_joint_arq3', 'greedy_joint_arq4',
                'expectimax_bayesian'), (0.50, 0.05, 0.07, 0.08, 0.12, 0.12, 0.06)),
    # Mezcla con autojuego (§4.68): copias anteriores de F, BC humano, baselines que juegan planes e I/J/K. Solo para
    # ``train2 --control``, que guarda las copias (``league.SnapshotStore``). G y H quedan solo para evaluar.
    'liga': (('liga_pasado', 'human_bc', 'greedy_joint_arq3', 'greedy_joint_arq4', 'expectimax_bayesian', 'liga_fija'),
             (0.40, 0.30, 0.08, 0.08, 0.04, 0.10)),
    # Parte general de la elección del desplegado en M-D: los 4 rivales de la prueba N2b, por igual.
    'n2b': (('greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'greedy_joint_arq3'), (0.25, 0.25, 0.25, 0.25)),
}


def make_sampler(name: str):
    """Muestreador ``rng -> rival`` del mosaico ``name`` (ver ``MOSAICS``)."""
    foes, probs = MOSAICS[str(name)]
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum()

    def _sample(rng: np.random.Generator) -> str:
        return foes[int(rng.choice(len(foes), p=p))]

    return _sample

