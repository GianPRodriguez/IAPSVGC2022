"""Pool de equipos rivales del entrenamiento RL (16-11-2026, respuesta a la memorización).

La cuarta cola mostró que DDQN memoriza los equipos rivales de entrenamiento: 84 % de
victorias con equipos ``train`` frente a 50 % con equipos ``eval`` no vistos. Tres opciones,
todas apagadas por defecto (sin variables, el muestreo es idéntico al anterior):

- ``RL_HOLDOUT_VAL=1``: el entrenamiento usa ``fit`` (``train`` sin el subgrupo ``val``) y la
  validación periódica usa ``val``. Así ``best.pt`` se elige con equipos no vistos.
- ``RL_TRAIN_SUBSET=N``: solo los primeros N equipos del grupo de entrenamiento, en un orden
  fijo (subconjuntos anidados: los 50 están dentro de los 100). Sirve para la curva de escala:
  ¿la brecha train/eval baja al tener más equipos?
- ``RL_FOE_SYNTH=p``: con probabilidad p el rival juega un equipo sintético (ver
  ``showdown/rl/synth_teams.py``). Archivo: ``RL_FOE_SYNTH_FILE`` (por defecto
  ``showdown/rl/data/synth_teams.json``).

**Desde el 16-11-2026 (decisión del usuario tras la octava cola), los entrenadores de DDQN y
PPO activan la validación reservada por defecto** (``trainer_defaults``); ``RL_HOLDOUT_VAL=0``
la apaga. Fuera de esos entrenadores (preview, diagnósticos, tests) el valor por defecto sigue
siendo apagado.

Ninguna opción toca la evaluación final (Conclusión, grupo ``eval``): solo el entrenamiento.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional
import numpy as np

SYNTH_DEFAULT = Path(__file__).resolve().parent / 'data' / 'synth_teams.json'
TRAINING_SPLITS = ('train', 'fit')


def _flag(name: str) -> bool:
    return os.environ.get(name, '').strip().lower() in ('1', 'true', 'yes', 'on')


def holdout_val() -> bool:
    return _flag('RL_HOLDOUT_VAL')


class trainer_defaults:
    """Valores por defecto del pool para los entrenadores de DDQN y PPO (contexto).

    Activa ``RL_HOLDOUT_VAL=1`` si la variable no está definida y la restaura al salir, para
    que no se filtre a otros usos del mismo proceso (tests). Los subprocesos de los entornos
    paralelos la heredan porque se crean dentro del contexto.
    """

    def __enter__(self):
        self._prev = os.environ.get('RL_HOLDOUT_VAL')
        if self._prev is None:
            os.environ['RL_HOLDOUT_VAL'] = '1'
        return self

    def __exit__(self, *exc):
        if self._prev is None:
            os.environ.pop('RL_HOLDOUT_VAL', None)
        return False


def train_subset() -> int:
    try:
        return max(0, int(os.environ.get('RL_TRAIN_SUBSET', '0') or 0))
    except ValueError:
        raise ValueError(f"RL_TRAIN_SUBSET inválido: {os.environ.get('RL_TRAIN_SUBSET')!r}")


def synth_prob() -> float:
    try:
        p = float(os.environ.get('RL_FOE_SYNTH', '0') or 0)
    except ValueError:
        raise ValueError(f"RL_FOE_SYNTH inválido: {os.environ.get('RL_FOE_SYNTH')!r}")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f'RL_FOE_SYNTH debe estar en [0, 1]: {p}')
    return p


def md_prob() -> float:
    """Probabilidad de que el rival de entrenamiento sea un equipo Reg M-D (env ``PS_TEAM_MD_PROB``, pool v2)."""
    try:
        p = float(os.environ.get('PS_TEAM_MD_PROB', '0') or 0)
    except ValueError:
        raise ValueError(f"PS_TEAM_MD_PROB inválido: {os.environ.get('PS_TEAM_MD_PROB')!r}")
    if not 0.0 <= p <= 1.0:
        raise ValueError(f'PS_TEAM_MD_PROB debe estar en [0, 1]: {p}')
    return p


def regulation_foe(rng, pool: List, i: int, j: int, split: str, weights=None) -> int:
    """Con ``PS_TEAM_MD_PROB`` = p > 0 (solo grupos de entrenamiento): el rival sale de los equipos M-D del grupo
    con probabilidad p y de los M-C con 1 − p (uniforme, o con ``weights`` si se pasan); ``i`` (equipo propio)
    queda fuera. ``rng`` debe ser un generador propio: con p = 0 no se consume nada y el sorteo no cambia."""
    p = md_prob()
    if p <= 0.0 or split not in TRAINING_SPLITS:
        return j
    from showdown.inference_sim.team_factory import team_regulation
    want = 'md' if rng.random() < p else 'mc'
    cand = [k for k, t in enumerate(pool) if k != i and team_regulation(t) == want]
    if not cand:
        return j
    if weights is None:
        return int(cand[int(rng.integers(0, len(cand)))])
    w = np.array([float(weights[k]) for k in cand], dtype=np.float64)
    if w.sum() <= 0:
        return int(cand[int(rng.integers(0, len(cand)))])
    return int(cand[int(rng.choice(len(cand), p=w / w.sum()))])


def training_split() -> str:
    """Grupo de los rivales de entrenamiento: ``fit`` con validación reservada; si no, el de siempre."""
    from showdown.rl.pokeenv_backend import rl_team_split
    split = rl_team_split()
    return 'fit' if holdout_val() and split == 'train' else split


def validation_split() -> Optional[str]:
    """Grupo de la validación periódica: ``val`` con validación reservada; ``None`` = el de entrenamiento."""
    return 'val' if holdout_val() else None


def _order_key(team) -> str:
    from showdown.inference_sim.team_split import team_key
    return hashlib.sha256(('subset|' + team_key(team)).encode('utf-8')).hexdigest()


def subset(teams: List, n: int) -> List:
    """Primeros ``n`` equipos en un orden fijo por hash (anidados; no depende del orden del JSON)."""
    if n <= 0 or n >= len(teams):
        return list(teams)
    return sorted(teams, key=_order_key)[:n]


def base_pool(split: Optional[str] = None) -> List:
    """Equipos reales del grupo; ``RL_TRAIN_SUBSET`` solo recorta grupos de entrenamiento."""
    from showdown.inference_sim.team_factory import active_teams
    split = training_split() if split is None else split
    teams = list(active_teams(split))
    if split in TRAINING_SPLITS and train_subset():
        teams = subset(teams, train_subset())
    return teams


@lru_cache(maxsize=4)
def _load_synth(path: str):
    from showdown.inference_sim.team_factory import MonSet, TeamMeta
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    out = []
    for row in data['teams']:
        mons = [MonSet(**m) for m in row['mons']]
        out.append(TeamMeta(name=row['name'], source_url=row['source_url'], mons=mons))
    return out


def synth_pool() -> List:
    path = os.environ.get('RL_FOE_SYNTH_FILE', '').strip() or str(SYNTH_DEFAULT)
    if not Path(path).is_file():
        raise FileNotFoundError(f'RL_FOE_SYNTH activo pero falta {path} (python -m showdown.rl.synth_teams)')
    return _load_synth(path)


def maybe_synthetic_foe(rng, split: str, foe):
    """Con probabilidad ``RL_FOE_SYNTH`` reemplaza al rival real por uno sintético.

    Solo en grupos de entrenamiento. Sin la variable no consume números aleatorios (el muestreo
    queda idéntico al de antes).
    """
    p = synth_prob()
    if p <= 0.0 or split not in TRAINING_SPLITS:
        return foe
    if float(rng.random()) >= p:
        return foe
    pool = synth_pool()
    return pool[int(rng.integers(0, len(pool)))]


# Nivel 4 (G, protocolo §4.23): pesos de muestreo del equipo rival por plan principal (detect_plans).
ARQ4_DEFAULT_WEIGHTS = {'clima': 3.0, 'trick_room': 3.0, 'terreno': 1.5, 'tailwind': 1.0, 'sin plan': 1.0}
_ARQ4_CLASS_CACHE: dict = {}


def _plan_class(meta) -> str:
    """Clase del equipo (sin plan, clima, trick_room, tailwind, terreno) según su plan principal."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    key = tuple(str(getattr(m, 'species', '')) for m in getattr(meta, 'mons', ()) or ())
    if key not in _ARQ4_CLASS_CACHE:
        infos = [A.mon_info(i + 1, getattr(m, 'species', ''), getattr(m, 'ability', '') or '',
                            getattr(m, 'item', '') or '', getattr(m, 'moves', ()) or ())
                 for i, m in enumerate(getattr(meta, 'mons', ()) or ())]
        fits = A.detect_plans(infos)
        if not fits:
            c = 'sin plan'
        else:
            p = fits[0].plan
            c = {'weather': 'clima', 'terrain': 'terreno'}.get(p.kind) or p.name
        _ARQ4_CLASS_CACHE[key] = c
    return _ARQ4_CLASS_CACHE[key]


def arq4_weights(pool) -> list:
    """Peso de cada equipo del pool para el rival de nivel 4. ``RL_ARQ4_WEIGHTS='clima=3,trick_room=3,...'``."""
    w = dict(ARQ4_DEFAULT_WEIGHTS)
    raw = os.environ.get('RL_ARQ4_WEIGHTS', '').strip()
    for item in filter(None, (x.strip() for x in raw.split(','))):
        k, v = item.split('=', 1)
        w[k.strip()] = float(v)
    return [float(w.get(_plan_class(m), 1.0)) for m in pool]


# Opción D (protocolo §4.42): currículo de trick room. Con probabilidad ``RL_TR_CURRICULUM`` el equipo del rival se
# sortea entre los equipos de clase trick_room del grupo de entrenamiento, solo para los rivales de
# ``RL_TR_CURRICULUM_FOES`` (por defecto los que juegan el plan: human_bc y los greedy_joint de nivel 3 / 4).
# Sin la variable no hace nada ni consume números aleatorios del sorteo de siempre (generador propio).
TR_CURRICULUM_FOES_DEFAULT = ('human_bc', 'greedy_joint_arq3', 'greedy_joint_arq4')


def tr_curriculum_prob() -> float:
    try:
        return max(0.0, min(1.0, float(os.environ.get('RL_TR_CURRICULUM', '0') or 0)))
    except ValueError:
        return 0.0


def tr_curriculum_foes() -> tuple:
    raw = os.environ.get('RL_TR_CURRICULUM_FOES', '').strip()
    return tuple(x.strip() for x in raw.split(',') if x.strip()) if raw else TR_CURRICULUM_FOES_DEFAULT


def maybe_tr_curriculum_foe(seed, split: str, opponent: str, foe, our=None):
    """Equipo del rival bajo el currículo de TR (o ``foe`` sin cambios)."""
    p = tr_curriculum_prob()
    if p <= 0.0 or split not in TRAINING_SPLITS or opponent not in tr_curriculum_foes():
        return foe
    import numpy as np
    from showdown.inference_sim.team_split import team_key
    rng = np.random.default_rng(None if seed is None else int(seed) + 104729)
    if float(rng.random()) >= p:
        return foe
    ours = team_key(our) if our is not None else None
    tr = [m for k, m in _tr_teams(split) if k != ours]
    return tr[int(rng.integers(0, len(tr)))] if tr else foe


_TR_TEAMS: dict = {}


def _tr_teams(split: str) -> list:
    """[(clave, equipo)] de clase trick_room del grupo (memo por grupo y subconjunto)."""
    from showdown.inference_sim.team_split import team_key
    memo = (split, os.environ.get('RL_TRAIN_SUBSET', ''))
    if memo not in _TR_TEAMS:
        _TR_TEAMS[memo] = [(team_key(m), m) for m in base_pool(split) if _plan_class(m) == 'trick_room']
    return _TR_TEAMS[memo]
