"""Rivales aprendidos para la mezcla con autojuego de F (protocolo §4.68).

Dos rivales nuevos del entorno en vivo:

- ``liga_pasado``: copias anteriores del agente que se entrena. El entrenador guarda una foto de la política cada
  ``LIGA_CADA`` pasos en ``LIGA_DIR`` (la primera es el punto de partida) y cada proceso de entorno las lee de ahí. Con
  probabilidad ``LIGA_RECIENTE`` juega la más nueva; si no, una cualquiera de la historia, para no olvidar lo ya aprendido.
- ``liga_fija``: checkpoints fijos de ``LIGA_CHECKPOINTS`` (separados por comas), uno al azar. En el entrenamiento son I, J y
  K; en la evaluación, el F de partida.

Diferencias con ``ppo_v1`` (rival congelado de PPO v2): sortea su jugada (``LIGA_TEMPERATURA``, 1 por defecto; 0 = la más
probable), lleva memoria de serie propia y su equipo sale del pool del agente **por separado** (no es un espejo). Entre
partidas de una misma serie no cambia de copia.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

LEAGUE_FOES = ('liga_pasado', 'liga_fija')
TEAM_SEED_OFFSET = 32452843   # distinto del equipo propio (15485863): los dos sorteos son independientes
_CACHE: 'OrderedDict[tuple, Any]' = OrderedDict()
CACHE_MAX = 6                 # redes en memoria por proceso de entorno


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key, '').strip()
    return float(raw) if raw else default


def snapshots(folder: Optional[str] = None) -> List[Path]:
    """Fotos disponibles, de la más vieja a la más nueva."""
    d = folder or os.environ.get('LIGA_DIR', '').strip()
    return sorted(Path(d).glob('foto_*.pt')) if d else []


def fixed_checkpoints() -> List[Path]:
    return [Path(p.strip()) for p in os.environ.get('LIGA_CHECKPOINTS', '').split(',') if p.strip()]


def pick_checkpoint(kind: str, rng: np.random.Generator) -> Path:
    if kind == 'liga_fija':
        cks = fixed_checkpoints()
        if not cks:
            raise ValueError('liga_fija: falta LIGA_CHECKPOINTS')
        return cks[int(rng.integers(len(cks)))]
    cks = snapshots()
    if not cks:
        raise ValueError(f'liga_pasado: sin fotos en LIGA_DIR={os.environ.get("LIGA_DIR", "")!r}')
    if rng.random() < _env_float('LIGA_RECIENTE', 0.5):
        return cks[-1]
    return cks[int(rng.integers(len(cks)))]


def load_agent(path: Path):
    """Red en CPU, con caché por proceso (una foto no cambia después de escrita)."""
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    key = (str(path), path.stat().st_mtime_ns)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    ag = PPOAgent(PPOConfig(device='cpu'))
    ag.load(path, map_location='cpu')
    _CACHE[key] = ag
    while len(_CACHE) > CACHE_MAX:
        _CACHE.popitem(last=False)
    return ag


class SnapshotStore:
    """Guarda fotos de la política durante el entrenamiento. Escribe y luego renombra: nadie lee un archivo a medias."""

    def __init__(self, folder, every: Optional[int] = None):
        self.dir = Path(folder)
        self.every = max(1, int(every if every is not None else _env_float('LIGA_CADA', 50_000)))
        self.count = 0
        self._t0 = self._last = 0

    def _write(self, agent, step: int) -> None:
        from dataclasses import asdict
        self.dir.mkdir(parents=True, exist_ok=True)
        dst = self.dir / f'foto_{step:09d}.pt'
        tmp = dst.with_suffix('.tmp')
        agent._torch.save({'config': asdict(agent.cfg),
                           'net': {k: v.detach().cpu().clone() for k, v in agent.net.state_dict().items()},
                           'env_steps': int(agent.env_steps)}, tmp)
        os.replace(tmp, dst)
        self.count += 1

    def attach(self, agent) -> 'SnapshotStore':
        """Foto inicial, y otra tras la primera actualización que complete ``every`` pasos desde la anterior."""
        if snapshots(str(self.dir)):
            raise RuntimeError(f'{self.dir} ya tiene fotos de otro entrenamiento')
        self._t0 = self._last = int(agent.env_steps)
        self._write(agent, 0)
        update = agent.update

        def update_and_save(*a, **kw):
            out = update(*a, **kw)
            if int(agent.env_steps) - self._last >= self.every:
                self._last = int(agent.env_steps)
                self._write(agent, self._last - self._t0)
            return out

        agent.update = update_and_save
        return self


def uses_league(foes) -> bool:
    return any(f in LEAGUE_FOES for f in foes)


def missing_for(foes) -> List[str]:
    """Lo que falta en el entorno para poder jugar contra ``foes`` (vacío = todo listo)."""
    bad = []
    if 'liga_pasado' in foes and not os.environ.get('LIGA_DIR', '').strip():
        bad.append('liga_pasado sin LIGA_DIR: solo la prepara qd_ppo.train2 --control')
    if 'liga_fija' in foes:
        cks = fixed_checkpoints()
        bad += [f'LIGA_CHECKPOINTS no existe: {p}' for p in cks if not p.is_file()]
        if not cks:
            bad.append('LIGA_CHECKPOINTS vacío')
    if uses_league(foes):
        pv = os.environ.get('LIGA_PREVIEW', '').strip()
        if not pv or not Path(pv).is_file():
            bad.append(f'LIGA_PREVIEW no existe: {pv or "(vacío)"}')
    return bad


def build_league_foe(kind: str, *, account_configuration, battle_format, team, server_configuration, log_level, **extra):
    import multiprocessing

    from showdown.rl.ppo.player import PPOPlayer
    from showdown.rl.series_memory import SeriesMemory

    bad = missing_for((kind,))
    if bad:
        raise ValueError('; '.join(bad))
    if multiprocessing.current_process().name != 'MainProcess':
        import torch
        torch.set_num_threads(1)
    tau = _env_float('LIGA_TEMPERATURA', 1.0)

    class LeagueFoe(PPOPlayer):
        def __init__(self, *a, **kw):
            prev = os.environ.get('PPO_DEVICE')
            os.environ['PPO_DEVICE'] = 'cpu'   # el rival nunca usa la GPU del entrenamiento
            try:
                super().__init__(*a, checkpoint=None, greedy=tau == 0, temperature=tau if tau > 0 else 1.0,
                                 preview_checkpoint=os.environ['LIGA_PREVIEW'].strip(), **kw)
            finally:
                if prev is None:
                    os.environ.pop('PPO_DEVICE', None)
                else:
                    os.environ['PPO_DEVICE'] = prev
            self._pick_rng = np.random.default_rng()
            self.class_counts: Dict[str, int] = {}   # partidas por copia (policy_diag las informa)
            self.series = SeriesMemory()
            self._mem = SeriesMemory()
            self._mem_tag = None
            self._current: Optional[Path] = None

        def series_reset(self) -> None:
            self.series = SeriesMemory()

        def series_add_record(self, record) -> None:
            self.series.add(record)

        def _new_battle(self, battle) -> None:
            tag = getattr(battle, 'battle_tag', None)
            if tag != self._mem_tag:
                self._mem_tag = tag
                self._mem = SeriesMemory(records=list(self.series.records))
                if self._current is None or not self.series.records:   # partida 1 de la serie, o partida suelta
                    self._current = pick_checkpoint(kind, self._pick_rng)
                    self.agent = load_agent(self._current)
                    self.checkpoint_path = str(self._current)
                name = f'{self._current.parent.name}/{self._current.stem}'
                self.class_counts[name] = self.class_counts.get(name, 0) + 1
            battle._series_memory = self._mem

        def teampreview(self, battle, foe_keep=None):
            self._new_battle(battle)
            if foe_keep is None and self.series.records:
                from showdown.rl.frozen_preview import preview_series_condition_on
                if preview_series_condition_on():
                    foe_keep = self.series.foe_brought()
            return super().teampreview(battle, foe_keep=foe_keep)

        def choose_move(self, battle):
            self._new_battle(battle)
            return super().choose_move(battle)

    return LeagueFoe(account_configuration=account_configuration, battle_format=battle_format, team=team,
                     server_configuration=server_configuration, accept_open_team_sheet=True,
                     max_concurrent_battles=1, log_level=log_level, **extra)
