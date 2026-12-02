"""Rival vivo ``human_bc`` (baseline 5, docs/human_bc_spec.md §4, protocolo §4.26).

- Combate: el checkpoint del BC (``HUMAN_BC_CHECKPOINT``, por defecto ``~/iapsvgc_runs/human_bc/elegido/bc.pt``),
  que se carga como uno de PPO. **Muestrea** con temperatura ``HUMAN_BC_TEMPERATURE`` (1,0): un imitador
  determinista perdería la variedad humana. Las acciones ilegales quedan enmascaradas como en PPO.
- Vista previa: ``HUMAN_BC_PREVIEW`` (la cabeza de vista previa del BC, ``preview_bc.py``) con sorteo a τ = 1; sin
  ella, la vista previa congelada de PPO por defecto (también con sorteo).
- Equipos: **no es espejo**. Con probabilidad ``HUMAN_BC_HUMAN_TEAMS`` (0,5) el rival usa un equipo humano legal
  (``human_teams.json``) y si no el del pool, solo en grupos de entrenamiento: en validación y evaluación usa el
  pool, para comparar con los demás rivales sobre los mismos equipos.
- Memoria de serie propia: en modo BO3 el entorno le pasa cada partida terminada vista desde su lado
  (``series_add_record``) y la reinicia al empezar otra serie (``series_reset``). La obs del BC la usa igual que
  la del agente.
- CPU y un hilo de torch, como el rival PPO congelado.
- Copias por arquetipo (criterio 3 de §4.26, ``class_finetune.py``): si existe ``<HUMAN_BC_CLASS_DIR>/<clase>/bc.pt``
  (por defecto ``clases/`` junto al checkpoint), el rival la usa cuando su equipo es de esa clase. El entorno le
  pasa el equipo con ``set_team_meta``.
"""
from __future__ import annotations

import os
from typing import Optional

DEFAULT_CHECKPOINT = '~/iapsvgc_runs/human_bc/elegido/bc.pt'


def checkpoint_path() -> str:
    return os.path.expanduser(os.environ.get('HUMAN_BC_CHECKPOINT', '').strip() or DEFAULT_CHECKPOINT)


def temperature() -> float:
    """Temperatura del combate; 0 = determinista (la jugada más probable). Variantes del BC, §4.27."""
    raw = os.environ.get('HUMAN_BC_TEMPERATURE', '').strip()
    t = float(raw) if raw else 1.0
    if t < 0:
        raise ValueError(f'HUMAN_BC_TEMPERATURE debe ser >= 0: {t}')
    return t


PREVIEW_MODES = ('bc', 'bc_greedy', 'arq')


def preview_mode() -> str:
    """Vista previa del BC (§4.27): ``bc`` = cabeza del BC con sorteo (τ = 1); ``bc_greedy`` = su formación más
    probable; ``arq`` = regla de arquetipos del nivel 3 (abre quien pone el plan y quien lo aprovecha)."""
    m = os.environ.get('HUMAN_BC_PREVIEW_MODE', '').strip().lower() or 'bc'
    if m not in PREVIEW_MODES:
        raise ValueError(f'HUMAN_BC_PREVIEW_MODE inválido: {m!r} ({", ".join(PREVIEW_MODES)})')
    return m


def archetype_preview(battle, foe_keep=None) -> str:
    """Vista previa por la regla de arquetipos del nivel 3 (``greedy_joint``): orden de daño y luego el plan."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.battle_bots.greedy_joint.pokeenv_player import _foe_infos, _infos_from_mons, _species_name
    from showdown.battle_bots.greedy_solo.team_preview import (
        best_team_preview_order,
        mon_from_species,
        order_to_team_string,
    )
    own_src = list(battle.teampreview_team or list(battle.team.values()))
    foe_src = list(battle.teampreview_opponent_team or list(battle.opponent_team.values()))
    if foe_keep:
        from showdown.rl.series_memory import species_key
        keep = {species_key(x) for x in foe_keep}
        sub = [m for m in foe_src if species_key(_species_name(m)) in keep]
        if len(sub) >= 2:
            foe_src = sub
    our = [mon_from_species(i, _species_name(m)) for i, m in enumerate(own_src, start=1)]
    foes = [mon_from_species(i, _species_name(m)) for i, m in enumerate(foe_src, start=1)]
    order = best_team_preview_order(our, foes).order
    order, _fit = A.preview_order(_infos_from_mons(own_src), _foe_infos(foe_src), order)
    selected = set(order)
    for i, mon in enumerate(battle.teampreview_team or [], start=1):
        try:
            mon._selected_in_teampreview = i in selected  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    return f'/team {order_to_team_string(order)}'


def human_team_prob() -> float:
    p = float(os.environ.get('HUMAN_BC_HUMAN_TEAMS', '0.5') or 0.0)
    if not 0.0 <= p <= 1.0:
        raise ValueError(f'HUMAN_BC_HUMAN_TEAMS debe estar en [0, 1]: {p}')
    return p


def pick_foe_team(rng, split: str, pool_team):
    """Equipo del rival BC: humano legal con probabilidad ``HUMAN_BC_HUMAN_TEAMS`` (solo en entrenamiento)."""
    from showdown.rl.foe_pool import TRAINING_SPLITS
    p = human_team_prob()
    if p <= 0.0 or split not in TRAINING_SPLITS:
        return pool_team
    from showdown.human_bc.teams import human_teams
    teams = human_teams()
    if not teams or float(rng.random()) >= p:
        return pool_team
    return teams[int(rng.integers(0, len(teams)))]


def class_dir(checkpoint: str):
    from pathlib import Path
    raw = os.environ.get('HUMAN_BC_CLASS_DIR', '').strip()
    return Path(os.path.expanduser(raw)) if raw else Path(checkpoint).parent / 'clases'


def team_class(meta) -> Optional[str]:
    if meta is None or not getattr(meta, 'mons', None):
        return None
    try:
        from showdown.rl.foe_pool import _plan_class
        return _plan_class(meta)
    except Exception:  # noqa: BLE001
        return None


def foe_record_from_agent_battle(battle):
    """Partida terminada vista desde el rival: mismo protocolo, rol y resultado invertidos."""
    from showdown.rl.series_memory import GameRecord
    role = str(getattr(battle, 'player_role', None) or 'p1')
    foe_role = 'p2' if role == 'p1' else 'p1'
    won = getattr(battle, 'won', None)          # None = empate
    foe_won = None if won is None else (not bool(won))
    return GameRecord.from_messages(list(getattr(battle, '_replay_data', None) or []), our_role=foe_role,
                                    won=foe_won)


def build_human_bc_foe(*, account_configuration, battle_format, team, server_configuration, log_level,
                       checkpoint: Optional[str] = None, **extra):
    import multiprocessing
    from pathlib import Path

    from showdown.rl.ppo.player import PPOPlayer
    from showdown.rl.series_memory import SeriesMemory

    ck = checkpoint or checkpoint_path()
    if not Path(ck).is_file():
        raise FileNotFoundError(f'human_bc: falta el checkpoint del BC ({ck}); HUMAN_BC_CHECKPOINT')
    try:
        import torch
        if multiprocessing.current_process().name != 'MainProcess':
            torch.set_num_threads(1)
    except Exception:  # noqa: BLE001
        pass
    tau = temperature()

    class HumanBCFoe(PPOPlayer):
        """BC con muestreo, vista previa con sorteo y memoria de serie propia."""

        def __init__(self, *a, **kw):
            prev = os.environ.get('PPO_DEVICE')
            os.environ['PPO_DEVICE'] = 'cpu'
            try:
                pv = os.environ.get('HUMAN_BC_PREVIEW', '').strip() or None
                super().__init__(*a, checkpoint=ck, greedy=tau == 0, temperature=tau if tau > 0 else 1.0,
                                 preview_checkpoint=pv, **kw)
            finally:
                if prev is None:
                    os.environ.pop('PPO_DEVICE', None)
                else:
                    os.environ['PPO_DEVICE'] = prev
            if not getattr(self.agent.cfg, 'series_memory', False):
                raise ValueError(f'human_bc: {ck} no es un checkpoint del BC (falta series_memory)')
            self.preview_mode = preview_mode()
            fp = self._frozen_preview
            if fp is not None:
                fp.greedy = self.preview_mode == 'bc_greedy'
                fp.temperature = 1.0
            self.series = SeriesMemory()
            self._mem_tag = None
            self._mem = SeriesMemory()
            # Copias por arquetipo (clase con espacios -> guion bajo en el directorio).
            from showdown.rl.ppo.agent import PPOAgent, PPOConfig
            self._base_agent = self.agent
            self.class_agents = {}
            cdir = class_dir(ck)
            if cdir.is_dir():
                for sub in sorted(cdir.iterdir()):
                    f = sub / 'bc.pt'
                    if f.is_file():
                        ag = PPOAgent(PPOConfig(device='cpu'))
                        ag.load(str(f), map_location='cpu')
                        ag.cfg.mask_protect_streak = False
                        self.class_agents[sub.name.replace('_', ' ')] = ag
            self.team_class = None
            self.class_counts = {}

        def set_team_meta(self, meta) -> None:
            """Equipo de la próxima partida: elige la copia de su clase si existe."""
            self.team_class = team_class(meta)
            self.agent = self.class_agents.get(self.team_class, self._base_agent)
            key = self.team_class if self.agent is not self._base_agent else 'general'
            self.class_counts[key] = self.class_counts.get(key, 0) + 1

        # --- memoria de serie (la maneja el entorno) ---
        def series_reset(self) -> None:
            self.series = SeriesMemory()

        def series_add_record(self, record) -> None:
            self.series.add(record)

        def _attach_memory(self, battle) -> None:
            tag = getattr(battle, 'battle_tag', None)
            if tag != self._mem_tag:  # copia al empezar la partida: la partida en curso no cuenta
                self._mem_tag = tag
                self._mem = SeriesMemory(records=list(self.series.records))
            battle._series_memory = self._mem

        def teampreview(self, battle, foe_keep=None):
            self._attach_memory(battle)
            if foe_keep is None and self.series.records:
                from showdown.rl.frozen_preview import preview_series_condition_on
                if preview_series_condition_on():
                    foe_keep = self.series.foe_brought()
            if self.preview_mode == 'arq':
                try:
                    return archetype_preview(battle, foe_keep=foe_keep)
                except Exception as exc:  # noqa: BLE001 - se cuenta y cae a la vista previa del BC
                    self.decision_stats.record_exception(exc)
            return super().teampreview(battle, foe_keep=foe_keep)

        def choose_move(self, battle):
            self._attach_memory(battle)
            return super().choose_move(battle)

    return HumanBCFoe(account_configuration=account_configuration, battle_format=battle_format, team=team,
                      server_configuration=server_configuration, accept_open_team_sheet=True,
                      max_concurrent_battles=1, log_level=log_level, **extra)
