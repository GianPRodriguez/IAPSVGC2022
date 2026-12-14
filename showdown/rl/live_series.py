"""Memoria de serie BO3 para jugadores con red que juegan en vivo, fuera del entorno de entrenamiento.

En el entorno (``pokeenv_backend``) la memoria de las partidas previas de la serie se le pone a cada batalla
(``battle._series_memory``) y la observación la lee de ahí. Un ``PPOPlayer`` o ``DDQNPlayer`` que juega en vivo (la
Conclusión, la web) no lo hacía: con ``series_memory`` en su configuración jugaba cada partida de la serie con la
memoria vacía. ``enable_live_series_memory`` lo hace igual que el entorno y que el BC (``human_bc.foe``):

- al empezar cada partida, copia de las partidas ya terminadas de la serie (la partida en curso no cuenta);
- al terminar cada partida, la anota (``GameRecord.from_battle``, desde la vista del propio jugador);
- ``player.series_reset()`` empieza una serie nueva (lo llama quien organiza las series).

La vista previa recibe las especies que el rival trajo antes solo si el entorno lo hace (``preview_series_condition_on``).
"""
from __future__ import annotations

import inspect
from typing import Any


def enable_live_series_memory(player: Any) -> Any:
    """Activa la memoria de serie en vivo en ``player`` (idempotente). Devuelve el mismo jugador."""
    if getattr(player, '_live_series_on', False):
        return player
    from showdown.rl.series_memory import SeriesMemory

    player._live_series_on = True
    player._live_series = SeriesMemory()
    player._live_mem_tag = None
    player._live_mem = SeriesMemory()
    player.live_series_errors = 0

    def series_reset() -> None:
        player._live_series = SeriesMemory()
        player._live_mem_tag = None
        player._live_mem = SeriesMemory()

    def attach(battle) -> None:
        tag = getattr(battle, 'battle_tag', None)
        if tag != player._live_mem_tag:
            player._live_mem_tag = tag
            player._live_mem = SeriesMemory(records=list(player._live_series.records))
        battle._series_memory = player._live_mem

    orig_move = player.choose_move
    orig_preview = player.teampreview
    orig_finished = player._battle_finished_callback
    takes_keep = 'foe_keep' in inspect.signature(orig_preview).parameters

    def choose_move(battle):
        attach(battle)
        return orig_move(battle)

    def teampreview(battle, *a, **kw):
        attach(battle)
        if takes_keep and kw.get('foe_keep') is None and player._live_series.records:
            from showdown.rl.frozen_preview import preview_series_condition_on
            if preview_series_condition_on():
                kw['foe_keep'] = player._live_series.foe_brought()
        return orig_preview(battle, *a, **kw)

    def finished(battle):
        orig_finished(battle)
        try:
            player._live_series.add_battle(battle)
        except Exception:  # noqa: BLE001 - se cuenta; la partida ya terminó
            player.live_series_errors += 1

    player.series_reset = series_reset
    player.choose_move = choose_move
    player.teampreview = teampreview
    player._battle_finished_callback = finished
    return player


def series_games_recorded(player: Any) -> int:
    """Partidas anotadas en la serie en curso (0 si el jugador no tiene memoria en vivo)."""
    s = getattr(player, '_live_series', None)
    return len(s.records) if s is not None else 0
