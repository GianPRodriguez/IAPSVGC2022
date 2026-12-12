"""Registro por partida para analizar los entrenamientos por arquetipo (protocolo §4.53).

Solo escribe si está definida la variable de entorno correspondiente; sin ella nada cambia:

- ``RL_EPISODE_LOG=<prefijo>``: partidas de entrenamiento y de evaluación periódica de PPO y DDQN (``vec_env``);
- ``PREVIEW_EPISODE_LOG=<prefijo>``: partidas del entrenamiento de la vista previa (``team_preview_env``).

Cada proceso agrega a su propio archivo ``<prefijo>.<pid>.jsonl`` (sin bloqueos entre procesos). Un fallo al registrar
nunca detiene el entrenamiento: se descarta la línea y se avisa una vez.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Optional

COMBAT_VAR, PREVIEW_VAR = 'RL_EPISODE_LOG', 'PREVIEW_EPISODE_LOG'
_warned = False


def prefix(var: str) -> str:
    return os.environ.get(var, '').strip()


def write(var: str, rec: Dict[str, Any]) -> None:
    p = prefix(var)
    if not p:
        return
    with open(f'{p}.{os.getpid()}.jsonl', 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'t': round(time.time(), 1), **rec}, ensure_ascii=False) + '\n')


def warn(exc: BaseException) -> None:
    global _warned
    if not _warned:
        _warned = True
        print(f'[episode_log] registro por partida descartado: {exc!r}', file=sys.stderr, flush=True)


def team_info(meta) -> Dict[str, Any]:
    """Clase de arquetipo, regulación y clave de un equipo (``TeamMeta``)."""
    if meta is None:
        return {'equipo': None, 'clase_equipo': None, 'regulacion_equipo': None}
    from showdown.inference_sim.team_factory import team_regulation
    from showdown.inference_sim.team_split import team_key
    from showdown.rl.foe_pool import _plan_class
    return {'equipo': team_key(meta), 'clase_equipo': _plan_class(meta), 'regulacion_equipo': team_regulation(meta)}


def own_info(meta) -> Dict[str, Any]:
    """Equipo propio (pool de equipos propios, §4.54): nombre y clase; vacío si no se conoce."""
    if meta is None:
        return {}
    from showdown.rl.foe_pool import _plan_class
    return {'equipo_propio': getattr(meta, 'name', None), 'clase_propia': _plan_class(meta)}


def formation(preview_policy) -> Optional[str]:
    order = getattr(preview_policy, 'last_order', None)
    return ''.join(str(x) for x in order) if order else None


def log_combat(env, lite: Dict[str, Any], opponent: str) -> None:
    """Una partida terminada de ``vec_env`` (llamar antes del reset siguiente)."""
    if not prefix(COMBAT_VAR):
        return
    try:
        backend = getattr(env, 'backend', None)
        write(COMBAT_VAR, {'rival': str(opponent), 'grupo': getattr(backend, '_team_split', None) or 'entrenamiento',
                           **team_info(getattr(backend, 'last_foe_meta', None)),
                           **own_info(getattr(backend, 'last_our_meta', None)),
                           'resultado': lite.get('outcome'), 'turnos': lite.get('turn'),
                           'trunc': lite.get('trunc_reason'), 'partida': (lite.get('series') or {}).get('partida'),
                           'formacion': formation(getattr(backend, '_preview_policy', None))})
    except Exception as exc:  # noqa: BLE001 - el registro nunca detiene el entrenamiento
        warn(exc)


def log_preview(items, rewards) -> None:
    """Un lote de la vista previa: ``items`` = [(ctx, acción nuestra | None, acción rival | None)]."""
    if not prefix(PREVIEW_VAR):
        return
    try:
        from types import SimpleNamespace
        from showdown.rl.team_preview_action import action_to_team_string
        for (ctx, a, _b), r in zip(items, rewards):
            meta = ctx.get('foe_meta') or SimpleNamespace(mons=ctx.get('foe_mons') or (), name=ctx.get('foe_team'))
            write(PREVIEW_VAR, {**team_info(meta), **own_info(ctx.get('our_meta')), 'formacion': None if a is None else action_to_team_string(int(a)),
                                'premio': float(r)})
    except Exception as exc:  # noqa: BLE001
        warn(exc)
