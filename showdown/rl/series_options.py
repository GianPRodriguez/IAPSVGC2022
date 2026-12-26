"""Opciones de PPO v3 / DDQN v2 (protocolo §4.16), comunes a los dos entrenadores por juego limpio.

- ``--series-memory 1``: bloque de memoria de serie BO3 en la obs (``cfg.series_memory``; rl_env_spec v1.35).
- ``--series-bo3 1``: los entornos agrupan las partidas en series BO3 contra el mismo rival y equipos
  (``RL_SERIES_BO3``). Por defecto sigue a ``--series-memory`` (sin series la memoria siempre estaría vacía).
- ``--mask-protect-streak 1``: la máscara quita el Protect consecutivo (``cfg.mask_protect_streak``).
- ``--preview-series 1``: el preview congelado ve en la partida 2–3 solo lo que el rival trajo antes
  (``PREVIEW_SERIES_CONDITION``; sin reentrenar el preview).
- ``--aux-coef c`` (fase 3, §4.24): con c > 0, cabeza auxiliar de modelado del rival (traído / abrió por bloque
  rival) y pérdida auxiliar con peso c; los entornos devuelven sus etiquetas (``RL_AUX_TARGETS``).
- ``--reward-hp-self k`` (§4.25): recompensa densa C2 con el término simétrico de vida: resta k·W_HP (W_HP = 0,05)
  por cada 100 % de PS propios perdidos (``RL_REWARD_HP_SELF``). k = 1 es el brazo pre-registrado en §4.23
  (−0,05 × vida propia perdida). Sin el flag, la variable no se toca (0 = recompensa del contrato).
- ``--init-from <ckpt>``: arranque en caliente desde la versión anterior (PPO v2 / DDQN v1): copia los
  pesos y amplía la primera capa del torso con columnas en cero para la memoria.

Todo queda en variables de entorno que heredan los procesos de los entornos vectorizados, y en
``train_meta.json`` (``serie_bo3``). Con ``--resume`` las opciones del modelo salen del checkpoint.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional


def add_series_cli_args(p) -> None:
    g = p.add_argument_group('PPO v3 / DDQN v2 (protocolo §4.16)')
    g.add_argument('--series-memory', type=int, choices=(0, 1), default=None,
                   help='memoria de serie BO3 en la obs (1 = PPO v3 / DDQN v2)')
    g.add_argument('--series-bo3', type=int, choices=(0, 1), default=None,
                   help='entornos en series BO3 (por defecto = --series-memory)')
    g.add_argument('--mask-protect-streak', type=int, choices=(0, 1), default=None,
                   help='máscara del Protect consecutivo (1 = PPO v3 / DDQN v2)')
    g.add_argument('--preview-series', type=int, choices=(0, 1), default=0,
                   help='preview condicionado a lo que el rival trajo en la serie (sin reentrenar)')
    g.add_argument('--aux-coef', type=float, default=None,
                   help='fase 3 (§4.24): peso de la tarea auxiliar de modelado del rival (0 = sin cabeza auxiliar)')
    g.add_argument('--reward-hp-self', type=float, default=None,
                   help='§4.25: término simétrico de vida en la recompensa (k·W_HP por 100 %% de PS propios perdidos)')
    g.add_argument('--obs-field-turns', type=int, choices=(0, 1), default=None,
                   help='§4.37: turnos restantes del campo en la obs (calculados en vivo)')
    g.add_argument('--obs-foe-plan', type=int, choices=(0, 1), default=None,
                   help='§4.37: bloque de plan del rival al final de la obs (PLAN_DIM)')
    g.add_argument('--obs-mega-live', type=int, choices=(0, 1), default=None,
                   help='§4.56: perfil con la forma actual y potencial Mega en paralelo (MEGA_DIM antes de los nombres)')
    g.add_argument('--combat-vocab', choices=('mc', 'md2'), default=None,
                   help='§4.53: md2 = la red de combate identifica los nombres nuevos de Reg M-D')
    g.add_argument('--init-from', default='',
                   help='arranque en caliente desde un checkpoint sin memoria (PPO v2 / DDQN v1)')


def series_opts_from_args(args) -> Dict[str, Any]:
    return {
        'series_memory': getattr(args, 'series_memory', None),
        'series_bo3': getattr(args, 'series_bo3', None),
        'mask_protect_streak': getattr(args, 'mask_protect_streak', None),
        'preview_series': getattr(args, 'preview_series', 0),
        'init_from': getattr(args, 'init_from', '') or '',
        'aux_coef': getattr(args, 'aux_coef', None),
        'reward_hp_self': getattr(args, 'reward_hp_self', None),
        'obs_field_turns': getattr(args, 'obs_field_turns', None),
        'obs_foe_plan': getattr(args, 'obs_foe_plan', None),
        'obs_mega_live': getattr(args, 'obs_mega_live', None),
        'combat_vocab': getattr(args, 'combat_vocab', None),
    }


def _rebuild(agent) -> None:
    if hasattr(agent, '_rebuild_net'):      # PPO
        agent._rebuild_net()
    else:                                   # DDQN: _ensure_torch reconstruye redes, optimizador y replay
        agent.online = None
        agent._ensure_torch()


def apply_series_options(agent, opts: Optional[Dict[str, Any]], *, resume: bool = False,
                         tag: str = 'rl') -> Dict[str, Any]:
    """Fija las opciones en el agente y en el entorno del proceso; devuelve el resumen para train_meta."""
    o = dict(opts or {})
    cfg = agent.cfg
    if not resume:
        if o.get('series_memory') is not None:
            cfg.series_memory = bool(o['series_memory'])
        if o.get('mask_protect_streak') is not None:
            cfg.mask_protect_streak = bool(o['mask_protect_streak'])
        if o.get('aux_coef') is not None and hasattr(cfg, 'aux_coef'):
            cfg.aux_coef = float(o['aux_coef'])
        for k in ('obs_field_turns', 'obs_foe_plan', 'obs_mega_live'):
            if o.get(k) is not None and hasattr(cfg, k):
                setattr(cfg, k, bool(o[k]))
        if o.get('combat_vocab') is not None:
            from showdown.rl.combat_names import check_vocab
            cfg.combat_vocab = check_vocab(o['combat_vocab'])
    net = getattr(agent, 'net', None) or getattr(agent, 'online', None)
    want_aux = float(getattr(cfg, 'aux_coef', 0.0) or 0.0) > 0
    if net is not None and (int(net.encoder.obs_dim) != int(agent.obs_dim)
                            or (getattr(net, 'aux', None) is not None) != want_aux):
        _rebuild(agent)
    init_info: Optional[Dict[str, Any]] = None
    if o.get('init_from') and not resume:
        init_info = agent.init_from_previous(o['init_from'])
        if hasattr(cfg, 'eps_start') and hasattr(cfg, 'eps_end'):
            # DDQN: el ε del programa empieza en 1,0 (política aleatoria) porque env_steps vuelve a 0; con una
            # política ya entrenada eso la destruiría. Se continúa con el ε final (0,05) desde el principio.
            init_info['eps_start'] = cfg.eps_start = float(cfg.eps_end)
        if bool(getattr(cfg, 'obs_field_turns', False)) and not init_info.get('turnos_origen'):
            # §4.37: las entradas de turnos siempre valieron 0 en el origen (nunca recibieron gradiente): se ponen
            # en 0 para que el arranque calcule lo mismo que el checkpoint de origen. Si el origen ya se entrenó con ellas (BCMD…), se conservan.
            from showdown.rl.warm_start import zero_field_turn_columns
            init_info['turnos_en_cero'] = zero_field_turn_columns(agent)
        print(f'[{tag}] arranque en caliente desde {o["init_from"]}: {init_info}', flush=True)
    series_bo3 = bool(cfg.series_memory) if o.get('series_bo3') is None else bool(o['series_bo3'])
    preview_series = bool(o.get('preview_series') or 0)
    os.environ['RL_OBS_SERIES_MEMORY'] = '1' if cfg.series_memory else '0'
    os.environ['RL_MASK_PROTECT_STREAK'] = '1' if cfg.mask_protect_streak else '0'
    os.environ['RL_SERIES_BO3'] = '1' if series_bo3 else '0'
    os.environ['PREVIEW_SERIES_CONDITION'] = '1' if preview_series else '0'
    os.environ['RL_AUX_TARGETS'] = '1' if want_aux else '0'
    os.environ['RL_OBS_FIELD_TURNS'] = '1' if bool(getattr(cfg, 'obs_field_turns', False)) else '0'
    os.environ['RL_OBS_FOE_PLAN'] = '1' if bool(getattr(cfg, 'obs_foe_plan', False)) else '0'
    os.environ['RL_COMBAT_VOCAB'] = str(getattr(cfg, 'combat_vocab', 'mc') or 'mc')
    os.environ['RL_OBS_MEGA_LIVE'] = '1' if bool(getattr(cfg, 'obs_mega_live', False)) else '0'
    os.environ['RL_OBS_TACTIC'] = '1' if bool(getattr(cfg, 'obs_tactic', False)) else '0'
    if o.get('reward_hp_self') is not None:
        os.environ['RL_REWARD_HP_SELF'] = str(max(0.0, float(o['reward_hp_self'])))
    from showdown.rl.reward import _hp_self_weight
    hp_self = _hp_self_weight()
    meta = {'series_memory': bool(cfg.series_memory), 'series_bo3': series_bo3,
            'mask_protect_streak': bool(cfg.mask_protect_streak), 'preview_series': preview_series,
            'obs_dim': int(agent.obs_dim), 'init_from': o.get('init_from') or None, 'init_info': init_info,
            'aux_coef': float(getattr(cfg, 'aux_coef', 0.0) or 0.0), 'reward_hp_self': hp_self,
            'obs_field_turns': bool(getattr(cfg, 'obs_field_turns', False)),
            'obs_foe_plan': bool(getattr(cfg, 'obs_foe_plan', False)),
            'obs_mega_live': bool(getattr(cfg, 'obs_mega_live', False)),
            'obs_tactic': bool(getattr(cfg, 'obs_tactic', False)),
            'combat_vocab': str(getattr(cfg, 'combat_vocab', 'mc') or 'mc')}
    print(f'[{tag}] PPO v3 / DDQN v2: memoria de serie={meta["series_memory"]}, series BO3={series_bo3}, '
          f'máscara Protect consecutivo={meta["mask_protect_streak"]}, preview condicionado={preview_series}, '
          f'obs={meta["obs_dim"]}, tarea auxiliar={meta["aux_coef"]}, vida propia en la recompensa={hp_self}',
          flush=True)
    return meta
