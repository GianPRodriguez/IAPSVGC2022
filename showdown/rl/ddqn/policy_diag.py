"""Desglose de las jugadas de una política DDQN sin exploración (diagnóstico previo al kick-off).

Juega partidas reales (rivales deterministas, equipo fijo del agente) con ε = 0 y clasifica la
decisión de cada hueco:

- ``pass_obligatorio``: la máscara solo permitía pasar (espacio vacío o cambio forzado de otro
  hueco). ``pass_con_opciones`` debería ser 0: la máscara quita ``pass`` cuando Showdown no lo
  acepta ("Can't pass: Your Pokémon must make a move").
- ``cambio_forzado`` / ``cambio_voluntario``.
- ``ataque_rival`` (un objetivo), ``area_rivales`` (todos los rivales), ``area_con_aliado``
  (daña también al aliado, p. ej. Earthquake), ``ataque_aliado`` (movimiento de daño dirigido al
  aliado), ``apoyo_aliado`` (de estado al aliado, p. ej. Helping Hand), ``protect`` y
  ``otro_estado`` (estado propio o de campo). ``mega`` cuenta aparte.

    python -m showdown.rl.ddqn.policy_diag --checkpoint <dir>/best.pt --games 50 --port 8370 \\
        --preview-checkpoint <preview>.pt --out logs/policy_diag.json

``--series`` (protocolo §4.16; PPO v3 / DDQN v2): ``--games`` pasa a ser el número de SERIES BO3 por rival
(mismo rival y mismos equipos hasta que alguien gane 2); se informa la tasa de victorias por partida 1/2/3 y
por serie. La obs lleva la memoria de serie si el checkpoint la usa, la máscara del Protect consecutivo sigue
al checkpoint y ``--preview-series`` condiciona el preview a lo que el rival trajo. ``--foe-tie`` activa el
sorteo de casi-empates de los rivales (por defecto deterministas, como siempre).

``--context`` (memorizacion_equipos.md §12) agrega el desglose de decisiones según el plan del
rival (Trick Room o Tailwind rival activos, Fake Out disponible, redirección, rival que puede
activar Trick Room; ver ``showdown/rl/context_diag.py``) y, por partida, los usos reales de Trick
Room, Tailwind, Fake Out y redirección de cada lado. ``--agent-team ''`` sortea el equipo del
agente en cada partida (del mismo grupo que el rival) y lo registra.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Dict

import numpy as np

FOES = ('random', 'greedy_solo', 'greedy_joint', 'expectimax_bayesian')
# Rivales opcionales (solo con --foes; van al final para no cambiar las semillas de los anteriores):
# greedy_joint_arq = arquetipo nivel 2; ppo_v1 = PPO v1 congelado en espejo (PPO_FOE_CHECKPOINTS).
EXTRA_FOES = ('greedy_joint_arq', 'ppo_v1', 'greedy_joint_arq3', 'greedy_joint_arq4',
              'human_bc', 'mcts_h', 'liga_fija')  # al final: no cambia las semillas de los demás (human_bc = baseline 5, §4.26)
_PROTECT = {'protect', 'detect', 'spikyshield', 'banefulbunker', 'kingsshield', 'silktrap',
            'obstruct', 'burningbulwark', 'wideguard', 'quickguard', 'maxguard'}


def _norm(s) -> str:
    return ''.join(ch for ch in str(s or '').lower() if ch.isalnum())


def classify(battle, slot: int, act, mask_slot: np.ndarray) -> str:
    """Categoría de la decisión ``act`` (SlotAction) del hueco ``slot``."""
    from showdown.rl.constants import PASS_ID
    if act.kind == 'pass':
        others = np.flatnonzero(np.asarray(mask_slot) > 0.5)
        return 'pass_obligatorio' if set(int(x) for x in others) <= {int(PASS_ID)} else 'pass_con_opciones'
    if act.kind == 'switch':
        fs = list(getattr(battle, 'force_switch', None) or [])
        return 'cambio_forzado' if (slot < len(fs) and bool(fs[slot])) else 'cambio_voluntario'
    moves = list(battle.available_moves[slot]) if slot < len(battle.available_moves) else []
    if not moves:
        return 'sin_movimientos'
    move = moves[int(max(0, min(len(moves) - 1, act.move_index)))]
    mid = _norm(getattr(move, 'id', ''))
    if mid in _PROTECT:
        return 'protect'
    tgt = _norm(getattr(getattr(move, 'target', None), 'name', ''))
    damaging = float(getattr(move, 'base_power', 0) or 0) > 0
    if tgt in ('alladjacentfoes',):
        return 'area_rivales'
    if tgt in ('alladjacent',):
        return 'area_con_aliado' if damaging else 'otro_estado'
    if int(act.target) == 2:
        return 'ataque_aliado' if damaging else 'apoyo_aliado'
    if int(act.target) in (0, 1) and tgt in ('normal', 'adjacentfoe', 'any', 'randomnormal'):
        return 'ataque_rival' if damaging else 'estado_rival'
    return 'otro_estado'


def team_weathers(team) -> set:
    """Climas que pone el equipo por habilidad efectiva (la de la Mega si lleva su piedra)."""
    from showdown.rl import team_preview_obs as P
    out = set()
    for m in getattr(team, 'mons', ()) or ():
        ab = P.to_id(getattr(m, 'ability', ''))
        ent = P.species_entry(getattr(m, 'species', ''))
        if ent is not None and getattr(m, 'item', ''):
            mid = P.mega_species_id(ent[0], P.to_id(m.item))
            if mid:
                ab = P.to_id((P._dex()['species'][mid].get('abilities') or {}).get('0')) or ab
        if ab in P._WEATHER_AB:
            out.add(P._WEATHER_AB[ab])
    return out


def run(*, checkpoint: str, games: int, port: int, seed: int, agent_team: str,
        preview_checkpoint: str = '', agent_kind: str = 'ddqn', context: bool = False,
        foes=FOES, sample: bool = False, temperature: float = 1.0,
        family: str = '', series: bool = False, preview_series: bool = False,
        foe_tie: bool = False, mask_protect: str = 'auto', aux: bool = False,
        foe_class: str = '', paired: bool = False, obs_check: bool = False, foe_weather: str = '', foe_regulation: str = '',
        save_replays: str = '', q_log: str = '') -> Dict[str, object]:
    from showdown.inference_sim.team_factory import load_agent_team
    from showdown.rl.action_space import decode_joint_action, decode_slot_action
    from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig
    from showdown.rl.ddqn.train import _joint_masks
    from showdown.rl.env import VGCEnv
    from showdown.rl.episode_log import team_info
    from showdown.rl.frozen_preview import configure_preview
    from showdown.rl.observation import build_observation_ddqn
    from showdown.rl.pe_adapter import pe_autoregressive_masks
    from showdown.rl.pokeenv_backend import PokeEnvBattleBackend
    from showdown.rl.reward import RewardCandidate

    # family: familia del preview congelado (p. ej. qd_ppo = preview QD-PGA con combate PPO, I 2.0)
    fam = family or agent_kind
    print('[diag] ' + configure_preview(fam, checkpoint=preview_checkpoint or None), flush=True)
    if agent_kind == 'ppo':
        from showdown.rl.observation import build_observation_ppo
        from showdown.rl.ppo.agent import PPOAgent, PPOConfig
        agent = PPOAgent(PPOConfig(device='cpu'))
    else:
        agent = DDQNAgent(DDQNConfig(device='cpu', replay_device='cpu', replay_capacity=64))
    agent.load(checkpoint, map_location='cpu')
    # Fase 3 (§4.24, H-M1): acierto de la cabeza auxiliar por partida de la serie (None sin cabeza auxiliar).
    probe = None
    if aux:
        from showdown.rl.aux_probe import AuxProbe
        probe = AuxProbe.maybe(agent, agent_kind)
        print(f'[diag] sonda auxiliar: {"activa" if probe else "sin cabeza auxiliar en el checkpoint"}', flush=True)
    qlog = None
    if q_log:  # §4.65: Q de la jugada elegida frente al retorno real
        if agent_kind != 'ddqn':
            raise ValueError('--q-log es solo para DDQN')
        from showdown.rl.ddqn.q_diag import QLog
        qlog = QLog(q_log, gamma=float(agent.cfg.gamma))
    # §4.36 D6: comprobación de la obs contra el estado crudo de poke-env.
    checker = None
    if obs_check:
        from showdown.human_bc.obs_check import ObsCheck
        checker = ObsCheck(foe_class=foe_class, foe_plan=bool(getattr(agent.cfg, 'obs_foe_plan', False)))
    # PPO v3 / DDQN v2: la máscara del Protect consecutivo y la memoria de serie siguen al checkpoint.
    mem_on = bool(getattr(agent.cfg, 'series_memory', False))
    turns_on = bool(getattr(agent.cfg, 'obs_field_turns', False))  # §4.37 (BC6)
    mega_on = bool(getattr(agent.cfg, 'obs_mega_live', False))  # §4.56
    tactic_on = bool(getattr(agent.cfg, 'obs_tactic', False))  # §4.69
    foe_plan_on = bool(getattr(agent.cfg, 'obs_foe_plan', False))
    vocab = str(getattr(agent.cfg, 'combat_vocab', 'mc') or 'mc')  # §4.53
    # mask_protect: 'auto' = la del checkpoint; '1' / '0' la fuerza (P1 de §4.16: máscara sin reentrenar).
    mask_on = bool(getattr(agent.cfg, 'mask_protect_streak', False)) if mask_protect == 'auto' else mask_protect == '1'
    os.environ['RL_MASK_PROTECT_STREAK'] = '1' if mask_on else '0'
    protect_streak: Dict[str, Counter] = defaultdict(Counter)  # situaciones de Protect repetible y repeticiones
    os.environ['PREVIEW_SERIES_CONDITION'] = '1' if preview_series else '0'
    our_team = load_agent_team(agent_team) if agent_team else None
    from showdown.rl.train_metrics import SeriesTally
    series_by_foe: Dict[str, SeriesTally] = defaultdict(SeriesTally)
    series_out: Dict[str, Dict] = {}
    by_foe: Dict[str, Counter] = defaultdict(Counter)
    results: Dict[str, Counter] = defaultdict(Counter)
    games_log = []  # equipo rival y resultado de cada partida (análisis de similitud con train)
    ctx_counts: Dict[str, Counter] = defaultdict(Counter)
    div: Dict[str, Counter] = defaultdict(Counter)  # sorteo frente a determinista (P1)
    if context:
        from showdown.rl import context_diag as CD
    if sample:  # P1: política estocástica reproducible
        import torch
        torch.manual_seed(int(seed))
    # Fase B del BC (§4.26): equipo rival fijo por arquetipo (la partida g usa el equipo g mód n de esa clase del
    # grupo actual) y, con ``paired``, la misma semilla para todos los rivales: pares (semilla, equipo) para McNemar.
    class_teams = []
    if foe_class:
        from showdown.inference_sim.team_factory import active_teams
        from showdown.inference_sim.team_split import team_key
        from showdown.rl.foe_pool import _plan_class
        from showdown.rl.pokeenv_backend import rl_team_split
        class_teams = sorted((tm for tm in active_teams(rl_team_split()) if _plan_class(tm) == foe_class),
                             key=team_key)
        if foe_weather:  # §4.45: solo los equipos cuyo clima (habilidad efectiva, Mega incluida) es ese
            class_teams = [tm for tm in class_teams if foe_weather in team_weathers(tm)]
        if foe_regulation:  # pool v2: solo equipos de esa regulación (mc / md)
            from showdown.inference_sim.team_factory import team_regulation
            class_teams = [tm for tm in class_teams if team_regulation(tm) == foe_regulation]
        if not class_teams:
            raise ValueError(f'--foe-class {foe_class!r}: sin equipos de esa clase en {rl_team_split()}')
        print(f'[diag] rival con equipos de clase {foe_class}: {len(class_teams)}', flush=True)
    foe_guard: Dict[str, Dict] = {}
    for fi, foe in enumerate(FOES + EXTRA_FOES):
        if foe not in foes:
            continue
        backend = PokeEnvBattleBackend(opponent=foe, start_ps=True, port=port, account_prefix='DdqnDiag',
                                       combat_family=family or 'ddqn', our_team=our_team, foe_tie=bool(foe_tie),
                                       series=bool(series))
        # Con --q-log se usa la recompensa del entrenamiento (densa); el resultado sale entonces de ``outcome``.
        env = VGCEnv(reward_candidate=RewardCandidate.DENSE if qlog else RewardCandidate.SPARSE, backend=backend,
                     max_episode_turns=40)
        # En modo serie, ``games`` = series; cada serie juega hasta 3 partidas (semilla de la 1.ª partida).
        plan = []
        for g in range(games):
            plan.extend([(g, k) for k in range(3)] if series else [(g, 0)])
        try:
            skip_series = -1
            for g, k in plan:
                if series and (g == skip_series or (k > 0 and backend._series.decided)):
                    skip_series = g
                    continue
                if series and k == 0 and backend._series.records and not backend._series.decided:
                    backend._series_broken = True  # la serie anterior quedó cortada: se empieza otra
                if class_teams:
                    backend._opp_team_arg = class_teams[g % len(class_teams)]
                # Sin --series, las mismas semillas de siempre (reproducibilidad de evaluaciones anteriores).
                env.reset(seed=int(seed) + 300_000 + (0 if paired else fi * 10_000) + ((g * 3 + k) if series else g))
                info = {}
                game_div = False
                for step_i in range(80):
                    battle = env.backend._battle
                    if agent_kind == 'ppo':
                        obs = build_observation_ppo(env._snap, abilities=bool(agent.cfg.obs_abilities),
                                                    memory=mem_on, field_turns=turns_on, foe_plan=foe_plan_on, vocab=vocab,
                                                    mega_live=mega_on, tactic=tactic_on)
                        p1, _ = pe_autoregressive_masks(battle, slot1_action_id=None)
                        m2f = (lambda x, _b=battle: pe_autoregressive_masks(_b, slot1_action_id=int(x))[1])
                        a1, a2, _lp, _v = agent.act(obs, p1, m2f, greedy=not sample, temperature=temperature)
                        if sample:  # ¿cuánto se aparta el sorteo del modo determinista? (P1)
                            g1, g2, _l, _vv = agent.act(obs, p1, m2f, greedy=True)
                            free = int((np.asarray(p1) > 0.5).sum()) > 1
                            t1 = int(getattr(battle, 'turn', 0) or 0) <= 1
                            for key, on in (('todas', True), ('turno_1', t1)):
                                if not (on and free):
                                    continue
                                div[foe][key + '_decisiones'] += 1
                                div[foe][key + '_hueco1_distinto'] += int(a1 != g1)
                                div[foe][key + '_jugada_distinta'] += int((a1, a2) != (g1, g2))
                            if free and (a1, a2) != (g1, g2):
                                game_div = True
                    else:
                        obs = build_observation_ddqn(env._snap, abilities=bool(agent.cfg.obs_abilities),
                                                     memory=mem_on, field_turns=turns_on, foe_plan=foe_plan_on, vocab=vocab,
                                                    mega_live=mega_on, tactic=tactic_on)
                        jm = _joint_masks(env)
                        a = agent.act(obs, jm, epsilon=0.0)
                        a1, a2 = decode_joint_action(int(a))
                        if qlog is not None:
                            qlog.step(agent.q_values(obs), jm, int(a), int(getattr(battle, 'turn', 0) or 0))
                    if probe is not None:
                        probe.step(obs, env._snap, first=step_i == 0)
                    if checker is not None:
                        checker.step(obs, env._snap, battle)
                    m1, _ = pe_autoregressive_masks(battle, slot1_action_id=None)
                    _, m2 = pe_autoregressive_masks(battle, slot1_action_id=int(a1))
                    ctxs = CD.contexts(env._snap, battle) if context else ()
                    for slot, (aid, m) in enumerate(((a1, m1), (a2, m2))):
                        sa = decode_slot_action(int(aid))
                        cat = classify(battle, slot, sa, m)
                        # ¿Venía de un Protect exitoso y tenía otro disponible? (lo que quita la máscara)
                        act_mons = list(getattr(battle, 'active_pokemon', None) or [])
                        mon_s = act_mons[slot] if slot < len(act_mons) else None
                        if mon_s is not None and int(getattr(mon_s, 'protect_counter', 0) or 0) >= 1 and any(
                                bool(getattr(mv, 'is_protect_counter', False))
                                for mv in (battle.available_moves[slot] if slot < len(battle.available_moves) else [])):
                            protect_streak[foe]['situaciones'] += 1
                            protect_streak[foe]['repitio_protect'] += int(cat == 'protect')
                        by_foe[foe][cat] += 1
                        if sa.kind == 'mega':
                            by_foe[foe]['mega'] += 1
                        by_foe[foe]['decisiones'] += 1
                        if foe == 'random' or cat in ('pass_obligatorio', 'cambio_forzado', 'sin_movimientos'):
                            continue  # contexto: solo decisiones libres contra los heurísticos
                        for c in ctxs:
                            ctx_counts[c][cat] += 1
                            ctx_counts[c]['decisiones'] += 1
                            if cat == 'ataque_rival':
                                ctx_counts[c]['ataques_un_rival'] += 1
                                # flag, no k: k es el índice de la partida dentro de la serie (--series + --context)
                                for flag, v in CD.target_flags(env._snap, int(sa.target)).items():
                                    ctx_counts[c][flag] += v
                    _o, _r, term, trunc, info = env.step((a1, a2))
                    if qlog is not None:
                        qlog.reward(_r)
                    if term or trunc:
                        break
                ret = float(info.get('outcome', 0.0) if qlog is not None else info.get('episode_return', 0.0))
                res = 'win' if ret > 0.05 else ('loss' if ret < -0.05 else 'tie')
                results[foe][res] += 1
                eng = info.get('engine') if isinstance(info, dict) else None
                ser = eng.get('series') if isinstance(eng, dict) else None
                if series:
                    series_by_foe[foe].add(ser, res == 'win')
                    if ser is None or not backend._series.records:
                        skip_series = g  # partida abortada: la serie se corta
                if sample and agent_kind == 'ppo':
                    div[foe]['partidas'] += 1
                    div[foe]['partidas_con_alguna_distinta'] += int(game_div)
                fs = env.backend.foe_state_episode() if hasattr(env.backend, 'foe_state_episode') else None
                rec = {'rival': foe, 'equipo': getattr(env.backend, 'last_foe_team', None), 'res': res, 'g': g,
                       **({'foe_state': fs} if fs else {}), **({'clase': foe_class} if foe_class else {})}
                _ti = team_info(getattr(env.backend, 'last_foe_meta', None))  # §4.53: análisis por arquetipo
                rec['clase_equipo'], rec['regulacion_equipo'] = _ti['clase_equipo'], _ti['regulacion_equipo']
                rec['turnos'] = int(info.get('turn', 0) or 0)
                if qlog is not None:
                    qlog.end(bool(term), partida=f'{foe}:{g}:{k}', rival=foe, clase=rec['clase_equipo'], res=res)
                if our_team is None or isinstance(our_team, list):
                    rec['nuestro_equipo'] = getattr(env.backend, 'last_our_team', None)
                if isinstance(our_team, list):  # pool de equipos propios (§4.54): nombre y clase del equipo sorteado
                    _om = getattr(env.backend, 'last_our_meta', None)
                    rec['equipo_propio'] = getattr(_om, 'name', None)
                    rec['clase_propia'] = team_info(_om)['clase_equipo']
                pp = getattr(env.backend, '_preview_policy', None)
                if getattr(pp, 'last_order', None):
                    rec['formacion'] = ''.join(str(x) for x in pp.last_order)  # 1-based, orden del equipo
                if getattr(pp, 'last_greedy_order', None):  # preview no determinista (P1b)
                    rec['formacion_determinista'] = ''.join(str(x) for x in pp.last_greedy_order)
                if context:
                    rec['eventos'] = CD.count_events(env.backend._battle)
                    _b = env.backend._battle
                    _me = getattr(_b, 'player_role', None) or 'p1'
                    _msgs = list(getattr(_b, '_replay_data', None) or [])
                    rec['tr_oportunidades'] = {  # §4.28: turnos en que cada lado pudo poner Trick Room
                        'nuestro': CD.tr_opportunities(
                            _msgs, _me, CD.meta_setters(getattr(env.backend, 'last_our_meta', None))),
                        'rival': CD.tr_opportunities(
                            _msgs, 'p2' if _me == 'p1' else 'p1',
                            CD.meta_setters(getattr(env.backend, 'last_foe_meta', None)))}
                if probe is not None:
                    rec['aux'] = probe.end_game(env.backend._battle, (ser or {}).get('partida', k + 1) if series else 1,
                                                foe)
                if series:
                    rec['serie'] = g
                    rec['partida'] = (ser or {}).get('partida', k + 1)
                    if getattr(pp, 'last_foe_keep', None):
                        rec['preview_vio'] = list(pp.last_foe_keep)
                games_log.append(rec)
                if save_replays:  # §4.38: log de Showdown de la partida (una línea JSON por partida)
                    _b = env.backend._battle
                    with open(save_replays, 'a', encoding='utf-8') as _fh:
                        _fh.write(json.dumps({'rival': foe, 'g': g, 'res': res, 'equipo': rec.get('equipo'),
                                              'clase_equipo': rec['clase_equipo'],
                                              'regulacion_equipo': rec['regulacion_equipo'],
                                              'formacion': rec.get('formacion'),
                                              'rol': getattr(_b, 'player_role', None) or 'p1',
                                              'msgs': [list(m) for m in (getattr(_b, '_replay_data', None) or [])]},
                                             ensure_ascii=False) + chr(10))
        finally:
            ds = getattr(getattr(backend, '_foe', None), 'decision_stats', None)
            if ds is not None:  # rivales con red (ppo_v1, human_bc): excepciones en sus decisiones
                foe_guard[foe] = ds.as_dict()
                cc = getattr(getattr(backend, '_foe', None), 'class_counts', None)
                if cc:  # human_bc: partidas con la copia por arquetipo o con el BC general
                    foe_guard[foe]['copias'] = dict(cc)
                pc = getattr(getattr(backend, '_foe', None), 'plan_counts', None)
                if pc:  # human_bc híbrido (§4.29): decisiones con el plan forzado
                    foe_guard[foe]['plan'] = dict(pc)
                vc = getattr(getattr(backend, '_foe', None), 'preview_counts', None)
                if vc and vc['responde']:  # human_bc que se adapta (§4.73): vistas previas con respuesta y distintas de la regla
                    foe_guard[foe]['vista_previa'] = dict(vc)
                kc = getattr(getattr(backend, '_foe', None), 'pikl_counts', None)
                if kc:  # human_bc piKL (§4.33): decisiones con puntajes del nivel 4 y cobertura del núcleo
                    foe_guard[foe]['pikl'] = dict(kc)
            env.close()
        if series:
            series_out[foe] = series_by_foe[foe].flush()
    total = Counter()
    for c in by_foe.values():
        total.update(c)
    return {'checkpoint': checkpoint, 'games_per_foe': games,
            'por_rival': {f: dict(c) for f, c in by_foe.items()},
            'resultados': {f: dict(c) for f, c in results.items()},
            'partidas': games_log,
            'preview_forzado': os.environ.get('PREVIEW_FORCE_ORDER', '') or None,
            'joint_arquetipo': os.environ.get('PS_JOINT_ARCHETYPE', '') or None,
            'obs_habilidades': bool(agent.cfg.obs_abilities),
            'muestreo': {'activo': bool(sample), 'temperatura': float(temperature)} if sample else None,
            'preview_muestreo': ({'temperatura': float(os.environ.get('PREVIEW_TEMPERATURE', '1.0') or 1.0)}
                                 if os.environ.get('PREVIEW_SAMPLE', '').strip().lower() in ('1', 'true', 'yes')
                                 else None),
            'divergencia': {f: dict(c) for f, c in div.items()} if sample else None,
            'mascara_protect_consecutivo': {'activa': mask_on,
                                            'por_rival': {f: dict(c) for f, c in protect_streak.items()}},
            'series': ({'por_rival': series_out, 'preview_condicionado': bool(preview_series),
                        'rivales_con_sorteo': bool(foe_tie), 'memoria': mem_on,
                        'mascara_protect': bool(getattr(agent.cfg, 'mask_protect_streak', False))}
                       if series else None),
            'total': dict(total),
            'clase_rival': foe_class or None, 'clima_rival': foe_weather or None, 'regulacion_rival': foe_regulation or None,
            'preview_excluye': os.environ.get('PREVIEW_EXCLUDE', '') or None, 'semillas_pareadas': bool(paired),
            'rival_decisiones': foe_guard,
            **({'aux': probe.summary()} if probe is not None else {}),
            **({'obs_check': checker.summary()} if checker is not None else {}),
            **({'contexto': {c: dict(v) for c, v in ctx_counts.items()}} if context else {})}


def format_table(rep: Dict[str, object]) -> str:
    tot = rep['total']
    n = max(1, int(tot.get('decisiones', 0)))
    cats = ['ataque_rival', 'area_rivales', 'area_con_aliado', 'ataque_aliado', 'apoyo_aliado',
            'estado_rival', 'protect', 'otro_estado', 'cambio_voluntario', 'cambio_forzado',
            'pass_obligatorio', 'pass_con_opciones', 'sin_movimientos', 'mega']
    lines = ['| Categoría | Decisiones | % |', '|---|---|---|']
    for c in cats:
        lines.append(f"| {c} | {int(tot.get(c, 0))} | {100 * tot.get(c, 0) / n:.1f} % |")
    lines.append(f'| **total de decisiones de hueco** | {n} | |')
    lines += ['', '| Rival | Victorias | Derrotas |', '|---|---|---|']
    for f, r in rep['resultados'].items():
        lines.append(f"| {f} | {r.get('win', 0)} | {r.get('loss', 0)} |")
    ser = rep.get('series')
    if ser:
        lines += ['', '| Rival | Partida 1 | Partida 2 | Partida 3 | Series ganadas |', '|---|---|---|---|---|']
        for f, r in (ser.get('por_rival') or {}).items():
            cells = []
            for g in (1, 2, 3):
                n_g = r.get(f'n_partida_{g}')
                cells.append(f"{100 * r[f'wr_partida_{g}']:.1f} % ({n_g})" if n_g else '–')
            sw = f"{100 * r['wr_series']:.1f} % ({r['n_series']})" if r.get('n_series') else '–'
            lines.append(f'| {f} | ' + ' | '.join(cells) + f' | {sw} |')
    return '\n'.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--preview-checkpoint', default='')
    ap.add_argument('--games', type=int, default=50, help='partidas por rival')
    ap.add_argument('--port', type=int, default=8370)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--agent-team', default='showdown/rl/data/ddqn_team.txt')
    ap.add_argument('--out', default='logs/policy_diag.json')
    ap.add_argument('--agent', choices=('ddqn', 'ppo'), default='ddqn')
    ap.add_argument('--family', default='', help='familia del preview congelado (p. ej. qd_ppo); defecto: --agent')
    # Por defecto también el nivel 3 de arquetipos (métrica secundaria, protocolo §2; 27-11-2026). Va al final de
    # FOES + EXTRA_FOES: no cambia las semillas de los demás rivales.
    ap.add_argument('--foes', default=','.join(FOES + ('greedy_joint_arq3',)),
                    help='rivales a jugar (lista separada por comas)')
    ap.add_argument('--sample', action='store_true',
                    help='PPO: sortear la acción de la política en vez de tomar la más probable (P1)')
    ap.add_argument('--temperature', type=float, default=1.0, help='temperatura del sorteo (con --sample)')
    ap.add_argument('--series', action='store_true',
                    help='series BO3 (protocolo §4.16): --games = series por rival; resultados por partida y serie')
    ap.add_argument('--preview-series', action='store_true',
                    help='preview condicionado a lo que el rival trajo en la serie (con --series)')
    ap.add_argument('--foe-tie', action='store_true', help='rivales con sorteo de casi-empates (no deterministas)')
    ap.add_argument('--mask-protect', choices=('auto', '0', '1'), default='auto',
                    help='máscara del Protect consecutivo: auto = la del checkpoint; 1/0 la fuerza (P1, §4.16)')
    ap.add_argument('--context', action='store_true',
                    help='desglose por plan del rival y usos de movimientos clave (§12)')
    ap.add_argument('--aux', action='store_true',
                    help='fase 3 (§4.24, H-M1): acierto de la cabeza auxiliar por partida de la serie y momento')
    ap.add_argument('--foe-class', default='', help='equipos rivales de una sola clase de arquetipo (fase B del BC)')
    ap.add_argument('--foe-weather', default='', choices=('', 'sun', 'rain', 'sand', 'snow'),
                    help='con --foe-class clima: solo equipos de ese clima (§4.45)')
    ap.add_argument('--paired', action='store_true', help='misma semilla por partida para todos los rivales')
    ap.add_argument('--obs-check', action='store_true', help='§4.36 D6: obs frente al estado crudo de poke-env')
    ap.add_argument('--foe-regulation', default='', choices=('', 'mc', 'md'),
                    help='pool v2: con --foe-class, solo equipos rivales de esa regulación')
    ap.add_argument('--q-log', default='', help='§4.65: jsonl con Q y retorno real de cada decisión (solo DDQN; ver q_diag.py)')
    ap.add_argument('--save-replays', default='', help='§4.38: jsonl con el log de Showdown de cada partida')
    args = ap.parse_args(argv)
    rep = run(checkpoint=args.checkpoint, games=args.games, port=args.port, seed=args.seed,
              agent_team=args.agent_team, preview_checkpoint=args.preview_checkpoint,
              agent_kind=args.agent, context=args.context, sample=args.sample, temperature=args.temperature,
              foes=tuple(f.strip() for f in args.foes.split(',') if f.strip()), family=args.family,
              series=bool(args.series), preview_series=bool(args.preview_series), foe_tie=bool(args.foe_tie),
              mask_protect=args.mask_protect, aux=bool(args.aux), foe_class=args.foe_class, foe_weather=args.foe_weather, foe_regulation=args.foe_regulation, paired=bool(args.paired),
              obs_check=bool(args.obs_check), save_replays=args.save_replays, q_log=args.q_log)
    with open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(rep, fh, indent=1)
    print(format_table(rep))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
