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

import json
import os
from functools import lru_cache
from pathlib import Path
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


def top_p() -> float:
    """Sorteo recortado (top-p) del combate (§4.31 paso 2 / §4.32); 1 = sin recorte. Solo con τ > 0."""
    raw = os.environ.get('HUMAN_BC_TOP_P', '').strip()
    p = float(raw) if raw else 1.0
    if not 0.0 < p <= 1.0:
        raise ValueError(f'HUMAN_BC_TOP_P debe estar en (0, 1]: {p}')
    return p


def nucleus_sample(probs, p: float, rng) -> int:
    """Índice muestreado entre las acciones más probables que suman ``p`` (la primera siempre entra)."""
    import numpy as np
    pr = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-pr)
    sp = pr[order]
    keep = (np.cumsum(sp) - sp) < p - 1e-9
    q = np.zeros_like(pr)
    q[order[keep]] = sp[keep]
    q /= q.sum()
    return int(rng.choice(len(q), p=q))


def pikl_lambda() -> Optional[float]:
    """λ de piKL (§4.33) en puntos de utilidad del nivel 4; vacío = sin piKL."""
    raw = os.environ.get('HUMAN_BC_PIKL_LAMBDA', '').strip()
    if not raw:
        return None
    lam = float(raw)
    if lam <= 0:
        raise ValueError(f'HUMAN_BC_PIKL_LAMBDA debe ser > 0: {lam}')
    return lam


def pikl_weights(p, q, lam: float):
    """π ∝ p · exp((Q − max Q) / λ) (§4.33). ``q[i] = None``: par sin puntaje, recibe la media de Q ponderada por p
    de los pares con puntaje. Devuelve (π, hubo_puntajes)."""
    import numpy as np
    p = np.asarray(p, dtype=np.float64)
    have = np.array([x is not None for x in q])
    if not have.any() or p[have].sum() <= 0:
        return p / p.sum(), False
    qq = np.array([float(x) if x is not None else 0.0 for x in q])
    qq[~have] = float((p[have] * qq[have]).sum() / p[have].sum())
    w = p * np.exp((qq - qq.max()) / float(lam))
    return w / w.sum(), True


def joint_nucleus(p, top: float = 0.95) -> set:
    """Índices de los pares de mayor p que suman ``top`` (el primero siempre entra)."""
    import numpy as np
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind='stable')
    sp = p[order] / p.sum()
    keep = (np.cumsum(sp) - sp) < top - 1e-9
    return {int(i) for i in order[keep]}


def move_key(battle, slot: int, move, target: int):
    """Clave (movimiento, objetivo de Showdown normalizado) para casar acciones del BC con átomos del nivel 4."""
    from showdown.rl.pe_adapter import _norm
    mons = list(getattr(battle, 'active_pokemon', None) or [])
    mon = mons[slot] if slot < len(mons) else None
    try:
        targets = list(battle.get_possible_showdown_targets(move, mon)) if mon is not None else []
    except Exception:  # noqa: BLE001
        targets = []
    if targets and target not in targets:
        target = targets[0]
    return (_norm(getattr(move, 'id', str(move))), int(target))


def bc_action_key(battle, slot: int, aid: int):
    from showdown.rl.action_space import decode_slot_action
    from showdown.rl.pe_adapter import spec_target_to_pe
    act = decode_slot_action(int(aid))
    if act.kind not in ('move', 'mega'):
        return None
    moves = list(battle.available_moves[slot]) if slot < len(battle.available_moves) else []
    if not moves or act.move_index >= len(moves):
        return None
    move = moves[act.move_index]
    return move_key(battle, slot, move, spec_target_to_pe(slot, int(act.target), move))


def atom_key(battle, slot: int, atom):
    """Como ``to_order`` del nivel 4: ``moves[move_slot − 1]`` y el objetivo si es válido (la mega no entra)."""
    if atom is None:
        return None
    moves = list(battle.available_moves[slot]) if slot < len(battle.available_moves) else []
    ms = int(getattr(atom, 'move_slot', 0) or 0)
    if not moves or not 0 < ms <= len(moves):
        return None
    return move_key(battle, slot, moves[ms - 1], int(getattr(atom, 'target', 0) or 0))


def pikl_q(battle, pairs, sink) -> list:
    """Q de cada par (a₁, a₂) del BC desde la lista de puntajes del nivel 4 (``joint._SCORE_SINK``)."""
    both = {}
    left = {}
    right = {}
    for s, al, ar in sink:
        kl, kr = atom_key(battle, 0, al), atom_key(battle, 1, ar)
        if al is not None and ar is not None:
            if kl is not None and kr is not None:
                both[(kl, kr)] = max(float(s), both.get((kl, kr), float('-inf')))
        elif al is not None and kl is not None:
            left[kl] = max(float(s), left.get(kl, float('-inf')))
        elif ar is not None and kr is not None:
            right[kr] = max(float(s), right.get(kr, float('-inf')))
    out = []
    for a1, a2 in pairs:
        k1, k2 = bc_action_key(battle, 0, a1), bc_action_key(battle, 1, a2)
        if both:
            out.append(both.get((k1, k2)) if k1 is not None and k2 is not None else None)
        elif left:
            out.append(left.get(k1) if k1 is not None else None)
        elif right:
            out.append(right.get(k2) if k2 is not None else None)
        else:
            out.append(None)
    return out


PREVIEW_MODES = ('bc', 'bc_greedy', 'arq')


def preview_mode() -> str:
    """Vista previa del BC (§4.27): ``bc`` = cabeza del BC con sorteo (τ = 1); ``bc_greedy`` = su formación más
    probable; ``arq`` = regla de arquetipos del nivel 3 (abre quien pone el plan y quien lo aprovecha)."""
    m = os.environ.get('HUMAN_BC_PREVIEW_MODE', '').strip().lower() or 'bc'
    if m not in PREVIEW_MODES:
        raise ValueError(f'HUMAN_BC_PREVIEW_MODE inválido: {m!r} ({", ".join(PREVIEW_MODES)})')
    return m


PLAN_MODES = ('', 'tr', 'trtw', 'plan')


def plan_mode() -> str:
    """``HUMAN_BC_PLAN`` (protocolo §4.29). '' = BC puro; 'tr' = fuerza Trick Room si es el plan del equipo;
    'trtw' (§4.43) = fuerza Trick Room o Tailwind si es el plan del equipo (clima y campo quedan al BC);
    'plan' = fuerza el movimiento que pone el plan (Trick Room, Tailwind, clima o campo por movimiento)."""
    v = os.environ.get('HUMAN_BC_PLAN', '').strip().lower()
    if v in ('0', 'off', 'no', 'none'):
        v = ''
    if v not in PLAN_MODES:
        raise ValueError(f'HUMAN_BC_PLAN={v!r}: use uno de {PLAN_MODES}')
    return v


def tr_support() -> bool:
    """``HUMAN_BC_TR_SUPPORT=1`` (nota de §5.42): mientras un hueco pone Trick Room por la regla de plan, el otro lo
    protege como lo hacen los humanos: Fake Out (solo en su primer turno en el campo) al rival más ofensivo que no sea
    Fantasma, o Follow Me / Rage Powder. Apagado por defecto; solo actúa con ``HUMAN_BC_PLAN`` tr / trtw / plan."""
    return os.environ.get('HUMAN_BC_TR_SUPPORT', '').strip().lower() in ('1', 'true', 'yes', 'on')


SUPPORT_REDIRECT = ('followme', 'ragepowder')


def _offense(mon) -> float:
    bs = getattr(mon, 'base_stats', None) or {}
    return float(max(bs.get('atk', 0), bs.get('spa', 0)))


def support_action(battle, tr_slot: int, m_slot):
    """(hueco, id de acción) de apoyo para el hueco que no pone el TR; None si no hay. ``m_slot``: máscara de ese hueco
    (para el hueco 1 puede ser None: la legalidad se comprueba al elegir). Objetivos: 0 / 1 rivales, 3 uno mismo."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.rl.constants import N_MOVE_SLOTS, N_TARGETS
    slot = 1 - tr_slot
    moves = list(getattr(battle, 'available_moves', None) or [])
    mv = list(moves[slot]) if slot < len(moves) else []
    act = list(getattr(battle, 'active_pokemon', None) or [])
    me = act[slot] if slot < len(act) else None
    foes = list(getattr(battle, 'opponent_active_pokemon', None) or [])

    def ok(aid: int) -> bool:
        return m_slot is None or (aid < len(m_slot) and m_slot[aid] > 0)

    ids = [A._id(getattr(m, 'id', m)) for m in mv[:N_MOVE_SLOTS]]
    if 'fakeout' in ids and me is not None and getattr(me, 'first_turn', False):
        mi = ids.index('fakeout')
        cands = []
        for ti in (0, 1):
            f = foes[ti] if ti < len(foes) else None
            if f is None or getattr(f, 'fainted', False):
                continue
            types = {str(getattr(t, 'name', t)).lower() for t in (getattr(f, 'types', None) or []) if t is not None}
            if 'ghost' in types:
                continue
            cands.append((_offense(f), ti))
        for _, ti in sorted(cands, reverse=True):
            if ok(mi * N_TARGETS + ti):
                return slot, mi * N_TARGETS + ti
    for name in SUPPORT_REDIRECT:
        if name in ids:
            mi = ids.index(name)
            for ti in range(N_TARGETS):
                if ok(mi * N_TARGETS + ti):
                    return slot, mi * N_TARGETS + ti
    return None


def team_plan(battle):
    """PlanFit del equipo propio contra el rival (regla de arquetipos del nivel 3); None si no tiene plan."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.battle_bots.greedy_joint.pokeenv_player import _foe_infos, _infos_from_mons
    own = list(battle.team.values())
    foes = list(battle.teampreview_opponent_team or list(battle.opponent_team.values()))
    return A.choose_plan(_infos_from_mons(own), _foe_infos(foes))


def plan_move_needed(battle, fit, mode: str) -> set:
    """Ids de los movimientos que ponen el plan y que hoy faltan (vacío si el plan está activo o no aplica)."""
    if fit is None or not mode:
        return set()
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.battle_bots.greedy_joint.pokeenv_player import _field_key, _terrain_str, _weather_str
    plan = fit.plan
    if mode == 'tr' and plan.name != 'trick_room':
        return set()
    if mode == 'trtw' and plan.name not in ('trick_room', 'tailwind'):
        return set()
    if plan.name == 'trick_room':
        fields = {_field_key(k) for k in (getattr(battle, 'fields', None) or {}).keys()}
        return set() if 'TRICKROOM' in fields else {'trickroom'}
    if plan.name == 'tailwind':
        mine = {_field_key(k) for k in (getattr(battle, 'side_conditions', None) or {}).keys()}
        return set() if 'TAILWIND' in mine else {'tailwind'}
    if A.plan_field_active(fit, _weather_str(battle), _terrain_str(battle)):
        return set()
    return set(plan.setter_moves)


def plan_action(battle, m0, needed: set):
    """(hueco, id de acción) del primer activo que puede usar un movimiento de ``needed``; None si ninguno.

    Primera acción sin mega de ese movimiento (el objetivo de Trick Room / Tailwind / clima no importa). En el hueco 0
    se exige que la máscara la permita; en el hueco 1 la legalidad depende de a0 y se comprueba al elegir."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.rl.constants import N_MOVE_SLOTS, N_TARGETS
    if not needed:
        return None
    moves = list(getattr(battle, 'available_moves', None) or [])
    for slot in (0, 1):
        mv = list(moves[slot]) if slot < len(moves) else []
        for mi, move in enumerate(mv[:N_MOVE_SLOTS]):
            if A._id(getattr(move, 'id', move)) not in needed:
                continue
            for ti in range(N_TARGETS):
                aid = mi * N_TARGETS + ti
                if slot == 1 or m0[aid] > 0:
                    return slot, aid
    return None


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


def lead_score(own, foe, d_of, d_fo, speed) -> float:
    """Pareja ``own`` contra pareja ``foe``: daño que hace menos daño que recibe (tope 1 por objetivo). Quien va antes pesa más."""
    first = lambda i, j: 0.75 + 0.25 * float(speed[i, j])  # noqa: E731 - speed en [-1, 1]
    hit = sum(min(1.0, sum(first(i, j) * min(1.0, float(d_of[i, j])) for i in own)) for j in foe)
    take = sum(min(1.0, sum((1.5 - first(i, j)) * min(1.0, float(d_fo[i, j])) for j in foe)) for i in own)
    return hit - take


def counter_order(base, has_plan: bool, foe_leads, foe_all, d_of, d_fo, speed):
    """Formación (1-based) que mejor responde a la pareja ``foe_leads`` (0-based). Con plan, el que lo pone sigue abriendo."""
    from showdown.rl.team_preview_action import canonical_mask, decode_preview_action
    best, best_s = tuple(base), -1e9
    for a, ok in enumerate(canonical_mask()):
        f = decode_preview_action(a)
        if not ok or (has_plan and base[0] - 1 not in f[:2]):
            continue
        sc = lead_score(f[:2], foe_leads, d_of, d_fo, speed) + 0.25 * lead_score(f[2:], foe_all, d_of, d_fo, speed)
        if sc > best_s + 1e-9:
            best, best_s = tuple(i + 1 for i in f), sc
    return best


def counter_preview(battle, foe_leads) -> str:
    """§4.73: rival que se adapta. Supone que el otro repite la pareja de la partida anterior y le responde."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    from showdown.battle_bots.greedy_joint.pokeenv_player import _foe_infos, _infos_from_mons
    from showdown.rl.frozen_preview import mark_selected_in_teampreview, obs_bundle_from_pokeenv_battle
    from showdown.rl.series_memory import species_key
    from showdown.rl.team_preview_obs import pair_matrices
    base = archetype_preview(battle)
    order = tuple(int(c) for c in base if c.isdigit())
    b = obs_bundle_from_pokeenv_battle(battle)
    leads = [j for j, m in enumerate(b.foe) if species_key(m.species) in set(foe_leads)]
    if len(leads) != 2:
        raise ValueError(f'counter_preview: pareja anterior {sorted(foe_leads)} no reconocida en la hoja')
    fit = A.choose_plan(_infos_from_mons(list(battle.teampreview_team or battle.team.values())),
                        _foe_infos(list(battle.teampreview_opponent_team or battle.opponent_team.values())))
    order = counter_order(order, fit is not None, leads, range(6), *pair_matrices(b.our, b.foe, field=True))
    mark_selected_in_teampreview(battle, order)
    return '/team ' + ''.join(str(i) for i in order)


def punish_key(rival, own, leads) -> str:
    """Clave de la tabla del rival que castiga: equipo al que enfrenta, equipo propio y pareja con que abrió el otro."""
    from showdown.rl.series_memory import species_key
    return '|'.join(','.join(sorted(species_key(x) for x in part)) for part in (rival, own, leads))


@lru_cache(maxsize=2)
def _punish_table(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def punish_order(battle, foe_leads):
    """§4.73: respuesta buscada en partidas simuladas a la pareja ``foe_leads`` (None si no está en la tabla)."""
    from showdown.rl.frozen_preview import _species_name
    own = [_species_name(m) for m in battle.teampreview_team or battle.team.values()]
    foe = [_species_name(m) for m in battle.teampreview_opponent_team or battle.opponent_team.values()]
    r = _punish_table(os.environ['HUMAN_BC_PREVIEW_PUNISH']).get(punish_key(foe, own, foe_leads))
    return tuple(int(c) for c in r) if r else None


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


def decision_key(battle) -> tuple:
    """Identifica la decisión en curso: la misma petición del simulador da la misma clave."""
    req = getattr(battle, 'last_request', None) or {}
    rq = req.get('rqid') if isinstance(req, dict) else None
    if rq is not None:
        return ('rqid', rq)
    return ('turno', int(getattr(battle, 'turn', 0) or 0),
            tuple(bool(x) for x in (getattr(battle, 'force_switch', None) or [])))


class TurnHistory:
    """Obs de las últimas decisiones de la partida en curso (§4.62). Repetir una decisión reemplaza, no duplica."""

    def __init__(self, size: int = 32):
        self.size, self.tag, self.rows = int(size), None, []

    def stack(self, battle, obs, k: int):
        """Las ``k`` últimas obs pegadas, la actual al final y ceros delante si faltan."""
        import numpy as np
        tag, key = getattr(battle, 'battle_tag', None), decision_key(battle)
        if tag != self.tag:
            self.tag, self.rows = tag, []
        if self.rows and self.rows[-1][0] == key:
            self.rows.pop()
        self.rows = (self.rows + [(key, np.asarray(obs, dtype=np.float32))])[-self.size:]
        last = [o for _k, o in self.rows[-k:]]
        out = np.zeros((k, len(last[-1])), dtype=np.float32)
        out[k - len(last):] = np.stack(last)
        return out.reshape(-1)


def foe_record_from_agent_battle(battle):
    """Partida terminada vista desde el rival: mismo protocolo, rol y resultado invertidos."""
    from showdown.rl.series_memory import GameRecord
    role = str(getattr(battle, 'player_role', None) or 'p1')
    foe_role = 'p2' if role == 'p1' else 'p1'
    won = getattr(battle, 'won', None)          # None = empate
    foe_won = None if won is None else (not bool(won))
    msgs = list(getattr(battle, '_replay_data', None) or [])
    rec = GameRecord.from_messages(msgs, our_role=foe_role, won=foe_won)
    rec.own = GameRecord.from_messages(msgs, our_role=role, won=won)  # §4.62: lo que hizo el propio BC
    return rec


def fp_ctx(fp) -> bool:
    """¿La vista previa usa el contexto de la serie (§4.62)?"""
    if fp is None:
        return False
    fp._ensure()
    return bool(getattr(fp, 'ctx_dim', 0))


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
            self.turn_history = TurnHistory()   # §4.62
            self.series = SeriesMemory()
            self.preview_counts = {'responde': 0, 'cambia': 0, 'sin_tabla': 0}   # §4.73
            self._mem_tag = None
            self._mem = SeriesMemory()
            # Copias por arquetipo. Clave = nombre del directorio ('sin_plan', 'trick_room'), con guion bajo.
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
                        self.class_agents[sub.name] = ag
            self.team_class = None
            self.class_counts = {}
            self.plan_mode = plan_mode()
            self.tr_support = tr_support() and bool(self.plan_mode)
            self.top_p = top_p()
            import numpy as _np
            self._rng = _np.random.default_rng()
            self._plan_tag, self._plan_fit = None, None
            self.plan_counts = {}
            self.pikl_lambda = pikl_lambda()
            self.pikl_counts = {}
            self._scorer = None
            if self.pikl_lambda is not None:
                if self.plan_mode:
                    raise ValueError('human_bc: piKL (§4.33) no se combina con la regla de plan')
                self._scorer = self._build_scorer()

        def _build_scorer(self):
            """Evaluador interno del nivel 4 (sin conexión): solo da los puntajes de los pares a piKL."""
            import uuid

            from poke_env.ps_client.account_configuration import AccountConfiguration

            from showdown.battle_bots.greedy_joint.joint import wrap_archetype_level
            from showdown.battle_bots.greedy_joint.pokeenv_player import GreedyJointPlayer
            sc = GreedyJointPlayer(account_configuration=AccountConfiguration('pk' + uuid.uuid4().hex[:10], None),
                                   battle_format=self.format, start_listening=False)
            return wrap_archetype_level(sc, 4)

        def _count(self, key: str, n: int = 1) -> None:
            self.pikl_counts[key] = self.pikl_counts.get(key, 0) + n

        def set_team_meta(self, meta) -> None:
            """Equipo de la próxima partida: elige la copia de su clase si existe."""
            self.team_class = team_class(meta)
            self.agent = self.class_agents.get((self.team_class or '').replace(' ', '_'), self._base_agent)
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
            order = tuple(int(c) for c in os.environ.get('HUMAN_BC_FORCE_ORDER', '').strip())   # §4.73: al buscar respuestas
            if not order and self.series.records and os.environ.get('HUMAN_BC_PREVIEW_PUNISH', '').strip():
                order = punish_order(battle, self.series.records[-1].leads())
                self.preview_counts['responde'] += 1
                self.preview_counts['sin_tabla'] += order is None
            if order:
                from showdown.rl.frozen_preview import mark_selected_in_teampreview
                mark_selected_in_teampreview(battle, order)
                return '/team ' + ''.join(str(i) for i in order)
            if foe_keep is None and self.series.records:
                from showdown.rl.frozen_preview import preview_series_condition_on
                if preview_series_condition_on():
                    foe_keep = self.series.foe_brought()
            if fp_ctx(self._frozen_preview):  # §4.62: la vista previa ya ve las partidas anteriores con la hoja completa
                self._frozen_preview.series_records = list(self.series.records)
                foe_keep = None
            if self.preview_mode == 'arq':
                try:
                    if self.series.records and os.environ.get('HUMAN_BC_PREVIEW_ADAPT', '').strip() == '1':
                        plain = archetype_preview(battle)   # §4.73
                        cmd = counter_preview(battle, self.series.records[-1].leads())
                        self.preview_counts['responde'] += 1
                        self.preview_counts['cambia'] += cmd != plain
                        return cmd
                    return archetype_preview(battle, foe_keep=foe_keep)
                except Exception as exc:  # noqa: BLE001 - se cuenta y cae a la vista previa del BC
                    self.decision_stats.record_exception(exc)
            return super().teampreview(battle, foe_keep=foe_keep)

        def choose_move(self, battle):
            self._attach_memory(battle)
            if self.plan_mode:
                try:
                    order = self._plan_move(battle)
                    if order is not None:
                        return order
                except Exception as exc:  # noqa: BLE001 - se cuenta y juega el BC puro
                    self.decision_stats.record_exception(exc)
            if self._scorer is not None and not any(getattr(battle, 'force_switch', None) or []):
                return self._pikl_move(battle)
            return self._bc_move(battle)

        def _bc_joint(self, battle):
            """Pares legales (a₁, a₂) y p_BC(a₁) · p_BC(a₂ | a₁) a τ = 1 (o la del rival), sin recorte."""
            import numpy as np
            import torch

            from showdown.rl.pe_adapter import pe_autoregressive_masks
            ag = self.agent
            obs = self._obs(battle)
            m1, _ = pe_autoregressive_masks(battle, slot1_action_id=None)
            tau = max(1e-3, float(self.temperature))
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=ag.device).view(1, -1)
                z1, _z, _v = ag.net(x)
                m1t = torch.as_tensor(m1, dtype=torch.float32, device=ag.device).view(1, -1)
                p1 = torch.softmax(ag._apply_mask(z1, m1t) / tau, -1)[0].cpu().numpy()
                legal = [int(a) for a in np.flatnonzero((np.asarray(m1) > 0.5) & (p1 > 0))]
                h = ag.net.features(x)
                pairs, probs = [], []
                for a1 in legal:
                    m2 = np.asarray(pe_autoregressive_masks(battle, slot1_action_id=a1)[1], dtype=np.float32)
                    z2 = ag.net.slot2_logits(h, torch.tensor([a1], dtype=torch.long, device=ag.device))
                    m2t = torch.as_tensor(m2, dtype=torch.float32, device=ag.device).view(1, -1)
                    p2 = torch.softmax(ag._apply_mask(z2, m2t) / tau, -1)[0].cpu().numpy()
                    for a2 in np.flatnonzero((m2 > 0.5) & (p2 > 0)):
                        pairs.append((a1, int(a2)))
                        probs.append(float(p1[a1]) * float(p2[a2]))
            return pairs, np.asarray(probs, dtype=np.float64)

        async def _l4_sink(self, battle) -> list:
            from showdown.battle_bots.greedy_joint import joint as J
            sink: list = []
            tok = J._SCORE_SINK.set(sink)
            try:
                res = self._scorer.choose_move(battle)
                if hasattr(res, '__await__'):
                    await res
            finally:
                J._SCORE_SINK.reset(tok)
            return sink

        async def _pikl_move(self, battle):
            """piKL (§4.33): π ∝ p_BC · exp((Q − max Q) / λ), Q del evaluador conjunto del nivel 4."""
            from showdown.rl.pe_adapter import joint_order_from_spec_actions
            self._count('decisiones')
            try:
                sink = await self._l4_sink(battle)
                pairs, p = self._bc_joint(battle)
                if not pairs:
                    raise ValueError('piKL: sin pares legales del BC')
                q = pikl_q(battle, pairs, sink)
                pi, scored = pikl_weights(p, q, self.pikl_lambda)
            except Exception as exc:  # noqa: BLE001 - error del evaluador: juega el BC y se cuenta (§4.33)
                if os.environ.get('PS_RL_STRICT', '').strip() in ('1', 'true', 'yes'):
                    raise
                self._count('error')
                self._count('error:' + type(exc).__name__)
                return self._bc_move(battle)
            i = int(self._rng.choice(len(pairs), p=pi))
            if scored:
                self._count('con_puntajes')
                self._count('pares_con_puntaje', sum(x is not None for x in q))
                self._count('pares', len(q))
                if i in joint_nucleus(p, 0.95):
                    self._count('en_nucleo')
                if int(p.argmax()) != i:
                    self._count('distinto_del_bc')
            else:
                self._count('sin_puntajes')
            a1, a2 = pairs[i]
            self.last_actions = (int(a1), int(a2))
            order, used_fallback = joint_order_from_spec_actions(battle, (a1, a2))
            self.decision_stats.record_ok(order_fallback=bool(used_fallback))
            return order

        def _obs(self, battle):
            """Obs del BC: la de PPO v4 más el bloque de plan si el checkpoint lo usa (§4.32)."""
            from showdown.human_bc.plan_obs import with_plan
            from showdown.rl.observation import build_observation_ppo
            from showdown.rl.pe_adapter import player_stat_beliefs, snapshot_from_battle
            snap = snapshot_from_battle(battle, stat_beliefs=player_stat_beliefs(self))
            obs = build_observation_ppo(snap, abilities=bool(getattr(self.agent.cfg, 'obs_abilities', False)),
                                        memory=bool(getattr(self.agent.cfg, 'series_memory', False)),
                                        field_turns=bool(getattr(self.agent.cfg, 'obs_field_turns', False)),
                                        foe_plan=bool(getattr(self.agent.cfg, 'obs_foe_plan', False)),
                                        vocab=str(getattr(self.agent.cfg, 'combat_vocab', 'mc') or 'mc'),
                                        mega_live=bool(getattr(self.agent.cfg, 'obs_mega_live', False)),
                                        tactic=bool(getattr(self.agent.cfg, 'obs_tactic', False)))
            obs = with_plan(obs, battle, self.agent.cfg)
            k = int(getattr(self.agent.cfg, 'turn_memory', 0) or 0)
            return self.turn_history.stack(battle, obs, k) if k else obs

        def _act(self, obs, m1, m2_fn):
            """Como ``agent.act``, con sorteo recortado si ``HUMAN_BC_TOP_P`` < 1 (y τ > 0)."""
            if self.top_p >= 1.0 or self.greedy:
                a1, a2, _lp, _v = self.agent.act(obs, m1, m2_fn, greedy=self.greedy, temperature=self.temperature)
                return int(a1), int(a2)
            import numpy as np
            import torch
            ag = self.agent
            with torch.no_grad():
                x = torch.as_tensor(obs, dtype=torch.float32, device=ag.device).view(1, -1)
                z1, _z, _v = ag.net(x)
                m1t = torch.as_tensor(m1, dtype=torch.float32, device=ag.device).view(1, -1)
                p1 = torch.softmax(ag._apply_mask(z1, m1t) / max(1e-3, self.temperature), -1)[0].cpu().numpy()
                a1 = nucleus_sample(p1 * (np.asarray(m1) > 0.5), self.top_p, self._rng)
                m2 = np.asarray(m2_fn(a1), dtype=np.float32)
                h = ag.net.features(x)
                z2 = ag.net.slot2_logits(h, torch.tensor([a1], dtype=torch.long, device=ag.device))
                m2t = torch.as_tensor(m2, dtype=torch.float32, device=ag.device).view(1, -1)
                p2 = torch.softmax(ag._apply_mask(z2, m2t) / max(1e-3, self.temperature), -1)[0].cpu().numpy()
                a2 = nucleus_sample(p2 * (m2 > 0.5), self.top_p, self._rng)
            return a1, a2

        def _bc_move(self, battle):
            """Decisión del BC (como ``PPOPlayer.choose_move``, con la obs y el sorteo del BC)."""
            from poke_env.player.battle_order import DefaultBattleOrder

            from showdown.rl.pe_adapter import joint_order_from_spec_actions, pe_autoregressive_masks
            try:
                obs = self._obs(battle)
                m1, _ = pe_autoregressive_masks(battle, slot1_action_id=None)

                def m2_fn(a1: int):
                    return pe_autoregressive_masks(battle, slot1_action_id=a1)[1]

                a1, a2 = self._act(obs, m1, m2_fn)
                self.last_actions = (int(a1), int(a2))
                order, used_fallback = joint_order_from_spec_actions(battle, (a1, a2))
                self.decision_stats.record_ok(order_fallback=bool(used_fallback))
                return order
            except Exception as exc:  # noqa: BLE001 - como PPOPlayer: se cuenta y juega por defecto
                self.decision_stats.record_exception(exc)  # con PS_RL_STRICT=1 la propaga
                return DefaultBattleOrder()

        def _plan_move(self, battle):
            """Híbrido (§4.29): un hueco pone el plan; la red elige el otro condicionada a esa acción."""
            import numpy as np

            from showdown.rl.pe_adapter import joint_order_from_spec_actions, pe_autoregressive_masks
            tag = getattr(battle, 'battle_tag', None)
            if tag != self._plan_tag:
                self._plan_tag, self._plan_fit = tag, team_plan(battle)
            needed = plan_move_needed(battle, self._plan_fit, self.plan_mode)
            if not needed or any(getattr(battle, 'force_switch', None) or []):
                return None
            m1, _ = pe_autoregressive_masks(battle, slot1_action_id=None)

            def m2_fn(a1: int):
                return pe_autoregressive_masks(battle, slot1_action_id=a1)[1]

            pick = plan_action(battle, m1, needed)
            if pick is None:
                return None
            slot, aid = pick
            obs = self._obs(battle)
            sup = support_action(battle, slot, m1 if slot == 1 else None)                 if self.tr_support and 'trickroom' in needed else None
            if sup is not None:  # nota de §5.42: el otro hueco protege al que pone el TR
                s_slot, s_aid = sup
                a0_id, a1_id = (aid, s_aid) if slot == 0 else (s_aid, aid)
                only = np.zeros(len(m1), dtype=np.float32)
                only[a0_id] = 1.0

                def m2_both(a_first: int):
                    m2 = np.asarray(m2_fn(a_first), dtype=np.float32)
                    if m2[a1_id] <= 0:
                        return m2
                    out = np.zeros_like(m2)
                    out[a1_id] = 1.0
                    return out
                a1, a2 = self._act(obs, only, m2_both)
                both = int(a1) == a0_id and int(a2) == a1_id
                self.plan_counts['apoyo' if both else 'apoyo_no_legal'] =                     self.plan_counts.get('apoyo' if both else 'apoyo_no_legal', 0) + 1
            elif slot == 0:
                only = np.zeros(len(m1), dtype=np.float32)
                only[aid] = 1.0
                a1, a2 = self._act(obs, only, m2_fn)  # §4.34: el hueco libre con la forma de elegir del BC (top-p)
            else:
                def m2_forced(a_first: int):
                    m2 = np.asarray(m2_fn(a_first), dtype=np.float32)
                    if m2[aid] <= 0:
                        return m2  # ilegal tras a0: el BC elige libre
                    out = np.zeros_like(m2)
                    out[aid] = 1.0
                    return out
                a1, a2 = self._act(obs, m1, m2_forced)
            forced = int(a1) == aid if slot == 0 else int(a2) == aid
            key = 'forzado' if forced else 'no_legal'
            self.plan_counts[key] = self.plan_counts.get(key, 0) + 1
            self.last_actions = (int(a1), int(a2))
            order, used_fallback = joint_order_from_spec_actions(battle, (a1, a2))
            self.decision_stats.record_ok(order_fallback=bool(used_fallback))
            return order

    return HumanBCFoe(account_configuration=account_configuration, battle_format=battle_format, team=team,
                      server_configuration=server_configuration, accept_open_team_sheet=True,
                      max_concurrent_battles=1, log_level=log_level, **extra)
