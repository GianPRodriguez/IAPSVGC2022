"""Greedy poke-env players + espejo IAP Battle + contraste vs PS local.

ValidatedGreedyPlayer      → base greedy_solo
ValidatedGreedyJointPlayer → base greedy_joint

Ambos comparten ValidatedBattleMixin (sync + soundness OTS).
"""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import Dict, List, Optional, Type

from poke_env.battle import AbstractBattle, DoubleBattle
from poke_env.player import Player
from poke_env.ps_client import AccountConfiguration, LocalhostServerConfiguration

from showdown.battle_bots.expectimax_bayesian.pokeenv_player import ExpectimaxBayesianPlayer
from showdown.battle_bots.greedy_joint.pokeenv_player import GreedyJointPlayer
from showdown.battle_bots.greedy_solo.pokeenv_player import GreedyDamagePlayer
from showdown.inference_sim.battle_state_check import (
    StateCheckReport,
    StateMismatch,
    contrast_battle,
    record_contrasts,
)
from showdown.inference_sim.chat_quiet import chat_print
from showdown.inference_sim.feeder import bootstrap_battle, feed_line
from showdown.inference_sim.paths import BATTLE_FORMAT
from showdown.inference_sim.soundness import (
    SoundnessReport,
    check_soundness,
    record_timeline,
    snapshot_beliefs,
)
from showdown.inference_sim.team_factory import MonSet, TeamMeta, to_showdown_export
from showdown.stat_inference import reset_sp_limits

# Sync estable en |turn|; inferencia también en daño/switch
_SYNC_ACTIONS = frozenset({'turn'})
_INFER_ACTIONS = frozenset({
    'turn', '-damage', 'move', 'switch', 'drag', 'faint',
})


def _is_ps_battle_room(room: str) -> bool:
    """Solo salas battle-* (no game-bestof padre ni lobby)."""
    tag = (room or '').lstrip('>').strip()
    return tag.startswith('battle-')


PLAYER_A_CHOICES = (
    'greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'ddqn', 'ppo',
    'mcts_puct', 'mcts_puct_nash', 'qd_ppo', 'qd_pga', 'qd_ppga',
)
PLAYER_B_CHOICES = (
    'random', 'greedy_solo', 'greedy_joint', 'expectimax_bayesian', 'ddqn', 'ppo',
    'mcts_puct', 'mcts_puct_nash', 'qd_ppo', 'qd_pga', 'qd_ppga',
)


def _player_log_level() -> int:
    """Nivel de log de los jugadores poke-env (30 = solo avisos).

    ``PS_PLAYER_LOG_LEVEL=25`` muestra los ``|error|`` que Showdown devuelve a una
    orden (útil para diagnosticar reintentos / cuelgues).
    """
    import os

    try:
        return int(os.environ.get('PS_PLAYER_LOG_LEVEL', '30'))
    except ValueError:
        return 30


def _calibration_set_truth(opp_team) -> None:
    """Verdad terreno para la calibración de la inferencia (PS_CALIB_LOG); no-op si no está activa."""
    try:
        from showdown.inference_sim import calibration
        calibration.set_truth(opp_team)
    except Exception:
        pass


    import os
    if os.environ.get('PS_ORACLE_SP') == '1':  # diagnóstico: SP verdaderos del rival
        try:
            from showdown.inference_sim.soundness import _lookup_truth
            from showdown.stat_inference import set_oracle_lookup
            from teams.team_converter import normalize_name
            set_oracle_lookup(lambda sp: _lookup_truth(opp_team, normalize_name(sp))[0])
        except Exception:
            pass


SP_INFO_MODES = ('inference', 'oracle', 'oracle_spe', 'none', 'spe_min', 'spe_max', 'meta', 'standard')


def apply_sp_info_mode(iap_battle, mode: str, opp_team_fn) -> None:
    """Diagnóstico: cuánta información de Stat Points del rival recibe este jugador.

    - ``inference`` (producción): OTS + bases; los SP se estrechan con daño/velocidad.
    - ``oracle``: SP verdaderos del rival desde el inicio (inferencia perfecta).
    - ``oracle_spe``: solo el SP de Velocidad verdadero; el resto como en producción.
    - ``none``: OTS + bases; las creencias nunca se estrechan (todo el rango de SP).
      Predeterminado de greedy_solo / greedy_joint (``default_sp_info_mode``): en
      partida la inferencia no estrecha nada y cuesta ~2x tiempo (ver specs v1.6).
    - ``spe_min`` / ``spe_max``: como ``none`` pero la Spe de todos los rivales fija
      en SP 0 / SP máx (diagnóstico: ¿importa la Spe rival a la decisión?).
    - ``meta`` ("opción C"): como ``none`` pero los 6 stats de cada rival fijos al reparto
      más frecuente del prior meta (leave-one-out si está activo), que respeta el
      presupuesto de 66 SP, en vez de SP 32 en HP/Atk/Def/SpA/SpD + prior en Spe.
    - ``standard`` (protocolo §4.49, enmienda A): como ``meta`` pero con la misma fuente con la que se armaron los
      equipos de repeticiones (``meta_sp_prior.standard_sp``: compendio M-C completo y regla por naturaleza para las
      especies que no están). Una sola fuente de SP: contra equipos de repeticiones, los SP asumidos son los del equipo.

    ``opp_team_fn`` devuelve el TeamMeta rival vigente (cambia entre series).
    """
    mode = str(mode or 'inference').strip().lower()
    if mode not in SP_INFO_MODES:
        raise ValueError(f'sp_info_mode desconocido: {mode!r} (opciones: {SP_INFO_MODES})')
    beliefs = getattr(iap_battle, 'stat_beliefs', None)
    if beliefs is None or mode == 'inference':
        return
    if mode == 'none':
        beliefs.inference_off = True
    elif mode == 'meta':
        from showdown.meta_sp_prior import preferred_sp_map
        from showdown.stat_inference import SP_MIN, STAT_KEYS, _apply_oracle, sp_limits

        beliefs.inference_off = True
        full = {s: set(range(SP_MIN, sp_limits()[0] + 1)) for s in STAT_KEYS}

        def _meta_lookup(belief):
            return preferred_sp_map(
                species=belief.species, nature=belief.nature, candidates=full,
                exclude=getattr(beliefs, 'prior_exclude', None),
            )
        _meta_lookup.wants_belief = True
        beliefs.oracle_lookup = _meta_lookup
        for belief in list(beliefs.beliefs.values()):
            _apply_oracle(belief, beliefs.oracle_lookup)
    elif mode == 'standard':
        from showdown.meta_sp_prior import standard_sp
        from showdown.stat_inference import _apply_oracle

        beliefs.inference_off = True

        def _standard_lookup(belief):
            return standard_sp(belief.species, belief.nature)
        _standard_lookup.wants_belief = True
        beliefs.oracle_lookup = _standard_lookup
        for belief in list(beliefs.beliefs.values()):
            _apply_oracle(belief, beliefs.oracle_lookup)
    elif mode in ('spe_min', 'spe_max'):
        from showdown.stat_inference import SP_MIN, _apply_oracle, sp_limits

        beliefs.inference_off = True
        fixed = {'spe': int(SP_MIN if mode == 'spe_min' else sp_limits()[0])}
        beliefs.oracle_lookup = lambda _species: dict(fixed)
        for belief in list(beliefs.beliefs.values()):
            _apply_oracle(belief, beliefs.oracle_lookup)
    else:
        # Oráculo: la inferencia sigue activa como respaldo si una especie no se
        # encuentra en la verdad; sobre un SP ya resuelto no cambia nada (narrow
        # descarta intersecciones vacías).
        from showdown.inference_sim.soundness import _lookup_truth
        from showdown.stat_inference import _apply_oracle
        from teams.team_converter import normalize_name

        keep = ('spe',) if mode == 'oracle_spe' else None

        def _lookup(sp):
            truth = _lookup_truth(opp_team_fn(), normalize_name(sp))[0]
            if truth and keep:
                truth = {k: v for k, v in truth.items() if k in keep}
            return truth

        beliefs.oracle_lookup = _lookup
        # bootstrap_battle ya creó las creencias de los 6 rivales (OTS) antes de que
        # existiera el oráculo: aplicarlo también a ésas, no solo a las nuevas.
        for belief in list(beliefs.beliefs.values()):
            _apply_oracle(belief, beliefs.oracle_lookup)


# Preview independiente del combate (análisis factorial preview × combate).
# own = el preview propio del agente; greedy = tipado+BST (Greedy-Solo/Joint);
# expectimax = roles + calidad de leads (Expectimax-Bayesian).
PREVIEW_CHOICES = (
    'own', 'greedy', 'expectimax',
    # Diagnóstico del preview de expectimax (2026-11-15):
    'expectimax_noroles',  # sin bonos de rol (tipado + BST + calidad de lead)
    'expectimax_nolead',   # sin calidad de lead (leads = orden de la hoja, como greedy)
    'sheet',               # los 4 primeros de la hoja, en su orden (prior del diseñador)
    'expectimax_typing',   # solo pesos de tipado/BST de expectimax (sin roles ni lead)
    'greedy_roles25',      # greedy (α=β=1, γ=0.01) + bonos de rol al 25 %
    'expectimax_legacy',   # preview de expectimax hasta v1.6 (roles por especie + lead)
    # Opción 2: roles leídos de los MOVIMIENTOS del team sheet propio, sobre greedy.
    'greedy_moveroles10',
    'greedy_moveroles25',
)


def _heuristic_preview(self, battle, order_fn) -> str:
    """teampreview genérico: order_fn(our, foes) -> orden 1-based de 4 (leads primero)."""
    from showdown.battle_bots.greedy_solo.pokeenv_player import _species_name
    from showdown.battle_bots.greedy_solo.team_preview import (
        mon_from_species,
        order_to_team_string,
    )

    our = [mon_from_species(i, _species_name(m)) for i, m in
           enumerate(battle.teampreview_team or list(battle.team.values()), start=1)]
    foe_src = battle.teampreview_opponent_team or list(battle.opponent_team.values())
    foes = [mon_from_species(i, _species_name(m)) for i, m in enumerate(foe_src, start=1)]
    if getattr(order_fn, 'uses_moves', False):
        order = tuple(order_fn(our, foes, role_moves=_own_role_moves(self, battle)))
    else:
        order = tuple(order_fn(our, foes))
    selected = set(order)
    for i, mon in enumerate(battle.teampreview_team or [], start=1):
        try:
            mon._selected_in_teampreview = i in selected
        except Exception:
            pass
    self.last_preview_order = order_to_team_string(order)
    return f'/team {self.last_preview_order}'


_LEGACY_W = dict(alpha=1.05, beta=1.25, gamma=0.008)  # pesos de expectimax ≤ v1.6
_GREEDY_W = dict(alpha=1.0, beta=1.0, gamma=0.01)


def _expectimax_variant_order(role_weight: float, lead_weight: Optional[float], weights=None,
                              move_roles: bool = False):
    def fn(our, foes, role_moves=None):
        from showdown.battle_bots.expectimax_bayesian import team_preview as ep
        lw = ep.LEGACY_LEAD_QUALITY_WEIGHT if lead_weight is None else lead_weight
        kw = dict(weights or {})
        if move_roles:
            kw['role_moves'] = role_moves or {}
        scored, _ = ep.best_expectimax_preview_with_meta(
            our, foes, role_weight=role_weight, lead_weight=lw, **kw,
        )
        return scored.order
    fn.uses_moves = move_roles
    return fn


def _own_role_moves(self, battle) -> Dict[int, set]:
    """Índice 1-based (orden de teampreview) → ids de movimientos propios del team sheet."""
    out: Dict[int, set] = {}
    team = getattr(self, 'user_team', None)
    mons = list(getattr(team, 'mons', None) or [])
    for i, m in enumerate(mons, start=1):
        out[i] = {normalize_move_id(x) for x in (getattr(m, 'moves', None) or [])}
    if not out:
        for i, mon in enumerate(battle.teampreview_team or [], start=1):
            out[i] = {normalize_move_id(x) for x in (getattr(mon, 'moves', None) or {})}
    return out


def normalize_move_id(name) -> str:
    return ''.join(ch for ch in str(name or '').lower() if ch.isalnum())


def _sheet_order(our, foes):
    return [m.index for m in our][:4] or [1, 2, 3, 4]


_PREVIEW_VARIANTS = {
    # Variantes del diagnóstico: relativas al preview legacy (≤ v1.6), pesos explícitos.
    'expectimax_noroles': _expectimax_variant_order(0.0, None, weights=_LEGACY_W),
    'expectimax_nolead': _expectimax_variant_order(1.0, 0.0, weights=_LEGACY_W),
    'sheet': _sheet_order,
    'expectimax_typing': _expectimax_variant_order(0.0, 0.0, weights=_LEGACY_W),
    'greedy_roles25': _expectimax_variant_order(0.25, 0.0, weights=_GREEDY_W),
    'expectimax_legacy': _expectimax_variant_order(1.0, None, weights=_LEGACY_W),
    'greedy_moveroles10': _expectimax_variant_order(0.10, 0.0, weights=_GREEDY_W, move_roles=True),
    'greedy_moveroles25': _expectimax_variant_order(0.25, 0.0, weights=_GREEDY_W, move_roles=True),
}


def preview_function(kind: Optional[str]):
    """Función teampreview(self, battle) del preview pedido; None = el propio del agente."""
    key = str(kind or 'own').strip().lower().replace('-', '_')
    if key not in PREVIEW_CHOICES:
        raise ValueError(f'preview desconocido: {kind!r} (opciones: {PREVIEW_CHOICES})')
    if key == 'own':
        return None
    if key == 'greedy':
        return GreedyDamagePlayer.teampreview
    if key == 'expectimax':
        return ExpectimaxBayesianPlayer.teampreview
    order_fn = _PREVIEW_VARIANTS[key]
    return lambda self, battle: _heuristic_preview(self, battle, order_fn)


def apply_prior_leave_one_out(iap_battle, opp_team) -> bool:
    """Prior meta sin el equipo rival (leave-one-out). PS_PRIOR_LOO=0 lo desactiva.

    El compendio MetaVGC del prior es el mismo pool de equipos de la evaluación: sin
    esto el prior incluye el set verdadero del rival. Solo quita información; el agente
    no recibe nada del equipo rival. Devuelve True si quedó aplicado.
    """
    import os as _os
    beliefs = getattr(iap_battle, 'stat_beliefs', None)
    if beliefs is None or opp_team is None:
        return False
    if _os.environ.get('PS_PRIOR_LOO', '1').strip().lower() in ('0', 'false', 'no', 'off'):
        beliefs.set_prior_exclusion(None)
        return False
    from showdown.meta_sp_prior import exclusion_from_team

    beliefs.set_prior_exclusion(exclusion_from_team(opp_team))
    return True


class ValidatedBattleMixin:
    """
    Feed del protocolo a Battle IAP + contraste con poke-env.
    Opcionalmente valida soundness de Stat Points vs OTS (ground truth).
    """

    # Modo de información de SP si nadie fija ``sp_info_mode`` (None = usar este).
    default_sp_info_mode = 'inference'
    sp_info_mode = None
    # Preview forzado (PREVIEW_CHOICES); None/'own' = el preview propio del agente.
    preview_override = None

    def teampreview(self, battle):
        fn = preview_function(getattr(self, 'preview_override', None))
        if fn is not None:
            return fn(self, battle)
        return super().teampreview(battle)

    def effective_sp_info_mode(self) -> str:
        mode = getattr(self, 'sp_info_mode', None) or self.default_sp_info_mode
        return str(mode).strip().lower()

    def __init__(
        self,
        *,
        user_team: TeamMeta,
        opp_team: TeamMeta,
        state_report: StateCheckReport,
        soundness_report: Optional[SoundnessReport] = None,
        account_configuration: Optional[AccountConfiguration] = None,
        battle_format: str = BATTLE_FORMAT,
        skip_sync: bool = False,
        **kwargs,
    ):
        self.user_team = user_team
        self.opp_team = opp_team
        _calibration_set_truth(opp_team)
        self.state_report = state_report
        self.soundness_report = soundness_report
        # Fast tune: sin espejo IAP / contrast / OTS (solo poke-env + BO3 bookkeeping).
        self.skip_sync = bool(skip_sync)
        self.iap_battle = None
        self.protocol_log: List[str] = []
        self._bootstrapped = False
        self._our_role = 'p1'
        self._role_confirmed = False
        self._ready_to_check = False
        self._pe_battle: Optional[AbstractBattle] = None
        # Lineas del game actual (para replay si el rol p1/p2 se corrige tarde).
        self._game_lines: List[str] = []
        self._pending_lines: List[str] = []
        # Líneas ya aplicadas vía flush de pending; evita doble feed del re-envío
        # del cliente. Counter (no set): dos |-unboost| idénticos (2× Intimidate)
        # deben poder aplicarse tras el flush sin que el 2º live se pierda.
        self._recently_flushed: Counter = Counter()
        # Compact BO3: [(turns, won), ...] de cada game de la serie en curso
        self.series_games: List[tuple] = []
        self.series_rewards: List = []
        self.all_rewards: List = []
        self._reward_acc = None
        self._logged_game_tags: set = set()
        self._last_turn_log = -1
        kwargs.setdefault('server_configuration', LocalhostServerConfiguration)
        kwargs.setdefault('accept_open_team_sheet', True)
        kwargs.setdefault('max_concurrent_battles', 1)
        kwargs.setdefault('log_level', _player_log_level())
        super().__init__(
            account_configuration=account_configuration,
            battle_format=battle_format,
            team=to_showdown_export(user_team),
            **kwargs,
        )
        # Champions OTS público → expectimax (sin SP). No-op si el player no lo soporta.
        try:
            from showdown.battle_bots.expectimax_bayesian.ots import ots_sheet_from_team_meta
            if hasattr(self, 'set_opp_ots_sheet'):
                self.set_opp_ots_sheet(ots_sheet_from_team_meta(opp_team))
        except Exception:
            pass

    # El espejo IAP se recrea en cada juego del BO3 (y sus creencias de SP con él).
    @property
    def iap_battle(self):
        return self.__dict__.get('_iap_battle_obj')

    @iap_battle.setter
    def iap_battle(self, value) -> None:
        old = self.__dict__.get('_iap_battle_obj')
        if old is not None and old is not value:
            self._log_sp_info_summary(old)
        self.__dict__['_iap_battle_obj'] = value

    def _log_sp_info_summary(self, iap_battle) -> None:
        """PS_SP_INFO_DEBUG=1: cuánto sabía este jugador de los SP rivales al descartar el espejo."""
        import os as _os
        if _os.environ.get('PS_SP_INFO_DEBUG') != '1':
            return
        beliefs = getattr(getattr(iap_battle, 'stat_beliefs', None), 'beliefs', None) or {}
        sizes = [len(b.candidates[s]) for b in beliefs.values() for s in b.candidates]
        if not sizes:
            return
        resolved = sum(1 for n in sizes if n == 1)
        narrowed = sum(1 for b in beliefs.values() for s in b.candidates if len(b.candidates[s]) < 33)
        print(
            f'[SP-INFO] {self.username} mode={self.effective_sp_info_mode()} '
            f'turn={getattr(iap_battle, "turn", "?")} mons={len(beliefs)} '
            f'stats_resueltos={resolved}/{len(sizes)} estrechados={narrowed} '
            f'cands_medio={sum(sizes) / len(sizes):.1f} '
            f'obs={sum(b.observations for b in beliefs.values())} '
            f'descartadas={sum(b.skipped for b in beliefs.values())}',
            flush=True,
        )

    def reset_for_next_battle(self, user_team: TeamMeta, opp_team: TeamMeta) -> None:
        self.user_team = user_team
        self.opp_team = opp_team
        _calibration_set_truth(opp_team)
        try:
            from showdown.battle_bots.expectimax_bayesian.ots import ots_sheet_from_team_meta
            if hasattr(self, 'set_opp_ots_sheet'):
                self.set_opp_ots_sheet(ots_sheet_from_team_meta(opp_team))
        except Exception:
            pass
        self.iap_battle = None
        self._bootstrapped = False
        self.protocol_log = []
        # No forzar p1: en BO3/challenges el rol se conserva; pisarlo aplica
        # |switch| al bando equivocado hasta el próximo |player|.
        self._ready_to_check = False
        self._pe_battle = None
        self._pe_battle_tag = ''
        self._game_lines = []
        self._pending_lines = []
        self._recently_flushed = Counter()
        self.series_games = []
        self.series_rewards = []
        self._reward_acc = None
        self._logged_game_tags = set()
        self._orphan_forfeit_tags = set()
        self._last_turn_log = -1
        self.update_team(to_showdown_export(user_team))
        # Crítico: drenar cola BO3 de poke-env (si un timeout anterior no vio |win|,
        # battle_against se cuelga en join() aunque el BO3 nuevo termine 3-0).
        try:
            from showdown.inference_sim.bo3_runtime import reset_bo3_runtime_state
            reset_bo3_runtime_state(self)
        except Exception:
            pass

    def choose_move(self, battle: AbstractBattle):
        """Si el BO3 ya está decidido, forfeit de games huérfanos (evita g4/g5)."""
        try:
            from showdown.inference_sim.bo3_runtime import bo3_series_decided
            from poke_env.player.battle_order import (
                DefaultBattleOrder,
                DoubleBattleOrder,
            )

            games = list(getattr(self, 'series_games', None) or [])
            if bo3_series_decided(games):
                tag = (getattr(battle, 'battle_tag', None) or '').lstrip('>')
                sent = getattr(self, '_orphan_forfeit_tags', None)
                if sent is None:
                    sent = set()
                    self._orphan_forfeit_tags = sent
                if tag and tag not in sent:
                    sent.add(tag)
                    try:
                        loop = asyncio.get_running_loop()
                        # PS exige /forfeit en la room, no en consola.
                        loop.create_task(
                            self.ps_client.send_message('/forfeit', room=tag)
                        )
                    except Exception:
                        pass
                return DoubleBattleOrder(DefaultBattleOrder(), DefaultBattleOrder())
        except Exception:
            pass
        return super().choose_move(battle)  # type: ignore[misc]

    def _preview_ordered_team(self) -> TeamMeta:
        """Reordena el TeamMeta según last_preview_order (leads = primeros 2)."""
        order = (getattr(self, 'last_preview_order', None) or '1234').strip()
        digits = [int(c) for c in order if c.isdigit()]
        if len(digits) < 2:
            return self.user_team
        mons: List[MonSet] = list(self.user_team.mons)
        picked: List[MonSet] = []
        for d in digits:
            idx = d - 1
            if 0 <= idx < len(mons):
                picked.append(mons[idx])
        for m in mons:
            if m not in picked:
                picked.append(m)
        return TeamMeta(
            name=self.user_team.name,
            source_url=getattr(self.user_team, 'source_url', '') or '',
            mons=picked,
        )

    async def _handle_battle_message(self, split_messages: List[List[str]]):
        room = split_messages[0][0] if split_messages else ''
        pending_sync = False
        pending_infer = False
        is_battle_room = _is_ps_battle_room(room)

        # Modo rápido (--skip-sync): sin feed IAP / contrast / OTS.
        if getattr(self, 'skip_sync', False):
            try:
                await super()._handle_battle_message(split_messages)
            except KeyError as exc:
                if not is_battle_room:
                    raise
                if len(self.protocol_log) < 420:
                    self.protocol_log.append(f'# poke-env KeyError skipped: {exc!r}')
                return
            except Exception as exc:
                name = type(exc).__name__
                msg = str(exc).lower()
                if name in (
                    'ConnectionClosedOK', 'ConnectionClosedError', 'ConnectionClosed',
                ) or 'close' in msg:
                    return
                if not is_battle_room:
                    raise
                if len(self.protocol_log) < 420:
                    self.protocol_log.append(f'# poke-env handler skipped: {exc!r}')
                return
            if not is_battle_room:
                return
            pe = self._current_pe_battle(room)
            if pe is not None:
                self._pe_battle = pe
                pe_tag = (
                    getattr(pe, 'battle_tag', None) or room or ''
                ).lstrip('>').strip()
                if pe_tag and pe_tag != getattr(self, '_pe_battle_tag', ''):
                    self._pe_battle_tag = pe_tag
                    self._reset_reward_acc(pe_tag)
                self._observe_reward(pe)
            self._note_finished_game(room, pe)
            return

        # Antes de alimentar: si poke-env ya cambió de battle-*, resetear espejo.
        if is_battle_room:
            pe_early = self._current_pe_battle(room)
            if pe_early is not None:
                pe_tag = (
                    getattr(pe_early, 'battle_tag', None) or room or ''
                ).lstrip('>').strip()
                if pe_tag and pe_tag != getattr(self, '_pe_battle_tag', ''):
                    prev = getattr(self, '_pe_battle_tag', '')
                    self._pe_battle_tag = pe_tag
                    if prev:
                        self.iap_battle = None
                        self._game_lines = []
                        self._pending_lines = []
                        self._recently_flushed = Counter()
                        self._ready_to_check = False
                        self._last_turn_log = -1

        for parts in split_messages[1:]:
            if not parts:
                continue
            line = '|'.join(parts)
            if not line.startswith('|'):
                line = '|' + line
            if len(self.protocol_log) < 400:
                self.protocol_log.append(line)
            elif len(self.protocol_log) == 400:
                self.protocol_log.append('# protocol_log truncated')

            if len(parts) > 2 and parts[1] == 'player':
                pid = parts[2].strip()
                nick = parts[3].strip() if len(parts) > 3 else ''
                if nick and nick == self.username and pid in ('p1', 'p2'):
                    old_role = self._our_role
                    self._our_role = pid
                    self._role_confirmed = True
                    if (
                        self.iap_battle is not None
                        and old_role != pid
                        and self._game_lines
                    ):
                        self._rebuild_iap_from_game_lines(room)
                    elif self.iap_battle is None and self._pending_lines:
                        # |start| llegó antes que |player|: crear espejo y vaciar buffer.
                        self._ensure_iap(room)
                    else:
                        self._sync_role_ids()

            action = parts[1].strip() if len(parts) > 1 else ''

            # Nueva partida del BO3: reiniciar espejo IAP en |start| (no en cada
            # |init| suelto: vaciar sin bootstrap deja el espejo a medias).
            if is_battle_room and action == 'start':
                self.iap_battle = None
                self._ready_to_check = False
                self._last_turn_log = -1
                self._game_lines = []
                self._pending_lines = []
                self._recently_flushed = Counter()
                self._pe_battle_tag = (room or '').lstrip('>').strip()
                self._ensure_iap(room)

            # Contador de flush solo cubre el re-envío inmediato post-bootstrap.
            # Si sobra (línea idéntica no reenviada), envenena turnos futuros
            # (mismo |-unboost|…|spa|1| cada turno → pe spa siempre -1 vs iap).
            if is_battle_room and action in ('turn', 'request') and self._recently_flushed:
                self._recently_flushed = Counter()

            # No alimentar IAP con mensajes de la sala padre game-bestof*.
            if not is_battle_room:
                continue

            if self.iap_battle is None:
                self._ensure_iap(room)
            if self.iap_battle is None:
                # Sin rol p1/p2 aún: bufferizar para no aplicar |switch| al bando malo.
                if action not in ('player', 'start'):
                    self._pending_lines.append(line)
                continue

            prev_iap_uid = ''
            if self.iap_battle is not None:
                prev_iap_uid = str(
                    getattr(getattr(self.iap_battle, 'user', None), 'id', '') or ''
                ).strip().lower()
            # Pending del bootstrap ya se aplicó en _flush_pending_lines; esas
            # líneas no vuelven por el socket (eran batches previos). No usar
            # Counter de skip: leftovers envenenaban |-unboost|/|-fieldstart|
            # idénticos en turnos posteriores.
            try:
                fed = feed_line(self.iap_battle, line)
                if not line.startswith('#'):
                    self._game_lines.append(line)
            except Exception as exc:
                self.state_report.feed_errors += 1
                # Conservar la línea para rebuild aunque el handler falle
                # (p.ej. |-fieldstart| Grassy Terrain).
                if not line.startswith('#'):
                    self._game_lines.append(line)
                self.state_report.add(
                    StateMismatch(
                        battle_tag=room,
                        turn=int(getattr(self.iap_battle, 'turn', 0) or 0),
                        field='feed',
                        expected='ok',
                        got=repr(exc),
                        detail=line[:160],
                    )
                )
                fed = None
            # |request| trae side.id: si el rol p1/p2 estaba mal (o el espejo
            # acababa de flippear bandos), reconstruir desde el log.
            if (fed == 'request' or action == 'request') and self.iap_battle is not None:
                req_role = str(getattr(self.iap_battle.user, 'id', '') or '').strip().lower()
                flipped = bool(getattr(self.iap_battle, '_request_side_flipped', False))
                if flipped:
                    try:
                        delattr(self.iap_battle, '_request_side_flipped')
                    except Exception:
                        self.iap_battle._request_side_flipped = False
                need_rebuild = False
                if req_role in ('p1', 'p2'):
                    if req_role != self._our_role:
                        need_rebuild = True
                    elif (
                        prev_iap_uid in ('p1', 'p2')
                        and prev_iap_uid != req_role
                    ):
                        need_rebuild = True
                    elif flipped:
                        need_rebuild = True
                    if need_rebuild:
                        self._our_role = req_role
                        self._role_confirmed = True
                        if self._game_lines:
                            self._rebuild_iap_from_game_lines(room)
            if action == 'switch' or fed == 'switch':
                self._ready_to_check = True
            key = fed or action
            if key in _SYNC_ACTIONS:
                pending_sync = True
                try:
                    turn_n = int(getattr(self.iap_battle, 'turn', 0) or 0)
                except Exception:
                    turn_n = 0
                if turn_n > 0 and turn_n != getattr(self, '_last_turn_log', -1):
                    self._last_turn_log = turn_n
                    g = len(getattr(self, 'series_games', []) or []) + 1
                    chat_print(f'  g{g}:t{turn_n}')
            if key in _INFER_ACTIONS:
                pending_infer = True

        try:
            await super()._handle_battle_message(split_messages)
        except KeyError as exc:
            # NUNCA tragar errores en sala padre game-bestof*: si se pierde |win|,
            # la cola poke-env no hace task_done → hang / short_bo3 en cascada.
            if not is_battle_room:
                raise
            if len(self.protocol_log) < 420:
                self.protocol_log.append(f'# poke-env KeyError skipped: {exc!r}')
            return
        except Exception as exc:
            name = type(exc).__name__
            msg = str(exc).lower()
            if name in (
                'ConnectionClosedOK', 'ConnectionClosedError', 'ConnectionClosed',
            ) or 'close' in msg:
                return
            if not is_battle_room:
                raise
            if len(self.protocol_log) < 420:
                self.protocol_log.append(f'# poke-env handler skipped: {exc!r}')
            return

        if not is_battle_room:
            return

        pe = self._current_pe_battle(room)
        if pe is not None:
            self._pe_battle = pe
            pe_tag = (getattr(pe, 'battle_tag', None) or room or '').lstrip('>').strip()
            # Nueva hija battle-* del BO3: no reutilizar espejo del juego anterior
            # (síntoma: pe.turn=6 iap.turn=1 + fields/species fantasma).
            if pe_tag and pe_tag != getattr(self, '_pe_battle_tag', ''):
                prev = getattr(self, '_pe_battle_tag', '')
                self._pe_battle_tag = pe_tag
                self._reset_reward_acc(pe_tag)
                if prev and self.iap_battle is not None:
                    self.iap_battle = None
                    self._game_lines = []
                    self._pending_lines = []
                    self._recently_flushed = Counter()
                    self._ready_to_check = False
                    self._last_turn_log = -1
                    self._ensure_iap(room)
            pe_role = getattr(pe, 'player_role', None)
            if pe_role in ('p1', 'p2') and pe_role != self._our_role:
                self._our_role = pe_role
                self._role_confirmed = True
                if self._game_lines or self._pending_lines:
                    self._rebuild_iap_from_game_lines(room)
                else:
                    self._ensure_iap(room)
                    self._flush_pending_lines()

        self._sync_role_ids()

        # Ancla campo/boosts a PE (anti-péndulo sync E2E). Tras rebuild/feed.
        if self.iap_battle is not None and pe is not None:
            try:
                from showdown.inference_sim.battle_state_check import (
                    mirror_pe_field_and_boosts_into_iap,
                )
                mirror_pe_field_and_boosts_into_iap(self.iap_battle, pe)
            except Exception:
                pass

        if (
            self._ready_to_check
            and self.iap_battle is not None
            and pe is not None
            and not getattr(pe, 'finished', False)
        ):
            if pending_sync:
                self._contrast(room, pe)
            if pending_infer and self.soundness_report is not None:
                self._check_inference(room)

        if pe is not None:
            self._observe_reward(pe)
        self._note_finished_game(room, pe)

    def _reset_reward_acc(self, tag: str = '') -> None:
        from showdown.inference_sim.reward_telemetry import BattleRewardAccumulator

        self._reward_acc = BattleRewardAccumulator()
        self._reward_acc.reset(tag=tag)

    def _observe_reward(self, pe: AbstractBattle) -> None:
        try:
            if self._reward_acc is None:
                tag = str(getattr(pe, 'battle_tag', '') or '')
                self._reset_reward_acc(tag)
            assert self._reward_acc is not None
            self._reward_acc.observe(pe)
        except Exception:
            pass

    def _note_finished_game(self, room: str, pe: Optional[AbstractBattle]) -> None:
        """Registra gN:tT W/L al cerrar cada partida del BO3."""
        if pe is None or not getattr(pe, 'finished', False):
            return
        tag = (getattr(pe, 'battle_tag', None) or room or '').lstrip('>').strip()
        if not tag or tag in self._logged_game_tags:
            return
        # Solo batallas hijas; la sala padre es game-bestof*
        if not tag.startswith('battle-'):
            return
        # BO3 ya decidido: no registrar g4/g5 fantasma ni rewards extra.
        try:
            from showdown.inference_sim.bo3_runtime import bo3_series_decided
            if bo3_series_decided(list(getattr(self, 'series_games', None) or [])):
                return
        except Exception:
            pass
        self._logged_game_tags.add(tag)
        turns = int(getattr(pe, 'turn', 0) or 0)
        won = bool(getattr(pe, 'won', False))
        self.series_games.append((turns, won))
        try:
            if self._reward_acc is None:
                self._reset_reward_acc(tag)
            assert self._reward_acc is not None
            summary = self._reward_acc.finalize(pe)
            if not hasattr(self, 'series_rewards') or self.series_rewards is None:
                self.series_rewards = []
            self.series_rewards.append(summary)
            # Batch-wide list (survives reset_for_next_battle series clear)
            if not hasattr(self, 'all_rewards') or self.all_rewards is None:
                self.all_rewards = []
            self.all_rewards.append(summary)
        except Exception:
            pass
        try:
            flush = getattr(self, 'flush_battle_outcome', None)
            if callable(flush):
                flush(won)
        except Exception:
            pass
        self._reward_acc = None
        g = len(self.series_games)
        chat_print(f'  g{g}:t{turns}{"W" if won else "L"}')

    def series_games_compact(self) -> str:
        if not self.series_games:
            return '-'
        rewards = list(getattr(self, 'series_rewards', None) or [])
        parts = []
        for i, (turns, won) in enumerate(self.series_games, start=1):
            base = f'g{i}:t{turns}{"W" if won else "L"}'
            if i - 1 < len(rewards):
                r = rewards[i - 1]
                base += f' c2={r.c2_return:+.2f}'
            parts.append(base)
        return ' '.join(parts)

    def _current_pe_battle(self, room: str) -> Optional[AbstractBattle]:
        battles = getattr(self, 'battles', None) or {}
        if not battles:
            return None
        tag = (room or '').lstrip('>').strip()
        if tag and tag in battles:
            return battles[tag]
        for key, bat in battles.items():
            k = str(key).lstrip('>')
            if tag and (k == tag or tag.endswith(k) or k.endswith(tag)):
                return bat
        for bat in battles.values():
            if not getattr(bat, 'finished', False):
                return bat
        return None

    def _ensure_iap(self, room: str) -> None:
        if self.iap_battle is not None:
            return
        pe = self._current_pe_battle(room) or self._pe_battle
        pe_role = getattr(pe, 'player_role', None) if pe is not None else None
        if pe_role in ('p1', 'p2'):
            self._our_role = pe_role
            self._role_confirmed = True
        if not self._role_confirmed or self._our_role not in ('p1', 'p2'):
            return
        reset_sp_limits()
        ordered = self._preview_ordered_team()
        self.iap_battle = bootstrap_battle(ordered, self.opp_team)
        import os as _os
        mode = self.effective_sp_info_mode()
        if _os.environ.get('PS_ORACLE_SP_EXPECTIMAX') == '1' and hasattr(self, 'set_opp_ots_sheet'):
            mode = 'oracle'  # Diagnóstico: SP verdaderos SOLO para el jugador expectimax.
        # Primero la exclusión leave-one-out: el modo 'meta' la usa al fijar los stats.
        apply_prior_leave_one_out(self.iap_battle, self.opp_team)
        apply_sp_info_mode(self.iap_battle, mode, lambda: self.opp_team)
        self._sync_role_ids()
        self._bootstrapped = True
        if len(self.protocol_log) < 420:
            self.protocol_log.append(
                f'# iap bootstrap room={room} role={self._our_role} '
                f'preview={getattr(self, "last_preview_order", "")}'
            )
        self._flush_pending_lines()

    def _flush_pending_lines(self) -> None:
        if self.iap_battle is None or not self._pending_lines:
            return
        pending = list(self._pending_lines)
        self._pending_lines = []
        self._recently_flushed = Counter()
        for line in pending:
            try:
                feed_line(self.iap_battle, line)
                if not line.startswith('#'):
                    self._game_lines.append(line)
            except Exception as exc:
                self.state_report.feed_errors += 1
                if len(self.protocol_log) < 420:
                    self.protocol_log.append(f'# pending feed error: {exc!r}')

    def _rebuild_iap_from_game_lines(self, room: str) -> None:
        """Reconstruye el espejo IAP con el rol correcto y re-aplica el game."""
        lines = [ln for ln in self._game_lines if not ln.startswith('#')]
        pending = list(self._pending_lines)
        self.iap_battle = None
        self._bootstrapped = False
        self._game_lines = []
        self._pending_lines = []
        self._recently_flushed = Counter()
        self._ready_to_check = False
        self._ensure_iap(room)
        if self.iap_battle is None:
            self._pending_lines = lines + pending
            return
        for line in lines + pending:
            try:
                fed = feed_line(self.iap_battle, line)
                self._game_lines.append(line)
                if fed == 'switch' or '|switch|' in line or line.startswith('|switch|'):
                    self._ready_to_check = True
            except Exception as exc:
                self.state_report.feed_errors += 1
                if len(self.protocol_log) < 420:
                    self.protocol_log.append(f'# replay feed error: {exc!r}')
        if len(self.protocol_log) < 420:
            self.protocol_log.append(
                f'# iap rebuild room={room} role={self._our_role} lines={len(self._game_lines)}'
            )

    def _sync_role_ids(self) -> None:
        if self.iap_battle is None:
            return
        self.iap_battle.user.id = self._our_role
        self.iap_battle.opponent.id = 'p2' if self._our_role == 'p1' else 'p1'

    def _contrast(self, room: str, pe_battle: AbstractBattle) -> None:
        if not isinstance(pe_battle, DoubleBattle):
            return
        try:
            pe_turn = int(getattr(pe_battle, 'turn', 0) or 0)
            iap_turn = int(getattr(self.iap_battle, 'turn', 0) or 0) if self.iap_battle else 0
            # Espejo de otra partida / rebuild a medias: rehacer desde el log.
            if (
                pe_turn >= 2
                and iap_turn >= 1
                and abs(pe_turn - iap_turn) > 1
                and self._game_lines
            ):
                self._rebuild_iap_from_game_lines(room)
                self._sync_role_ids()
            elif self._severe_species_desync(pe_battle) and self._game_lines:
                self._rebuild_iap_from_game_lines(room)
                self._sync_role_ids()
            try:
                from showdown.inference_sim.battle_state_check import (
                    mirror_pe_field_and_boosts_into_iap,
                )
                mirror_pe_field_and_boosts_into_iap(self.iap_battle, pe_battle)
            except Exception:
                pass
            found = contrast_battle(self.iap_battle, pe_battle, battle_tag=room)
            record_contrasts(self.state_report, found)
        except Exception as exc:
            self.state_report.feed_errors += 1
            if len(self.protocol_log) < 420:
                self.protocol_log.append(f'# contrast error: {exc!r}')

    def _severe_species_desync(self, pe_battle: AbstractBattle) -> bool:
        """True si our/foe vivos no coinciden en especies (no solo sets disjuntos)."""
        if self.iap_battle is None:
            return False
        try:
            from showdown.inference_sim.battle_state_check import (
                _actives_iap,
                _actives_pe,
                _canon,
                _species_iap,
                _species_pe,
            )

            def _alive_sets(pe_mons, iap_mons):
                pe_set = {
                    _canon(_species_pe(m))
                    for m in pe_mons
                    if m is not None and not getattr(m, 'fainted', False) and _species_pe(m)
                }
                iap_set = {
                    _canon(_species_iap(m))
                    for m in iap_mons
                    if m is not None
                    and not getattr(m, 'is_fainted', False)
                    and _species_iap(m)
                }
                return pe_set, iap_set

            pe_ours, pe_foes = _actives_pe(pe_battle)
            iap_ours, iap_foes = _actives_iap(self.iap_battle)
            for pe_set, iap_set in (
                _alive_sets(pe_ours, iap_ours),
                _alive_sets(pe_foes, iap_foes),
            ):
                if not pe_set or not iap_set:
                    continue
                # Cualquier especie de PE ausente en IAP (o al revés) = desync.
                if pe_set != iap_set:
                    return True
            return False
        except Exception:
            return False

    def _severe_our_species_desync(self, pe_battle: AbstractBattle) -> bool:
        """Compat: alias de desync our-side."""
        return self._severe_species_desync(pe_battle)

    def _check_inference(self, room: str) -> None:
        if self.soundness_report is None or self.iap_battle is None:
            return
        try:
            before = self.soundness_report.failure_count
            check_soundness(
                self.iap_battle,
                self.opp_team,
                battle_tag=room,
                recent_lines=self.protocol_log,
                report=self.soundness_report,
            )
            turn_n = int(getattr(self.iap_battle, 'turn', 0) or 0)
            snaps = snapshot_beliefs(
                self.iap_battle,
                self.opp_team,
                turn=turn_n,
                event='turn',
            )
            for sid, snap in snaps.items():
                hist = self.soundness_report.timelines.get(sid) or []
                if hist:
                    prev = hist[-1]
                    for stat, rng in (snap.get('ranges') or {}).items():
                        prev_n = (prev.get('ranges') or {}).get(stat, {}).get('n')
                        cur_n = rng.get('n')
                        if prev_n and cur_n and cur_n < prev_n:
                            self.soundness_report.narrowing_events += 1
            record_timeline(self.soundness_report, snaps)
            _ = before
        except Exception as exc:
            self.soundness_report.battle_errors += 1
            if len(self.protocol_log) < 420:
                self.protocol_log.append(f'# soundness error: {exc!r}')


class ValidatedGreedyPlayer(ValidatedBattleMixin, GreedyDamagePlayer):
    """Greedy-Solo + espejo IAP / sync / OTS. Sin inferencia; los 6 stats rivales al reparto
    más frecuente del prior meta leave-one-out (opción C, spec v1.8)."""

    default_sp_info_mode = 'meta'


class ValidatedGreedyJointPlayer(ValidatedBattleMixin, GreedyJointPlayer):
    """Greedy-Joint + espejo IAP / sync / OTS. Sin inferencia; los 6 stats rivales al reparto
    más frecuente del prior meta leave-one-out (opción C, spec v1.8)."""

    default_sp_info_mode = 'meta'


class ValidatedExpectimaxBayesianPlayer(ValidatedBattleMixin, ExpectimaxBayesianPlayer):
    """Expectimax-Bayesian + espejo IAP / sync / OTS. Inferencia de SP apagada por defecto
    (spec v1.8): juegos idénticos con o sin inferencia y la mitad de tiempo."""

    default_sp_info_mode = 'none'


def _ddqn_player_classes():
    from showdown.rl.ddqn.player import DDQNPlayer, make_validated_ddqn_player_class
    return DDQNPlayer, make_validated_ddqn_player_class()


def _ppo_player_classes():
    from showdown.rl.ppo.player import PPOPlayer, make_validated_ppo_player_class
    return PPOPlayer, make_validated_ppo_player_class()


def _mcts_puct_player_classes():
    from showdown.rl.mcts_puct.player import (
        MCTSPuctPlayer,
        make_validated_mcts_puct_player_class,
    )
    return MCTSPuctPlayer, make_validated_mcts_puct_player_class()


def _mcts_puct_nash_player_classes():
    from showdown.rl.mcts_puct_nash.player import (
        MCTSPuctNashPlayer,
        make_validated_mcts_puct_nash_player_class,
    )
    return MCTSPuctNashPlayer, make_validated_mcts_puct_nash_player_class()


def _qd_ppo_player_classes():
    from showdown.rl.qd_ppo.player import (
        QDPPOPlayer,
        make_validated_qd_ppo_player_class,
    )
    return QDPPOPlayer, make_validated_qd_ppo_player_class()


def _qd_pga_player_classes():
    from showdown.rl.qd_pga.player import (
        QDPGAPlayer,
        make_validated_qd_pga_player_class,
    )
    return QDPGAPlayer, make_validated_qd_pga_player_class()


def _qd_ppga_player_classes():
    from showdown.rl.qd_ppga.player import (
        QDPPGAPlayer,
        make_validated_qd_ppga_player_class,
    )
    return QDPPGAPlayer, make_validated_qd_ppga_player_class()


def validated_player_class(kind: str) -> Type[Player]:
    """Player A del robusto: siempre validated (sync + OTS)."""
    key = str(kind or 'greedy_solo').strip().lower().replace('-', '_')
    if key == 'greedy_solo':
        return ValidatedGreedyPlayer
    if key == 'greedy_joint':
        return ValidatedGreedyJointPlayer
    if key == 'expectimax_bayesian':
        return ValidatedExpectimaxBayesianPlayer
    if key == 'ddqn':
        _, ValidatedDDQNPlayer = _ddqn_player_classes()
        return ValidatedDDQNPlayer
    if key == 'ppo':
        _, ValidatedPPOPlayer = _ppo_player_classes()
        return ValidatedPPOPlayer
    if key == 'mcts_puct':
        _, ValidatedMCTSPuctPlayer = _mcts_puct_player_classes()
        return ValidatedMCTSPuctPlayer
    if key == 'mcts_puct_nash':
        _, ValidatedMCTSPuctNashPlayer = _mcts_puct_nash_player_classes()
        return ValidatedMCTSPuctNashPlayer
    if key == 'qd_ppo':
        _, ValidatedQDPPOPlayer = _qd_ppo_player_classes()
        return ValidatedQDPPOPlayer
    if key == 'qd_pga':
        _, ValidatedQDPGAPlayer = _qd_pga_player_classes()
        return ValidatedQDPGAPlayer
    if key == 'qd_ppga':
        _, ValidatedQDPPGAPlayer = _qd_ppga_player_classes()
        return ValidatedQDPPGAPlayer
    raise ValueError(
        f'player-a inválido: {kind!r}. Opciones: {", ".join(PLAYER_A_CHOICES)}'
    )


def opponent_player_class(kind: str) -> Type[Player]:
    """Player B: sin wrapper validated (puede ser random o greedy)."""
    from poke_env.player import RandomPlayer

    key = str(kind or 'random').strip().lower().replace('-', '_')
    if key == 'random':
        return RandomPlayer
    if key == 'greedy_solo':
        return GreedyDamagePlayer
    if key == 'greedy_joint':
        return GreedyJointPlayer
    if key == 'expectimax_bayesian':
        return ExpectimaxBayesianPlayer
    if key == 'ddqn':
        DDQNPlayer, _ = _ddqn_player_classes()
        return DDQNPlayer
    if key == 'ppo':
        PPOPlayer, _ = _ppo_player_classes()
        return PPOPlayer
    if key == 'mcts_puct':
        MCTSPuctPlayer, _ = _mcts_puct_player_classes()
        return MCTSPuctPlayer
    if key == 'mcts_puct_nash':
        MCTSPuctNashPlayer, _ = _mcts_puct_nash_player_classes()
        return MCTSPuctNashPlayer
    if key == 'qd_ppo':
        QDPPOPlayer, _ = _qd_ppo_player_classes()
        return QDPPOPlayer
    if key == 'qd_pga':
        QDPGAPlayer, _ = _qd_pga_player_classes()
        return QDPGAPlayer
    if key == 'qd_ppga':
        QDPPGAPlayer, _ = _qd_ppga_player_classes()
        return QDPPGAPlayer
    raise ValueError(
        f'player-b inválido: {kind!r}. Opciones: {", ".join(PLAYER_B_CHOICES)}'
    )


def make_opponent_player(
    kind: str,
    *,
    team: TeamMeta,
    account_configuration: AccountConfiguration,
    battle_format: str,
    server_configuration=LocalhostServerConfiguration,
    preview_checkpoint: Optional[str] = None,
    preview_kind: Optional[str] = None,
    checkpoint: Optional[str] = None,
) -> Player:
    cls = opponent_player_class(kind)
    kwargs = dict(
        account_configuration=account_configuration,
        battle_format=battle_format,
        team=to_showdown_export(team),
        server_configuration=server_configuration,
        accept_open_team_sheet=True,
        max_concurrent_battles=1,
        log_level=_player_log_level(),
    )
    # Family combat players accept frozen preview + optional combat ckpt.
    key = str(kind or '').strip().lower().replace('-', '_')
    if key in {
        'ddqn', 'ppo', 'qd_ppo', 'qd_pga', 'qd_ppga',
        'mcts_puct', 'mcts_puct_nash',
    }:
        if preview_checkpoint is not None:
            kwargs['preview_checkpoint'] = preview_checkpoint
        if preview_kind is not None:
            kwargs['preview_kind'] = preview_kind
        if checkpoint is not None:
            kwargs['checkpoint'] = checkpoint
    return cls(**kwargs)
