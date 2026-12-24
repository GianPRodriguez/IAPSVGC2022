"""poke-env MCTS+PUCT player + Validated factory."""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
from poke_env.battle import AbstractBattle, DoubleBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder, DefaultBattleOrder

from showdown.rl.action_space import decode_joint_action
from showdown.rl.family_preview_mixin import FamilyPreviewMixin
from showdown.rl.mcts_puct.agent import MCTSPuctAgent, MCTSPuctConfig
from showdown.rl.pe_adapter import (
    joint_order_from_spec_actions,
    legal_joint_mask as pe_legal_joint_mask,
    snapshot_from_battle,
)

_LOG = logging.getLogger(__name__)


# Memo del preview por búsqueda (por proceso): la búsqueda es determinista dado (equipos, config),
# así que en un BO3 las partidas 2 y 3 reutilizan la formación de la 1 (≈ 1/3 del costo y sin
# diferencias por el deadline). Solo se guardan resultados sin fallback.
_PREVIEW_MEMO: dict = {}
_PREVIEW_MEMO_MAX = 512


def _preview_key(ours, foes, cfg, brought=None) -> tuple:
    def mk(m):
        return (m.species, tuple(m.types), m.ability, m.item, tuple(m.moves),
                tuple(sorted((m.stats or {}).items())) if isinstance(getattr(m, 'stats', None), dict) else ())
    from showdown.rl.mcts_puct import arch_ext as _X
    return (tuple(mk(m) for m in ours), tuple(mk(m) for m in foes), cfg.decision, cfg.phase, cfg.seed,
            cfg.our_combos, cfg.foe_combos, cfg.n_rollouts, cfg.turns, _X.arch_on(), tuple(brought or ()))


def _series_key(battle) -> tuple:
    foe = tuple(sorted(str(getattr(m, 'species', '')) for m in (getattr(battle, 'opponent_team', None) or {}).values()))
    return (str(getattr(battle, 'opponent_username', '') or ''), foe)


def series_update(player, battle) -> None:
    """S (protocolo §4.19): qué trajo el rival y qué movimientos usó en esta partida (se acumula en la serie)."""
    from showdown.rl.mcts_puct import arch_ext as _X
    if not _X.series_on():
        return
    mem = getattr(player, '_series_mem', None)
    if mem is None:
        mem = player._series_mem = {}
    ent = mem.setdefault(_series_key(battle), {'brought': [], 'moves': {}})
    for mon in (getattr(battle, 'opponent_active_pokemon', None) or []):
        if mon is not None:
            sp = str(getattr(mon, 'species', ''))
            if sp and sp not in ent['brought'] and len(ent['brought']) < 4:
                ent['brought'].append(sp)
    for mon in (getattr(battle, 'opponent_team', None) or {}).values():
        used = {_X._id(mid) for mid, mv in (getattr(mon, 'moves', None) or {}).items()
                if getattr(mv, 'current_pp', 1) < getattr(mv, 'max_pp', 1)}
        if used:
            ent['moves'].setdefault(_X._id(getattr(mon, 'species', '')), set()).update(used)


def series_moves(player, battle):
    from showdown.rl.mcts_puct import arch_ext as _X
    if not _X.series_on():
        return None
    ent = (getattr(player, '_series_mem', None) or {}).get(_series_key(battle))
    return ent['moves'] if ent else None


def series_brought(player, battle):
    """Los 4 que el rival trajo en partidas anteriores de la serie (None en la partida 1)."""
    from showdown.rl.mcts_puct import arch_ext as _X
    if not _X.series_on():
        return None
    mem = getattr(player, '_series_mem', None)
    if mem is None:
        mem = player._series_mem = {}
    key = _series_key(battle)
    if not (getattr(player, 'series_games', None) or []):
        mem.pop(key, None)            # partida 1 de una serie: memoria nueva
        return None
    ent = mem.get(key)
    return list(ent['brought']) if ent and len(ent['brought']) == 4 else None


def act_with_series(player, battle, fn):
    """Corre ``fn()`` con los defaults del player (G 8 / H 2.3) y los movimientos que el rival usó en la serie
    visibles para el puntaje S3."""
    from showdown.rl.mcts_puct import arch_ext as _X
    return _X.with_defaults(player, lambda: _act_with_series(player, battle, fn))


def _act_with_series(player, battle, fn):
    from showdown.rl.mcts_puct import arch_ext as _X
    series_update(player, battle)
    mv = series_moves(player, battle)
    if not mv:
        return fn()
    tok = _X.SERIES_MOVES.set(mv)
    try:
        return fn()
    finally:
        _X.SERIES_MOVES.reset(tok)


def _record_anomaly(kind: str, battle, detail: str = '') -> None:
    """Una línea por excepción/fallback en ``MCTS_STATS_FILE`` (si está definida).

    Los avisos de logging salen de los subprocesos de run_robust_e2e y pueden perderse;
    el archivo permite a la cola del servidor contarlos de forma fiable.
    """
    path = os.environ.get('MCTS_STATS_FILE', '').strip()
    if not path:
        return
    try:
        tag = str(getattr(battle, 'battle_tag', '?'))
        turn = int(getattr(battle, 'turn', 0) or 0)
        with open(path, 'a', encoding='utf-8') as fh:
            fh.write(f'{kind}\t{tag}\t{turn}\t{detail}\n')
    except Exception:
        pass


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


class MCTSPuctPlayer(FamilyPreviewMixin, Player):
    """Preview por búsqueda (``mean``) + MCTS+PUCT joint policy.

    Preview por defecto: **búsqueda** con S3 (``search_preview``, decisión ``mean``), confirmada
    el 22-11-2026 (protocolo §5.5): +4,1 pts sobre el greedy contra joint y +4,1 contra
    expectimax (C9+C10, McNemar con Holm). ``MCTS_PREVIEW=greedy`` vuelve al preview greedy
    (tipado + BST, el de solo/joint/expectimax; default hasta el 22-11-2026).
    ``team_preview_nash`` nunca se entrenó (solo un checkpoint de smoke con etiquetas
    mock), así que la familia caía al orden fijo ``/team 1234`` (−4 pts medidos).
    ``MCTS_PREVIEW=nash`` vuelve al preview de familia (requiere checkpoint;
    ``MCTS_PREVIEW_CKPT`` elige cuál). Si el checkpoint no carga y se cae al orden fijo,
    se registra la anomalía ``preview_fallback`` (antes pasaba en silencio).

    Env: ``MCTS_SIMS`` (presupuesto), ``MCTS_SEED``, ``MCTS_PUCT_VERSION`` (5 por
    defecto = S3 fase 3c, confirmada; 6 = 3d; 4 = 3b; 3 = S3 fase 3a; 2 = S2 open-loop; 1 = búsqueda
    original). Contadores (``mcts_stats``): decisiones,
    excepciones (→ orden por defecto) y fallbacks del adaptador (→ orden al azar);
    antes eran silenciosos.
    """

    _combat_family_id = 'mcts_puct'

    # G 8 (protocolo §5.20): memoria de serie BO3 por defecto; MCTS_SERIES=0 vuelve a G 5.2.
    ext_defaults = {'series': True}

    def __init__(
        self,
        *args,
        n_sims: Optional[int] = None,
        seed: int = 0,
        preview_checkpoint: Optional[str] = None,
        preview_kind: Optional[str] = None,
        **kwargs,
    ):
        kwargs.setdefault('accept_open_team_sheet', True)
        super().__init__(*args, **kwargs)
        sims = n_sims if n_sims is not None else _env_int('MCTS_SIMS', 200)
        self.agent = MCTSPuctAgent(
            MCTSPuctConfig(
                n_sims=int(sims),
                seed=_env_int('MCTS_SEED', seed),
                version=_env_int('MCTS_PUCT_VERSION', 5),
            )
        )
        self.last_joint = 0
        from showdown.rl.mcts_puct import net_guide as _NG
        self.net_guide = _NG.NetGuide(_NG.net_path()) if _NG.net_path() else None   # §4.64
        self.mcts_stats = {
            'decisions': 0, 'exceptions': 0, 'adapter_fallbacks': 0,
            'trivial': 0, 'search_sec': 0.0,
            'calc_requests': 0, 'calc_missing': 0, 'calc_errors': 0, 'calc_sec': 0.0,
            'foe_no_moves': 0,
        }
        self.init_family_preview(
            preview_checkpoint=preview_checkpoint or os.environ.get('MCTS_PREVIEW_CKPT') or None,
            preview_kind=preview_kind,
        )

    def teampreview(self, battle) -> str:
        mode = (os.environ.get('MCTS_PREVIEW') or 'search').strip().lower()
        if mode == 'nash':
            out = FamilyPreviewMixin.teampreview(self, battle)
            fp = getattr(self, '_frozen_preview', None)
            if fp is not None and not fp.available:
                _record_anomaly('preview_fallback', battle, str(getattr(fp, '_load_error', '')))
            return out
        if mode == 'search':
            # La búsqueda tarda ~7 s (más bajo carga). Síncrona bloqueaba el bucle asyncio y las
            # conexiones nuevas de otros jugadores del proceso caían por ``open_timeout`` (10 s) de
            # poke-env (servidor, 21-11-2026). poke-env espera la corrutina; la calculadora usa lock.
            return self._search_preview_async(battle)
        from showdown.battle_bots.greedy_solo.pokeenv_player import GreedyDamagePlayer
        return GreedyDamagePlayer.teampreview(self, battle)

    async def _search_preview_async(self, battle) -> str:
        """``_search_preview`` en un hilo, sin bloquear el bucle de eventos de poke-env."""
        import asyncio
        return await asyncio.to_thread(self._search_preview, battle)

    def _search_preview(self, battle) -> str:
        """Preview por búsqueda con S3 (``search_preview``), con los defaults del player (G 8 / H 2.3)."""
        from showdown.rl.mcts_puct import arch_ext as _X
        return _X.with_defaults(self, lambda: self._search_preview_inner(battle))

    def _search_preview_inner(self, battle) -> str:
        """Preview por búsqueda con S3 (``search_preview``); cae al greedy si falla."""
        from showdown.battle_bots.greedy_solo.pokeenv_player import GreedyDamagePlayer
        from showdown.rl.mcts_puct.search_preview import SearchPreviewConfig, choose_formation
        from showdown.rl.pe_adapter import mon_from_pe
        try:
            our_src = list(getattr(battle, 'teampreview_team', None) or list(battle.team.values()))
            # Rival: poke-env vuelca la hoja abierta (``showteam``: movimientos, ítem, habilidad) en
            # ``opponent_team``; ``teampreview_opponent_team`` solo trae la especie (sin movimientos la
            # búsqueda no simula nada). Igual que ``frozen_preview.obs_bundle_from_pokeenv_battle``.
            foe_ots = list((getattr(battle, 'opponent_team', None) or {}).values())
            foe_src = foe_ots or list(getattr(battle, 'teampreview_opponent_team', None) or [])
            ours = [mon_from_pe(m, is_active=False, own=True) for m in our_src]
            foes = [mon_from_pe(m, is_active=False, own=False) for m in foe_src]
            ver = int(self.agent.cfg.version)
            cfg = SearchPreviewConfig(
                decision=os.environ.get('MCTS_PREVIEW_DECISION', 'mean').strip().lower(),
                phase=os.environ.get('MCTS_PREVIEW_PHASE', {7: '3e', 6: '3d', 5: '3c', 4: '3b'}.get(ver, '3c')),
                seed=int(self.agent.cfg.seed),
                deadline_sec=float(os.environ.get('MCTS_PREVIEW_DEADLINE', '90') or 90),  # confirmado con 90 s
            )
            beliefs = getattr(getattr(self, 'iap_battle', None), 'stat_beliefs', None)
            brought = series_brought(self, battle)
            key = _preview_key(ours, foes, cfg, brought)
            hit = _PREVIEW_MEMO.get(key)
            if hit is not None:
                order = list(hit)
                self.mcts_stats['preview_memo_hits'] = self.mcts_stats.get('preview_memo_hits', 0) + 1
            else:
                extra = {'foe_brought': brought} if brought else {}   # sin serie: llamada idéntica a G 5.2
                order, info = choose_formation(ours, foes, cfg, stat_beliefs=beliefs, **extra)
                self.mcts_stats['preview_sec'] = self.mcts_stats.get('preview_sec', 0.0) + info.elapsed_sec
                if info.fallback:
                    _record_anomaly('preview_search_fallback', battle, info.fallback)
                else:
                    if len(_PREVIEW_MEMO) >= _PREVIEW_MEMO_MAX:
                        _PREVIEW_MEMO.clear()
                    _PREVIEW_MEMO[key] = tuple(order)
            if any(not m.moves for m in foes):
                _record_anomaly('preview_foe_no_moves', battle, str(sum(1 for m in foes if not m.moves)))
            selected = set(order)
            for i, mon in enumerate(getattr(battle, 'teampreview_team', None) or [], start=1):
                try:
                    mon._selected_in_teampreview = i in selected  # requisito de poke-env
                except Exception:
                    pass
            self.last_preview_order = ''.join(str(int(i)) for i in order)
            return f'/team {self.last_preview_order}'
        except Exception as exc:
            _record_anomaly('preview_search_fallback', battle, repr(exc)[:160])
            return GreedyDamagePlayer.teampreview(self, battle)

    def _root_joints(self, battle):
        try:
            mask = pe_legal_joint_mask(battle)
            return [int(j) for j in np.flatnonzero(mask > 0.5)]
        except Exception:
            return None

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle)
        st = self.mcts_stats
        st['decisions'] += 1
        try:
            snap = snapshot_from_battle(battle)
            root = self._root_joints(battle) if int(self.agent.cfg.version) >= 2 else None
            beliefs = getattr(getattr(self, 'iap_battle', None), 'stat_beliefs', None)
            net = {}
            if self.net_guide is not None and root:
                try:
                    net = {'net_prior': (self.net_guide.prior(self, battle, root), self.net_guide.w)}
                    st['net_priors'] = st.get('net_priors', 0) + 1
                except Exception as exc:  # noqa: BLE001 - se anota y busca con el prior de siempre
                    _record_anomaly('net_prior', battle, repr(exc)[:200])
            joint = act_with_series(self, battle, lambda: self.agent.act(snap, root_joints=root, stat_beliefs=beliefs, **net))
            tel = self.agent.last_telemetry
            if tel is not None:
                st['search_sec'] += float(getattr(tel, 'elapsed_sec', 0.0) or 0.0)
                st['trivial'] += int(bool(getattr(tel, 'trivial', False)))
                st['calc_requests'] += int(getattr(tel, 'calc_requests', 0) or 0)
                st['calc_missing'] += int(getattr(tel, 'calc_missing', 0) or 0)
                st['calc_sec'] += float(getattr(tel, 'calc_sec', 0.0) or 0.0)
                st['foe_no_moves'] += int(getattr(tel, 'foe_no_moves', 0) or 0)
                if getattr(tel, 'calc_error', ''):
                    st['calc_errors'] += 1
                    _record_anomaly('calc_error', battle, str(tel.calc_error))
                if int(getattr(tel, 'calc_missing', 0) or 0) > 0:
                    _record_anomaly('calc_missing', battle,
                                    f'{tel.calc_missing}/{tel.calc_requests}')
                if int(getattr(tel, 'foe_no_moves', 0) or 0) > 0:
                    _record_anomaly('foe_no_moves', battle, str(tel.foe_no_moves))
            self.last_joint = int(joint)
            a1, a2 = decode_joint_action(joint)
            order, fb = joint_order_from_spec_actions(battle, (a1, a2))
            if fb:
                st['adapter_fallbacks'] += 1
                _record_anomaly('fallback', battle, f'{a1},{a2}')
                if st['adapter_fallbacks'] <= 3:
                    _LOG.warning('mcts_puct: orden ilegal %s en %s → jugada al azar',
                                 (a1, a2), getattr(battle, 'battle_tag', '?'))
            return order
        except Exception as exc:
            st['exceptions'] += 1
            _record_anomaly('exception', battle, repr(exc)[:200])
            if st['exceptions'] <= 3:
                _LOG.exception('mcts_puct: excepción en choose_move → orden por defecto')
            return DefaultBattleOrder()


def make_validated_mcts_puct_player_class():
    from showdown.inference_sim.validated_greedy_player import ValidatedBattleMixin

    class ValidatedMCTSPuctPlayer(ValidatedBattleMixin, MCTSPuctPlayer):
        """MCTS+PUCT + IAP mirror sync / OTS.

        Sin inferencia de SP por defecto (22-11-2026, diagnóstico §9.1): en partidas de G la
        inferencia estrechó 0 de 14 016 stats y ``meta`` da las mismas partidas (5070 series
        emparejadas: +0,02 pts, p = 1) con 14 % menos de tiempo. Los 6 stats del rival al reparto
        más frecuente del prior meta leave-one-out, como greedy_solo / greedy_joint.
        """

        default_sp_info_mode = 'meta'

    return ValidatedMCTSPuctPlayer
