"""GreedyJointPlayer: poke-env con búsqueda conjunta 1-ply (Greedy-Joint)."""
from __future__ import annotations

from showdown.battle_bots.helpers import enforce_single_mega

import json
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
from collections import Counter

from poke_env.battle import AbstractBattle, DoubleBattle, Move, Pokemon
from poke_env.player import Player
from poke_env.player.battle_order import (
    BattleOrder,
    DefaultBattleOrder,
    DoubleBattleOrder,
    PassBattleOrder,
    SingleBattleOrder,
)
from poke_env.ps_client import LocalhostServerConfiguration

from showdown.battle_bots.greedy_solo.calc_async import warm_damage_calc
from showdown.battle_bots.greedy_solo.species_names import resolve_species_name
from showdown.battle_bots.greedy_solo.greedy import (
    CalcPoke,
    FieldContext,
    MoveOption,
    apply_belief_stats,
    best_forced_switch_slot,
    types_from_species,
)
from showdown.battle_bots.greedy_solo.pokeenv_player import no_action_fallback_order
from showdown.battle_bots.greedy_joint.joint import best_joint_double_action
from showdown.battle_bots.greedy_joint import diag as joint_diag
from showdown.battle_bots.greedy_joint.diag import record_battle
from showdown.battle_bots.greedy_solo.team_preview import (
    best_team_preview_order,
    mon_from_species,
    order_to_team_string,
)
from showdown.inference_sim.stale_room_guard import StaleRoomGuardMixin

from showdown.battle_bots import diversity_log
from showdown.battle_bots.greedy_joint import joint as _joint_mod

_MOVES_PATH = Path(__file__).resolve().parents[3] / 'API' / 'JSONs' / 'moves.json'


def _arch_level() -> int:
    return int(_joint_mod._archetype_level())


def _infos_from_mons(mons, user_team=None):
    """``MonInfo`` (arquetipos, nivel 3) del equipo propio: hoja propia si la hay (validated), si no poke-env."""
    from showdown.battle_bots.greedy_joint import archetypes as A
    sets = list(getattr(user_team, 'mons', None) or [])
    out = []
    for i, mon in enumerate(mons, start=1):
        st = sets[i - 1] if i - 1 < len(sets) else None
        if st is not None and A._id(getattr(st, 'species', ''))[:5] == A._id(_species_name(mon))[:5]:
            out.append(A.mon_info(i, st.species, st.ability or '', st.item or '', st.moves or ()))
        else:
            moves = list((getattr(mon, 'moves', None) or {}).keys())
            out.append(A.mon_info(i, _species_name(mon), str(getattr(mon, 'ability', '') or ''),
                                  str(getattr(mon, 'item', '') or ''), moves))
    return out


def _sp_id(mon) -> str:
    return ''.join(ch for ch in _species_name(mon).lower() if ch.isalnum())


def _team_key(battle) -> str:
    '''Clave del equipo rival (especies ordenadas) para la memoria de serie del nivel 4.'''
    src = getattr(battle, 'teampreview_opponent_team', None) or list(
        (getattr(battle, 'opponent_team', None) or {}).values())
    return '|'.join(sorted(_sp_id(m) for m in src))


def _foe_infos(mons):
    from showdown.battle_bots.greedy_joint import archetypes as A
    return [A.mon_info(i, _species_name(m)) for i, m in enumerate(mons, start=1)]


def _joint_tie_margin() -> float:
    """``PS_JOINT_TIE_MARGIN``: margen de casi-empate para la variante estocástica (0 = off)."""
    import os
    try:
        return max(0.0, float(os.environ.get('PS_JOINT_TIE_MARGIN', '0') or 0.0))
    except ValueError:
        return 0.0


async def _log_joint_diversity(best_l, best_r, *args, **kwargs) -> None:
    """Traza de diversidad: ¿joint juega lo mismo que greedy_solo en este estado?"""
    from showdown.battle_bots.expectimax_bayesian.divergence import pair_sig
    from showdown.battle_bots.greedy_solo.greedy import best_double_action
    n_cands, changed = _joint_mod.LAST_TIE
    try:
        solo_l, solo_r, _ = await best_double_action(*args, **kwargs)
        same_solo = pair_sig(best_l, best_r) == pair_sig(solo_l, solo_r)
    except Exception:
        same_solo = None
    diversity_log.write({'agent': 'greedy_joint', 'same_solo': same_solo,
                         'tie_cands': int(n_cands), 'tie_changed': bool(changed)})


@lru_cache(maxsize=1)
def _moves_dex() -> dict:
    try:
        from showdown.regulation import patch_moves_json
        return patch_moves_json(json.loads(_MOVES_PATH.read_text(encoding='utf-8')))
    except Exception:
        return {}


@lru_cache(maxsize=2048)
def _move_name_cached(move_id: str) -> str:
    mid = str(move_id)
    data = _moves_dex()
    entry = data.get(mid) or data.get(mid.replace('-', ''))
    if entry and entry.get('name'):
        return entry['name']
    return mid.replace('-', ' ').title()


def _species_name(mon: Pokemon) -> str:
    for attr in ('species', 'name', 'nickname'):
        val = getattr(mon, attr, None)
        if val:
            return resolve_species_name(str(val))
    return 'Magikarp'


def _move_name(move: Move) -> str:
    if getattr(move, 'id', None):
        return _move_name_cached(str(move.id))
    return str(getattr(move, 'name', move))


def _effect_names(mon: Pokemon) -> set:
    out = set()
    effects = getattr(mon, 'effects', None) or {}
    for key in effects.keys():
        name = key.name if hasattr(key, 'name') else str(key)
        out.add(name.upper().replace('_', '').replace(' ', ''))
    return out


def _poke_to_calc(mon: Pokemon) -> CalcPoke:
    stats = {
        'hp': int(mon.max_hp or 100),
        'atk': int((mon.stats or {}).get('atk') or mon.base_stats.get('atk') or 100),
        'def': int((mon.stats or {}).get('def') or mon.base_stats.get('def') or 100),
        'spa': int((mon.stats or {}).get('spa') or mon.base_stats.get('spa') or 100),
        'spd': int((mon.stats or {}).get('spd') or mon.base_stats.get('spd') or 100),
        'spe': int((mon.stats or {}).get('spe') or mon.base_stats.get('spe') or 100),
    }
    boosts = {
        'atk': int(mon.boosts.get('atk', 0) or 0),
        'def': int(mon.boosts.get('def', 0) or 0),
        'spa': int(mon.boosts.get('spa', 0) or 0),
        'spd': int(mon.boosts.get('spd', 0) or 0),
        'spe': int(mon.boosts.get('spe', 0) or 0),
    }
    item = None
    if mon.item and mon.item not in ('unknown_item', 'unknownitem'):
        item = str(mon.item)
    ability = None
    if mon.ability:
        ability = str(mon.ability)
    status = ''
    if mon.status:
        status = str(mon.status.name if hasattr(mon.status, 'name') else mon.status).lower()
        if status in ('none', 'empty'):
            status = ''
    types = tuple(
        str(t.name).capitalize() if hasattr(t, 'name') else str(t)
        for t in (mon.types or []) if t
    )
    species = _species_name(mon)
    effects = _effect_names(mon)
    tera = None
    is_tera = bool(getattr(mon, 'terastallized', False) or getattr(mon, 'is_terastallized', False))
    if getattr(mon, 'tera_type', None):
        tera = str(mon.tera_type.name if hasattr(mon.tera_type, 'name') else mon.tera_type)
    return CalcPoke(
        species=species,
        nature='Serious',
        item=item,
        ability=ability,
        status=status,
        boosts=boosts,
        stats=stats,
        cur_hp=int(mon.current_hp or stats['hp']),
        types=types or types_from_species(species),
        ability_on=bool(effects & {'FLASHFIRE', 'SLOWSTART', 'ELECTROMORPHOSIS'}),
        just_switched=bool(getattr(mon, 'first_turn', False)),
        tera_type=tera,
        is_terastallized=is_tera,
        is_helping_hand='HELPINGHAND' in effects,
        is_charged='CHARGE' in effects,
        protect_counter=int(getattr(mon, 'protect_counter', 0) or 0),
        is_protected=bool(effects & {
            'PROTECT', 'DETECT', 'SPIKYSHIELD', 'BANEFULBUNKER', 'KINGSSHIELD',
            'OBSTRUCT', 'SILKTRAP', 'BURNINGBULWARK', 'MAXGUARD',
        }),
        has_substitute='SUBSTITUTE' in effects,
        is_redirecting=bool(effects & {'FOLLOWME', 'RAGEPOWDER', 'SPOTLIGHT'}),
        allies_fainted=0,
        is_two_turn_charging=bool(getattr(mon, 'preparing', False)),
        must_recharge=bool(getattr(mon, 'must_recharge', False))
        or ('MUSTRECHARGE' in effects),
    )


def _count_pe_fainted(mons) -> int:
    n = 0
    for mon in mons or []:
        if mon is None:
            continue
        if getattr(mon, 'fainted', False) or int(getattr(mon, 'current_hp', 1) or 0) <= 0:
            n += 1
    return n


def _move_option(move: Move, slot_hint: int) -> MoveOption:
    cat = 'Status'
    if move.category:
        cat = str(move.category.name if hasattr(move.category, 'name') else move.category)
    return MoveOption(
        slot=slot_hint,
        name=_move_name(move),
        target_type=str(move.target.name if hasattr(move.target, 'name') else (move.target or 'normal')),
        category=cat,
    )


def _weather_str(battle: DoubleBattle) -> Optional[str]:
    w = battle.weather
    if not w:
        return None
    if isinstance(w, dict):
        # {Weather.SUNNYDAY: turn}
        for key in w.keys():
            name = key.name if hasattr(key, 'name') else str(key)
            return name.lower().replace('_', '')
        return None
    return str(getattr(w, 'name', w)).lower().replace('_', '')


def _terrain_str(battle: DoubleBattle) -> Optional[str]:
    fields = getattr(battle, 'fields', None) or {}
    for key in fields.keys():
        name = key.name if hasattr(key, 'name') else str(key)
        low = name.lower().replace('_', '')
        if 'terrain' in low or low in ('electricterrain', 'grassyterrain', 'mistyterrain', 'psychicterrain'):
            return low
    return None


def _field_key(key) -> str:
    name = key.name if hasattr(key, 'name') else str(key)
    return name.upper().replace('_', '').replace(' ', '')


def _side_has(conds, *names: str) -> bool:
    want = {n.upper().replace('_', '') for n in names}
    for key in (conds or {}).keys():
        if _field_key(key) in want:
            return True
    return False


def _field_context_from_pe(battle: DoubleBattle) -> FieldContext:
    weather = _weather_str(battle)
    terrain = _terrain_str(battle)
    fields = getattr(battle, 'fields', None) or {}
    field_ids = {_field_key(k) for k in fields.keys()}
    our_sc = getattr(battle, 'side_conditions', None) or {}
    opp_sc = getattr(battle, 'opponent_side_conditions', None) or {}

    actives = []
    for mon in list(battle.active_pokemon or []) + list(battle.opponent_active_pokemon or []):
        if mon is not None and not getattr(mon, 'fainted', False):
            actives.append(mon)

    def _has_abi(ab: str) -> bool:
        for mon in actives:
            raw = getattr(mon, 'ability', None)
            if not raw:
                continue
            name = raw.name if hasattr(raw, 'name') else str(raw)
            if name.lower().replace(' ', '').replace('-', '').replace('_', '') == ab:
                return True
        return False

    return FieldContext(
        weather=weather,
        terrain=terrain,
        wonder_room='WONDERROOM' in field_ids,
        magic_room='MAGICROOM' in field_ids,
        gravity='GRAVITY' in field_ids,
        trick_room='TRICKROOM' in field_ids,
        tailwind=_side_has(our_sc, 'TAILWIND'),
        opp_tailwind=_side_has(opp_sc, 'TAILWIND'),
        reflect=_side_has(opp_sc, 'REFLECT'),
        light_screen=_side_has(opp_sc, 'LIGHTSCREEN'),
        aurora_veil=_side_has(opp_sc, 'AURORAVEIL'),
        is_beads_of_ruin=_has_abi('beadsofruin'),
        is_sword_of_ruin=_has_abi('swordofruin'),
        is_tablets_of_ruin=_has_abi('tabletsofruin'),
        is_vessel_of_ruin=_has_abi('vesselofruin'),
    )


class GreedyJointPlayer(StaleRoomGuardMixin, Player):
    """
    Greedy-Joint (poke-env):
      - Team Preview: cobertura tipada + BST
      - Combate: 1-ply sobre A1×A2 (daño combinado + redirect + utilidades)
      - Switches en force_switch; sin switch voluntario táctico. Excepción
        alineada con Solo: lado sin acción jugable → primer banco disponible.
    """

    # Margen de casi-empate por instancia (rivales de entrenamiento RL); None = PS_JOINT_TIE_MARGIN.
    tie_margin: Optional[float] = None

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('server_configuration', LocalhostServerConfiguration)
        kwargs.setdefault('accept_open_team_sheet', True)
        kwargs.setdefault('max_concurrent_battles', 1)
        super().__init__(*args, **kwargs)
        self.last_preview_order: str = '1234'
        self.last_decision_score: float = 0.0
        self._diag_kinds: Counter = Counter()
        self._arch_plans: dict = {}   # nivel 3: plan elegido en el preview, por batalla
        from showdown.battle_bots.greedy_joint.level4 import Level4State
        self._l4 = Level4State()      # nivel 4: memoria de lecturas y de la serie (§4.23)
        # Precalienta calc (TCP/stdio) fuera del primer turno crítico
        try:
            warm_damage_calc()
        except Exception:
            pass
        # Precarga dex de movimientos / species index
        try:
            _moves_dex()
        except Exception:
            pass

    def _battle_finished_callback(self, battle: AbstractBattle):
        if battle.battle_tag in self._l4.brought:   # el nivel 4 jugó esta batalla (el callback no lleva el nivel)
            try:
                self._l4.finish(battle, _team_key(battle))
            except Exception:
                pass
        try:
            won = getattr(battle, 'won', None)
            if self._diag_kinds:
                record_battle(bool(won) if won is not None else None, self._diag_kinds)
        except Exception:
            pass
        self._diag_kinds = Counter()
        return super()._battle_finished_callback(battle)

    def teampreview(self, battle: AbstractBattle) -> str:
        assert isinstance(battle, DoubleBattle)
        our: List = []
        for i, mon in enumerate(battle.teampreview_team or list(battle.team.values()), start=1):
            our.append(mon_from_species(i, _species_name(mon)))

        foe_src = battle.teampreview_opponent_team or list(battle.opponent_team.values())
        if _arch_level() >= 4:
            # Nivel 4 (A): en la partida siguiente contra el mismo rival y equipo, contra los 4 que trajo antes.
            prev = self._l4.previous_brought(str(getattr(battle, 'opponent_username', '') or ''),
                                             _team_key(battle))
            if prev:
                sub = [m for m in foe_src if _sp_id(m) in set(prev)]
                if len(sub) >= 2:
                    foe_src = sub
        foes = [mon_from_species(i, _species_name(m)) for i, m in enumerate(foe_src, start=1)]

        scored = best_team_preview_order(our, foes)
        order = scored.order
        if _arch_level() >= 3:
            # Nivel 3: abre quien pone el plan + quien lo aprovecha / protege (archetypes.py).
            from showdown.battle_bots.greedy_joint import archetypes as A
            own_src = battle.teampreview_team or list(battle.team.values())
            order, fit = A.preview_order(_infos_from_mons(own_src, getattr(self, 'user_team', None)),
                                         _foe_infos(foe_src), order)
            self._arch_plans[battle.battle_tag] = fit
        # Marcar seleccionados (requisito poke-env)
        selected = set(order)
        for i, mon in enumerate(battle.teampreview_team or [], start=1):
            try:
                mon._selected_in_teampreview = i in selected  # type: ignore[attr-defined]
            except Exception:
                pass
        self.last_preview_order = order_to_team_string(order)
        return f'/team {self.last_preview_order}'

    def choose_move(self, battle: AbstractBattle):
        assert isinstance(battle, DoubleBattle)
        return self._choose_move_async(battle)

    async def _choose_move_async(self, battle: DoubleBattle) -> BattleOrder:
        if any(battle.force_switch):
            return self._forced_switch_order(battle)

        actives = list(battle.active_pokemon)
        foes_raw = list(battle.opponent_active_pokemon)
        foes: List[Tuple[int, CalcPoke]] = []
        for idx, foe in enumerate(foes_raw):
            if foe is None or foe.fainted:
                continue
            tid = battle.OPPONENT_1_POSITION if idx == 0 else battle.OPPONENT_2_POSITION
            foes.append((tid, _poke_to_calc(foe)))

        # Si hay espejo IAP (ValidatedGreedy), enriquecer foes con belief SP.
        iap = getattr(self, 'iap_battle', None)
        if iap is not None:
            enriched: List[Tuple[int, CalcPoke]] = []
            for tid, calc in foes:
                matched = None
                for attr in ('active1', 'active2'):
                    mon = getattr(getattr(iap, 'opponent', None), attr, None)
                    if mon is None:
                        continue
                    if str(getattr(mon, 'name', '')).lower().replace('-', '') == (
                        calc.species.lower().replace('-', '').replace(' ', '')
                    ):
                        matched = mon
                        break
                if matched is not None:
                    beliefs = getattr(iap, 'stat_beliefs', None)
                    if beliefs is not None:
                        try:
                            apply_belief_stats(calc, beliefs.belief_for(matched))
                        except Exception:
                            pass
                    vs = getattr(matched, 'volatile_statuses', None) or {}
                    calc.has_substitute = bool(vs.get('substitute'))
                    calc.is_redirecting = bool(getattr(matched, 'is_redirecting', False))
                    calc.is_protected = bool(getattr(matched, 'is_protected', False))
                enriched.append((tid, calc))
            foes = enriched

        weather = _weather_str(battle)
        terrain = _terrain_str(battle)
        field_ctx = _field_context_from_pe(battle)

        left_mon = actives[0] if len(actives) > 0 else None
        right_mon = actives[1] if len(actives) > 1 else None
        left_moves_raw = battle.available_moves[0] if len(battle.available_moves) > 0 else []
        right_moves_raw = battle.available_moves[1] if len(battle.available_moves) > 1 else []

        left_opts = [_move_option(m, i + 1) for i, m in enumerate(left_moves_raw)]
        right_opts = [_move_option(m, i + 1) for i, m in enumerate(right_moves_raw)]

        left_calc = _poke_to_calc(left_mon) if left_mon and not left_mon.fainted else None
        right_calc = _poke_to_calc(right_mon) if right_mon and not right_mon.fainted else None
        our_fainted = _count_pe_fainted(list(battle.team.values()) if getattr(battle, 'team', None) else [])
        if left_calc is not None:
            left_calc.allies_fainted = our_fainted
        if right_calc is not None:
            right_calc.allies_fainted = our_fainted
        foe_fainted = _count_pe_fainted(
            list(battle.opponent_team.values()) if getattr(battle, 'opponent_team', None) else []
        )
        for _tid, foe in foes:
            foe.allies_fainted = foe_fainted

        can_mega_l = bool(battle.can_mega_evolve[0]) if battle.can_mega_evolve else False
        can_mega_r = bool(battle.can_mega_evolve[1]) if len(battle.can_mega_evolve) > 1 else False
        from showdown.format_rules import allow_tera
        can_tera_l = allow_tera(bool(battle.can_tera[0]) if battle.can_tera else False)
        can_tera_r = allow_tera(
            bool(battle.can_tera[1]) if battle.can_tera and len(battle.can_tera) > 1 else False
        )
        tera_l = str(left_mon.tera_type.name) if left_mon and left_mon.tera_type else None
        tera_r = str(right_mon.tera_type.name) if right_mon and right_mon.tera_type else None

        plan_tok = None
        l4_tok = None
        l4_switch = None
        if _arch_level() >= 3:
            plan_weather = weather
            if _arch_level() >= 4:
                from showdown.battle_bots.greedy_joint import level4 as L4
                wt = L4.field_turns(battle)['weather']
                if wt is not None and wt <= 1:
                    plan_weather = None        # D: el clima propio vence; cuenta como ausente para reponerlo
            plan_tok = _joint_mod._ARCHETYPE_PLAN.set((self._battle_plan(battle), plan_weather, terrain))
        if _arch_level() >= 4:
            l4_ctx, l4_switch = self._level4_context(battle)
            l4_tok = _joint_mod._LEVEL4.set(l4_ctx)
            if l4_switch is not None:          # F: el hueco que cambia no mueve
                if l4_switch[0] == 0:
                    left_calc, left_opts = None, []
                else:
                    right_calc, right_opts = None, []
        try:
            best_l, best_r, total = await best_joint_double_action(
                left_calc, right_calc, left_opts, right_opts, foes,
                weather=weather, terrain=terrain,
                can_mega_left=can_mega_l, can_mega_right=can_mega_r,
                can_tera_left=can_tera_l, can_tera_right=can_tera_r,
                tera_left=tera_l, tera_right=tera_r,
                field_ctx=field_ctx,
                tie_margin=(float(self.tie_margin) if self.tie_margin is not None
                            else _joint_tie_margin()),
            )
        finally:
            if plan_tok is not None:
                _joint_mod._ARCHETYPE_PLAN.reset(plan_tok)
            if l4_tok is not None:
                _joint_mod._LEVEL4.reset(l4_tok)
        self.last_decision_score = total
        if diversity_log.enabled():
            await _log_joint_diversity(
                best_l, best_r, left_calc, right_calc, left_opts, right_opts, foes,
                weather=weather, terrain=terrain,
                can_mega_left=can_mega_l, can_mega_right=can_mega_r,
                can_tera_left=can_tera_l, can_tera_right=can_tera_r,
                tera_left=tera_l, tera_right=tera_r, field_ctx=field_ctx,
            )
        try:
            # Leer del módulo (no importar LAST_KIND por valor: se reasigna en note_turn_kind).
            kind = str(getattr(joint_diag, 'LAST_KIND', None) or 'none')
            if kind and kind != 'none':
                self._diag_kinds[kind] += 1
        except Exception:
            pass

        # Greedy-Joint: sin switch voluntario táctico. Única excepción (alineada con
        # Greedy-Solo): lado sin acción jugable → cambio forzado de facto.
        used_switches: list = []

        def to_order(
            mon: Optional[Pokemon],
            moves: Sequence[Move],
            action,
            can_mega: bool,
            can_tera: bool,
        ) -> SingleBattleOrder:
            if mon is None or mon.fainted:
                return PassBattleOrder()
            if action is None or not moves:
                side = 0 if mon is left_mon else 1
                return no_action_fallback_order(battle, side, used_switches)
            move = moves[action.move_slot - 1] if 0 < action.move_slot <= len(moves) else moves[0]
            targets = battle.get_possible_showdown_targets(move, mon)
            target = action.target if action.target in targets else (targets[0] if targets else 0)
            use_tera = allow_tera(action.mega == 2 and can_tera and action.ko)
            use_mega = can_mega and (action is None or action.mega != 2)
            return Player.create_order(
                move,
                mega=use_mega,
                terastallize=use_tera,
                move_target=target,
            )

        o1 = to_order(left_mon, left_moves_raw, best_l, can_mega_l, can_tera_l)
        o2 = to_order(right_mon, right_moves_raw, best_r, can_mega_r, can_tera_r)
        if l4_switch is not None:
            if l4_switch[0] == 0:
                o1 = SingleBattleOrder(l4_switch[1])
            else:
                o2 = SingleBattleOrder(l4_switch[1])
        o1, o2 = enforce_single_mega(
            o1, o2,
            float(getattr(best_l, 'total_damage_pct', None) or getattr(best_l, 'damage_pct', 0.0) or 0.0), float(getattr(best_r, 'total_damage_pct', None) or getattr(best_r, 'damage_pct', 0.0) or 0.0),
        )
        return DoubleBattleOrder(o1, o2)

    def _battle_plan(self, battle: DoubleBattle):
        """Nivel 3: plan de la batalla (el del preview; si no hubo, se calcula con el equipo)."""
        tag = battle.battle_tag
        if tag not in self._arch_plans:
            from showdown.battle_bots.greedy_joint import archetypes as A
            own = list(battle.team.values()) if getattr(battle, 'team', None) else []
            foe = list(battle.opponent_team.values()) if getattr(battle, 'opponent_team', None) else []
            self._arch_plans[tag] = A.choose_plan(
                _infos_from_mons(own, getattr(self, 'user_team', None)), _foe_infos(foe))
        fit = self._arch_plans.get(tag)
        if _arch_level() >= 4 and fit is not None:
            # Nivel 4 (E): sin setter vivo del plan, el siguiente plan con un setter vivo, o ninguno.
            try:
                from showdown.battle_bots.greedy_joint import archetypes as A
                from showdown.battle_bots.greedy_joint import level4 as L4
                own = list(battle.team.values()) if getattr(battle, 'team', None) else []
                alive = {i for i, m in enumerate(own, start=1)
                         if not m.fainted and getattr(m, '_selected_in_teampreview', True)}
                if not any(i in alive for i in fit.setters):
                    fits = A.detect_plans(_infos_from_mons(own, getattr(self, 'user_team', None)))
                    return L4.plan_b(fits, alive)
            except Exception:
                return fit
        return fit

    def _level4_context(self, battle: DoubleBattle):
        '''Nivel 4: contexto de la decisión para ``joint._LEVEL4`` y cambio defensivo (F) o None.'''
        from showdown.battle_bots.greedy_joint import level4 as L4
        from showdown.battle_bots.greedy_joint.joint import _pairwise_type_threat
        self._l4.observe(battle)
        rng, temp = self._l4.battle_rng(battle.battle_tag, str(getattr(self, 'username', '') or ''))
        user = str(getattr(battle, 'opponent_username', '') or '')

        def tid_of(idx):
            return battle.OPPONENT_1_POSITION if idx == 0 else battle.OPPONENT_2_POSITION

        protect_p = {}
        for idx, foe in enumerate(battle.opponent_active_pokemon):
            if foe is not None and not foe.fainted:
                protect_p[int(tid_of(idx))] = self._l4.protect_prob(user, foe)
        fit = self._battle_plan(battle)

        def base_spe(mon):
            try:
                return int((getattr(mon, 'base_stats', None) or {}).get('spe', 80))
            except Exception:
                return 80

        ctx = {'rng': rng, 'temp': temp, 'eps': L4.eps(), 'protect_p': protect_p,
               'setup_tids': L4.setup_targets(battle, tid_of),
               'stall_slots': L4.stall_slots(battle, fit.plan.name if fit is not None else None, base_spe),
               'protect_slots': L4.protect_slots(battle, _pairwise_type_threat, _poke_to_calc)}
        force = dict(ctx['protect_slots'])
        for slot in ctx['stall_slots']:
            force[slot] = max(force.get(slot, 0.0), L4.P_PROTECT_STALL)
        ctx['protect_force'] = force
        ctx['read_p'] = {}
        for idx, foe in enumerate(battle.opponent_active_pokemon):
            if foe is not None and not foe.fainted:
                rp = self._l4.read_prob(user, foe)
                if int(getattr(battle, 'turn', 0) or 0) <= 1:
                    lp = self._l4.lead_read_prob(user, foe)   # v3 (B3): Protect de turno 1 visto en la serie
                    if lp > rp:
                        rp = lp
                        L4.note('lectura_turno1')
                if rp > 0:
                    ctx['read_p'][int(tid_of(idx))] = rp
        try:
            sw = L4.defensive_switch(battle, rng, _pairwise_type_threat, _poke_to_calc)
        except Exception:
            sw = None
        L4.note('decisiones')
        if sw is not None:
            L4.note('cambio_defensivo')
        if ctx['stall_slots']:
            L4.note('ganar_tiempo')
        if ctx['setup_tids']:
            L4.note('castigo_setup')
        if any(p > 0.3 for p in protect_p.values()):
            L4.note('lectura_protect_alta')
        if ctx['protect_force']:
            L4.note('protect_probable', len(ctx['protect_force']))
        if ctx['read_p']:
            L4.note('lectura_fuerte_posible')
        return ctx, sw

    def _plan_switch_pick(self, battle: DoubleBattle, switches):
        """Nivel 3: en un cambio forzado, vuelve quien pone el clima / campo si se perdió; si está, quien lo
        aprovecha. None = sin preferencia (se usa el criterio de tipos)."""
        if _arch_level() < 3 or not switches:
            return None
        from showdown.battle_bots.greedy_joint import archetypes as A
        fit = self._battle_plan(battle)
        if fit is None or fit.plan.kind == 'speed':
            return None
        infos = _infos_from_mons(switches)
        if not A.plan_field_active(fit, _weather_str(battle), _terrain_str(battle)):
            for mon, info in zip(switches, infos):
                if A.is_auto_setter(info, fit.plan):
                    return mon
        best, best_s = None, 0.0
        for mon, info in zip(switches, infos):
            sc = A.abuser_score(info, fit.plan)
            if sc > best_s:
                best, best_s = mon, sc
        return best

    def _forced_switch_order(self, battle: DoubleBattle) -> BattleOrder:
        foe_types = []
        for foe in battle.opponent_active_pokemon:
            if foe and not foe.fainted:
                foe_types.append(
                    tuple(
                        str(t.name).capitalize() if hasattr(t, 'name') else str(t)
                        for t in foe.types if t
                    )
                )
        orders: List[SingleBattleOrder] = []
        used = set()
        for i, need in enumerate(battle.force_switch):
            if not need:
                # Showdown exige `pass` en el hueco que NO cambia durante un cambio
                # forzado. Con `default` lo toma como otro cambio y responde
                # "You sent more switches than Pokémon that need to switch"; poke-env
                # reintenta la misma orden hasta que un 1/1000 de azar acepta `default`.
                orders.append(PassBattleOrder())
                continue
            switches = [s for s in battle.available_switches[i] if s not in used]
            if not switches:
                orders.append(PassBattleOrder())
                continue
            ranked = []
            for s in switches:
                types = tuple(
                    str(t.name).capitalize() if hasattr(t, 'name') else str(t)
                    for t in s.types if t
                ) or types_from_species(_species_name(s))
                # fake slot index
                ranked.append((s, types))
            # Reusar scorer: map to slots
            reserved = [(idx, types) for idx, (_s, types) in enumerate(ranked)]
            best_i = 0
            if reserved and foe_types:
                best_slot = best_forced_switch_slot(reserved, foe_types)
                best_i = int(best_slot)
            pick = ranked[best_i][0]
            plan_pick = self._plan_switch_pick(battle, switches)
            if plan_pick is not None:
                pick = plan_pick
            used.add(pick)
            orders.append(SingleBattleOrder(pick))
        while len(orders) < 2:
            orders.append(PassBattleOrder())
        return DoubleBattleOrder(orders[0], orders[1])
