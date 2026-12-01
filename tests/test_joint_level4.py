"""greedy_joint nivel 4 (protocolo §4.23): no determinismo, lecturas, cambios defensivos, turnos del campo, plan B,
adaptación en la serie y pesos de equipos rivales."""
from __future__ import annotations

import random
from types import SimpleNamespace as NS

from showdown.battle_bots.greedy_joint import joint as J
from showdown.battle_bots.greedy_joint import level4 as L4


class _Key:
    def __init__(self, name):
        self.name = name


def _mon(sp, protect_counter=0, boosts=None, fainted=False, spe=80):
    return NS(species=sp, protect_counter=protect_counter, boosts=boosts or {}, fainted=fainted,
              base_stats={'spe': spe})


def _atom(move, dmg):
    return J.JointAtom(move_slot=1, target=1, damage_pct=dmg, move_name=move)


def test_pick_is_argmax_at_zero_temp_and_varies_with_temp():
    ctx = {'rng': random.Random(0), 'temp': 0.0, 'eps': 0.0}
    assert J._level4_pick([10.0, 50.0, 20.0], ctx) == 1
    ctx = {'rng': random.Random(0), 'temp': 25.0, 'eps': 0.0}
    picks = [J._level4_pick([40.0, 50.0, -100.0], ctx) for _ in range(400)]
    assert picks.count(0) > 50 and picks.count(1) > picks.count(0)   # casi-empate: ambos
    assert picks.count(2) <= 12                                       # el muy malo, casi nunca
    ctx = {'rng': random.Random(1), 'temp': 0.0, 'eps': 1.0}
    assert len({J._level4_pick([0.0, 100.0, 0.0], ctx) for _ in range(60)}) == 3


def test_adjust_protect_setup_and_stall():
    ctx = {'protect_p': {1: 0.5}, 'setup_tids': {2}, 'stall_slots': {1}}
    a = _atom('shadowball', {1: 40.0})
    b = _atom('protect', {})
    assert J._level4_adjust((a, b), ctx) == -J.L4_PROTECT_W * 0.5 * 40.0 + J.L4_STALL_BONUS
    c = _atom('moonblast', {2: 50.0})                       # 2 se potenció y es compañero del que hará Protect
    assert J._level4_adjust((c, None), ctx) == (J.L4_SETUP_PUNISH_W + J.L4_PARTNER_W) * 50.0


def test_overrides_force_protect_and_strong_reads():
    atk1, atk2 = _atom('shadowball', {1: 60.0}), _atom('moonblast', {2: 30.0})
    prot, other = _atom('protect', {}), _atom('flamethrower', {1: 50.0})
    pairs = [(500.0, (atk1, other)), (300.0, (prot, other)), (450.0, (atk2, other)), (100.0, (prot, atk2))]
    yes, no = NS(random=lambda: 0.0), NS(random=lambda: 0.99)
    assert J._level4_overrides(pairs, 0, {'rng': yes, 'protect_force': {0: 0.35}}) == 1
    assert J._level4_overrides(pairs, 0, {'rng': no, 'protect_force': {0: 0.35}}) == 0
    # lectura fuerte: el hueco 0 le pega solo al 1, que suele hacer Protect → pasa a pegarle al 2 (mismo hueco 1)
    assert J._level4_overrides(pairs, 0, {'rng': yes, 'read_p': {1: 0.5}}) == 2
    assert J._level4_overrides(pairs, 0, {'rng': no, 'read_p': {1: 0.5}}) == 0


def test_protect_slots_threat_scout_and_no_consecutive():
    foe, weak, safe = _mon('Foe'), _mon('Weak'), _mon('Safe')
    tf = lambda f, o: {'Weak': 120.0, 'Safe': 20.0}[o.species]  # noqa: E731
    b = NS(turn=3, opponent_active_pokemon=[foe, None], active_pokemon=[weak, safe])
    assert L4.protect_slots(b, tf, lambda m: m) == {0: L4.P_PROTECT_THREAT}
    b.turn = 1
    assert L4.protect_slots(b, tf, lambda m: m) == {0: L4.P_PROTECT_THREAT, 1: L4.P_PROTECT_SCOUT}
    weak.protect_counter = 1
    assert 0 not in L4.protect_slots(b, tf, lambda m: m)


def test_reads_memory_counts_protect_once_per_turn_and_persists():
    st = L4.Level4State()
    for turn, pc in ((2, 1), (3, 0), (4, 1), (4, 1)):         # el turno 4 repetido no se cuenta dos veces
        b = NS(opponent_username='agente', battle_tag='b1', turn=turn,
               opponent_active_pokemon=[_mon('Gholdengo', protect_counter=pc), None])
        st.observe(b)
    assert st.protect[('agente', 'gholdengo')] == [2.0, 3.0]
    p = st.protect_prob('agente', _mon('Gholdengo'))
    assert abs(p - min((2 + 0.5) / (3 + 2), L4.PROTECT_CAP)) < 1e-9
    assert st.protect_prob('agente', _mon('Gholdengo', protect_counter=1)) < p   # consecutivo: menos probable
    assert st.protect_prob('otro', _mon('Gholdengo')) == 0.25                    # prior para quien no se vio
    assert st.read_prob('agente', _mon('Gholdengo')) == p                        # 3 turnos y p ≥ 0,3: lectura fuerte
    assert st.read_prob('otro', _mon('Gholdengo')) == 0.0                         # sin evidencia: no


def test_series_preview_memory():
    st = L4.Level4State()
    b = NS(opponent_username='agente', battle_tag='b1', turn=3,
           opponent_active_pokemon=[_mon('Gholdengo'), _mon('Staraptor')])
    st.observe(b)
    st.finish(b, 'equipo')
    assert st.previous_brought('agente', 'equipo') == ['gholdengo', 'staraptor']
    assert st.previous_brought('agente', 'otro') is None
    assert st.previous_brought('nadie', 'equipo') is None


def test_battle_rng_temperature_in_range_and_stable():
    st = L4.Level4State()
    r1, t1 = st.battle_rng('b1', 'yo')
    r2, t2 = st.battle_rng('b1', 'yo')
    assert r1 is r2 and t1 == t2
    lo, hi = L4.TAU_RANGE
    assert lo * L4.TEMP_SCALE <= t1 <= hi * L4.TEMP_SCALE


def test_setup_targets_and_field_turns():
    b = NS(OPPONENT_1_POSITION=1, OPPONENT_2_POSITION=2,
           opponent_active_pokemon=[_mon('A', boosts={'spa': 2}), _mon('B', boosts={'def': 1})])
    assert L4.setup_targets(b, lambda i: (1, 2)[i]) == {1}
    tr, tw, rain = _Key('TRICK_ROOM'), _Key('TAILWIND'), _Key('RAINDANCE')
    b = NS(turn=7, fields={tr: 4}, opponent_side_conditions={tw: 6}, weather={rain: 3},
           active_pokemon=[_mon('Fast', spe=110), _mon('Slow', spe=30)])
    ft = L4.field_turns(b)
    assert ft == {'trick_room': 2, 'opp_tailwind': 3, 'weather': 1}
    assert L4.stall_slots(b, 'lluvia', lambda m: m.base_stats['spe']) == {0}   # TR ajeno por vencer: el rápido
    assert L4.stall_slots(b, 'trick_room', lambda m: m.base_stats['spe']) == set()


def test_defensive_switch_and_plan_b():
    weak, strong, foe = _mon('Weak'), _mon('Strong'), _mon('Foe')
    threat = {('Foe', 'Weak'): 120.0, ('Foe', 'Strong'): 30.0}
    b = NS(opponent_active_pokemon=[foe, None], active_pokemon=[weak, None],
           available_switches=[[strong], []])
    tf = lambda f, o: threat[(f.species, o.species)]  # noqa: E731
    always = NS(random=lambda: 0.0)
    never = NS(random=lambda: 0.99)
    assert L4.defensive_switch(b, always, tf, lambda m: m) == (0, strong)
    assert L4.defensive_switch(b, never, tf, lambda m: m) is None
    fits = [NS(setters=[1]), NS(setters=[3])]
    assert L4.plan_b(fits, {2, 3}) is fits[1]
    assert L4.plan_b(fits, {2}) is None


def test_backend_registers_level4_and_weights():
    import showdown.rl.pokeenv_backend as B
    from showdown.rl import foe_pool as F
    assert B.ARCHETYPE_FOE_LEVEL['greedy_joint_arq4'] == 4 and 'greedy_joint_arq4' in B.LIVE_OPPONENTS
    pool = F.base_pool('train')
    w = F.arq4_weights(pool)
    cls = [F._plan_class(m) for m in pool]
    assert all(wi == F.ARQ4_DEFAULT_WEIGHTS[c] for wi, c in zip(w, cls))
    a = B._default_team_metas(seed=5, split='train')
    b = B._default_team_metas(seed=5, split='train')
    assert (a[0].name, a[1].name) == (b[0].name, b[1].name)   # sin el nivel 4: el sorteo no cambia


# ---------------------------------------------------------------- v3 (protocolo §4.25)
def test_v3_less_noise_and_default_is_v2(monkeypatch):
    monkeypatch.delenv('L4_VERSION', raising=False)
    assert L4.version() == 2 and L4.tau_range() == L4.TAU_RANGE and L4.eps() == L4.EPS
    assert L4.read_min() == (L4.READ_MIN_TURNS, L4.READ_MIN_P) and not L4.v3_reads()
    monkeypatch.setenv('L4_VERSION', '3')
    assert L4.tau_range() == L4.V3_TAU_RANGE and L4.eps() == L4.V3_EPS
    st = L4.Level4State()
    _r, t = st.battle_rng('b9', 'yo')
    assert L4.V3_TAU_RANGE[0] * L4.TEMP_SCALE <= t <= L4.V3_TAU_RANGE[1] * L4.TEMP_SCALE
    assert L4.v3_reads() and L4.read_min() == (L4.V3_READ_MIN_TURNS, L4.V3_READ_MIN_P)
    monkeypatch.setenv('L4_V3_READS', '0')                  # variante solo con menos azar
    assert not L4.v3_reads() and L4.read_min() == (L4.READ_MIN_TURNS, L4.READ_MIN_P)
    assert L4.tau_range() == L4.V3_TAU_RANGE


def test_v3_faster_reads(monkeypatch):
    st = L4.Level4State()
    for turn, pc in ((2, 1), (3, 0)):                        # 2 turnos, 1 Protect: p = 1,5 / 4 = 0,375
        st.observe(NS(opponent_username='agente', battle_tag='b1', turn=turn,
                      opponent_active_pokemon=[_mon('Gholdengo', protect_counter=pc), None]))
    monkeypatch.delenv('L4_VERSION', raising=False)
    assert st.read_prob('agente', _mon('Gholdengo')) == 0.0     # v2: hacen falta 3 turnos
    monkeypatch.setenv('L4_VERSION', '3')
    assert abs(st.read_prob('agente', _mon('Gholdengo')) - 0.375) < 1e-9


def test_v3_turn1_protect_read_from_series(monkeypatch):
    st = L4.Level4State()
    # Partida 1: Gholdengo abre con Protect (protect_counter > 0 en la decisión del turno 2); Staraptor no.
    st.observe(NS(opponent_username='agente', battle_tag='b1', turn=2,
                  opponent_active_pokemon=[_mon('Gholdengo', protect_counter=1), _mon('Staraptor')]))
    st.observe(NS(opponent_username='agente', battle_tag='b1', turn=3,
                  opponent_active_pokemon=[_mon('Gholdengo', protect_counter=1), _mon('Staraptor')]))
    assert st.lead_protect[('agente', 'gholdengo')] == [1.0, 1.0]   # solo el turno 2 cuenta como turno 1
    assert st.lead_protect[('agente', 'staraptor')] == [0.0, 1.0]
    monkeypatch.delenv('L4_VERSION', raising=False)
    assert st.lead_read_prob('agente', _mon('Gholdengo')) == 0.0    # v2: sin lectura de turno 1
    monkeypatch.setenv('L4_VERSION', '3')
    assert st.lead_read_prob('agente', _mon('Gholdengo')) == min(0.75, L4.PROTECT_CAP)
    assert st.lead_read_prob('agente', _mon('Staraptor')) == 0.0    # 0,25 < 0,5
    assert st.lead_read_prob('otro', _mon('Gholdengo')) == 0.0
    monkeypatch.setenv('L4_V3_READS', '0')
    assert st.lead_read_prob('agente', _mon('Gholdengo')) == 0.0
