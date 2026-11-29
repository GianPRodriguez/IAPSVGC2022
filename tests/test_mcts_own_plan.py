"""Extensión P de G / H (plan propio, hipótesis H-P1, protocolo §4.22): preview y cambio forzado."""
from __future__ import annotations

from showdown.rl.action_space import decode_joint_action, encode_joint_action
from showdown.rl.constants import PASS_ID, SWITCH_BASE
from showdown.rl.mcts_puct import arch_ext as X
from showdown.rl.snapshot import BattleSnapshot, FieldSnapshot, MonSnapshot, SideSnapshot


def _mon(sp, moves, ability='', item='', hp=100.0, fainted=False):
    st = {'hp': 180, 'atk': 150, 'def': 120, 'spa': 120, 'spd': 120, 'spe': 80}
    return MonSnapshot(species=sp, hp_pct=hp, moves=moves, stats=st, ability=ability, item=item, fainted=fainted)


def _rain_snap(weather='', setter_hp=100.0):
    pel = _mon('Pelipper', ('hurricane', 'weatherball', 'tailwind', 'protect'), ability='Drizzle', hp=setter_hp)
    bas = _mon('Basculegion', ('wavecrash', 'lastrespects', 'aquajet', 'protect'), ability='Swift Swim')
    arc = _mon('Archaludon', ('electroshot', 'dracometeor', 'flashcannon', 'protect'), ability='Stamina')
    gho = _mon('Gholdengo', ('makeitrain', 'shadowball', 'nastyplot', 'protect'), ability='Good as Gold',
               fainted=True, hp=0.0)
    our = SideSnapshot(active=[gho, arc], bench=[bas, pel])
    foe = SideSnapshot(active=[_mon('Incineroar', ('fakeout', 'flareblitz', 'partingshot', 'knockoff'),
                                    ability='Intimidate'), _mon('Amoonguss', ('spore', 'ragepowder'),
                                                                ability='Regenerator')], bench=[None, None])
    s = BattleSnapshot(turn=3, our=our, foe=foe, field=FieldSnapshot(weather=weather))
    s.force_switch = (True, False)
    return s


def _joints():
    return [encode_joint_action(SWITCH_BASE + 0, PASS_ID), encode_joint_action(SWITCH_BASE + 1, PASS_ID)]


def test_off_by_default(monkeypatch):
    monkeypatch.delenv('MCTS_OWN_PLAN', raising=False)
    js = _joints()
    assert X.filter_forced_switch(_rain_snap(), js) is js


def test_brings_back_setter_without_rain_and_abuser_with_rain(monkeypatch):
    monkeypatch.setenv('MCTS_OWN_PLAN', '1')
    s = _rain_snap(weather='')
    assert X.switch_pick(s) == 1                                  # Pelipper (banca 1) pone la lluvia
    keep = X.filter_forced_switch(s, _joints())
    assert [decode_joint_action(j)[0] for j in keep] == [SWITCH_BASE + 1]
    s = _rain_snap(weather='RainDance')
    assert X.switch_pick(s) == 0                                  # con lluvia: Basculegion (Swift Swim)
    monkeypatch.delenv('MCTS_OWN_PLAN')


def test_low_hp_setter_not_forced(monkeypatch):
    monkeypatch.setenv('MCTS_OWN_PLAN', '1')
    s = _rain_snap(weather='', setter_hp=10.0)
    assert X.switch_pick(s) is None
    js = _joints()
    assert X.filter_forced_switch(s, js) is js
    monkeypatch.delenv('MCTS_OWN_PLAN')


def test_not_forced_turn_unchanged(monkeypatch):
    monkeypatch.setenv('MCTS_OWN_PLAN', '1')
    s = _rain_snap()
    s.force_switch = (False, False)
    js = _joints()
    assert X.filter_forced_switch(s, js) is js
    monkeypatch.delenv('MCTS_OWN_PLAN')


def test_preview_bonus_and_plan_only_for_auto_field():
    s = _rain_snap()
    team = list(s.our.active) + list(s.our.bench)
    assert X.own_field_plan(team).plan.name == 'lluvia'
    pf = X.own_plan_formation(team, list(s.foe.active))
    assert pf is not None and X.preview_bonus(pf, pf) == X.OWN_PLAN_PREVIEW_W
    assert X.preview_bonus((pf[1], pf[0]) + pf[2:], pf) == X.OWN_PLAN_PREVIEW_W
    assert X.preview_bonus((9, 8, 7, 6), pf) == 0.0
    tw = [_mon('Talonflame', ('tailwind', 'bravebird'), ability='Gale Wings'),
          _mon('Kingambit', ('kowtowcleave', 'suckerpunch'), ability='Supreme Overlord')]
    assert X.own_field_plan(tw) is None                         # Tailwind no es clima / campo al entrar


def test_preview_adds_own_plan_and_bonus(monkeypatch):
    from showdown.rl.mcts_puct.search_preview import SearchPreviewConfig, choose_formation
    monkeypatch.delenv('MCTS_ARCH', raising=False)
    monkeypatch.delenv('MCTS_OWN_PLAN', raising=False)
    s = _rain_snap()
    ours = [_mon('Pelipper', ('hurricane', 'weatherball', 'tailwind', 'protect'), ability='Drizzle'),
            _mon('Basculegion', ('wavecrash', 'lastrespects', 'aquajet', 'protect'), ability='Swift Swim'),
            _mon('Archaludon', ('electroshot', 'dracometeor', 'flashcannon', 'protect'), ability='Stamina'),
            _mon('Gholdengo', ('makeitrain', 'shadowball', 'nastyplot', 'protect'), ability='Good as Gold'),
            _mon('Rillaboom', ('fakeout', 'grassyglide'), ability='Grassy Surge'),
            _mon('Incineroar', ('fakeout', 'flareblitz'), ability='Intimidate')]
    foes = list(s.foe.active) + [_mon('Kingambit', ('kowtowcleave', 'suckerpunch')),
                                 _mon('Dragonite', ('extremespeed', 'tailwind')),
                                 _mon('Garchomp', ('earthquake', 'dragonclaw')),
                                 _mon('Sneasler', ('fakeout', 'closecombat'))]
    for m in ours + foes:
        m.types = m.types or ('Normal',)
    cfg = SearchPreviewConfig(n_rollouts=1, turns=1, deadline_sec=60)
    rf = lambda reqs: [(20, 20)] * len(reqs)  # noqa: E731
    _o, off = choose_formation(ours, foes, cfg, ranges_fn=rf)
    monkeypatch.setenv('MCTS_OWN_PLAN', '1')
    order, on = choose_formation(ours, foes, cfg, ranges_fn=rf)
    assert not off.fallback and not on.fallback
    pf = X.own_plan_formation(ours, foes)
    assert pf in on.values and pf[0] in (1, 2) and pf[1] in (1, 2)   # Pelipper + Basculegion
    for f, v in on.values.items():
        if f in off.values:
            assert abs(v - off.values[f] - X.preview_bonus(f, pf)) < 1e-9
