"""Opción 2 (protocolo §4.48, rl_env_spec v1.46): efectos de campo cruzados en las matrices de la vista previa."""
import numpy as np
import pytest

from showdown.rl import team_preview_obs as P
from showdown.rl.team_preview_obs import (
    FIELD_TEAM_WEIGHT, FieldState, PreviewMonFeat, PreviewObsBundle, encode_preview_obs, expected_damage_frac,
    mon_profile, obs_field_scope, pair_matrices, preview_obs_scope, speed_relation,
)

STATS = {'hp': 180, 'atk': 120, 'def': 100, 'spa': 120, 'spd': 100, 'spe': 100}


def mon(species, item=None, ability=None, moves=(), stats=None):
    return PreviewMonFeat(species=species, item=item, ability=ability, nature='Hardy', moves=tuple(moves),
                          stats=dict(stats or STATS))


PRIMARINA = mon('Primarina', 'Sitrus Berry', 'Liquid Voice', ('Hydro Pump', 'Protect'))
CHARIZARD_Y = mon('Charizard', 'Charizardite Y', 'Blaze', ('Heat Wave', 'Protect'))
INCINEROAR = mon('Incineroar', 'Sitrus Berry', 'Intimidate', ('Flare Blitz', 'Fake Out'))
FILLER = mon('Garchomp', 'Life Orb', 'Rough Skin', ('Stomping Tantrum', 'Protect'))


def team(*mons):
    return list(mons) + [None] * (6 - len(mons))


def test_off_is_unchanged():
    our, foe = [PRIMARINA, INCINEROAR, FILLER], [CHARIZARD_Y, FILLER, INCINEROAR]
    with obs_field_scope(False):
        base = pair_matrices(our, foe)
    for a, b in zip(base, pair_matrices(our, foe, field=False)):
        assert np.array_equal(a, b)
    with obs_field_scope(False):
        o = encode_preview_obs(PreviewObsBundle(our=our, foe=foe))
    assert o.shape == (P.OBS_DIM,)


def test_drought_mega_halves_water_against_it():
    a, b = mon_profile(PRIMARINA), mon_profile(CHARIZARD_Y)
    assert b.ability == 'drought'  # habilidad de la Mega
    plain = expected_damage_frac(a, b)
    sun = expected_damage_frac(a, b, FieldState('sun'))
    assert sun == pytest.approx(0.5 * plain, rel=0.05)
    d_on = pair_matrices(team(PRIMARINA), team(CHARIZARD_Y), field=True)[0][0, 0]
    assert d_on == pytest.approx(sun, rel=1e-5)  # el que pone el sol es parte del par: peso 1


def test_teammate_sun_mixes_with_team_weight():
    our = [INCINEROAR, CHARIZARD_Y]
    foe = [FILLER]
    off = pair_matrices(our, foe, field=False)[0][0, 0]
    on = pair_matrices(our, foe, field=True)[0][0, 0]
    sun = expected_damage_frac(mon_profile(INCINEROAR), mon_profile(FILLER), FieldState('sun'))
    assert on == pytest.approx((1 - FIELD_TEAM_WEIGHT) * off + FIELD_TEAM_WEIGHT * sun, rel=1e-5)
    assert on > off


def test_weather_speed_and_negation():
    chloro = mon('Venusaur', 'Sitrus Berry', 'Chlorophyll', ('Giga Drain',), {**STATS, 'spe': 80})
    other = mon('Garchomp', 'Sitrus Berry', 'Rough Skin', ('Earthquake',), {**STATS, 'spe': 120})
    pa, pb = mon_profile(chloro), mon_profile(other)
    assert speed_relation(pa, pb) < 0
    assert speed_relation(pa, pb, FieldState('sun')) > 0
    neg = mon_profile(mon('Golduck', 'Sitrus Berry', 'Cloud Nine', ('Surf',), {**STATS, 'spe': 100}))
    assert speed_relation(pa, neg, FieldState('sun')) < 0  # Cloud Nine anula el clima


def test_terrain_and_aura():
    raichu = mon('Raichu', 'Raichunite X', 'Static', ('Thunderbolt',))
    pr = mon_profile(raichu)
    assert pr.ability == 'electricsurge'
    tgt = mon_profile(mon('Gyarados', 'Sitrus Berry', 'Intimidate', ('Waterfall',)))
    pz = mon_profile(mon('Pikachu', 'Light Ball', 'Static', ('Thunderbolt',)))
    assert expected_damage_frac(pz, tgt, FieldState(terrain='electric')) > expected_damage_frac(pz, tgt)
    fairy = mon_profile(mon('Primarina', 'Sitrus Berry', 'Torrent', ('Moonblast',)))
    tgt2 = mon_profile(mon('Garchomp', 'Sitrus Berry', 'Rough Skin', ('Earthquake',)))
    base = expected_damage_frac(fairy, tgt2)
    assert expected_damage_frac(fairy, tgt2, FieldState(aura=(('fairy', 1.0),))) == pytest.approx(base * 4 / 3, rel=0.03)


def test_scope_in_frozen_policy(tmp_path):
    from showdown.rl.frozen_preview import FrozenPreviewPolicy
    from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent, PreviewPPOConfig
    ck = tmp_path / 'f.pt'
    PreviewPPOAgent(PreviewPPOConfig(canonical=True, obs_field=True)).save(ck)
    pol = FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint=str(ck))
    assert pol.available and pol.obs_field
    old = tmp_path / 'o.pt'
    PreviewPPOAgent(PreviewPPOConfig(canonical=True)).save(old)
    pol2 = FrozenPreviewPolicy(kind='team_preview_ppo', checkpoint=str(old))
    assert pol2.available and not pol2.obs_field
    our, foe = [PRIMARINA, INCINEROAR], [CHARIZARD_Y, FILLER]
    with preview_obs_scope(True, True):
        on = encode_preview_obs(PreviewObsBundle(our=our, foe=foe))
    with preview_obs_scope(True, False):
        off = encode_preview_obs(PreviewObsBundle(our=our, foe=foe))
    assert not np.array_equal(on, off)
