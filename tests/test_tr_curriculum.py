"""Opción D (§4.42): currículo de trick room en el sorteo del equipo rival."""
from showdown.rl import foe_pool as F


def test_off_by_default(monkeypatch):
    monkeypatch.delenv('RL_TR_CURRICULUM', raising=False)
    foe = object()
    assert F.maybe_tr_curriculum_foe(1, 'train', 'human_bc', foe) is foe


def test_on_only_for_listed_foes_and_training(monkeypatch):
    monkeypatch.setenv('RL_TR_CURRICULUM', '1')
    foe = object()
    got = F.maybe_tr_curriculum_foe(3, 'train', 'human_bc', foe)
    assert got is not foe and F._plan_class(got) == 'trick_room'
    assert F.maybe_tr_curriculum_foe(3, 'eval', 'human_bc', foe) is foe  # evaluación intacta
    assert F.maybe_tr_curriculum_foe(3, 'train', 'greedy_solo', foe) is foe  # rival no listado
    monkeypatch.setenv('RL_TR_CURRICULUM_FOES', 'greedy_solo')
    assert F._plan_class(F.maybe_tr_curriculum_foe(3, 'train', 'greedy_solo', foe)) == 'trick_room'


def test_rate_and_not_our_team(monkeypatch):
    monkeypatch.setenv('RL_TR_CURRICULUM', '0.4')
    foe = object()
    pool = F.base_pool('train')
    ours = next(m for m in pool if F._plan_class(m) == 'trick_room')
    from showdown.inference_sim.team_split import team_key
    hits = [F.maybe_tr_curriculum_foe(s, 'train', 'human_bc', foe, ours) for s in range(2000)]
    swapped = [h for h in hits if h is not foe]
    assert 0.36 < len(swapped) / len(hits) < 0.44
    assert all(team_key(h) != team_key(ours) for h in swapped)
