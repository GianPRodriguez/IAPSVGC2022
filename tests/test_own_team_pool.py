"""Pool de equipos propios (protocolo §4.54, corte del 20-12): carga, sorteo por partida y exclusión como rival."""
import shutil

import pytest

from showdown.inference_sim import team_factory as TF
from showdown.rl.pokeenv_backend import pick_own_team

A, B = 'showdown/rl/data/md_team_a.txt', 'showdown/rl/data/md_team_b.txt'


@pytest.fixture
def pool(tmp_path, monkeypatch):
    # La cola del servidor exporta PS_TEAM_EXCLUDE_DIR (pool5, con el Equipo B): el test parte sin exclusión.
    monkeypatch.delenv('PS_TEAM_EXCLUDE_DIR', raising=False)
    TF._excluded_sigs.cache_clear()
    shutil.copy(B, tmp_path / 'tailwind.txt')
    shutil.copy(A, tmp_path / 'atail.txt')
    return tmp_path


def test_file_is_single_team():
    t = TF.load_agent_team(A)
    assert not isinstance(t, list) and len(t.mons) == 6


def test_dir_is_sorted_pool(pool):
    t = TF.load_agent_team(pool)
    assert [x.name for x in t] == ['atail', 'tailwind']


def test_empty_dir_fails(tmp_path):
    with pytest.raises(ValueError):
        TF.load_agent_team(tmp_path)


def test_pick_is_deterministic_by_seed_and_covers_pool(pool):
    t = TF.load_agent_team(pool)
    assert pick_own_team(t, 7) is pick_own_team(t, 7)
    assert {pick_own_team(t, s).name for s in range(40)} == {'atail', 'tailwind'}
    single = TF.load_agent_team(A)
    assert pick_own_team(single, 3) is single
    assert pick_own_team(None, 3) is None


def test_exclude_dir_removes_same_sheet(pool, monkeypatch):
    teams = [TF.load_team_file(A), TF.load_team_file(B)]
    monkeypatch.setattr(TF, '_active_teams_all', lambda: teams)
    monkeypatch.setattr('showdown.inference_sim.team_split.filter_teams', lambda ts, which=None: list(ts))
    assert len(TF.active_teams('train')) == 2
    (pool / 'atail.txt').unlink()
    TF._excluded_sigs.cache_clear()
    monkeypatch.setenv('PS_TEAM_EXCLUDE_DIR', str(pool))
    left = TF.active_teams('train')
    assert [x.name for x in left] == ['md_team_a']


def test_exclude_dir_also_filters_human_teams(pool, monkeypatch):
    from showdown.human_bc import teams as HT
    a, b = TF.load_team_file(A), TF.load_team_file(B)
    monkeypatch.setattr(HT, '_load', lambda p: [('tailwind', a), ('tailwind', b)])
    monkeypatch.setattr(HT, 'teams_path', lambda: __import__('pathlib').Path(__file__))
    assert len(HT.human_teams()) == 2
    (pool / 'atail.txt').unlink()
    TF._excluded_sigs.cache_clear()
    monkeypatch.setenv('PS_TEAM_EXCLUDE_DIR', str(pool))
    assert [t.name for t in HT.human_teams()] == ['md_team_a']
