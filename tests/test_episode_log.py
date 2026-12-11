"""Registro por partida de los entrenamientos (``showdown/rl/episode_log.py``, protocolo §4.53)."""
import json
from types import SimpleNamespace

import pytest

from showdown.rl import episode_log as EL


@pytest.fixture()
def team():
    from showdown.inference_sim.team_factory import active_teams
    return active_teams('all')[0]


def _read(tmp_path, name):
    return [json.loads(x) for p in tmp_path.glob(f'{name}.*.jsonl') for x in p.read_text(encoding='utf-8').splitlines()]


def _env(team, split=None):
    return SimpleNamespace(backend=SimpleNamespace(
        _team_split=split, last_foe_meta=team, _preview_policy=SimpleNamespace(last_order=(3, 1, 2, 6))))


def test_off_by_default(tmp_path, monkeypatch, team):
    monkeypatch.delenv(EL.COMBAT_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    EL.log_combat(_env(team), {'outcome': 1.0}, 'greedy_joint')
    assert not list(tmp_path.iterdir())


def test_combat_line_has_class_and_regulation(tmp_path, monkeypatch, team):
    monkeypatch.setenv(EL.COMBAT_VAR, str(tmp_path / 'ppo'))
    EL.log_combat(_env(team), {'outcome': 1.0, 'turn': 7, 'series': {'partida': 2}}, 'human_bc')
    EL.log_combat(_env(team, 'val'), {'outcome': -1.0}, 'greedy_joint')
    a, b = _read(tmp_path, 'ppo')
    assert a['rival'] == 'human_bc' and a['grupo'] == 'entrenamiento' and b['grupo'] == 'val'
    assert a['clase_equipo'] in ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')
    assert a['regulacion_equipo'] == 'mc' and a['formacion'] == '3126' and a['partida'] == 2 and a['turnos'] == 7
    assert a['resultado'] == 1.0 and b['resultado'] == -1.0


def test_preview_line(tmp_path, monkeypatch, team):
    monkeypatch.setenv(EL.PREVIEW_VAR, str(tmp_path / 'pv'))
    EL.log_preview([({'foe_meta': team}, 0, None), ({'foe_meta': team}, None, None)], [1.0, -1.0])
    a, b = _read(tmp_path, 'pv')
    assert len(a['formacion']) == 4 and b['formacion'] is None and b['premio'] == -1.0 and a['clase_equipo']


def test_failure_never_raises(monkeypatch, tmp_path, team):
    monkeypatch.setenv(EL.COMBAT_VAR, str(tmp_path / 'no_existe' / 'x'))
    EL.log_combat(_env(team), {'outcome': 1.0}, 'greedy_joint')


def test_vec_env_writes_one_line_per_episode(tmp_path, monkeypatch):
    from showdown.rl.vec_env import EnvSpec, _EnvRunner
    monkeypatch.setenv(EL.COMBAT_VAR, str(tmp_path / 'mock'))
    r = _EnvRunner(EnvSpec(opponent='mock', mock_max_turns=2), seed=0)
    r.reset()
    done = 0
    for _ in range(12):
        out = r.step((0, 0), None)
        done += bool(out['terminated'] or out['truncated'])
    assert done and len(_read(tmp_path, 'mock')) == done
