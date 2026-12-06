"""Nota de §5.42: currículo de trick room al entrenar la vista previa (PREVIEW_TR_CURRICULUM)."""
import numpy as np

from showdown.rl import team_preview_env as E
from showdown.rl.foe_pool import _plan_class


def _env():
    env = E.TeamPreviewEnv.__new__(E.TeamPreviewEnv)
    env._rng = np.random.default_rng(0)
    env._teams = None
    return env


def test_off_keeps_draw(monkeypatch):
    monkeypatch.delenv('PREVIEW_TR_CURRICULUM', raising=False)
    monkeypatch.delenv('PREVIEW_FOE_ARQ4_WEIGHTS', raising=False)
    a = [_env()._sample_metavgc_context()['foe_team'] for _ in range(1)]
    e1, e2 = _env(), _env()
    assert [e1._sample_metavgc_context()['foe_team'] for _ in range(20)] == \
        [e2._sample_metavgc_context()['foe_team'] for _ in range(20)] and a


def test_on_raises_tr_rate(monkeypatch):
    monkeypatch.delenv('PREVIEW_FOE_ARQ4_WEIGHTS', raising=False)
    monkeypatch.setenv('PREVIEW_TR_CURRICULUM', '0.6')
    env = _env()
    teams = {t.name: t for t in env._metavgc_teams()}
    foes = [env._sample_metavgc_context()['foe_team'] for _ in range(300)]
    rate = sum(_plan_class(teams[f]) == 'trick_room' for f in foes) / len(foes)
    assert 0.5 < rate < 0.72  # 0,6 + 0,4 × ~6,5 %
