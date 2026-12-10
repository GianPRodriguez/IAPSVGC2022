"""Prior de SP con los equipos del pool v2 (META_SP_PRIOR_POOL, para G y H en M-D)."""
import json

import pytest

from showdown import meta_sp_prior as M
from showdown.inference_sim.pool_v2 import POOL_PATH
from showdown.inference_sim.team_split import split_keys


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ('META_SP_PRIOR_POOL', 'PS_TEAM_POOL', 'PS_TEAM_SPLIT'):
        monkeypatch.delenv(k, raising=False)
    yield
    monkeypatch.undo()
    M.load_meta_sp_prior(force=True)


def test_off_by_default(monkeypatch):
    base = M.load_meta_sp_prior(force=True)
    monkeypatch.setenv('META_SP_PRIOR_POOL', '1')  # sin pool v2 no hace nada
    assert M.load_meta_sp_prior() == base and not M.pool_sources_on()


def test_pool_v2_covers_every_team(monkeypatch):
    monkeypatch.setenv('PS_TEAM_POOL', 'v2')
    M.load_meta_sp_prior(force=True)
    monkeypatch.setenv('META_SP_PRIOR_POOL', '1')
    n = M.load_meta_sp_prior()  # sin force: cambiar la bandera recarga
    rows = M._pool_rows()
    assert len(rows) == len(json.loads(POOL_PATH.read_text(encoding='utf-8'))['regulacion'])
    assert n == sum(len(t['mons']) for t in rows)
    assert all(M._species_marginal.get(M._norm(m['species'])) for t in rows for m in t['mons'])


def test_eval_only_sees_train(monkeypatch):
    monkeypatch.setenv('PS_TEAM_POOL', 'v2')
    monkeypatch.setenv('META_SP_PRIOR_POOL', '1')
    monkeypatch.setenv('PS_TEAM_SPLIT', 'eval')
    from showdown.inference_sim.team_split import team_key
    train = split_keys('train')
    assert M.load_meta_sp_prior(force=True) == sum(len(t['mons']) for t in M._pool_rows() if team_key(t) in train)
