"""Dex por regulación (CHAMPIONS_DEX): M-C por defecto, M-D con las Megas nuevas."""
import pytest

from showdown.rl import team_preview_obs as P


@pytest.fixture
def reg(monkeypatch):
    def _set(value):
        if value is None:
            monkeypatch.delenv('CHAMPIONS_DEX', raising=False)
        else:
            monkeypatch.setenv('CHAMPIONS_DEX', value)
        P._dex.cache_clear()
        P._profile_cached.cache_clear()
    yield _set
    monkeypatch.delenv('CHAMPIONS_DEX', raising=False)
    P._dex.cache_clear()
    P._profile_cached.cache_clear()


def test_default_is_mc(reg):
    reg(None)
    assert P.dex_regulation() == 'mc'
    assert P._dex()['meta']['ps_commit'] == '5b01be810'
    assert P._dex()['species']['heatranmega']['abilities'] == {'0': 'Flash Fire', 'H': 'Flame Body'}


def test_md_megas(reg):
    reg('md')
    d = P._dex()
    assert d['meta']['ps_commit'] == '7aa073fb2'
    assert d['species']['heatranmega']['abilities'] == {'0': 'Water Compaction'}
    for form in ('curly', 'droopy', 'stretchy'):
        assert d['species'][f'tatsugiri{form}mega']['abilities'] == {'0': 'Special Order'}
    assert 'specialorder' in d['abilities']
    for stone in ('heatranite', 'tatsugirinite', 'latiasite', 'latiosite'):
        assert not d['items'][stone].get('isNonstandard')
    assert P.mega_species_id('heatran', 'heatranite') == 'heatranmega'
    assert P.mega_species_id('latias', 'latiasite') == 'latiasmega'


def test_bad_value(reg):
    reg('mz')
    with pytest.raises(ValueError):
        P.dex_regulation()


def test_md_ability_flags():
    idx = {k: i for i, k in enumerate(P.ABILITY_FLAGS)}
    f, _ = P._ability_flags('specialorder')
    assert f[idx['power']] == 1.0
    f, _ = P._ability_flags('watercompaction')
    assert f[idx['bulk']] == 1.0
