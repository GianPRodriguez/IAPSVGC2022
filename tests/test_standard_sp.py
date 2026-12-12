"""Una sola fuente de SP (protocolo §4.49, enmienda A): ``standard_sp`` = lo que usó la conversión de repeticiones."""
import json

import pytest

from showdown import meta_sp_prior as M


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ('META_SP_PRIOR_POOL', 'PS_TEAM_POOL', 'PS_TEAM_SPLIT'):
        monkeypatch.delenv(k, raising=False)
    yield
    monkeypatch.undo()
    M.load_meta_sp_prior(force=True)


def test_matches_conversion_default_sp():
    """Con el compendio completo cargado (como al convertir), default_sp y standard_sp coinciden en todo."""
    from showdown.human_bc.convert import default_sp
    M.load_meta_sp_prior(force=True)
    rows = json.loads(M._JSON_PATH.read_text(encoding='utf-8'))
    pairs = {(m['species'], m.get('nature') or '') for t in rows for m in t.get('mons') or []}
    pairs |= {(s, n) for s, _ in list(pairs)[:40] for n in ('Modest', 'Bold', 'Careful', 'Adamant', 'Hasty')}
    pairs |= {('Regidrago', 'Modest'), ('Heatran', 'Calm'), ('Regieleki', 'Timid')}
    assert len(pairs) > 100
    for s, n in pairs:
        assert M.standard_sp(s, n) == default_sp(s, n), (s, n)


def test_independent_of_loaded_prior(monkeypatch):
    """El prior global cargado con otro grupo o con el pool no cambia standard_sp."""
    ref = {s: M.standard_sp(s, 'Adamant') for s in ('Incineroar', 'Rillaboom', 'Regidrago')}
    monkeypatch.setenv('PS_TEAM_SPLIT', 'train')
    M.load_meta_sp_prior(force=True)
    assert {s: M.standard_sp(s, 'Adamant') for s in ref} == ref


def test_unknown_species_uses_nature_rule():
    assert M.standard_sp('Regidrago', 'Modest') == {'hp': 2, 'atk': 0, 'def': 0, 'spa': 32, 'spd': 0, 'spe': 32}
    assert M.standard_sp('Heatran', 'Calm') == {'hp': 32, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 32, 'spe': 2}


def test_mega_names_fall_back_to_base():
    idx = M._standard_index()
    base = next(s for s in ('charizard', 'gengar', 'kangaskhan', 'metagross') if s in idx)
    assert M.standard_sp(base + 'megay', 'Timid') == M.standard_sp(base, 'Timid')
    assert M.standard_sp(base.capitalize() + '-Mega-Y', 'Timid') == M.standard_sp(base, 'Timid')


def test_standard_mode_fixes_beliefs():
    from showdown.inference_sim.validated_greedy_player import SP_INFO_MODES, apply_sp_info_mode
    from showdown.stat_inference import TeamStatBeliefs, StatBelief

    assert 'standard' in SP_INFO_MODES
    beliefs = TeamStatBeliefs()
    b = StatBelief('regidrago', {'hp': 200, 'atk': 100, 'def': 50, 'spa': 100, 'spd': 50, 'spe': 80}, 'Modest')
    beliefs.beliefs['regidrago'] = b

    class _B:
        stat_beliefs = beliefs
    apply_sp_info_mode(_B(), 'standard', lambda: None)
    assert beliefs.inference_off
    assert {k: next(iter(v)) for k, v in b.candidates.items()} == M.standard_sp('Regidrago', 'Modest')
