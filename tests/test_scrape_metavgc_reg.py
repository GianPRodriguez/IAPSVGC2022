"""Scraper de MetaVGC por regulación (M-C por defecto, M-D con --reg md)."""
from showdown.inference_sim import scrape_metavgc as S


def test_reg_switch():
    try:
        S.set_reg('mc')
        assert S.OUT.name == 'metavgc_regmc_teams.json'
        assert S.is_reg_mc_page('x pokemonchampions-regc y') and not S.is_reg_mc_page('pokemonchampions-regd')
        assert S.is_reg_mc_slug('team-by-a-at-reg-m-c-3')
        S.set_reg('md')
        assert S.OUT.name == 'metavgc_regmd_teams.json'
        assert S.is_reg_mc_page('pokemonchampions-regd') and not S.is_reg_mc_page('pokemonchampions-regc')
        assert S.is_reg_mc_slug('froslass-mega-by-a-at-metavgc-arena-6-reg-m-d-10')
        assert not S.is_reg_mc_slug('team-by-a-at-reg-m-c-3')
    finally:
        S.set_reg('mc')


def test_floette_eternal():
    assert S.clean_species('Floette Eternal') == 'Floette-Eternal'
