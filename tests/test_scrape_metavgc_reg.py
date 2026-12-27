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


def test_md_evidence():
    try:
        S.set_reg('md')
        assert S.has_reg_evidence({'name': 'x at Alpensee Tour (Reg M-D) #86', 'slug': 'a-by-b-at-alpensee-tour-reg-m-d-86'})
        assert S.has_reg_evidence({'name': 'ApexVGC REG MD TOUR-1', 'slug': 'x'})
        assert not S.has_reg_evidence({'name': '#3-5-0 at 2027 Las Vegas Pokémon VGC Regional',
                                       'slug': 'a-by-b-at-2027-las-vegas-pokemon-vgc-regional-championships'})
        assert not S.has_reg_evidence({'name': 'reg mdx', 'slug': 'x'})
        S.set_reg('mc')
        assert S.has_reg_evidence({'name': 'cualquiera', 'slug': 'x'})
    finally:
        S.set_reg('mc')


def _page(evs, fmt='pokemonchampions-regd'):
    import json
    mon = lambda i: {'name': f'Mon{i}', 'description': f'Ability: A | Item: I{i} | Nature: Jolly | Moves: M{i}, N, O, P'}  # noqa: E731
    ld = json.dumps({'mainEntity': {'@type': 'SportsTeam', 'member': [mon(i) for i in range(6)]}})
    pay = ''.join(json.dumps({'moves': [f'M{i}', 'N', 'O', 'P'], 'nature': 'Jolly', 'evs': e}, separators=(',', ':')) for i, e in enumerate(evs))
    tit = ''.join(f'<i title="EVs: {e["hp"]} HP"></i>' for e in evs if e)
    return f'<title>T</title><script type="application/ld+json">{ld}</script>{tit}{fmt}' + pay.replace('"', '\\"')


def test_missing_spreads_are_matched_by_moves():
    full = [{'hp': i + 1, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0} for i in range(6)]
    t = S.parse_team_page('x/a-by-b', _page(full))
    assert [m['sp']['hp'] for m in t['mons']] == [1, 2, 3, 4, 5, 6] and not any(m.get('sp_estimado') for m in t['mons'])
    gap = [full[0], None, *full[2:]]
    t = S.parse_team_page('x/a-by-b', _page(gap))   # sin el arreglo, el reparto del 3.º caía en el 2.º
    assert [m['sp']['hp'] for m in t['mons']][2:] == [3, 4, 5, 6] and sum(t['mons'][1]['sp'].values()) > 0
    assert [bool(m.get('sp_estimado')) for m in t['mons']] == [False, True, False, False, False, False]
    assert S.parse_team_page('x/a-by-b', _page([None] * 6)) is None


def test_sitemap_is_complete_and_resumable(monkeypatch, tmp_path):
    ev = lambda n: [{'hp': n, 'atk': i, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0} for i in range(6)]  # noqa: E731
    pages = {'a-by-x-at-cup-reg-m-d-1': _page(ev(1)), 'b-by-x-at-cup-reg-m-d-1': _page(ev(1)),   # mismo contenido
             'c-by-x-at-cup-reg-m-d-2': _page(ev(2), 'pokemonchampions-regd pokemonchampions-regc'),
             'd-by-x-at-cup-reg-m-d-3': _page(ev(3), 'pokemonchampions-regc'), 'e-by-x-at-2027-regional': _page(ev(4))}
    fail, asked = {'c-by-x-at-cup-reg-m-d-2'}, []

    def fake(url, tries=3, timeout=0):
        s = url.rsplit('/', 1)[-1]
        if s == 'sitemap.xml':
            return ''.join(f'<loc>https://metavgc.com{q}/teams/{k}</loc>' for k in pages for q in ('', '/es'))
        asked.append(s)
        if s in fail:
            raise OSError('sin red')
        return pages[s]
    monkeypatch.setattr(S, '_fetch_retry', fake)
    try:
        S.set_reg('md')
        out = tmp_path / 'md.json'
        r = S.append_from_sitemap(out)
        assert (r['de_la_regulacion'], r['nuevos'], r['repetido'], r['otro formato'], r['errores']) == (4, 1, 1, 1, 1)
        fail.clear(), asked.clear()
        r = S.append_from_sitemap(out)
        assert asked == ['c-by-x-at-cup-reg-m-d-2'] and r['total'] == 2
    finally:
        S.set_reg('mc')
