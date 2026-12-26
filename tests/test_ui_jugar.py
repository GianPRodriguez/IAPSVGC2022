"""Página Jugar de la UI Streamlit: lector del export (sin SP), nombres de sprites y la página en Reg M-D."""
from __future__ import annotations

from pathlib import Path

import pytest

from showdown.ui.team_view import parse_export, sprite_id

ROOT = Path(__file__).resolve().parents[1]

EXPORT = """Raichu @ Raichunite Y
Ability: Lightning Rod
Level: 50
EVs: 32 HP / 1 Def / 10 SpD / 23 Spe
Timid Nature
- Zap Cannon
- Focus Blast
- Protect
- Fake Out

Sparky (Arcanine-Hisui) (M) @ Sitrus Berry
Ability: Intimidate
EVs: 32 HP
Adamant Nature
- Rock Slide
- Flare Blitz
"""


def test_parse_export_reads_species_item_ability_nature_moves():
    mons = parse_export(EXPORT)
    assert [m['species'] for m in mons] == ['Raichu', 'Arcanine-Hisui']
    assert mons[0]['item'] == 'Raichunite Y'
    assert mons[0]['ability'] == 'Lightning Rod'
    assert mons[0]['nature'] == 'Timid'
    assert mons[0]['moves'] == ['Zap Cannon', 'Focus Blast', 'Protect', 'Fake Out']
    assert mons[1]['item'] == 'Sitrus Berry'


def test_parse_export_hides_stat_points():
    for mon in parse_export(EXPORT):
        assert not any('EVs' in str(v) or '32 HP' in str(v) for v in mon.values())


@pytest.mark.parametrize('species,expected', [
    ('Arcanine-Hisui', 'arcanine-hisui'),
    ('Charizard-Mega-Y', 'charizard-megay'),
    ('Urshifu-Rapid-Strike', 'urshifu-rapidstrike'),
    ("Farfetch’d", 'farfetchd'),
    ('Rillaboom', 'rillaboom'),
])
def test_sprite_id(species, expected):
    assert sprite_id(species) == expected


def test_formats_are_reg_md():
    from showdown.ui import battle_bridge, rl_bridge
    assert battle_bridge.FORMAT_FIXED == 'gen9championsvgc2026regmdbo3'
    assert rl_bridge.FORMAT == 'gen9championsvgc2026regmdbo3'


def test_content_covers_all_agents():
    from showdown.ui.content.agents_v2_es import AGENT_LETTERS, AGENTS_V2, FODA, POR_DENTRO, PREVIEWS
    for k in AGENT_LETTERS:
        assert POR_DENTRO[k] and set(FODA[k]) == {'F', 'O', 'D', 'A'}
        assert AGENTS_V2[k]['preview'] in PREVIEWS
        assert AGENTS_V2[k]['preview_nombre'] and AGENTS_V2[k]['preview_como']   # fichas autocontenidas
        texto = ' '.join(str(v) for v in AGENTS_V2[k].values()) + POR_DENTRO[k]
        assert 'el mismo texto' not in texto


def test_jugar_page_lists_11_agents_without_server_choice(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import showdown.ui.battle_bridge as bb
    monkeypatch.setattr(bb, 'load_bot_credentials', lambda: ('bot', 'x', ''))
    at = testing.AppTest.from_file(str(ROOT / 'showdown' / 'ui' / 'pages' / '2_Jugar.py'), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.selectbox[0].options) == 11
    assert all('Servidor' not in r.label for r in at.radio)
    assert all('11 agentes' not in e.label for e in at.expander)
    assert [b.label for b in at.button] == ['Invitar a BO3']   # A se puede invitar
    at.selectbox[0].set_value('G').run()
    assert not at.exception
    assert not at.button                                         # G solo tiene ficha: sin invitación
    assert any('todavía no se puede invitar' in i.value for i in at.info)


def test_inicio_status_cards_and_links(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import showdown.ui.battle_bridge as bb
    monkeypatch.setattr(bb, 'load_bot_credentials', lambda: ('', '', ''))
    at = testing.AppTest.from_file(str(ROOT / 'showdown' / 'ui' / 'app.py'), default_timeout=60)
    at.run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics['Agentes listos'] == '4 / 11'
    assert metrics['Bot'] == '—'
    assert [b.label for b in at.button] == ['Ir a Jugar →', 'Abrir Laboratorio →']
    assert all('Público' not in m.value for m in at.markdown)


def test_jugar_sample_team_shows_ready_line(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import showdown.ui.battle_bridge as bb
    import showdown.ui.team_view as tv
    monkeypatch.setattr(bb, 'load_bot_credentials', lambda: ('bot', 'x', ''))
    monkeypatch.setattr(tv, 'sprite_url', lambda species: None)        # sin red en los tests
    at = testing.AppTest.from_file(str(ROOT / 'showdown' / 'ui' / 'pages' / '2_Jugar.py'), default_timeout=60)
    at.run()
    at.radio[0].set_value('Equipo A').run()
    assert not at.exception
    assert any(s.value.startswith('Equipo listo: ') and s.value.count(',') == 5 for s in at.success)
