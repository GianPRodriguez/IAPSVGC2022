"""Interfaz en dos idiomas y página Partidas (lector de repeticiones, sin nombres de cuentas)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / 'showdown' / 'ui'
SPANISH = re.compile(r'[¿¡ñáíóú]|\b(el|los|las|una|para|con|que|del|equipo|agente|turno|partida)\b', re.I)

REPLAY = """<script type="text/plain" class="battle-log-data">
|uhtml|bestof|<h2><strong>Game 2</strong> of <a href="/game-bestof3-gen9championsvgc2026regmdbo3-123">a best-of-3</a></h2>
|player|p1|HumanName|1|1011
|player|p2|BotName|2|1004
|poke|p1|Garchomp, L50, M|
|poke|p2|Torkoal, L50, M|
|teamsize|p1|4
|teamsize|p2|4
|start
|switch|p1a: Garchomp|Garchomp, L50, M|100/100
|switch|p1b: Gyarados|Gyarados, L50, F|100/100
|switch|p2a: Torkoal|Torkoal, L50, M|160/160
|switch|p2b: Nick|Dragapult, L50, M|196/196
|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Torkoal
|turn|1
|
|move|p1b: Gyarados|Protect|p1b: Gyarados
|-singleturn|p1b: Gyarados|Protect
|move|p2b: Nick|Aura Sphere|p1a: Garchomp
|-supereffective|p1a: Garchomp|1
|-damage|p1a: Garchomp|0 fnt
|faint|p1a: Garchomp
|move|p2a: Torkoal|Hurricane|p1b: Gyarados
|-activate|p1b: Gyarados|move: Protect
|
|upkeep
|
|switch|p1a: Umbreon|Umbreon, L50|100/100
|turn|2
|
|move|p1b: Gyarados|Hyper Voice|p2a: Torkoal|[spread] p2a
|-damage|p2a: Torkoal|80/160
|win|%s
</script>"""


def test_parse_game_reward_and_anonymity():
    from showdown.ui.replay_view import parse_game
    g = parse_game(REPLAY % 'BotName', 'Bot Name')
    assert (g.series, g.game, g.won, len(g.turns)) == ('123', 2, True, 2)
    t1, t2 = g.turns
    assert t1.reward == pytest.approx(20.0)            # KO 0,15 + 100 % de vida × 0,05
    assert t2.reward == pytest.approx(100.0)           # ganar; el daño propio no resta en la candidata 2
    assert g.turns[-1].total == pytest.approx(120.0)
    ko = next(a for a in t1.actions if a.name == 'Aura Sphere')
    assert (ko.who, ko.species) == ('yo', 'Dragapult')
    assert ko.hits[0].ko and ko.hits[0].tags == ['supereffective'] and ko.hits[0].loss == pytest.approx(1.0)
    assert next(a for a in t1.actions if a.name == 'Hurricane').hits[0].tags == ['protected']
    assert t2.end.left('rival', 4) == pytest.approx(3.0) and t2.end.left('yo', 4) == pytest.approx(3.5)
    assert 'HumanName' not in repr(g) and 'BotName' not in repr(g)


def test_parse_game_loss_and_unknown_account():
    from showdown.ui.replay_view import parse_game
    assert parse_game(REPLAY % 'HumanName', 'BotName').turns[-1].reward == pytest.approx(-100.0)
    assert parse_game(REPLAY % 'BotName', 'otra') is None


def test_english_content_mirrors_spanish():
    from showdown.ui.content import agents_v2_en as en, agents_v2_es as es
    for name in ('FAMILIES', 'PREVIEWS', 'AGENTS_V2', 'PARTIDA', 'POR_DENTRO', 'FODA'):
        a, b = getattr(es, name), getattr(en, name)
        assert list(a) == list(b)
        for k in a:
            if isinstance(a[k], dict):
                assert set(a[k]) == set(b[k])
            texts = list(b[k].items()) if isinstance(b[k], dict) else [('', b[k])]
            for f, v in texts:
                if f not in ('id', 'familia', 'preview', 'spec'):
                    assert not SPANISH.search(str(v)), (name, k, f, v)
    assert all(en.AGENTS_V2[k]['id'] == es.AGENTS_V2[k]['id'] for k in es.AGENT_LETTERS)


def _ui_text(at) -> str:
    out = []
    for kind in ('title', 'subheader', 'markdown', 'caption', 'info', 'warning', 'error', 'success'):
        out += [str(x.value) for x in getattr(at, kind)]
    out += [x.label for kind in ('button', 'metric', 'selectbox', 'radio', 'toggle', 'slider') for x in getattr(at, kind)]
    return '\n'.join(x for x in out if '<style>' not in x)


@pytest.mark.parametrize('page', ['inicio.py', 'pages/2_Jugar.py', 'pages/3_Laboratorio.py', 'pages/5_Partidas.py'])
def test_pages_in_english_have_no_spanish(page, monkeypatch, tmp_path):
    testing = pytest.importorskip('streamlit.testing.v1')
    import showdown.ui.battle_bridge as bb
    import showdown.ui.team_view as tv
    monkeypatch.setattr(bb, 'load_bot_credentials', lambda: ('bot', 'x', ''))
    monkeypatch.setattr(tv, 'sprite_url', lambda species: None)
    d = tmp_path / 'F' / 'replays'
    d.mkdir(parents=True)
    (d / 'BotName - battle-gen9championsvgc2026regmdbo3-9.html').write_text(REPLAY % 'BotName', encoding='utf-8')
    monkeypatch.setenv('IAPSVGC_LADDER_DIR', str(tmp_path))
    at = testing.AppTest.from_file(str(UI / page), default_timeout=60)
    at.session_state['lang'] = 'en'
    at.run()
    assert not at.exception
    text = _ui_text(at)
    assert not SPANISH.search(text), SPANISH.search(text)
    assert 'HumanName' not in text and 'BotName' not in text


def test_language_switch_in_app(monkeypatch):
    testing = pytest.importorskip('streamlit.testing.v1')
    import showdown.ui.battle_bridge as bb
    monkeypatch.setattr(bb, 'load_bot_credentials', lambda: ('', '', ''))
    at = testing.AppTest.from_file(str(UI / 'app.py'), default_timeout=60)
    at.query_params['lang'] = 'en'
    at.run()
    assert not at.exception
    assert [b.label for b in at.button] == ['Go to Play →', 'Open the Lab →']
