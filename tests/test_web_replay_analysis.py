"""Parser de replays de la web: leads, planes del rival, Protect, ataques al Protect, cambios y resultado."""
from __future__ import annotations

from scripts.analysis import web_replay_analysis as W

LOG = '''<script type="text/plain" class="battle-log-data">>battle-x
|player|p1|rival|1|
|player|p2|teamofabrexuxa|2|
|poke|p1|Pelipper, L50|
|poke|p2|Gholdengo, L50|
|start
|switch|p1a: Pelipper|Pelipper, L50|100/100
|-weather|RainDance|[from] ability: Drizzle|[of] p1a: Pelipper
|switch|p1b: Basculegion|Basculegion, L50|100/100
|switch|p2a: Gholdengo|Gholdengo, L50|100/100
|switch|p2b: Staraptor|Staraptor, L50|100/100
|turn|1
|move|p1a: Pelipper|Protect|p1a: Pelipper
|-singleturn|p1a: Pelipper|Protect
|move|p2a: Gholdengo|Shadow Ball|p1a: Pelipper
|-activate|p1a: Pelipper|move: Protect
|move|p2b: Staraptor|Protect|p2b: Staraptor
|move|p1b: Basculegion|Wave Crash|p2a: Gholdengo
|-damage|p2a: Gholdengo|0 fnt
|faint|p2a: Gholdengo
|turn|2
|move|p2b: Staraptor|Protect|p2b: Staraptor
|switch|p2b: Rillaboom|Rillaboom, L50|100/100
|-sidestart|p1: rival|move: Tailwind
|win|rival
</script>'''


def test_parse_game(tmp_path):
    p = tmp_path / 'r.html'
    p.write_text(LOG, encoding='utf-8')
    g = W.parse_game(p, 'x')
    assert g.bot_side == 'p2' and g.won is False and g.turns == 2
    assert g.bot_leads == ['Gholdengo', 'Staraptor'] and g.foe_leads == ['Pelipper', 'Basculegion']
    assert g.foe_plans == {'lluvia': 0, 'tailwind': 2}
    assert g.bot_protect == 2 and g.bot_protect_consec == 1 and g.bot_into_protect == 1
    assert g.bot_switches == 1 and g.first_ko == 'rival' and g.faint_diff[1] == -1
    assert W.archetype(g) == 'lluvia + tailwind'
