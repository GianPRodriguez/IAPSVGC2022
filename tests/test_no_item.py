"""Un Pokémon sin objeto se exporta sin objeto, y el validador mira el equipo tal como se envía."""
import copy

import pytest

from showdown.inference_sim import validate_regmc_teams as V
from showdown.inference_sim.team_factory import SABLEYEVGC, to_showdown_export

FMT = 'gen9championsvgc2026regmcbo3'


def _team(item):
    t = copy.deepcopy(SABLEYEVGC)
    t.mons[-1].item = item
    return t


@pytest.mark.parametrize('item', ['No Item', '', 'none', None])
def test_sin_objeto(item):
    exp = to_showdown_export(_team(item))
    assert exp.count(' @ ') == 5
    sent = V.packed_as_played(exp)
    assert sent.count(']') == 5 and 'noitem' not in sent and sent.split(']')[-1].split('|')[2] == ''


def test_equipo_sin_objeto_es_valido_y_noitem_no():
    if not (V.POKEMON_SHOWDOWN_ROOT / 'dist' / 'sim' / 'team-validator.js').is_file():
        pytest.skip('sin Showdown')
    exp = to_showdown_export(_team('No Item'))
    good = V.packed_as_played(exp)
    head = exp.split('\n\n')[-1].split('\n')[0]
    bad = V.packed_as_played(exp.replace(head, head + ' @ No Item'))
    r = V.validate_exports([{'name': 'a', 'text': exp, 'packed': good}, {'name': 'b', 'text': exp, 'packed': bad}], format_id=FMT)
    assert r[0]['ok'], r[0]
    assert not r[1]['ok'] and 'noitem' in ' '.join(r[1]['problems'])


def test_export_ilegible_se_descarta(monkeypatch):
    monkeypatch.setattr(V, 'packed_as_played', lambda e: '')
    monkeypatch.setattr(V, 'validate_exports', lambda rows, format_id: [{'name': r['name'], 'ok': True, 'problems': []} for r in rows])
    V.clear_validation_cache()
    ok, bad = V.validate_team_metas([_team('Leftovers')], format_id=FMT)
    V.clear_validation_cache()
    assert not ok and 'poke-env' in bad[0][1][0]
