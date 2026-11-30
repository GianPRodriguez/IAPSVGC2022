"""Preview por búsqueda de G para PPO / DDQN (D-search-preview, protocolo §4.23)."""
from __future__ import annotations

from types import SimpleNamespace as NS

from showdown.rl import search_preview_rl as SP


def test_flag(monkeypatch):
    monkeypatch.delenv('RL_PREVIEW_SEARCH', raising=False)
    assert not SP.search_preview_on()
    monkeypatch.setenv('RL_PREVIEW_SEARCH', '1')
    assert SP.search_preview_on()


def test_order_uses_search_and_series(monkeypatch):
    import showdown.rl.mcts_puct.search_preview as S
    import showdown.rl.pe_adapter as PA
    calls = []

    def fake_choose(ours, foes, cfg, foe_brought=None):
        calls.append(foe_brought)
        return (3, 1, 2, 4), NS(fallback='')

    monkeypatch.setattr(S, 'choose_formation', fake_choose)
    monkeypatch.setattr(PA, 'mon_from_pe', lambda m, is_active=False, own=True: NS(species=m.species))
    SP._MEMO.clear()
    mons = [NS(species=f'S{i}') for i in range(6)]
    b = NS(teampreview_team=mons, team={}, opponent_team={i: NS(species=f'F{i}') for i in range(6)})
    assert SP.order(b) == '/team 3124'
    assert calls == [None] and mons[2]._selected_in_teampreview and not mons[4]._selected_in_teampreview
    assert SP.order(b, foe_brought=['F1', 'F2', 'F3', 'F4']) == '/team 3124'
    assert calls[-1] == ['F1', 'F2', 'F3', 'F4']
    SP.order(b)                                   # memo: misma llamada sin serie no vuelve a buscar
    assert len(calls) == 2


def test_order_falls_back():
    assert SP.order(NS()) == '/team 1234'
