"""Pruebas del ladder de §4.58 (parte B) sin conexión: anonimato, sorteo, cierre de serie y repertorio."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

_P = Path(__file__).resolve().parents[1] / 'scripts' / 'online' / 'ladder_md_bo3.py'
_spec = importlib.util.spec_from_file_location('ladder_md_bo3', _P)
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)


def test_anon_is_stable_salted_and_hides_name():
    a = L.anon('Some Player', 'sal')
    assert a == L.anon('someplayer', 'sal') and len(a) == 12
    assert a != L.anon('Some Player', 'otra') and 'some' not in a


def test_team_draw_reproducible_and_covers_pool():
    draws = [L.pick_team_index(k, 5) for k in range(200)]
    assert draws == [L.pick_team_index(k, 5) for k in range(200)]
    assert set(draws) == set(range(5))


def test_series_decided():
    assert not L.series_decided([True, False])
    assert L.series_decided([True, None, True])
    assert L.series_decided([False, True, False])
    assert not L.series_decided([None])


def test_repertoire_for(tmp_path):
    rep = tmp_path / 'repertorio.json'
    (tmp_path / 'clima.pt').write_bytes(b'x')
    rep.write_text(json.dumps({'clima': {'archivo': 'clima.pt'}, 'tailwind': {'archivo': 'best_elite.pt'}}))
    assert L.repertoire_for(str(rep), 'base.pt', 'clima') == str(tmp_path / 'clima.pt')
    assert L.repertoire_for(str(rep), 'base.pt', 'tailwind') == 'base.pt'
    assert L.repertoire_for(str(rep), 'base.pt', 'trick_room') == 'base.pt'
    assert L.repertoire_for('', 'base.pt', 'clima') == 'base.pt'


def test_team_class_from_battle_reads_open_sheet():
    mons = {f'p2: {s}': NS(species=s, ability=a, item='', moves={m: None for m in mv}) for s, a, mv in (
        ('torkoal', 'drought', ['eruption', 'protect']), ('venusaur', 'chlorophyll', ['sleeppowder', 'protect']),
        ('incineroar', 'intimidate', ['fakeout', 'partingshot']), ('amoonguss', 'regenerator', ['spore', 'ragepowder']),
        ('garchomp', 'roughskin', ['earthquake', 'protect']), ('rillaboom', 'grassysurge', ['fakeout', 'grassyglide']))}
    c = L.team_class_from_battle(NS(opponent_team=mons))
    assert c in ('clima', 'sin plan', 'tailwind', 'terreno', 'trick_room')
    assert L.team_class_from_battle(NS(opponent_team={})) == ''


def test_own_accounts_reads_all_ladder_usernames(monkeypatch):
    monkeypatch.delenv('PS_LADDER_Z_USERNAME', raising=False)
    env = {'PS_LADDER_F_USERNAME': 'Cuenta Uno', 'PS_LADDER_K_USERNAME': 'Cuenta-Dos9', 'PS_USERNAME': 'otro'}
    assert L.own_accounts(env) == {'cuentauno', 'cuentados9'}


def test_series_closes_when_ladder_never_returns(monkeypatch):
    """§4.58 enm. D: la serie se decide (0-2) pero el «win» de la sala BO3 no llega y ladder(1) no vuelve."""
    import asyncio

    monkeypatch.setattr(L, 'LADDER_GRACE_S', 0.05)
    monkeypatch.setattr(L, 'IDLE_S', 60.0)

    class FakeP:
        def __init__(self):
            self.battles = {}
            self._battle_count_queue = asyncio.Queue(1)
            self._loaded_ck = 'ck.pt'
            self.checkpoint_path = 'ck.pt'
            self._series_class = None
            self.ps_client = NS(loop=None)

        def series_reset(self):
            pass

        async def ladder(self, n):
            await self._battle_count_queue.put(None)      # «init» de la sala BO3
            for i in range(2):
                self.battles[f'g{i}'] = NS(finished=True, won=False, turn=4, opponent_username='Rival X',
                                           battle_tag=f'g{i}', rating=None, opponent_rating=None)
            await self._battle_count_queue.join()          # nunca llega el «win»: se queda aquí

    async def run():
        p = FakeP()
        p.ps_client.loop = asyncio.get_running_loop()
        row = await asyncio.wait_for(L.play_one_series(p, 3, 'eq', 'clima', 'sal', set()), 30)
        return p, row

    p, row = asyncio.run(run())
    assert row['resultado'] == 'perdida' and row['derrotas'] == 2 and row['cierre_forzado'] is True
    assert p._battle_count_queue.empty() and p._battle_count_queue._unfinished_tasks == 0


def test_unregistered_assertion_uses_getassertion():
    """§4.58 enm. E: cuenta sin contraseña → act=getassertion con el userid normalizado."""
    sent = {}

    def fake_post(url, data, timeout):
        sent.update(data)
        return NS(text='abc123,assertion')

    a = L.unregistered_assertion('https://x/action.php', 'Cuenta Uno', '4|xyz', post=fake_post)
    assert a == 'abc123,assertion'
    assert sent == {'act': 'getassertion', 'userid': 'cuentauno', 'challstr': '4|xyz'}
    import pytest
    with pytest.raises(RuntimeError):
        L.unregistered_assertion('u', 'Cuenta Uno', 'c', post=lambda *a, **k: NS(text=';'))
