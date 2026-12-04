"""Variantes del BC (protocolo §4.27): temperatura, vista previa y regla de elección en `val`."""
import json

import pytest

from showdown.human_bc import variant_select as V


@pytest.fixture(autouse=True)
def _banda_por_defecto(monkeypatch):
    """Las colas pueden exportar HUMAN_BC_HABIT_BAND (§4.30): estas pruebas usan la banda de §4.26."""
    for k in ('HUMAN_BC_HABIT_BAND', 'HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P', 'HUMAN_BC_PIKL_LAMBDA'):
        monkeypatch.delenv(k, raising=False)


def test_rejilla_de_12_variantes():
    vs = V.variants()
    assert len(vs) == 12 and len({n for n, _t, _p in vs}) == 12
    assert ('t10_bc', '1.0', 'bc') in vs and ('t0_arq', '0', 'arq') in vs


def _row(wr, protect, cambios, plan=50.0):
    return {'n': 100, 'n_clave': 60, 'wr_clave': wr, 'protect': protect, 'cambios': cambios,
            'plan_clima': plan, 'plan_trick_room': plan, 'plan_tailwind': plan, 'plan_media': plan}


def test_regla_de_eleccion():
    rows = {'a': _row(80, 10, 5), 'b': _row(70, 15, 5), 'c': _row(75, 8, 4, plan=40), 'd': _row(75.5, 9, 6, plan=60)}
    # b es la más difícil pero está fuera de la banda; c y d empatan (< 1 pt): gana d por plan.
    assert V.choose(rows) == ('d', True)
    # Ninguna en banda: la más cercana; desempate por victorias.
    rows2 = {'x': _row(70, 15, 5), 'y': _row(60, 16, 5), 'z': _row(65, 15, 10)}
    assert V.choose(rows2) == ('x', False)
    assert V.choose({}) == (None, False)


def _write(d, foe, c, s, games):
    d.mkdir(parents=True, exist_ok=True)
    (d / f'cls_ppo_s{s}_{c}.json').write_text(json.dumps({'partidas': [
        {'rival': foe, 'res': r, 'g': i, 'eventos': {'rival': {'acciones': 20, 'protect': 2, 'cambio_voluntario': 1,
                                                               V.PLAN_EVENT[c]: a}}}
        for i, (r, a) in enumerate(games)]}), encoding='utf-8')


def test_informe_desde_archivos(tmp_path):
    for s in V.SEEDS:
        for c in V.CLASSES:
            _write(tmp_path / 'ref_l4', V.L4, c, s, [('win', 1), ('win', 1), ('loss', 0)])
            _write(tmp_path / 't05_arq', V.BC, c, s, [('loss', 1), ('win', 1), ('loss', 1)])
            _write(tmp_path / 't10_bc', V.BC, c, s, [('win', 0), ('win', 0), ('win', 1)])
    txt, res = V.build(tmp_path)
    assert res['elegida'] == 't05_arq' and res['tau'] == '0.5' and res['vista_previa'] == 'arq' and res['en_banda']
    assert abs(res['filas']['t05_arq']['wr_clave'] - 100 / 3) < 1e-6
    assert res['filas']['t05_arq']['plan_trick_room'] == 100.0 and res['filas']['t10_bc']['protect'] == 10.0
    assert 'nivel 4 (referencia)' in txt and 'sin datos' in txt


def test_temperatura_y_modos_de_vista_previa(monkeypatch):
    from showdown.human_bc import foe as F
    monkeypatch.setenv('HUMAN_BC_TEMPERATURE', '0')
    assert F.temperature() == 0.0
    monkeypatch.setenv('HUMAN_BC_TEMPERATURE', '-1')
    with pytest.raises(ValueError):
        F.temperature()
    monkeypatch.delenv('HUMAN_BC_TEMPERATURE')
    assert F.temperature() == 1.0
    monkeypatch.delenv('HUMAN_BC_PREVIEW_MODE', raising=False)
    assert F.preview_mode() == 'bc'
    monkeypatch.setenv('HUMAN_BC_PREVIEW_MODE', 'arq')
    assert F.preview_mode() == 'arq'
    monkeypatch.setenv('HUMAN_BC_PREVIEW_MODE', 'otra')
    with pytest.raises(ValueError):
        F.preview_mode()


def test_rival_determinista_y_vista_previa_greedy(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from poke_env.ps_client import AccountConfiguration

    from showdown.human_bc.foe import build_human_bc_foe
    from showdown.human_bc.train_bc import build_agent
    ag, _ = build_agent(None, 'cpu')
    ag.save(tmp_path / 'bc.pt')
    monkeypatch.setenv('HUMAN_BC_TEMPERATURE', '0')
    monkeypatch.setenv('HUMAN_BC_PREVIEW_MODE', 'bc_greedy')
    monkeypatch.delenv('HUMAN_BC_PREVIEW', raising=False)
    foe = build_human_bc_foe(account_configuration=AccountConfiguration('BotBCVar', None),
                             battle_format='gen9championsvgc2026regmc', team=None, server_configuration=None,
                             log_level=40, checkpoint=str(tmp_path / 'bc.pt'), start_listening=False)
    assert foe.greedy is True and foe.preview_mode == 'bc_greedy'
    assert foe._frozen_preview is None or foe._frozen_preview.greedy is True
