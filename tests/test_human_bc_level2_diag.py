"""Diagnóstico del nivel 2 (protocolo §4.36): level2_diag y obs_check con datos sintéticos."""
import json

import numpy as np
import pytest

from showdown.human_bc import level2_diag as D
from showdown.human_bc import obs_check as O


def _game(rival, g, res, cls, act=0, form='1234'):
    return {'rival': rival, 'g': g, 'res': res, 'clase': cls, 'formacion': form,
            'eventos': {'rival': {D.ACT_KEY[cls]: act}, 'nuestro': {}}}


def _write(p, d):
    p.write_text(json.dumps(d), encoding='utf-8')


def test_paired_ci_and_power_math():
    pr = [(0, 1)] * 30 + [(1, 0)] * 10 + [(1, 1)] * 60
    ci = D.paired_ci(pr)
    assert ci['diff'] == pytest.approx(20.0)
    assert ci['lo'] < 20.0 < ci['hi']
    assert ci['discordantes'] == pytest.approx(0.4)
    assert D.paired_ci([])['n'] == 0


def test_counterplay_detects_less_activation(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for fam in ('ppo', 'ddqn'):
        for s in D.SEEDS:
            for c in D.CLASSES:
                for arm, act in (('C5', 1), ('BC5', 0)):
                    gs = [_game(r, g, 'win', c, act=act if g < 40 else 0) for r in ('mcts_h', 'human_bc')
                          for g in range(60)]
                    ctx = {'rival_puede_trick_room': {'al_que_activa_trick_room': 10 + (5 if arm == 'BC5' else 0),
                                                      'esperado_trick_room': 20},
                           'turno_1': {'al_que_activa_trick_room': 5, 'esperado_trick_room': 10},
                           'rival_trick_room': {'protect': 10, 'decisiones': 100}}
                    _write(diag / f'n2a_{fam}_{arm}_s{s}_{c}.json', {'partidas': gs, 'contexto': ctx})
    r = D.counterplay(diag)
    for fam in ('ppo', 'ddqn'):
        assert r[fam]['D2a']['diff'] < 0 and r[fam]['D2a']['hi'] < 0
        assert r[fam]['D2b']['rival_puede_trick_room']['diff'] == pytest.approx(0.25)
        assert r[fam]['hubo_contrajuego']
        assert r[fam]['D2d']['C5']['con_plan'][1] > 0


def test_preview_same_formation_and_candidate(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for fam in ('ppo', 'ddqn'):
        for s in D.SEEDS:
            for c in D.CLASSES:
                gs = []
                for g in range(60):
                    form = '1234' if g % 3 else '5612'  # el más usado es 12 (2/3) y gana la mitad
                    res = 'win' if (form == '5612' or g % 2) else 'loss'
                    gs.append(_game('mcts_h', g, res, c, form=form))
                for arm in ('C5', 'BC5'):
                    _write(diag / f'n2a_{fam}_{arm}_s{s}_{c}.json', {'partidas': gs})
    r = D.preview(diag)
    assert r['D3a']['misma_formacion'] == pytest.approx(100.0)
    assert r['candidata']
    assert D.lead('5612') == '56' and D.lead('2134') == '12'


def test_curve_gain_and_flags(tmp_path):
    cdir = tmp_path / 'curva'
    cdir.mkdir()
    for fam in ('ppo', 'ddqn'):
        for s in D.SEEDS:
            for c in D.CLASSES:
                def wr(p):
                    return {'partidas': [{'rival': 'human_bc', 'g': g, 'res': 'win' if g < p else 'loss'}
                                         for g in range(30)]}
                _write(cdir / f'{fam}_ini_s{s}_{c}.json', wr(24))
                _write(cdir / f'{fam}_C5_final_s{s}_{c}.json', wr(24))
                _write(cdir / f'{fam}_BC5_final_s{s}_{c}.json', wr(29))
    r = D.curve(tmp_path)
    for fam in ('ppo', 'ddqn'):
        assert r[fam]['compañero_facil']  # 80 % al inicio
        assert r[fam]['dif_ganancias']['diff'] == pytest.approx(100 * 5 / 30)
        assert not r[fam]['no_aprende']
        assert r[fam]['por_paso']['BC5']['final']['wr'] == pytest.approx(100 * 29 / 30)


def test_dose_rule(tmp_path):
    for fam in ('ppo', 'ddqn'):
        for s in D.SEEDS:
            for arm, hb in (('C5', 0), ('BC5', 1000)):
                d = tmp_path / f'{fam}_{arm}_s{s}'
                d.mkdir()
                eps = {'greedy_joint_arq4': 1000, 'random': 9000}
                if hb:
                    eps['human_bc'] = hb
                _write(d / 'train_meta.json', {'phase_log': [{'ep_counts': eps}]})
    mix = {'uniforme': {'clima': 0.2, 'trick_room': 0.2, 'tailwind': 0.2},
           'human_bc': {'clima': 0.2, 'trick_room': 0.2, 'tailwind': 0.2},
           'greedy_joint_arq4': {'clima': 0.3, 'trick_room': 0.3, 'tailwind': 0.1}}
    act = {'human_bc': {'clima': 1.0, 'trick_room': 0.9, 'tailwind': 0.5},
           'greedy_joint_arq4': {'clima': 1.0, 'trick_room': 0.5, 'tailwind': 0.4}}
    r = D.dose(tmp_path, mix, act)
    for fam in ('ppo', 'ddqn'):
        assert r[fam]['C5']['activas']['clima'][0] == pytest.approx(300.0)
        assert r[fam]['BC5']['activas']['clima'][0] == pytest.approx(500.0)
        # +200 clima, +180 TR, +100 tailwind = 480 de 11 000 episodios (4,4 %) → insuficiente por la regla absoluta
        assert r[fam]['insuficiente'] is True


def test_training_logs(tmp_path):
    (tmp_path / 'ddqn_BC5_s0.txt').write_text('a wr_human_=0.500 b\nwr_human_=0.550\n' * 10, encoding='utf-8')
    d = tmp_path / 'ppo_BC5_s0'
    d.mkdir()
    (d / 'train_metrics.jsonl').write_text('\n'.join(json.dumps(x) for x in (
        {'kind': 'update', 'step': 10000, 'series': {'wr_partida_1': 0.7}},
        {'kind': 'update', 'step': 50000, 'series': {'wr_partida_1': 0.8}},
        {'kind': 'update', 'step': 60000, 'series': {'wr_partida_1': 0.1}})), encoding='utf-8')
    r = D.training_logs(tmp_path)
    assert r['ddqn_wr_human']['s0']['n'] == 20
    assert r['ppo_fase0']['s0'] == {'inicio': 0.7, 'final': 0.8, 'n': 2}


def test_obs_check_summary_flags_empty_turns():
    c = {'decisiones': 100, 'trick_room_total': 100, 'trick_room_coincide': 100, 'trick_room_activo': 20,
         'trick_room_turnos_llenos': 0, 'our_tailwind_total': 100, 'our_tailwind_coincide': 100,
         'opp_tailwind_total': 100, 'opp_tailwind_coincide': 99, 'clima_total': 100, 'clima_coincide': 100,
         'bandera_trickroom_total': 10, 'bandera_trickroom_encendida': 10}
    s = O.summarize(c)
    assert s['cumple']['trick_room'] and s['cumple']['tailwind_rival']
    assert not s['cumple']['turnos_trick_room']
    assert s['cumple']['bandera_trickroom']
    assert not s['cumple']['bandera_tailwind']  # sin datos no cumple


def test_raw_state_from_battle_like_object():
    class K:
        def __init__(self, name):
            self.name = name

    class B:
        fields = {K('TRICK_ROOM'): 3, K('PSYCHIC_TERRAIN'): 2}
        weather = {K('SUNNYDAY'): 1}
        side_conditions = {K('TAILWIND'): 1}
        opponent_side_conditions = {}
    r = O.raw_state(B())
    assert r == {'trick_room': True, 'weather': 'sun', 'our_tailwind': True, 'opp_tailwind': False, 'terrain': True}


def test_obs_check_step_reads_field_block(monkeypatch):
    from showdown.rl.constants import OBS_DIM
    from showdown.rl.observation import obs_layout
    chk = O.ObsCheck()
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    f0 = obs_layout()['field'][0]
    obs[f0 + O.F_TR] = 1.0
    obs[f0 + O.F_WEATHER['']] = 1.0

    class Snap:
        class foe:
            active = []

    class B:
        fields = {'trickroom': 1}
        weather = {}
        side_conditions = {}
        opponent_side_conditions = {}
    chk.step(obs, Snap, B())
    s = chk.summary()
    assert s['coincidencia']['trick_room'] == 1.0
    assert s['turnos_llenos_con_efecto']['trick_room'] == 0.0
