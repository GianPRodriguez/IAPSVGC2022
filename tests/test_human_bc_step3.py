"""Paso 3 del BC (protocolo §4.32; docs/human_bc_spec.md §9): bloque de plan, rating, top-p y elección."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from showdown.human_bc import plan_obs as PO
from showdown.human_bc import step3_select as S
from showdown.rl.constants import PLAN_DIM, obs_dim_for


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ('HUMAN_BC_HABIT_BAND', 'HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P', 'HUMAN_BC_PIKL_LAMBDA',
              'RL_OBS_PLAN'):
        monkeypatch.delenv(k, raising=False)


def test_codificador_estructurado_con_bloque():
    from showdown.rl.encoders import StructuredEncoder, combat_encoder
    for mem in (False, True):
        a, b = combat_encoder(obs_dim_for(mem)), combat_encoder(obs_dim_for(mem, True))
        assert isinstance(b, StructuredEncoder) and b.out_dim == a.out_dim + PLAN_DIM


def test_dimensiones_del_bloque():
    assert PLAN_DIM == 11
    assert obs_dim_for(True, True) == obs_dim_for(True) + PLAN_DIM
    assert PO.rating_column(100) == 110


def test_bloque_equipo_vacio_turno_1():
    b = SimpleNamespace(team={}, turn=1, available_moves=[[], []])
    v = PO.plan_block(b, 0.7)
    assert v.shape == (PLAN_DIM,)
    assert v[PO.CLASSES.index('sin plan')] == 1.0 and v[:5].sum() == 1.0
    assert v[PO.TURN_IDX[0]] == 1.0 and v[PO.TURN_IDX[1]] == 0.0
    assert abs(v[PO.RATING_IDX] - 0.7) < 1e-6


def test_with_plan_respeta_el_checkpoint():
    b = SimpleNamespace(team={}, turn=2, available_moves=[])
    obs = np.zeros(5, dtype=np.float32)
    assert PO.with_plan(obs, b, SimpleNamespace(plan_obs=False)) is obs
    cfg = SimpleNamespace(plan_obs=True, rating_cond=True, rating_play=0.9)
    out = PO.with_plan(obs, b, cfg)
    assert out.shape == (5 + PLAN_DIM,) and abs(out[5 + PO.RATING_IDX] - 0.9) < 1e-6 and out[5 + PO.TURN_IDX[1]] == 1
    assert PO.rating_play(SimpleNamespace(rating_cond=False, rating_play=0.9)) == 0.0
    assert PO.normalize_rating(1500, 1000, 2000) == 0.5 and PO.normalize_rating(3000, 1000, 2000) == 1.0


def test_activacion_por_variable(monkeypatch):
    assert not PO.plan_obs_on()
    monkeypatch.setenv('RL_OBS_PLAN', '1')
    assert PO.plan_obs_on()


def test_nucleus_sample_recorta():
    from showdown.human_bc.foe import nucleus_sample, top_p
    rng = np.random.default_rng(0)
    probs = np.array([0.6, 0.3, 0.07, 0.03])
    got = {nucleus_sample(probs, 0.9, rng) for _ in range(400)}
    assert got == {0, 1}                                  # 0,6 + 0,3 = 0,9: la tercera queda fuera
    assert {nucleus_sample(probs, 0.5, rng) for _ in range(50)} == {0}
    assert top_p() == 1.0


def test_top_p_invalido(monkeypatch):
    from showdown.human_bc.foe import top_p
    monkeypatch.setenv('HUMAN_BC_TOP_P', '0.95')
    assert top_p() == 0.95
    monkeypatch.setenv('HUMAN_BC_TOP_P', '0')
    with pytest.raises(ValueError):
        top_p()


def _res(nll=1.30, top1=0.5, ref=1.5, val=1.31):
    return {'test': {'nll': nll, 'top1': top1, 'azar': 0.1, 'clase=clima': {'n': 400, 'top1': 0.45}},
            'val': {'nll': val}, 'test_ppo_v4': {'nll': ref}}


def test_fase_a_y_tope_de_nll():
    ok, c = S.phase_a(_res())
    assert ok and all(c.values())
    ok, c = S.phase_a(_res(nll=1.40))
    assert not ok and not c['NLL ≤ 1,372']
    ok, c = S.phase_a({**_res(), 'test': {**_res()['test'], 'clase=clima': {'n': 400, 'top1': 0.3}}})
    assert not ok and not c['A3']


def test_eleccion_del_modelo():
    rows = {'M0': {'ok': True, 'ratio': 0.73, 'nll_val': 1.30},
            'M1': {'ok': True, 'ratio': 0.90, 'nll_val': 1.33},
            'M2': {'ok': True, 'ratio': 0.91, 'nll_val': 1.31},
            'M3': {'ok': False, 'ratio': 1.20, 'nll_val': 1.29}}
    assert S.choose_model(rows) == 'M2'                   # M1 y M2 empatan (< 0,02): menor NLL de val
    rows['M2']['nll_val'] = 1.35
    assert S.choose_model(rows) == 'M1'
    rows['M1']['ratio'] = rows['M2']['ratio'] = 0.70
    assert S.choose_model(rows) == 'M0'                   # ninguno supera a M0
    assert S.choose_model({'M0': {'ok': True, 'ratio': 0.7}}) == 'M0'


def test_informe_de_modelos(tmp_path):
    runs, calib = tmp_path / 'runs', tmp_path / 'runs' / 'paso3'
    for m, d, r in (('M0', runs / 'elegido', 0.73), ('M1', calib / 'm1', 0.95)):
        d.mkdir(parents=True)
        (d / 'bc_result.json').write_text(json.dumps(_res()))
        c = calib / f'calib_{m.lower()}'
        c.mkdir(parents=True)
        (c / 'tr_calib.json').write_text(json.dumps({'tr': {'val': {'humanos': 0.2, 'τ = 1': 0.2 * r},
                                                            'turno 1': {'humanos': 0.5, 'τ = 1': 0.3}}}))
    txt, res = S.build_models(runs, calib)
    assert res['elegido'] == 'M1' and res['checkpoint'].endswith('bc.pt')
    assert '**Elegido: M1' in txt and 'sin datos' in txt  # M2 y M3 faltan


def test_tablero_fila_de_nll():
    from showdown.human_bc.closure_report import imitation
    rows = imitation({'cobertura': 0.95, 'forma': 'top-p 0,95', 'nll_prueba': 1.35, 'modelo': 'M2'})
    assert [r[-1] for r in rows] == [True, True]
    rows = imitation({'nll_prueba': 1.40})
    assert len(rows) == 1 and rows[0][-1] is False


torch = pytest.importorskip('torch')


def _plan_shard(tmp_path, n=96, seed=0):
    from showdown.human_bc import build_dataset as B
    from showdown.rl.constants import SLOT_ACTION_N
    rng = np.random.default_rng(seed)
    dim = obs_dim_for(True, True)
    m = np.zeros((n, SLOT_ACTION_N), dtype=bool)
    m[:, :8] = True
    a = rng.integers(0, 8, size=n)
    y0 = np.zeros((n, SLOT_ACTION_N), dtype=np.uint8)
    y1 = np.zeros((n, SLOT_ACTION_N), dtype=np.uint8)
    y0[np.arange(n), a] = 1
    y1[np.arange(n), (a + 1) % 8] = 1
    obs = rng.normal(size=(n, dim)).astype(np.float16)
    obs[:, 0] = a
    cls = ('clima', 'trick_room', 'tailwind')
    buf = {'obs': list(obs), 'm0': list(m), 'm1': list(m), 'y0': list(y0), 'y1': list(y1),
           'meta': [(f'anon_{i % 10}', 1300 + 5 * i, B.split_of(f'anon_{i % 10}'), 0, 1, f'g{i}', cls[i % 3], 1, 0)
                    for i in range(n)]}
    B.write_shard(tmp_path, 0, buf)


def _args(tmp_path, out, **kw):
    from showdown.human_bc import train_bc as T
    base = dict(data=str(tmp_path), out=str(out), name='p', init=None, compare=None, min_rating=0, min_rating_q=None,
                epochs=1, patience=5, batch=32, lr=1e-3, weight_decay=0.0, device='cpu', seed=0, only_class=None,
                plan_obs=False, rating_cond=False)
    base.update(kw)
    return T.argparse.Namespace(**base)


def test_m1_m2_m3_entrenan_y_cargan(tmp_path):
    from showdown.human_bc import train_bc as T
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    _plan_shard(tmp_path)
    r1 = T.train(_args(tmp_path, tmp_path / 'm1', plan_obs=True))
    assert r1['plan_obs'] and not r1['rating_cond']
    r2 = T.train(_args(tmp_path, tmp_path / 'm2', plan_obs=True, rating_cond=True))
    assert r2['rating_cond'] and r2['rating']['min'] < r2['rating']['max'] and 0 < r2['rating']['juego'] <= 1
    ag = PPOAgent(PPOConfig(device='cpu'))
    ag.load(tmp_path / 'm2' / 'bc.pt')
    assert ag.cfg.plan_obs and ag.cfg.rating_cond and ag.obs_dim == obs_dim_for(True, True)
    from showdown.rl.encoders import StructuredEncoder
    assert isinstance(ag.net.encoder, StructuredEncoder)  # el bloque no cambia la arquitectura (va al segmento crudo)
    r3 = T.train(_args(tmp_path, tmp_path / 'm3', init=str(tmp_path / 'm2' / 'bc.pt'), only_class='clima,trick_room'))
    assert r3['plan_obs'] and r3['rating_cond'] and 'val_todo' in r3
    r0 = T.train(_args(tmp_path, tmp_path / 'm0'))     # sin bloque: recorta las columnas del conjunto
    assert not r0['plan_obs']
    with pytest.raises(ValueError):
        T.train(_args(tmp_path, tmp_path / 'mx', rating_cond=True))
