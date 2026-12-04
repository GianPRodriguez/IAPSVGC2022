"""Informe de la fase B del BC (protocolo §4.26, criterios 4–6, H-BC1)."""
import json

import pytest

from showdown.human_bc import phase_b_report as R


@pytest.fixture(autouse=True)
def _banda_por_defecto(monkeypatch):
    """Las colas pueden exportar HUMAN_BC_HABIT_BAND (§4.30): estas pruebas usan la banda de §4.26."""
    for k in ('HUMAN_BC_HABIT_BAND', 'HUMAN_BC_TEMPERATURE', 'HUMAN_BC_PREVIEW_MODE', 'HUMAN_BC_PLAN', 'HUMAN_BC_TOP_P', 'HUMAN_BC_PIKL_LAMBDA'):
        monkeypatch.delenv(k, raising=False)


def _g(rival, res, g, clase=None, act=0, protect=0, cambios=0, acciones=20):
    ev = {'acciones': acciones, 'protect': protect, 'cambio_voluntario': cambios}
    if clase:
        ev[R.PLAN_EVENT[clase]] = act
    return {'rival': rival, 'res': res, 'g': g, 'eventos': {'rival': ev}, **({'clase': clase} if clase else {})}


def _write(tmp, name, games, guard=None):
    (tmp / name).write_text(json.dumps({'partidas': games, 'rival_decisiones': guard or {}}), encoding='utf-8')


def test_mcnemar_unilateral():
    assert abs(R.binom_upper_p(10, 10) - 1 / 1024) < 1e-12
    assert R.binom_upper_p(0, 0) == 1.0
    m = R.mcnemar_less([(1, 0)] * 30 + [(0, 1)] * 5 + [(1, 1)] * 65)
    assert m['b'] == 30 and m['c'] == 5 and abs(m['diff'] - 25.0) < 1e-9 and m['p'] < 1e-4
    assert R.mcnemar_less([(0, 1)] * 10)['p'] == 1.0


def test_informe_pasa_y_falla(tmp_path):
    for s in R.SEEDS:
        for c in R.PLAN_CLASSES:
            games = []
            for g in range(40):
                games.append(_g(R.L4, 'win', g, c, act=int(g % 2 == 0), protect=2, cambios=1))
                games.append(_g(R.BC, 'win' if g % 4 == 0 else 'loss', g, c, act=1, protect=2, cambios=1))
            _write(tmp_path, f'cls_ppo_s{s}_{c}.json', games,
                   {R.BC: {'decisions': 1000, 'exceptions': 0, 'by_error': {}}})
        for fam in ('ppo', 'ddqn'):
            _write(tmp_path, f'hab_{fam}_s{s}.json', [_g(R.BC, 'win', g, protect=2, cambios=1) for g in range(10)])
    txt, res = R.build(tmp_path)
    assert res['integridad']['ok'] and res['criterio_4'] and res['criterio_5'] and res['criterio_6']
    assert res['pasa_b'] and 'Fase B: **pasa**' in txt
    assert res['h_bc1']['clima']['n'] == 120 and res['h_bc1']['clima']['diff'] > 70
    # Hábitos fuera de banda (Protect 50 %) y excepciones del BC por encima del tope: no pasa.
    _write(tmp_path, 'hab_ppo_s0.json', [_g(R.BC, 'win', g, protect=10, cambios=1) for g in range(200)],
           {R.BC: {'decisions': 300, 'exceptions': 200, 'by_error': {'ValueError': 200}}})
    txt2, res2 = R.build(tmp_path)
    assert not res2['criterio_4'] and not res2['integridad']['ok'] and not res2['pasa_b']


def test_sin_datos_no_pasa(tmp_path):
    txt, res = R.build(tmp_path)
    assert not res['pasa_b'] and 'sin datos' in txt


def test_h_bc1_ampliado_ddqn_y_tailwind(tmp_path):
    for s in R.SEEDS:
        for c in R.PLAN_CLASSES:
            games = [_g(R.L4, 'win', g, c) for g in range(30)] + [_g(R.BC, 'loss', g, c) for g in range(30)]
            _write(tmp_path, f'cls_ppo_s{s}_{c}.json', games)
            if c != 'tailwind':  # DDQN v3: el BC no es más difícil que el nivel 4 (empate)
                _write(tmp_path, f'cls_ddqn_s{s}_{c}.json',
                       [_g(R.L4, 'win', g, c) for g in range(30)] + [_g(R.BC, 'win', g, c) for g in range(30)])
    txt, res = R.build(tmp_path)
    amp = res['h_bc1_amp']
    assert amp['ppo:tailwind']['confirma'] and amp['ppo:tailwind']['n'] == 90
    assert not amp['ddqn:clima']['confirma'] and amp['ddqn:trick_room']['diff'] == 0
    assert '## 6b. H-BC1 ampliado' in txt
