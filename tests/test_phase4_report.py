"""Informe de la fase 4 (protocolo §4.25): elección del nivel 4 v3, brazo A y brazos R / C."""
from __future__ import annotations

import json
import random
import zlib

from scripts.analysis import phase4_report as R


def _ev(foe_protect, foe_switch, our_switch=1):
    return {'nuestro': {'acciones': 20, 'protect': 3, 'cambio_voluntario': our_switch, 'setup': 1,
                        'ataque_al_protect': 1},
            'rival': {'acciones': 100, 'protect': foe_protect, 'cambio_voluntario': foe_switch}}


def _rv(acts, fam, k, variant, foe_rates):
    part = []
    for foe, (win_p, fp, fs) in foe_rates.items():
        rng = random.Random(zlib.crc32(f'{fam}|{k}|{variant}|{foe}'.encode()))
        part += [{'rival': foe, 'res': 'win' if rng.random() < win_p else 'loss', 'eventos': _ev(fp, fs)}
                 for _ in range(200)]
    (acts / f'rv_{fam}_s{k}_{variant}.json').write_text(json.dumps({'partidas': part}))


def _write_reval(out, v3a, v3b):
    acts = out / 'acts'
    acts.mkdir(parents=True)
    for fam in R.FAMS:
        for k in R.SEEDS:
            _rv(acts, fam, k, 'v2', {R.L3: (0.80, 1, 0), R.L4: (0.80, 9, 5)})
            _rv(acts, fam, k, 'v3a', {R.L4: v3a})
            _rv(acts, fam, k, 'v3b', {R.L4: v3b})


def test_select_harder_variant_that_meets_habits(tmp_path):
    _write_reval(tmp_path, v3a=(0.80, 9, 5), v3b=(0.70, 10, 5))   # v3a no es más difícil; v3b sí
    v, lines = R.select_version(tmp_path)
    assert v == '3b' and any('v3b' in x and '**sí**' in x for x in lines)


def test_select_falls_back_to_v2(tmp_path):
    _write_reval(tmp_path, v3a=(0.60, 2, 5), v3b=(0.79, 9, 5))    # v3a: Protect fuera de rango; v3b: no más difícil
    assert R.select_version(tmp_path)[0] == '2'
    assert R.main(['select', str(tmp_path)]) == 0
    assert json.loads((tmp_path / 'l4_version.json').read_text())['version'] == '2'


def _ser(path, k, p_l4, switch=1):
    part = []
    for foe in ('greedy_joint', R.L3, R.L4):
        rng = random.Random(k * 7 + len(foe))
        for s in range(80):
            p = p_l4 if foe == R.L4 else 0.7
            w = [rng.random() < p for _ in range(3)]
            n = 2 if w[0] == w[1] else 3
            part += [{'rival': foe, 'serie': s, 'partida': i + 1, 'res': 'win' if w[i] else 'loss',
                      'eventos': _ev(9, 5, switch)} for i in range(n)]
    path.write_text(json.dumps({'partidas': part}))


def _evf(path, k, p=0.8):
    rng = random.Random(100 + k)
    part = [{'rival': f, 'res': 'win' if rng.random() < p else 'loss', 'eventos': _ev(9, 5)}
            for f in R.NI_FOES for _ in range(200)]
    path.write_text(json.dumps({'partidas': part}))


def test_full_report(tmp_path):
    out, mem = tmp_path / 'p4', tmp_path / 'mem'
    _write_reval(out, v3a=(0.70, 9, 5), v3b=(0.75, 9, 5))
    (out / 'diag').mkdir()
    (mem / 'diag').mkdir(parents=True)
    for k in R.SEEDS:
        _ser(mem / 'diag' / f'ser_ppo_N_s{k}.json', k, 0.5)
        _ser(mem / 'diag' / f'ser_ppo_M_s{k}.json', k, 0.95)
        _ser(out / 'diag' / f'ser_ppo_A_s{k}.json', k, 0.95)
        for arm in ('N', 'M'):
            _evf(mem / 'diag' / f'ev_ppo_{arm}_s{k}.json', k)
        _evf(out / 'diag' / f'ev_ppo_A_s{k}.json', k)
        for fam in R.FAMS:
            _ser(out / 'diag' / f'ser_{fam}_C_s{k}.json', k, 0.5, switch=1)
            _ser(out / 'diag' / f'ser_{fam}_R_s{k}.json', k, 0.95 if fam == 'ppo' else 0.5, switch=3)
            _evf(out / 'diag' / f'ev_{fam}_C_s{k}.json', k)
            _evf(out / 'diag' / f'ev_{fam}_R_s{k}.json', k)
    txt = R.build(out, mem)
    assert 'nivel 4 v3a' in txt and '**Versión elegida para los brazos R / C: nivel 4 v3a**' in txt
    sec2 = txt.split('## 2.')[1].split('## 3.')[0]
    assert sec2.count('**se confirma**') == 2             # TA y NA; TMA no (A = M)
    assert 'TMA' in sec2 and 'no se confirma' in sec2
    sec3 = txt.split('## 3.')[1]
    assert sec3.count('**se confirma**') == 3             # TR PPO, NR PPO, NR DDQN
    assert '| ppo | R | nivel 4, series | 15.0 % | 15.0 % |' in sec3
