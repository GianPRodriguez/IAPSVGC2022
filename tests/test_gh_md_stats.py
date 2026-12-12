"""Estadística de G y H en Reg M-D (protocolo §4.49): P1 sobre clima y terreno, P2 sobre Trick Room."""
from __future__ import annotations

import json
import random

from scripts.server import gh_md_stats as S

CLS = {'Lluvia': 'clima', 'Campo': 'terreno', 'TR': 'trick_room', 'Viento': 'tailwind', 'Nada': 'sin plan'}


def _cls(t: str) -> str:
    return CLS[t.rstrip('0123456789')]


def _fake(tmp_path, p_gain=0.25, tr_gain=0.3, only=('clima', 'terreno')):
    rng = random.Random(3)
    teams = [f'{c}{i}' for c in CLS for i in range(12)]
    for seed in range(11401, 11421):
        rows = {a: [] for a in S.ARMS}
        for i, ta in enumerate(teams):
            tb = teams[(i + 7) % len(teams)]
            base = rng.random() < 0.6
            for d in ('fwd', 'rev'):
                gain = _cls(ta) in only and rng.random() < p_gain
                gs = base or (_cls(ta) == 'trick_room' and rng.random() < tr_gain) or rng.random() < 0.05
                rows['G3'].append((d, ta, tb, base))
                rows['GS3'].append((d, ta, tb, gs))
                rows['GSP3'].append((d, ta, tb, gs or gain))
                rows['HAS3'].append((d, ta, tb, base))
                rows['HASP3'].append((d, ta, tb, base or gain))
                for a in ('GS0', 'GSP0', 'HAS0', 'HASP0'):
                    rows[a].append((d, ta, tb, base))
        for a, r in rows.items():
            with open(tmp_path / f'{a}_s{seed}.jsonl', 'w', encoding='utf-8') as fh:
                for d, ta, tb, won in r:
                    fh.write(json.dumps({'seed': seed, 'dir': d, 'team_a': ta, 'team_b': tb, 'a_won': won,
                                         'error': False}) + '\n')


def test_detects_planned_effects(tmp_path):
    _fake(tmp_path)
    txt = S.build(str(tmp_path), cls=_cls)
    for k in ('P1_G', 'P1_H', 'NI_G', 'NI_H', 'P2_G'):
        assert next(x for x in txt.splitlines() if x.startswith(k + ':')).endswith('-> rechaza'), k
    assert 'G 8.1 = G 8 + P; H 2.4 = H 2.3 + P; H-P2 confirmada' in txt
    assert 'GSP3 − GS3 [terreno]' in txt and 'C21 = 11401–11434' in txt


def test_terrain_counts_for_p1(tmp_path):
    _fake(tmp_path, only=('terreno',))  # P solo ayuda con terreno: P1 igual se detecta (clima + terreno)
    line = next(x for x in S.build(str(tmp_path), cls=_cls).splitlines() if x.startswith('P1_G:'))
    assert line.endswith('-> rechaza')


def test_no_effect_no_decision(tmp_path):
    _fake(tmp_path, p_gain=0.0, tr_gain=0.0)
    assert 'G se queda en 8; H se queda en 2.3; H-P2 no confirmada' in S.build(str(tmp_path), cls=_cls)


def test_inference_by_species(tmp_path):
    (tmp_path / 'GS3_s11401.txt').write_text(
        '--- inference failure samples (capped) ---\n'
        '- regidrago.hp: true_sp=2 excluido de candidatos\n- regidrago.spa: true_sp=32 excluido\n'
        '- heatran.def: true_sp=1 excluido\n', encoding='utf-8')
    assert S.inference_by_species(str(tmp_path)) == 'regidrago 2, heatran 1'
    assert S.inference_by_species(str(tmp_path / 'no')) == 'sin reportes'
