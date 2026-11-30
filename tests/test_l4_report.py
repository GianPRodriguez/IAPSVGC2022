"""Informe del entrenamiento contra el nivel 4 (protocolo §4.23, fase 2): pruebas T4 / N4 y hábitos."""
from __future__ import annotations

import json
import random

from scripts.analysis import l4_report as R


def _write(diag, fam, arm, k, wins_by_foe, habits=None):
    partidas, res = [], {}
    for foe, wins in wins_by_foe.items():
        res[foe] = {'win': sum(wins), 'loss': len(wins) - sum(wins)}
        partidas += [{'rival': foe, 'res': 'win' if w else 'loss',
                      'eventos': {'nuestro': habits or {'acciones': 10, 'protect': 2}}} for w in wins]
    (diag / f'ev_{fam}_{arm}_s{k}.json').write_text(json.dumps({'resultados': res, 'partidas': partidas}))


def test_l4_report(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    rng = random.Random(0)
    for fam in R.FAMS:
        for k in R.SEEDS:
            base = {f: [int(rng.random() < 0.8) for _ in range(200)] for f in R.NI_FOES}
            c4 = [int(rng.random() < 0.5) for _ in range(200)]
            l4 = [1 if (x or rng.random() < 0.4) else 0 for x in c4]
            _write(diag, fam, 'C4', k, {**base, R.L4: c4})
            _write(diag, fam, 'L4', k, {**base, R.L4: l4}, {'acciones': 10, 'protect': 1, 'cambio_voluntario': 1})
            _write(diag, fam, 'prev', k, {**base, R.L4: c4})
    txt = R.build(tmp_path)
    assert txt.count('**se confirma**') == 4
    assert '| ppo | L4 | 10.0 % | 10.0 % | 0.0 % | 0.0 % |' in txt
    assert '| ppo | C4 | 20.0 % | 0.0 % |' in txt
