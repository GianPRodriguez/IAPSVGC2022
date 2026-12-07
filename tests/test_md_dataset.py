"""Conjunto M-C + M-D del BC: rating M-D por percentil y unión de conjuntos (human_bc_spec 0.43)."""
import gzip
import json
import os

import numpy as np
import pytest

from showdown.human_bc.train_bc import map_md_ratings


def _d():
    mc = np.arange(1300, 1700, 4)  # 100 ratings M-C
    md = np.arange(1100, 1300, 2)  # 100 ratings M-D, más bajos
    return {'rating': np.r_[mc, md].astype(np.int16), 'reg': np.r_[np.zeros(100), np.ones(100)].astype(np.int8),
            'split': np.zeros(200, dtype=np.int8)}


def test_percentile_mapping(monkeypatch):
    monkeypatch.delenv('HUMAN_BC_MD_RATING', raising=False)
    d = _d()
    map_md_ratings(d)
    md = d['rating'][100:]
    assert (d['rating'][:100] == np.arange(1300, 1700, 4)).all()  # M-C intacto
    assert md.min() >= 1300 and md.max() <= 1700
    assert np.all(np.diff(md) >= 0)  # conserva el orden
    assert abs(np.median(md) - np.median(d['rating'][:100])) <= 4
    assert (d['rating_crudo'][100:] == np.arange(1100, 1300, 2)).all()


def test_raw_mode_and_no_md(monkeypatch):
    monkeypatch.setenv('HUMAN_BC_MD_RATING', 'crudo')
    d = _d()
    map_md_ratings(d)
    assert (d['rating'][100:] == np.arange(1100, 1300, 2)).all() and 'rating_crudo' not in d
    monkeypatch.delenv('HUMAN_BC_MD_RATING')
    d = _d()
    d['reg'][:] = 0
    map_md_ratings(d)
    assert 'rating_crudo' not in d
    monkeypatch.setenv('HUMAN_BC_MD_RATING', 'x')
    with pytest.raises(ValueError):
        map_md_ratings(_d())


def test_reference_is_train_split(monkeypatch):
    monkeypatch.delenv('HUMAN_BC_MD_RATING', raising=False)
    d = _d()
    d['split'][100:150] = 1  # M-D de validación: no entran en la referencia
    d['rating'][100:150] = 900
    map_md_ratings(d)
    assert d['rating'][100:150].max() <= 1300  # por debajo de toda la referencia M-D → cola baja de M-C


def test_merge(tmp_path):
    from showdown.human_bc.merge_datasets import merge
    try:
        os.symlink(tmp_path, tmp_path / '_probe')
    except (OSError, NotImplementedError):
        pytest.skip('sin enlaces simbólicos en este sistema')
    srcs = []
    for name, n, reg in (('mc', 2, 0), ('md', 1, 1)):
        s = tmp_path / name
        s.mkdir()
        for i in range(n):
            np.savez(s / f'turnos_{i:03d}.npz', reg=np.full(3, reg, dtype=np.int8))
        with gzip.open(s / 'preview.jsonl.gz', 'wt', encoding='utf-8') as f:
            f.write(json.dumps({'reg': reg}) + '\n')
        srcs.append(s)
    info = merge(tmp_path / 'out', srcs)
    assert info['fragmentos'] == 3
    regs = [int(np.load(tmp_path / 'out' / f'turnos_{i:03d}.npz')['reg'][0]) for i in range(3)]
    assert regs == [0, 0, 1]
    with gzip.open(tmp_path / 'out' / 'preview.jsonl.gz', 'rt', encoding='utf-8') as f:
        assert [json.loads(x)['reg'] for x in f] == [0, 1]


def test_md_decide(tmp_path):
    from showdown.human_bc.md_report import decide
    d = decide(tmp_path / 'nada.json')
    assert d['companero'] == 'BC6TR' and d['tr_support'] == 0 and d['preview_tr_curriculum'] == 0.0
    (tmp_path / 'bc12.json').write_text(json.dumps({'S': {'mejora': True}, 'T': {'mejora': False}}))
    (tmp_path / 'bc11.json').write_text(json.dumps({'mejora': True}))
    d = decide(tmp_path / 'bc12.json', tmp_path / 'bc11.json')
    assert d['companero'] == 'BC6TRS' and d['tr_support'] == 1 and d['preview_tr_curriculum'] == 0.0
    assert d['bc11_trtw'].startswith('mejora')
    (tmp_path / 'bc12.json').write_text(json.dumps({'S': {'mejora': False}, 'T': {'mejora': True}}))
    d = decide(tmp_path / 'bc12.json')
    assert d['companero'] == 'BC6TR' and d['preview_tr_curriculum'] == 0.5
