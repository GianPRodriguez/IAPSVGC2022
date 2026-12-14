"""Informe de I/J/K del corte (protocolo §4.55): pareo QD frente al control, FODA y configuración para la Conclusión."""
import json
from pathlib import Path

from showdown.rl.qd_ppo import ijk_corte_report as R


def _diag(path: Path, wins_by_game):
    games = [{'rival': rival, 'g': g, 'res': 'win' if w else 'loss'} for (rival, g), w in wins_by_game.items()]
    path.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def _setup(tmp_path: Path, qd_better: bool):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for arm in ('ctl', 'i', 'j', 'k'):
        better = qd_better and arm != 'ctl'
        for c in R.CLASSES:
            for prefix in ('n2amd', 'n2a'):
                w = {(f, g): (g % 2 == 0) or (better and g % 4 == 1) for f in R.UNSEEN for g in range(20)}
                _diag(diag / f'{prefix}_{arm}_{c}.json', w)
        w = {(f, g): (g % 3 != 0) or better for f in R.NI_FOES for g in range(20)}
        _diag(diag / f'n2b_{arm}.json', w)
        for c in R.EXTRA:
            _diag(diag / f'descmd_{arm}_{R.slug(c)}.json', {(f, g): g % 2 == 0 for f in R.UNSEEN for g in range(10)})
        if arm != 'ctl':
            (tmp_path / arm).mkdir()
            (tmp_path / arm / 'summary.json').write_text(json.dumps({
                'cells': 25 if arm == 'i' else 12,
                'best_reeval': {'win_rate': 0.90, 'classes': {'clima': {'win_rate': 0.7}}}}), encoding='utf-8')
            (tmp_path / arm / 'repertorio.json').write_text(json.dumps({
                'defecto': {'archivo': 'best_elite.pt'},
                'clima': {'archivo': 'elite_clima.pt' if arm == 'j' else 'best_elite.pt',
                          'win_rate_ronda2': 0.60, 'win_rate_unico_ronda2': 0.55}}), encoding='utf-8')


def test_pairs_only_same_games(tmp_path):
    _setup(tmp_path, qd_better=False)
    pr = R.pairs(tmp_path / 'diag', 'n2amd', 'i', R.CLASSES, R.UNSEEN)
    assert len(pr) == 3 * 2 * 20
    assert all(a['g'] == b['g'] and a['rival'] == b['rival'] for a, b, _c in pr)


def test_report_effects_and_foda(tmp_path):
    _setup(tmp_path, qd_better=True)
    text, data = R.build(tmp_path)
    i = data['brazos']['i']
    assert i['celdas']['n2amd']['diff'] > 0           # el QD gana más en las mismas partidas
    assert i['foda']['Q-F1']['cumple'] is True          # 25 celdas > 20
    assert data['brazos']['j']['foda']['Q-F1']['cumple'] is False
    assert i['foda']['Q-D1']['cumple'] is False         # QD por encima del control en eval
    assert i['foda']['Q-O2']['cumple'] is True          # +5 pts en la ronda 2 de clima
    assert data['brazos']['j']['archivo']['especialistas'] == ['clima']
    assert '## I (QD-PPO)' in text and 'Q-D2' in text


def test_no_effect_when_equal(tmp_path):
    _setup(tmp_path, qd_better=False)
    _text, data = R.build(tmp_path)
    assert data['brazos']['k']['celdas']['n2b']['diff'] == 0
    assert data['brazos']['k']['foda']['Q-D1']['cumple'] is True


def test_env_lines(tmp_path):
    lines = R.env_lines(tmp_path)
    assert any(x.startswith('IJK_I_CK=') and x.endswith('best_elite.pt') for x in lines)
    assert any(x.startswith('IJK_J_REP=') and x.endswith('repertorio.json') for x in lines)
    assert any(x.startswith('IJK_CTL_CK=') and x.endswith('final.pt') for x in lines)


def test_main_writes_files(tmp_path):
    _setup(tmp_path, qd_better=False)
    assert R.main([str(tmp_path)]) == 0
    for f in ('ijk.md', 'ijk.json', 'ijk.env'):
        assert (tmp_path / f).is_file()
