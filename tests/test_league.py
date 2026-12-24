"""Mezcla con autojuego de F (protocolo §4.68): fotos, elección del rival, equipos e informe."""
import json
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.rl import league as L  # noqa: E402
from showdown.rl.ppo.agent import PPOAgent, PPOConfig  # noqa: E402

FMT = 'gen9championsvgc2026regmc'


def _agent(seed=0):
    torch.manual_seed(seed)
    return PPOAgent(PPOConfig(device='cpu', seed=seed, series_memory=True))


@pytest.fixture(autouse=True)
def _limpio(monkeypatch):
    for k in ('LIGA_DIR', 'LIGA_CHECKPOINTS', 'LIGA_PREVIEW', 'LIGA_CADA', 'LIGA_RECIENTE', 'LIGA_TEMPERATURA'):
        monkeypatch.delenv(k, raising=False)
    L._CACHE.clear()


def test_mezcla_liga():
    from showdown.rl.qd_ppo.mosaic import MOSAICS
    p = dict(zip(*MOSAICS['liga']))
    assert sum(p.values()) == pytest.approx(1.0)
    assert p['liga_pasado'] == 0.40 and p['human_bc'] == 0.30 and p['liga_fija'] == 0.10
    assert not any(f.startswith('mcts') for f in p)                       # G y H solo evalúan
    for name in ('bcmd', 'humano', 'n2b'):
        assert not L.uses_league(MOSAICS[name][0])


def test_fotos_guardan_la_politica_de_cada_momento(tmp_path):
    ag = _agent()
    ag.env_steps = 700                                                    # el contador viene del checkpoint
    ag.update = lambda **kw: {}
    st = L.SnapshotStore(tmp_path / 'liga', every=100).attach(ag)
    w = ag.net.policy1.bias
    for _ in range(5):
        ag.env_steps += 60
        with torch.no_grad():
            w += 1.0
        ag.update()
    fotos = L.snapshots(str(tmp_path / 'liga'))
    assert [f.stem for f in fotos] == ['foto_000000000', 'foto_000000120', 'foto_000000240'] and st.count == 3
    b = [float(L.load_agent(f).net.policy1.bias[0]) for f in fotos]
    assert b[1] - b[0] == pytest.approx(2.0, abs=1e-5) and b[2] - b[0] == pytest.approx(4.0, abs=1e-5)
    assert not list((tmp_path / 'liga').glob('*.tmp'))
    with pytest.raises(RuntimeError):
        L.SnapshotStore(tmp_path / 'liga').attach(ag)                     # no mezcla fotos de dos entrenamientos


def test_eleccion_mitad_reciente_mitad_historia(tmp_path, monkeypatch):
    for i in range(10):
        (tmp_path / f'foto_{i:09d}.pt').touch()
    monkeypatch.setenv('LIGA_DIR', str(tmp_path))
    rng = np.random.default_rng(0)
    got = [int(L.pick_checkpoint('liga_pasado', rng).stem[5:]) for _ in range(4000)]
    assert abs(np.mean(np.array(got) == 9) - 0.55) < 0.03 and set(got) == set(range(10))
    with pytest.raises(ValueError):
        L.pick_checkpoint('liga_fija', rng)


def test_falta_configuracion(tmp_path, monkeypatch):
    from showdown.rl.qd_ppo.mosaic import MOSAICS
    from showdown.rl.qd_ppo.train2 import setup_league
    assert len(L.missing_for(MOSAICS['liga'][0])) == 3 and L.missing_for(MOSAICS['bcmd'][0]) == []
    with pytest.raises(ValueError):
        setup_league('liga', False, tmp_path)                             # I/J/K no guardan fotos
    assert setup_league('bcmd', False, tmp_path) is False
    monkeypatch.setenv('LIGA_DIR', '')
    assert setup_league('liga', True, tmp_path) is True and Path(L.os.environ['LIGA_DIR']) == (tmp_path / 'liga').resolve()


def test_rival_cambia_de_copia_por_serie_y_lleva_memoria(tmp_path, monkeypatch):
    from poke_env.ps_client import AccountConfiguration

    from showdown.rl import pokeenv_backend as B
    from showdown.rl.series_memory import GameRecord
    cks = []
    for i in range(3):
        cks.append(tmp_path / f'c{i}.pt')
        _agent(i).save(cks[-1])
    monkeypatch.setenv('LIGA_CHECKPOINTS', ','.join(map(str, cks)))
    monkeypatch.setattr(L, 'missing_for', lambda foes: [])
    monkeypatch.setenv('LIGA_PREVIEW', str(tmp_path / 'pv.pt'))
    from showdown.rl.ppo.player import PPOPlayer
    monkeypatch.setattr(PPOPlayer, 'init_family_preview', lambda self, **kw: None)
    foe = L.build_league_foe('liga_fija', account_configuration=AccountConfiguration('LigaTest', None), battle_format=FMT,
                             team=None, server_configuration=None, log_level=40, start_listening=False)
    assert foe.greedy is False and foe.temperature == 1.0
    vistos = set()
    for s in range(30):
        foe.series_reset()
        a = types.SimpleNamespace(battle_tag=f's{s}-1')
        foe._new_battle(a)
        uno = foe.checkpoint_path
        vistos.add(uno)
        assert a._series_memory.records == []
        foe.series_add_record(GameRecord(foe_role='p1', won=True))
        b = types.SimpleNamespace(battle_tag=f's{s}-2')
        foe._new_battle(b)
        assert foe.checkpoint_path == uno and len(b._series_memory.records) == 1   # misma serie, misma copia
    assert len(vistos) == 3 and sum(foe.class_counts.values()) == 60
    assert 'liga_pasado' in B.LIVE_OPPONENTS and 'liga_fija' not in B.MIRROR_FOES


def test_equipo_del_rival_sale_del_pool_propio_y_no_es_espejo():
    from showdown.rl.pokeenv_backend import pick_own_team
    pool = list('abcde')
    par = [(pick_own_team(pool, s), pick_own_team(pool, s + L.TEAM_SEED_OFFSET)) for s in range(3000)]
    assert abs(np.mean([a == b for a, b in par]) - 0.2) < 0.03 and {b for _a, b in par} == set(pool)


def test_entrenamiento_simulado_guarda_fotos(tmp_path, monkeypatch):
    from showdown.rl.qd_ppo.train2 import run_training
    monkeypatch.setenv('LIGA_CADA', '256')
    monkeypatch.setenv('LIGA_DIR', '')
    s = run_training(seed=0, smoke=True, control=True, mosaic='liga', checkpoint_dir=tmp_path / 'x')
    assert s['liga']['cada'] == 256 and s['liga']['fotos'] == len(L.snapshots(str(tmp_path / 'x' / 'liga'))) >= 3
    s = run_training(seed=0, smoke=True, control=True, mosaic='bcmd', checkpoint_dir=tmp_path / 'y')
    assert s['liga'] is None and not (tmp_path / 'y' / 'liga').exists()


def test_informe_liga(tmp_path):
    from showdown.rl import f_bc_report as F
    from showdown.rl.qd_ppo import ijk_corte_report as R
    for s in F.SEEDS:
        d = tmp_path / f's{s}' / 'diag'
        d.mkdir(parents=True)
        for arm in ('ctl', 'liga'):
            def w(name, foes, arm=arm, d=d):
                p = [{'rival': f, 'g': i, 'res': 'win' if i % 2 or (arm == 'liga' and i % 8 < 2) else 'loss'}
                     for f in foes for i in range(80)]
                sw = {f: {'cambio_voluntario': 40 if arm == 'liga' else 8} for f in foes}
                (d / f'{name}.json').write_text(json.dumps({'partidas': p, 'por_rival': sw}))
            for c in R.CLASSES:
                w(f'n2amd_{arm}_{R.slug(c)}', R.UNSEEN)
                w(f'n2a_{arm}_{R.slug(c)}', R.UNSEEN)
            w(f'n2b_{arm}', R.NI_FOES)
            w(f'h2h_{arm}', ('liga_fija',))
        (tmp_path / f's{s}' / 'liga').mkdir()
        (tmp_path / f's{s}' / 'liga' / 'summary.json').write_text(json.dumps({'reeval': [{'score': s == 1}]}))
    md, data = F.build(tmp_path, 'liga')
    assert data['adopta'] and 'R-FL1' in md and '| Cambios voluntarios por partida | 0.10 | 0.50 |' in md
    assert data['contra_F_de_partida'] == {'ctl': (120, 240), 'liga': (150, 240)}
    (tmp_path / 'f_bc.json').write_text(json.dumps({'adopta': True}))
    env = F.next_env(tmp_path, 'liga', 'viejo.pt', 'humano')
    assert 's1/liga/final.pt' in env and 'MOS=humano' in env
