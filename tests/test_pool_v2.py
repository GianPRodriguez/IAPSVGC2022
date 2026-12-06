"""Pool v2 (M-C + M-D): selección, separación, sorteo del rival M-D y cuota de M-D en el BC."""
from types import SimpleNamespace as N

import numpy as np
import pytest

from showdown.inference_sim import pool_v2 as PV


def _team(i, species, reg='mc'):
    return N(name=f'{reg}{i}', source_url=f'https://x/{reg}/{i}', mons=[N(species=s) for s in species])


BASE = ['Rillaboom', 'Sneasler', 'Salamence', 'Incineroar', 'Basculegion', 'Kingambit']


def test_select_caps_groups_and_prefers_new(monkeypatch):
    monkeypatch.setattr(PV, 'N_TOTAL', 12)
    mc = [_team(i, BASE) for i in range(8)]  # un grupo de 8 clones -> quedan 3
    mc += [_team(10 + i, BASE[:5] + [f'X{i}']) for i in range(3)]  # 3 grupos distintos
    md = [_team(i, BASE, 'md') for i in range(3)]  # mismo grupo ya lleno: no entran
    md += [_team(10 + i, ['Farigiraf', 'Hatterene', 'Torkoal', 'Ursaluna', 'Indeedee', f'Y{i}'], 'md')
           for i in range(10)]
    cls = lambda t: 'trick_room' if t.mons[0].species == 'Farigiraf' else 'tailwind'  # noqa: E731
    pool, reg, rep = PV.select(mc, md, {}, cls)
    assert rep['mc_v1_quedan'] == 6 and len(pool) == 12 and rep['md_elegidos'] == 6
    from showdown.inference_sim.team_split import team_key
    assert all(reg[team_key(t)] == 'md' for t in pool[6:])
    assert not any(t.mons[0].species == 'Rillaboom' and reg[team_key(t)] == 'md' for t in pool)


def test_select_extra_mc(monkeypatch):
    monkeypatch.setattr(PV, 'N_TOTAL', 8)
    mc = [_team(i, BASE) for i in range(5)]  # grupo v1 de 5 -> tope 3
    mc += [_team(10 + i, BASE[:5] + [f'X{i}']) for i in range(3)]
    md = [_team(0, ['Heatran', 'Latias', 'A', 'B', 'C', 'D'], 'md')]
    lv = [_team(i, ['Torkoal', 'Hatterene', 'E', 'F', 'G', f'Z{i}'], 'lv') for i in range(4)]
    pool, reg, rep = PV.select(mc, md, {}, lambda t: 'tailwind', lv)
    assert rep['mc_v1_reemplazados'] == 1 and rep['md_elegidos'] == 1 and rep['lv_elegidos'] == 2
    assert len(pool) == 8 and rep['origen'][md[0].source_url] == 'md'


def test_regulation_foe(monkeypatch):
    from showdown.inference_sim import team_factory as TF
    from showdown.rl import foe_pool as FP
    pool = [_team(i, BASE, 'mc') for i in range(5)] + [_team(i, BASE, 'md') for i in range(5)]
    monkeypatch.setattr(TF, 'team_regulation', lambda t: 'md' if '/md/' in t.source_url else 'mc')
    monkeypatch.delenv('PS_TEAM_MD_PROB', raising=False)
    assert FP.regulation_foe(np.random.default_rng(0), pool, 0, 3, 'train') == 3
    monkeypatch.setenv('PS_TEAM_MD_PROB', '0.3')
    rng = np.random.default_rng(1)
    picks = [FP.regulation_foe(rng, pool, 0, 3, 'train') for _ in range(4000)]
    frac = np.mean([p >= 5 for p in picks])
    assert abs(frac - 0.3) < 0.03 and 0 not in picks
    assert FP.regulation_foe(rng, pool, 0, 3, 'eval') == 3  # solo en entrenamiento


def test_md_share(monkeypatch):
    from showdown.human_bc.train_bc import sample_weights
    n = 1000
    d = {'rating': np.r_[np.full(950, 1500), np.full(50, 1250)].astype(np.int16),
         'clase': np.array(['tailwind'] * n), 'jugador': np.array([f'p{i % 200}' for i in range(n)]),
         'reg': np.r_[np.zeros(950), np.ones(50)].astype(np.int8)}
    idx = np.arange(n)
    monkeypatch.delenv('HUMAN_BC_MD_SHARE', raising=False)
    w0 = sample_weights(d, idx)
    assert w0[950:].sum() / w0.sum() == pytest.approx(0.05, abs=0.01)
    monkeypatch.setenv('HUMAN_BC_MD_SHARE', '0.25')
    w = sample_weights(d, idx)
    assert w[950:].sum() / w.sum() == pytest.approx(0.25, abs=0.01)


def test_pool_env_default(monkeypatch):
    from showdown.inference_sim import team_split as TS
    monkeypatch.delenv('PS_TEAM_POOL', raising=False)
    assert TS.team_pool() == 'v1' and TS.split_path() == TS.SPLIT_PATH
    monkeypatch.setenv('PS_TEAM_POOL', 'v2')
    assert TS.split_path() == PV.SPLIT_V2_PATH
    monkeypatch.setenv('PS_TEAM_POOL', 'v9')
    with pytest.raises(ValueError):
        TS.team_pool()
