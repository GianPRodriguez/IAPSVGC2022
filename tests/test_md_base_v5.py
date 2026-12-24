"""Base Reg M-D v5 (§4.59): solo M-D en el BC y en los rivales de entrenamiento."""
import numpy as np
from types import SimpleNamespace as NS


def test_count_md_by_group():
    from showdown.rl.md_only_pool import count_md
    t = lambda r, c: NS(r=r, c=c)  # noqa: E731
    groups = {'train': [t('md', 'tailwind'), t('mc', 'clima'), t('md', 'clima')], 'eval_md': [t('md', 'terreno')]}
    r = count_md(groups, lambda x: x.r, lambda x: x.c)
    assert r['train'] == {'total': 3, 'md': 2, 'clases_md': {'clima': 1, 'tailwind': 1}}
    assert r['eval_md']['md'] == 1


def test_md_prob_one_only_md_foes(monkeypatch):
    from showdown.inference_sim import team_factory as TF
    from showdown.rl import foe_pool as FP
    pool = [NS(source_url=f'/{"md" if i % 3 == 0 else "mc"}/{i}') for i in range(12)]
    monkeypatch.setattr(TF, 'team_regulation', lambda t: 'md' if '/md/' in t.source_url else 'mc')
    monkeypatch.setenv('PS_TEAM_MD_PROB', '1.0')
    rng = np.random.default_rng(0)
    picks = [FP.regulation_foe(rng, pool, 0, 1, 'train') for _ in range(500)]
    assert all(p % 3 == 0 and p != 0 for p in picks)


def test_md_only_ratings_stay_on_md_scale():
    """Sin filas M-C, el mapeo por percentil no toca los ratings (el BC juega en su propio percentil 90)."""
    from showdown.human_bc.train_bc import map_md_ratings
    d = {'reg': np.ones(5, dtype=np.int8), 'rating': np.array([1100, 1200, 1300, 1400, 1500]),
         'split': np.zeros(5, dtype=np.int8)}
    map_md_ratings(d)
    assert d['rating'].tolist() == [1100, 1200, 1300, 1400, 1500] and 'rating_crudo' not in d


def test_compare_rule_ignores_missing_mc():
    from showdown.human_bc import bc_compare as BCC
    md = {'n': 1000, 'jugadores': 30, 'dif': -0.05, 'lim_sup_95': -0.01, 'nll_vigente': 1.4}
    ok, _ = BCC.decide(md, {'n': 0, 'jugadores': 0})
    assert ok
