"""Vocabulario md2 (todo lo legal en Reg M-D): extiende a md y mc, y los modelos anteriores cargan y deciden igual."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DATA = Path('showdown/rl/data')
VOC = {v: json.loads((DATA / f).read_text(encoding='utf-8')) for v, f in
       (('mc', 'preview_vocab.json'), ('md', 'preview_vocab_md.json'), ('md2', 'preview_vocab_md2.json'))}


def _run(code, *args, vocab='md2'):
    env = dict(os.environ, PREVIEW_VOCAB=vocab, CHAMPIONS_DEX='md', REGMC_SKIP_PS_VALIDATE='1')
    r = subprocess.run([sys.executable, '-c', code, *map(str, args)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout


def test_vocab_extends_and_covers():
    for a, b in (('mc', 'md'), ('md', 'md2')):
        for k in VOC[a]:
            assert VOC[b][k][:len(VOC[a][k])] == VOC[a][k] and len(set(VOC[b][k])) == len(VOC[b][k])
    for k, names in {'species': ('heatran', 'regieleki', 'regidrago', 'latios', 'latias', 'dondozo', 'tatsugiri',
                                 'tatsugiridroopy', 'tatsugiristretchy', 'registeel'),
                     'items': ('heatranite', 'tatsugirinite', 'latiasite', 'choiceband', 'assaultvest'),
                     'abilities': ('commander', 'transistor', 'dragonsmaw', 'specialorder', 'watercompaction')}.items():
        assert not set(names) - set(VOC['md2'][k])


OBS = r'''
import json, sys
import numpy as np
from showdown.rl import team_preview_obs as P
from showdown.inference_sim.team_factory import load_scraped_teams
from showdown.inference_sim.pool_v2 import MD_JSON
t = load_scraped_teams(MD_JSON)
X = np.stack([P.encode_preview_obs(P.PreviewObsBundle(our=[P.mon_feat_from_monset(m, public_only=False) for m in a.mons],
              foe=[P.mon_feat_from_monset(m, public_only=True) for m in b.mons])) for a, b in zip(t[:8], t[8:16])])
'''


def test_adapted_obs_equals_older(tmp_path):
    f = tmp_path / 'o.json'
    ref = {}
    for v in ('mc', 'md'):
        _run(OBS + 'json.dump(X.tolist(), open(sys.argv[1], "w"))', f, vocab=v)
        ref[v] = json.loads(f.read_text())
    _run(OBS + ('D = {v: d for d, (v, _s) in P.OLDER_OBS_DIMS.items()}\n'
                'json.dump({v: P.adapt_obs(X, d).tolist() for v, d in D.items()}, open(sys.argv[1], "w"))'), f)
    assert json.loads(f.read_text()) == ref


@pytest.mark.parametrize('old', ['mc', 'md'])
def test_older_checkpoint_plays_and_widens(tmp_path, old):
    ck, f = tmp_path / 'old.pt', tmp_path / 'l.json'
    _run(OBS + ('import torch; torch.manual_seed(0)\n'
                'from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent\n'
                'a = PreviewPPOAgent(); a.save(sys.argv[1])\n'
                'json.dump(a.net(torch.as_tensor(X))[0].tolist(), open(sys.argv[2], "w"))'), ck, f, vocab=old)
    _run(OBS + r'''
import torch
from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent
ref, x = torch.tensor(json.load(open(sys.argv[2]))), torch.as_tensor(X)
ad = PreviewPPOAgent(); ad.load(sys.argv[1])
wi = PreviewPPOAgent(); wi.load(sys.argv[1], widen=True)
for a in (ad, wi):
    assert torch.allclose(a.net(x)[0], ref, atol=1e-5), (a.net(x)[0] - ref).abs().max()
new = [p for p in wi.net.parameters() if p.dim() == 2 and p.shape[-1] in (P.MON_DIM, P.OBS_DIM)]
assert new, 'sin capa ensanchada'
heatran = P.mon_feat_from_species('Heatran')  # su columna propia recibe gradiente: el entrenamiento puede aprenderla
y = P.encode_preview_obs(P.PreviewObsBundle(our=[heatran] * 4, foe=[heatran] * 4))
wi.net(torch.as_tensor(y[None]))[0][:, :9].sum().backward()
assert float(new[0].grad[:, P.SEM_DIM + P.species_index('heatran')].abs().sum()) > 0
wi.save(sys.argv[1]); again = PreviewPPOAgent(); again.load(sys.argv[1])  # ya es md2: carga directa
assert torch.allclose(again.net(x)[0], ref, atol=1e-5)
''', ck, f)


def test_newer_checkpoint_rejected_by_older(tmp_path):
    ck = tmp_path / 'md2.pt'
    _run('import sys\nfrom showdown.rl.team_preview_ppo.agent import PreviewPPOAgent; PreviewPPOAgent().save(sys.argv[1])', ck)
    _run('import sys\nfrom showdown.rl.team_preview_ppo.agent import PreviewPPOAgent\n'
         'try:\n    PreviewPPOAgent().load(sys.argv[1])\nexcept RuntimeError:\n    sys.exit(0)\nsys.exit(1)', ck, vocab='md')


def test_new_names_distinct_and_cosmetic_forms_share():
    out = _run('from showdown.rl import team_preview_obs as P\n'
               'i = P.species_index\n'
               'assert len({i(x) for x in ("heatran", "latios", "dondozo", "tatsugiri", "tatsugiridroopy")} - {0}) == 5\n'
               'assert i("vivillonocean") == i("vivillon") > 0 and i("noexiste") == 0\n'
               'from showdown.rl.constants import MON_BLOCK_DIM; print(MON_BLOCK_DIM)')
    assert out.split()[-1] == _run('from showdown.rl.constants import MON_BLOCK_DIM; print(MON_BLOCK_DIM)',
                                   vocab='mc').split()[-1]  # la observación de combate no cambia
