"""Vocabulario M-D que extiende al M-C: la obs adaptada reproduce la obs M-C y los checkpoints M-C cargan."""
import json
import os
import subprocess
import sys

import pytest

CODE = r'''
import json, sys
import numpy as np
from showdown.rl import team_preview_obs as P
from showdown.inference_sim.team_factory import load_scraped_teams
from showdown.rl.team_preview_obs import PreviewObsBundle, encode_preview_obs, mon_feat_from_monset
t = load_scraped_teams()
o = encode_preview_obs(PreviewObsBundle(our=[mon_feat_from_monset(m, public_only=False) for m in t[0].mons],
                                        foe=[mon_feat_from_monset(m, public_only=True) for m in t[5].mons]))
if P.vocab_version() == 'md':
    o = P.adapt_obs(o, P.OBS_DIM_MC)
json.dump(o.tolist(), open(sys.argv[1], 'w'))
'''


@pytest.mark.skipif(not os.path.isfile('showdown/rl/data/preview_vocab_md.json'), reason='falta preview_vocab_md.json')
def test_adapted_obs_equals_mc(tmp_path):
    outs = {}
    for v in ('mc', 'md'):
        env = dict(os.environ, PREVIEW_VOCAB=v, REGMC_SKIP_PS_VALIDATE='1')
        f = tmp_path / f'{v}.json'
        subprocess.run([sys.executable, '-c', CODE, str(f)], check=True, env=env)
        outs[v] = json.loads(f.read_text())
    assert outs['mc'] == outs['md']


@pytest.mark.skipif(not os.path.isfile('showdown/rl/data/preview_vocab_md.json'), reason='falta preview_vocab_md.json')
def test_mc_checkpoint_loads_under_md(tmp_path):
    ck = tmp_path / 'mc.pt'
    save = 'from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent; PreviewPPOAgent().save(r"%s")' % ck
    subprocess.run([sys.executable, '-c', save], check=True, env=dict(os.environ, PREVIEW_VOCAB='mc'))
    load = ('from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent; import numpy as np\n'
            'from showdown.rl.team_preview_obs import OBS_DIM, OBS_DIM_MC\n'
            'a = PreviewPPOAgent(); a.load(r"%s")\n'
            'assert OBS_DIM != OBS_DIM_MC\n'
            'x = np.zeros(OBS_DIM, dtype=np.float32); m = np.ones(360, dtype=np.float32)\n'
            'print(a.act(x, m, greedy=True)[0])' % ck)
    r = subprocess.run([sys.executable, '-c', load], env=dict(os.environ, PREVIEW_VOCAB='md'),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]


@pytest.mark.skipif(not os.path.isfile('showdown/rl/data/preview_vocab_md.json'), reason='falta preview_vocab_md.json')
def test_battle_obs_dim_fixed():
    code = ('from showdown.rl.constants import OBS_DIM, MON_BLOCK_DIM; '
            'from showdown.rl.team_preview_obs import MON_DIM_MC, MON_DIM; print(OBS_DIM, MON_BLOCK_DIM, MON_DIM_MC, MON_DIM)')
    out = {v: subprocess.run([sys.executable, '-c', code], env=dict(os.environ, PREVIEW_VOCAB=v), capture_output=True,
                             text=True, check=True).stdout.split() for v in ('mc', 'md')}
    assert out['mc'][:3] == out['md'][:3] and out['md'][3] != out['md'][2]


@pytest.mark.skipif(not os.path.isfile('showdown/rl/data/preview_vocab_md.json'), reason='falta preview_vocab_md.json')
def test_widened_equals_adapter(tmp_path):
    """Pesos ensanchados (para seguir entrenando en M-D) = red M-C con adaptador, en obs reales con especies nuevas."""
    ck = tmp_path / 'mc.pt'
    save = ('import torch; torch.manual_seed(0)\n'
            'from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent; PreviewPPOAgent().save(r"%s")' % ck)
    subprocess.run([sys.executable, '-c', save], check=True, env=dict(os.environ, PREVIEW_VOCAB='mc'))
    code = r'''
import sys, torch, numpy as np
from showdown.rl import team_preview_obs as P
from showdown.rl.team_preview_ppo.agent import PreviewPPOAgent
from showdown.inference_sim.team_factory import load_scraped_teams
from showdown.inference_sim.pool_v2 import MD_JSON
from showdown.rl.team_preview_obs import PreviewObsBundle, encode_preview_obs, mon_feat_from_monset
mc, md = load_scraped_teams(), load_scraped_teams(MD_JSON)
xs = [encode_preview_obs(PreviewObsBundle(our=[mon_feat_from_monset(m, public_only=False) for m in a.mons],
                                          foe=[mon_feat_from_monset(m, public_only=True) for m in b.mons]))
      for a, b in zip(md[:6], mc[:6])]
x = torch.as_tensor(np.stack(xs), dtype=torch.float32)
ad = PreviewPPOAgent(); ad.load(sys.argv[1])
wi = PreviewPPOAgent(); wi.load(sys.argv[1], widen=True)
assert ad.net is not wi.net
first = next(wi.net.parameters())
with torch.no_grad():
    la, va = ad.net(x)[:2]; lw, vw = wi.net(x)[:2]
assert torch.allclose(la, lw, atol=1e-5) and torch.allclose(va, vw, atol=1e-5), (la - lw).abs().max()
w = [p for n, p in wi.net.named_parameters() if p.dim() == 2 and p.shape[-1] in (P.MON_DIM, P.OBS_DIM)]
assert w, 'sin capa ensanchada'
print('ok')
'''
    r = subprocess.run([sys.executable, '-c', code, str(ck)], capture_output=True, text=True,
                       env=dict(os.environ, PREVIEW_VOCAB='md', CHAMPIONS_DEX='md', REGMC_SKIP_PS_VALIDATE='1'))
    assert r.returncode == 0 and 'ok' in r.stdout, r.stderr[-1500:]
