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
