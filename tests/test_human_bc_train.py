"""Entrenamiento del BC (docs/human_bc_spec.md §4, protocolo §4.26)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from showdown.human_bc import build_dataset as B  # noqa: E402
from showdown.human_bc import train_bc as T  # noqa: E402
from showdown.rl.constants import SLOT_ACTION_N  # noqa: E402


def test_nll_por_conjunto():
    z = torch.tensor([[0.0, 0.0, 0.0, 0.0] + [0.0] * (SLOT_ACTION_N - 4)])
    m = torch.zeros(1, SLOT_ACTION_N, dtype=torch.uint8)
    m[0, :4] = 1
    y = torch.zeros(1, SLOT_ACTION_N, dtype=torch.uint8)
    y[0, [1, 2]] = 1
    nll, has = T.set_nll(z, m, y, torch)
    assert has.item() and abs(nll.item() - (-np.log(0.5))) < 1e-5     # 2 de 4 legales equiprobables
    nll0, has0 = T.set_nll(z, m, torch.zeros_like(y), torch)
    assert not has0.item() and nll0.item() == 0.0


def test_pesos_tope_por_jugador_y_rating():
    n = 1000
    d = {'rating': np.r_[np.full(900, 1400), np.full(100, 1600)].astype(np.int16),
         'clase': np.array(['tailwind'] * 800 + ['trick_room'] * 200),
         'jugador': np.array(['anon_big'] * 700 + [f'anon_{i}' for i in range(300)])}
    w = T.sample_weights(d, np.arange(n))
    share = w[:700].sum() / w.sum()
    assert share <= T.PLAYER_CAP + 1e-6
    assert abs(w.mean() - 1.0) < 1e-5


def _fake_shard(tmp_path, n=64, seed=0):
    from showdown.rl.ppo.agent import obs_dim_for
    rng = np.random.default_rng(seed)
    dim = obs_dim_for(True)
    m = np.zeros((n, SLOT_ACTION_N), dtype=bool)
    m[:, :8] = True
    y0 = np.zeros((n, SLOT_ACTION_N), dtype=np.uint8)
    y1 = np.zeros((n, SLOT_ACTION_N), dtype=np.uint8)
    a = rng.integers(0, 8, size=n)
    y0[np.arange(n), a] = 1
    y1[np.arange(n), (a + 1) % 8] = 1
    obs = rng.normal(size=(n, dim)).astype(np.float16)
    obs[:, 0] = a  # la acción es aprendible desde la obs
    buf = {'obs': list(obs), 'm0': list(m), 'm1': list(m), 'y0': list(y0), 'y1': list(y1),
           'meta': [(f'anon_{i % 10}', 1400 + i, B.split_of(f'anon_{i % 10}'), 0, 1, f'g{i}', 'tailwind', 1, 0)
                    for i in range(n)]}
    B.write_shard(tmp_path, 0, buf)


def test_entrenamiento_minimo_y_checkpoint_ppo(tmp_path):
    _fake_shard(tmp_path)
    out = tmp_path / 'run'
    args = T.argparse.Namespace(data=str(tmp_path), out=str(out), name='prueba', init=None, compare=None,
                                min_rating=0, min_rating_q=None, epochs=2, patience=5, batch=32, lr=1e-3,
                                weight_decay=0.0, device='cpu', seed=0)
    res = T.train(args)
    assert (out / 'bc.pt').exists() and res['mejor_epoca'] >= 1
    assert 0.0 <= res['test']['top1'] <= 1.0 and res['test']['nll'] > 0
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    ag = PPOAgent(PPOConfig(device='cpu'))
    ag.load(out / 'bc.pt')                      # se carga como un checkpoint de PPO
    assert ag.cfg.series_memory and ag.cfg.obs_abilities and not ag.cfg.mask_protect_streak


def test_informe_elige_menor_nll_val(tmp_path):
    from showdown.human_bc import bc_report as R
    base = {'test': {'nll': 1.0, 'top1': 0.5, 'top3': 0.8, 'azar': 0.2, 'n_s0': 10, 'n_s1': 10, 'top1_s0': 0.5,
                     'top3_s0': 0.8, 'azar_s0': 0.2, 'nll_s0': 1.0, 'top1_s1': 0.5, 'top3_s1': 0.8, 'azar_s1': 0.2,
                     'nll_s1': 1.0}, 'init': 'cero', 'min_rating': 0, 'n': {'train': 1}, 'mejor_epoca': 1,
            'jugadores': {'train': 1, 'val': 1, 'test': 1}}
    for name, nll in (('a', 1.2), ('b', 0.9)):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'bc_result.json').write_text(json.dumps({**base, 'val': {'nll': nll}}))
        (tmp_path / name / 'bc.pt').write_bytes(b'x')
    txt = R.build(tmp_path, ['a', 'b'])
    assert '**Elegida: b.**' in txt and (tmp_path / 'elegido' / 'ELEGIDO.txt').read_text().strip() == 'b'


def test_criterio_3_y_copia_por_clase(tmp_path, monkeypatch):
    from showdown.human_bc import class_finetune as C
    test = {'top1': 0.5, 'clase=clima': {'n': 400, 'top1': 0.30}, 'clase=tailwind': {'n': 900, 'top1': 0.55},
            'clase=trick_room': {'n': 100, 'top1': 0.10}}
    assert set(C.failing_classes(test)) == {'clima'}           # trick_room: < 300 slots, no aplica
    # Flujo completo con un BC elegido de prueba: la clase falla, se afina la copia y se repite el criterio.
    _fake_shard(tmp_path)
    runs = tmp_path / 'runs'
    args = T.argparse.Namespace(data=str(tmp_path), out=str(runs / 'elegido'), name='e', init=None, compare=None,
                                min_rating=0, min_rating_q=None, epochs=1, patience=5, batch=32, lr=1e-3,
                                weight_decay=0.0, device='cpu', seed=0)
    T.train(args)
    monkeypatch.setattr(C, 'MIN_SLOTS', 1)
    monkeypatch.setattr(C, 'RATIO', 0.0)
    res = C.run(T.argparse.Namespace(runs=str(runs), data=str(tmp_path), epochs=1, patience=1, batch=32, lr=1e-4,
                                     weight_decay=0.0, device='cpu', seed=0))
    assert res['fallan'] == {} and res['criterio_3']                     # umbral 0: todo cumple
    monkeypatch.setattr(C, 'RATIO', 10.0)                                # umbral imposible: falla y la copia también
    res = C.run(T.argparse.Namespace(runs=str(runs), data=str(tmp_path), epochs=1, patience=1, batch=32, lr=1e-4,
                                     weight_decay=0.0, device='cpu', seed=0))
    assert set(res['fallan']) == {'tailwind'} and not res['criterio_3']
    assert (runs / 'clase_tailwind' / 'bc.pt').exists() and not (runs / 'elegido' / 'clases').exists()
    assert 'no se cumple en: tailwind' in (runs / 'clases_report.md').read_text(encoding='utf-8')
