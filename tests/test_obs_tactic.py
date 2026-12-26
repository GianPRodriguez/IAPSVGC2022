"""Bloque táctico de la observación (``obs_tactic``, protocolo §4.69, rl_env_spec v1.53)."""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pytest

from showdown.human_bc import switch_value as V
from showdown.rl import symmetry as SYM
from showdown.rl import tactic_obs as T
from showdown.rl.battle_history import parse_history
from showdown.rl.constants import (
    MEGA_DIM, NAMES_DIM, OBS_DIM, OBS_DIM_MEMORY, TACTIC_DIM, has_mega, has_names, has_tactic, obs_dim_for,
)
from showdown.rl.observation import build_observation, obs_layout
from showdown.rl.snapshot import FieldSnapshot
from tests.test_obs_mega_live import _asym, _mirror
from tests.test_rl_obs_v2 import _snap

ENVS = ('RL_OBS_TACTIC', 'RL_TACTIC_BLANK', 'RL_OBS_MEGA_LIVE', 'RL_COMBAT_VOCAB', 'RL_OBS_SERIES_MEMORY', 'RL_OBS_FIELD_TURNS',
        'RL_OBS_FOE_PLAN', 'RL_OBS_ABILITIES', 'RL_SERIES_BO3', 'RL_MASK_PROTECT_STREAK', 'PREVIEW_SERIES_CONDITION',
        'RL_AUX_TARGETS')
HAB = {'turns': 4.0, 'actions': 8.0, 'protect': 2.0, 'spread': 1.0, 'switch': 1.0, 'focus': 1.0, 'focus_turns': 2.0}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ENVS:
        monkeypatch.setenv(k, '')
    monkeypatch.setenv('RL_OBS_CALC', '0')


def _full():
    s = _asym()
    s.foe_habits = dict(HAB)
    s.foe.active[0].game_moves, s.foe.active[0].game_protects = 4, 2
    s.foe.active[1].game_switch_outs = 1
    return s


def _block(s, **kw):
    return build_observation(s, tactic=True, **kw)[-TACTIC_DIM:]


def _synthetic(off, inn, spd, snap=None):
    s = snap or _snap()
    pairs = np.stack([np.asarray(off) / 2, np.asarray(inn) / 2, np.asarray(spd)])
    return T.tactic_block(s, list(s.our.active) + list(s.our.reserve[:2]), list(s.foe.active) + list(s.foe.reserve), pairs)


def test_apagado_no_cambia_nada_y_encendido_solo_agrega_al_final(monkeypatch):
    for mega in (False, True):
        a = build_observation(_full(), mega_live=mega)
        b = build_observation(_full(), mega_live=mega, tactic=True)
        assert b.shape == (a.shape[0] + TACTIC_DIM,) and np.array_equal(b[:-TACTIC_DIM], a)
        assert np.isfinite(b).all() and np.abs(b[-TACTIC_DIM:]).max() <= 1.0
        assert all(np.count_nonzero(b[-TACTIC_DIM:][x:y]) for x, y in T.PARTS.values())
    s = _full()
    on = build_observation(s, tactic=True)
    assert build_observation(s).shape == (OBS_DIM,)                       # la memoria de la última obs respeta la opción
    monkeypatch.setenv('RL_OBS_TACTIC', '1')
    assert np.array_equal(build_observation(_full()), on)
    assert build_observation(_full(), tactic=False).shape == (OBS_DIM,)   # un rival sin el bloque manda sobre el entorno


def test_con_los_nombres_el_bloque_va_antes():
    a = build_observation(_full(), vocab='md2', mega_live=True)
    b = build_observation(_full(), vocab='md2', mega_live=True, tactic=True)
    assert np.array_equal(b[-NAMES_DIM:], a[-NAMES_DIM:])
    assert np.array_equal(b[:-NAMES_DIM - TACTIC_DIM], a[:-NAMES_DIM])


def test_tamanos_unicos():
    dims = {}
    for c in itertools.product((False, True), repeat=5):
        d = obs_dim_for(*c)
        assert d not in dims
        dims[d] = c
        assert (has_names(d), has_mega(d), has_tactic(d)) == c[2:]


@pytest.mark.parametrize('dim', [OBS_DIM + TACTIC_DIM, OBS_DIM_MEMORY + MEGA_DIM + TACTIC_DIM + NAMES_DIM])
def test_simetrias_son_involuciones(dim):
    p = SYM.obs_perms(dim)
    for g in range(SYM.N_ELEMENTS):
        assert sorted(p[g].tolist()) == list(range(dim))
    for bit in (SYM.BIT_OUR, SYM.BIT_FOE, SYM.BIT_BENCH):
        assert np.array_equal(p[bit][p[bit]], np.arange(dim))
    assert SYM.trainable_dim(dim)


@pytest.mark.parametrize('g', range(SYM.N_ELEMENTS))
def test_la_permutacion_es_la_batalla_en_espejo(g):
    base = build_observation(_full(), mega_live=True, tactic=True)
    mirrored = build_observation(_mirror(_full(), g), mega_live=True, tactic=True)
    bad = np.flatnonzero(~np.isclose(SYM.augment_obs(base[None], np.array([g]))[0], mirrored, atol=1e-6))
    assert bad.size == 0, (g, bad[:10])


@pytest.mark.parametrize('g', range(SYM.N_ELEMENTS))
def test_la_permutacion_con_matrices_al_azar(g):
    """La batalla de muestra deja muchas celdas iguales; con matrices al azar cada celda es distinta."""
    rng = np.random.default_rng(3)
    off, inn, spd = rng.uniform(0, 2, (4, 6)), rng.uniform(0, 2, (4, 6)), rng.uniform(-1, 1, (4, 6))
    base = _synthetic(off, inn, spd, _full())
    io = [1, 0, 2, 3] if g & SYM.BIT_OUR else [0, 1, 2, 3]
    if g & SYM.BIT_BENCH:
        io = io[:2] + [3, 2]
    jf = [1, 0, 2, 3, 4, 5] if g & SYM.BIT_FOE else list(range(6))
    m = _synthetic(*(x[io][:, jf] for x in (off, inn, spd)), _mirror(_full(), g))
    dim = OBS_DIM + TACTIC_DIM
    full = np.concatenate([np.zeros(OBS_DIM, np.float32), base])
    assert np.allclose(full[SYM.obs_perms(dim)[g]][OBS_DIM:], m, atol=1e-6)


def test_umbrales_y_criterios_iguales_a_los_del_analisis_del_ladder():
    assert (T.SAFE, T.USEFUL, T.GAIN) == (V.SAFE, V.USEFUL, V.GAIN)
    rng = np.random.default_rng(0)
    mask = np.zeros((1, 40))
    mask[:, V.SWITCH:V.SWITCH + 2] = 1
    seen = {'peligro': 0, 'claro': 0, 'amplio': 0}
    snap = _snap()                                                         # armar la batalla es lo lento: una para todas
    for _ in range(300):
        off, inn = rng.uniform(0, 1.6, (4, 6)), rng.uniform(0, 1.6, (4, 6))
        spd = rng.uniform(-1, 1, (4, 6))
        o = np.zeros((1, OBS_DIM), np.float32)
        for b in range(6):
            o[:, b * V.MON + V.DYN] = 1
        o[0, V.PAIRS:V.PAIRS + 72] = np.stack([off / 2, inn / 2, spd]).reshape(-1)
        b = _synthetic(off, inn, spd, snap)
        for s, r in enumerate(V.options(o, mask, mask)):
            sw = b[T.OFF_SWAP + 2 * s * T.SWAP_DIM:][:2 * T.SWAP_DIM].reshape(2, T.SWAP_DIM)
            assert bool(b[T.OFF_SLOT + s * T.SLOT_DIM]) == bool(r['peligro'][0])
            assert bool(sw[:, 3].any()) == bool(r['claro'][0]) and bool(sw[:, 4].any()) == bool(r['amplio'][0])
            for k in seen:
                seen[k] += int(r[k][0])
    assert all(v > 5 for v in seen.values()), seen


def test_velocidad_igual_a_la_batalla_con_el_campo_cambiado():
    a, b = obs_layout()['pairs']
    n = (b - a) // 3
    speed = lambda f: build_observation(_snap(f))[a + 2 * n:b]  # noqa: E731
    for tr in (False, True):
        blk = _block(_snap(FieldSnapshot(trick_room=tr)))
        m = blk[T.OFF_SPEED:T.OFF_FIRST].reshape(2, n)
        assert np.allclose(m[0], speed(FieldSnapshot(trick_room=tr, our_tailwind=True)), atol=1e-6)
        assert np.allclose(m[1], speed(FieldSnapshot(trick_room=tr, opp_tailwind=True)), atol=1e-6)
        first = blk[T.OFF_FIRST:T.OFF_FIRST + 8]
        now, other = speed(FieldSnapshot(trick_room=tr)), speed(FieldSnapshot(trick_room=not tr))
        cells = np.count_nonzero(now)
        assert first[4] == pytest.approx((now > 0).sum() / cells, abs=0.05)
        assert first[5] == pytest.approx((other > 0).sum() / cells, abs=0.05)
        # con Tailwind ya activo la celda describe que se acabe
    on = _block(_snap(FieldSnapshot(our_tailwind=True)))[T.OFF_SPEED:T.OFF_SPEED + n]
    assert np.allclose(on, speed(FieldSnapshot()), atol=1e-6)


def test_dano_sumado():
    off, inn, spd = np.zeros((4, 6)), np.zeros((4, 6)), np.ones((4, 6))
    off[0, 0], off[1, 0] = 0.6, 0.5       # solo entre los dos
    off[0, 1], off[1, 1] = 1.2, 0.1       # basta uno
    inn[0, 0], inn[0, 1] = 0.4, 0.3
    spd[1, 0] = -1
    b = _synthetic(off, inn, spd)
    assert np.allclose(b[T.OFF_DMG_FOE:T.OFF_DMG_FOE + 8], [0.55, 1, 0, 0, 0.65, 0, 1, 1])
    assert np.allclose(b[T.OFF_DMG_OUR:T.OFF_DMG_OUR + 4], [0.35, 0, 0, 0])


def test_huecos_vacios_y_debilitados():
    s = _full()
    s.our.active[0].fainted, s.our.active[0].hp_pct = True, 0.0
    b = _block(s)
    assert not b[T.OFF_SWAP:T.OFF_SWAP + 2 * T.SWAP_DIM].any() and not b[T.OFF_SLOT:T.OFF_SLOT + T.SLOT_DIM].any()
    assert b[T.OFF_BENCH] == 1.0          # para elegir el reemplazo sí se ve la reserva
    s = _full()
    for m in s.foe.active:
        m.fainted, m.hp_pct = True, 0.0
    b = _block(s)
    assert np.isfinite(b).all() and not b[:T.OFF_SPEED].any() and not b[T.OFF_DMG_FOE:T.OFF_HAB].any()
    s = _full()
    s.our.active[1], s.our.reserve = None, s.our.reserve[:1]
    s.our.bench, s.foe.active[0] = list(s.our.reserve), None
    assert np.isfinite(_block(s)).all()


LOG = [m.split('|') for m in """|switch|p1a: Ana|Ana, L50|100/100
|switch|p1b: Bea|Bea, L50|100/100
|switch|p2a: Uno|Uno, L50|100/100
|switch|p2b: Dos|Dos, L50|100/100
|turn|1
|switch|p2a: Tres|Tres, L50|100/100
|move|p2b: Dos|Protect|p2b: Dos
|move|p1a: Ana|Tackle|p2a: Tres
|turn|2
|move|p2a: Tres|U-turn|p1a: Ana
|switch|p2a: Uno|Uno, L50|100/100|[from] U-turn
|move|p2b: Dos|Tackle|p1a: Ana
|faint|p1a: Ana
|switch|p1a: Cid|Cid, L50|100/100
|turn|3
|move|p2a: Uno|Earthquake|p1a: Cid|[spread] p1a,p1b
|move|p2b: Dos|Tackle|p1b: Bea
|move|p2b: Dos|Tackle|p1b: Bea|[from]Instruct
|-damage|p2b: Dos|0 fnt
|faint|p2b: Dos
|switch|p2b: Tres|Tres, L50|100/100
|turn|4""".split('\n')]


def test_habitos_de_la_partida():
    h = parse_history(LOG)
    foe = h.habits['p2']
    # turno 1: cambio voluntario + Protect; 2: U-turn y Tackle al mismo; 3: Earthquake (área) y Tackle
    assert foe == {'turns': 3.0, 'switch': 1.0, 'actions': 6.0, 'protect': 1.0, 'spread': 1.0, 'focus_turns': 1.0, 'focus': 1.0}
    assert h.habits['p1'] == {'turns': 3.0, 'actions': 1.0}               # el reemplazo tras el KO no es voluntario
    m = h.mons
    assert (m['p2: Uno'].game_switch_outs, m['p2: Tres'].game_switch_outs, m['p2: Dos'].game_switch_outs) == (1, 0, 0)
    assert (m['p2: Dos'].game_moves, m['p2: Dos'].game_protects) == (3, 1)


def test_ally_switch_mueve_los_sitios():
    h = parse_history(LOG[:5] + [['', 'swap', 'p2a: Uno', '1', '[from] move: Ally Switch'], ['', 'turn', '2'],
                                 ['', 'switch', 'p2a: Tres', 'Tres, L50', '100/100']])
    assert h.mons['p2: Dos'].game_switch_outs == 1 and h.mons['p2: Uno'].game_switch_outs == 0


def test_habitos_en_el_bloque_y_partes_en_blanco(monkeypatch):
    b = _block(_full())
    assert np.allclose(b[T.OFF_HAB:T.OFF_HAB_MON], [0.4, 0.4, 0.25, 0.125, 0.5, 0.25])
    assert np.allclose(b[T.OFF_HAB_MON:T.OFF_HAB_MON + 6], [0.8, 0.5, 0, 0.2, 0, 1 / 3])
    assert not _block(_asym())[T.OFF_HAB:].any()                           # turno 1: sin datos
    monkeypatch.setenv('RL_TACTIC_BLANK', 'habitos,cambio')
    c = _block(_full())
    assert not c[:T.OFF_SPEED].any() and not c[T.OFF_HAB:].any()
    assert np.array_equal(c[T.OFF_SPEED:T.OFF_HAB], b[T.OFF_SPEED:T.OFF_HAB])
    monkeypatch.setenv('RL_TACTIC_BLANK', 'otra')
    with pytest.raises(ValueError, match='partes desconocidas'):
        _block(_full())


def test_coste():
    s = _full()
    o = build_observation(s)
    a, b = obs_layout()['pairs']
    t = time.perf_counter()
    for _ in range(20):
        T.tactic_block(s, list(s.our.active) + list(s.our.reserve[:2]), list(s.foe.active) + list(s.foe.reserve), o[a:b])
    assert (time.perf_counter() - t) / 20 < 0.02


torch = pytest.importorskip('torch')


def _agent(**kw):
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    torch.manual_seed(0)
    return PPOAgent(PPOConfig(device='cpu', **kw))


F_CFG = dict(series_memory=True, obs_field_turns=True, combat_vocab='md2', obs_mega_live=True)


def test_arranque_en_caliente_juega_igual(tmp_path):
    src = _agent(**F_CFG)
    p = src.save(tmp_path / 'f.pt')
    dst = _agent(**F_CFG, obs_tactic=True)
    info = dst.init_from_previous(p)
    assert any('fc1.weight' in x for x in info['ampliados']) and dst.obs_dim == src.obs_dim + TACTIC_DIM
    x = torch.rand(8, dst.obs_dim)
    x[:, -NAMES_DIM:] = 0
    cut = dst.obs_dim - NAMES_DIM
    y = torch.cat([x[:, :cut - TACTIC_DIM], x[:, cut:]], 1)
    a1 = torch.zeros(8, dtype=torch.long)
    with torch.no_grad():
        for u, v in zip(dst.net(x, a1=a1), src.net(y, a1=a1)):
            assert torch.allclose(u, v, atol=1e-5)


def test_config_ida_y_vuelta_y_checkpoints_anteriores(tmp_path):
    p = _agent(obs_tactic=True).save(tmp_path / 't.pt')
    b = _agent()
    b.load(p)
    assert b.cfg.obs_tactic and b.obs_dim == OBS_DIM + TACTIC_DIM
    q = _agent().save(tmp_path / 'o.pt')
    st = torch.load(q, map_location='cpu', weights_only=False)
    st['config'].pop('obs_tactic')
    torch.save(st, q)
    c = _agent(obs_tactic=True)
    c.load(q)
    assert not c.cfg.obs_tactic and c.obs_dim == OBS_DIM


def test_ancla_sin_el_bloque(tmp_path):
    ref = _agent(**F_CFG).save(tmp_path / 'bc.pt')
    f = _agent(**F_CFG, obs_tactic=True)
    f.init_from_previous(ref)
    f.set_anchor(ref, 0.1, 0.0, 100)
    keep = f._anchor['keep'].tolist()
    cut = f.obs_dim - NAMES_DIM
    assert keep == list(range(cut - TACTIC_DIM)) + list(range(cut, f.obs_dim))
    other = _agent(**F_CFG, obs_tactic=True).save(tmp_path / 'tac.pt')
    with pytest.raises(ValueError, match='otra obs'):
        _agent(**F_CFG).set_anchor(other, 0.1, 0.0, 100)


def test_entrenador_control_con_y_sin_el_bloque(tmp_path):
    from showdown.rl.qd_ppo.train2 import run_training
    q = str(_agent().save(tmp_path / 'base.pt'))
    c = run_training(seed=0, smoke=True, control=True, checkpoint_dir=tmp_path / 'tac', init_checkpoint=q, mega_live=True,
                     tactic=True, reset_optim=True)
    st = torch.load(tmp_path / 'tac' / 'final.pt', map_location='cpu', weights_only=False)
    assert c['obs_tactic'] and c['obs_mega_live'] and st['config']['obs_tactic'] is True and c['global_steps'] > 0
    r = run_training(seed=0, smoke=True, control=True, checkpoint_dir=tmp_path / 'ctl', init_checkpoint=q, reset_optim=True)
    assert r['obs_tactic'] is False


def test_conjuntos_de_datos_anteriores_siguen_valiendo(tmp_path, monkeypatch):
    monkeypatch.setenv('RL_OBS_ABILITIES', '1')                            # el valor por defecto de la red
    from showdown.human_bc import obs_flags as O
    from showdown.rl.ppo.agent import PPOConfig
    O.write(tmp_path)
    f = next(tmp_path.glob('*.json'))
    d = json.loads(f.read_text(encoding='utf-8'))
    d.pop('obs_tactic')                                                    # guardado antes de §4.69
    f.write_text(json.dumps(d), encoding='utf-8')
    O.check(tmp_path, PPOConfig(device='cpu'))
    with pytest.raises(ValueError):
        O.check(tmp_path, PPOConfig(device='cpu', obs_tactic=True))


def test_informe(tmp_path):
    from showdown.rl import f_bc_report as F
    from showdown.rl.qd_ppo import ijk_corte_report as R
    for s in F.SEEDS:
        d = tmp_path / f's{s}' / 'diag'
        d.mkdir(parents=True)
        for arm in ('ctl', 'tac'):
            def w(name, foes, arm=arm, d=d):
                p = [{'rival': f, 'g': i, 'res': 'win' if i % 2 or (arm == 'tac' and i % 8 < 2) else 'loss'}
                     for f in foes for i in range(80)]
                (d / f'{name}.json').write_text(json.dumps({'partidas': p, 'por_rival': {f: {'cambio_voluntario': 8} for f in foes}}))
            for c in R.CLASSES:
                w(f'n2amd_{arm}_{R.slug(c)}', R.UNSEEN)
                w(f'n2a_{arm}_{R.slug(c)}', R.UNSEEN)
            w(f'n2b_{arm}', R.NI_FOES)
            w(f'h2h_{arm}', ('liga_fija',))
    md, data = F.build(tmp_path, 'tac')
    assert data['adopta'] and 'R-OB1' in md and 'el bloque táctico' in md and data['contra_F_de_partida']['tac'] == (150, 240)


def test_de_la_batalla_de_showdown_a_la_observacion():
    from showdown.rl.pe_adapter import snapshot_from_battle
    from tests.test_rl_pe_adapter import _fake_battle
    b = _fake_battle()
    b.battle_tag = 'tactico-1'
    b._replay_data = [m.split('|') for m in """|switch|p2a: Landorus|Landorus, L50|100/100
|switch|p2b: Amoonguss|Amoonguss, L50|100/100
|turn|1
|move|p2a: Landorus|Protect|p2a: Landorus
|turn|2
|move|p2a: Landorus|Tackle|p1a: Incineroar
|turn|3""".split('\n')]
    b.opponent_team = {'p2: Landorus': b.opponent_active_pokemon[0], 'p2: Amoonguss': b.opponent_active_pokemon[1]}
    s = snapshot_from_battle(b)
    assert s.foe_habits == {'turns': 2.0, 'actions': 2.0, 'protect': 1.0}
    assert (s.foe.active[0].game_moves, s.foe.active[0].game_protects, s.foe.active[1].game_moves) == (2, 1, 0)
    blk = _block(s)
    assert np.allclose(blk[T.OFF_HAB:T.OFF_HAB + 3], [0.2, 0.1, 0.5]) and np.allclose(blk[T.OFF_HAB_MON:][:2], [0.4, 0.5])
