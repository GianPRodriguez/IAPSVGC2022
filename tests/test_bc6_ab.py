"""§4.38: medidas de B desde el log de Showdown y reglas A / B con datos sintéticos."""
import json

import pytest

from showdown.human_bc import bc6_ab as AB

SUN = [
    ['', 'switch', 'p2a: Torky', 'Torkoal, L50', '100/100'],
    ['', 'switch', 'p2b: Venusaur', 'Venusaur, L50', '100/100'],
    ['', 'switch', 'p1a: Garchomp', 'Garchomp, L50', '180/180'],
    ['', '-weather', 'SunnyDay', '[from] ability: Drought', '[of] p2a: Torky'],
    ['', 'turn', '1'],
    ['', 'move', 'p1a: Garchomp', 'Rock Slide', 'p2a: Torky'],
    ['', '-damage', 'p2a: Torky', '40/100'],
    ['', 'move', 'p1b: Incineroar', 'Protect', 'p1b: Incineroar'],
    ['', '-weather', 'SunnyDay', '[upkeep]'],
    ['', 'turn', '2'],
    ['', 'move', 'p1a: Garchomp', 'Dragon Claw', 'p2b: Venusaur'],
    ['', '-damage', 'p2b: Venusaur', '70/100'],
    ['', '-damage', 'p2b: Venusaur', '60/100', '[from] Sandstorm'],
    ['', 'move', 'p2b: Venusaur', 'Sludge Bomb', 'p1a: Garchomp'],
    ['', 'faint', 'p2a: Torky'],
    ['', '-weather', 'none'],
    ['', 'turn', '3'],
    ['', 'move', 'p1a: Garchomp', 'Earthquake', 'p2b: Venusaur', '[spread] p2b'],
]


def test_game_metrics_from_log():
    m = AB.game_metrics({'msgs': SUN, 'rol': 'p1'}, 'clima', {'torkoal'})
    assert m['ataques_temprano'] == 2 and m['ataques_temprano_al_que_pone'] == 1
    assert m['dano_al_que_pone'] == pytest.approx(60.0)
    assert m['dano_a_los_demas'] == pytest.approx(30.0)  # el daño residual no cuenta
    assert m['acciones_plan_activo'] == 3 and m['protect_plan_activo'] == 1  # turnos 1 y 2 con sol
    assert m['turnos_plan_activo'] == 2 and m['turnos'] == 3
    assert m['ko_temprano'] == 1


def test_log_setters_and_plan_fields():
    assert AB._log_setters({'msgs': SUN, 'rol': 'p1'}, 'clima') == {'torky'}
    assert 'sunnyday' in AB.plan_fields('clima') and AB.plan_fields('trick_room') == {'trickroom'}


def _write_replays(path, recs):
    path.write_text('\n'.join(json.dumps(r) for r in recs), encoding='utf-8')


def test_hyp_b_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(AB, 'sheet_setters', lambda team, cls: {'torkoal'})
    rep = tmp_path / 'replays'
    rep.mkdir()
    # BC6v21: el segundo ataque también va al que pone el clima (y no daña a Venusaur)
    alt_msgs = []
    for m in SUN:
        if m[1] == 'move' and 'Dragon Claw' in m:
            alt_msgs.append(['', 'move', 'p1a: Garchomp', 'Dragon Claw', 'p2a: Torky'])
        elif m[1] == '-damage' and m[3] == '70/100':
            alt_msgs.append(['', '-damage', 'p2a: Torky', '10/100'])
        else:
            alt_msgs.append(m)
    for s in AB.SEEDS:
        for c in AB.CLASSES:
            base = [{'rival': 'mcts_h', 'g': g, 'res': 'win', 'rol': 'p1', 'equipo': 't', 'msgs': SUN}
                    for g in range(30)]
            alt = [dict(r, res='loss' if r['g'] % 2 else 'win', msgs=alt_msgs if r['g'] % 2 else SUN) for r in base]
            _write_replays(rep / f'replays_ppo_BC5_s{s}_{c}.jsonl', base)
            _write_replays(rep / f'replays_ppo_BC6v21_s{s}_{c}.jsonl', alt)
    r = AB.hyp_b(tmp_path)
    assert r['clima']['B1']['diff'] == pytest.approx(0.25) and r['clima']['B1']['lo'] > 0
    assert r['clima']['B2']['diff'] == pytest.approx(-15.0) and r['clima']['B2']['hi'] < 0
    assert r['confirmada'] and not r['especifica_de_clima']  # las tres clases iguales en el sintético


def _diag(path, games):
    path.write_text(json.dumps({'partidas': games}), encoding='utf-8')


def test_hyp_a_rule(tmp_path):
    diag = tmp_path / 'diag'
    diag.mkdir()
    for s in AB.SEEDS:
        for c in AB.CLASSES:
            un = [{'rival': f, 'g': g, 'res': 'win', 'formacion': '1234'} for f in AB.UNSEEN for g in range(60)]
            un6 = [dict(x, res='loss' if x['g'] % 4 == 0 else 'win', formacion='5612') for x in un]
            l4 = [{'rival': AB.L4, 'g': g, 'res': 'loss' if g % 4 == 0 else 'win'} for g in range(30)]
            l46 = [dict(x, res='win') for x in l4]
            _diag(diag / f'n2a_ppo_BC6v21_s{s}_{c}.json', un)
            _diag(diag / f'n2a_ppo_BC6_s{s}_{c}.json', un6)
            _diag(diag / f'desc_ppo_BC6v21_s{s}_{c}.json', l4)
            _diag(diag / f'desc_ppo_BC6_s{s}_{c}.json', l46 + [{'rival': 'human_bc', 'g': 0, 'res': 'loss'}])
    r = AB.hyp_a(tmp_path)
    assert r['no_vistos']['diff'] == pytest.approx(-25.0) and r['no_vistos']['hi'] < 0
    assert r['nivel_4']['diff'] == pytest.approx(100 * 8 / 30) and r['nivel_4']['n'] == 270
    assert r['interaccion']['lo'] > 0 and r['confirmada']
    assert r['clima_misma_formacion'] == pytest.approx(0.0)
    txt, _ = AB.build(tmp_path)
    assert 'A se confirma:** sí' in txt


def test_sheet_setters_by_team_key():
    from showdown.inference_sim.team_factory import active_teams
    from showdown.inference_sim.team_split import team_key
    from showdown.rl.foe_pool import _plan_class
    t = next((x for x in active_teams('eval') if _plan_class(x) == 'trick_room'), None)
    if t is None:
        pytest.skip('sin equipos de trick room en eval')
    got = AB.sheet_setters(team_key(t), 'trick_room')
    assert got and all(isinstance(s, str) for s in got)
