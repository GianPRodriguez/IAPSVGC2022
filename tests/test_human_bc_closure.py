"""Tablero de cierre del baseline 5: todos los indicadores (nivel 1 + nivel 2, §4.32) y el veredicto."""
from showdown.human_bc import closure_report as C

BC = {'test': {'top1': 0.488, 'azar': 0.226, 'nll': 1.322,
               'clase=clima': {'n': 900, 'top1': 0.45}, 'clase=trick_room': {'n': 800, 'top1': 0.44},
               'clase=terreno': {'n': 100, 'top1': 0.10}},   # < 300 slots: no aplica
      'test_ppo_v4': {'nll': 3.074}}
M = {'wr_bc': 60.0, 'wr_l4': 75.0, 'p': 0.001, 'confirma': True}


def _fb(ok=True, amp=True):
    d = {'integridad': {'decisiones': 17000, 'excepciones': 0, 'ok': True},
         'banda_habitos': {'protect': [11.31, 16.69], 'cambios': [10.17, 16.49], 'fuente': 'escalera'},
         'habitos': {'ppo': {'protect': 14.0, 'cambio_voluntario': 12.0, 'banda': True},
                     'ddqn': {'protect': 13.0, 'cambio_voluntario': 11.0 if ok else 8.0, 'banda': ok}},
         'planes': {c: {'bc': 90.0, 'l4': 50.0, 'n': 402, 'ok': True} for c in ('clima', 'trick_room', 'tailwind')},
         'h_bc1': {c: dict(M) for c in ('clima', 'trick_room')}}
    if amp:
        d['h_bc1_amp'] = {k: dict(M) for k in ('ddqn:clima', 'ddqn:trick_room', 'ppo:tailwind')}
    return d


N2 = {'indicadores': [{'indicador': ind, 'valor': 'x', 'cumple': True} for _i, ind, _t in C.LEVEL2]}


def test_todo_cumple_se_puede_cerrar():
    txt, res = C.build(BC, None, _fb(), {'cobertura': 0.95, 'forma': 'top-p 0,95'}, 'variante x', N2)
    # Fase A 4 (A1, A2, A3 clima, A3 TR) + imitación 1 + fase B 8 + 6b 3 + nivel 2 7 = 23
    assert res['cerrar'] and res['nivel_1'] and res['cumplen'] == res['total'] == 23
    assert 'se puede cerrar el baseline 5' in txt and 'terreno' not in txt and 'variante x' in txt
    assert 'Nivel 1 (rival válido): 16 de 16 ✅' in txt and 'Nivel 2 (objetivo' in txt and '7 de 7 ✅' in txt


def test_nivel_1_completo_sin_nivel_2_no_cierra():
    txt, res = C.build(BC, None, _fb(), None)
    assert res['nivel_1'] and not res['cerrar'] and res['total'] == 22
    assert sum(1 for r in res['indicadores'] if r['grupo'] == 'Nivel 2' and r['cumple'] is None) == 7
    assert 'todavía no se puede cerrar' in txt and '- PPO: mejora contra arquetipos' in txt


def test_un_fallo_y_6b_sin_datos():
    txt, res = C.build(BC, None, _fb(ok=False, amp=False), None, with_level2=False)
    assert not res['cerrar'] and not res['nivel_1'] and res['total'] == 15
    assert res['cumplen'] == 11   # falla hábitos DDQN y 6b × 3 sin datos
    assert '- 4. Hábitos frente a DDQN v3' in txt and '- 6b. H-BC1 DDQN v3 clima' in txt


def test_copia_rescata_clase():
    bc = {'test': {**BC['test'], 'clase=clima': {'n': 900, 'top1': 0.30}}, 'test_ppo_v4': BC['test_ppo_v4']}
    _txt, res = C.build(bc, {'copias': {'clima': {'top1_copia': 0.42, 'cumple': True}}}, None)
    a3 = [r for r in res['indicadores'] if r['indicador'] == 'A3. Clase clima (top-1)'][0]
    assert a3['cumple'] is True and 'copia 42.0 %' in a3['valor']
