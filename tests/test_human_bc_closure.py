"""Tablero de cierre del baseline 5: todos los indicadores y el veredicto."""
from showdown.human_bc import closure_report as C

BC = {'test': {'top1': 0.488, 'azar': 0.226, 'nll': 1.322,
               'clase=clima': {'n': 900, 'top1': 0.45}, 'clase=trick_room': {'n': 800, 'top1': 0.44},
               'clase=terreno': {'n': 100, 'top1': 0.10}},   # < 300 slots: no aplica
      'test_ppo_v4': {'nll': 3.074}}


def _fb(ok=True):
    return {'integridad': {'decisiones': 17000, 'excepciones': 0, 'ok': True},
            'banda_habitos': {'protect': [11.31, 16.69], 'cambios': [10.17, 16.49], 'fuente': 'escalera'},
            'habitos': {'ppo': {'protect': 14.0, 'cambio_voluntario': 12.0, 'banda': True},
                        'ddqn': {'protect': 13.0, 'cambio_voluntario': 11.0 if ok else 8.0, 'banda': ok}},
            'planes': {c: {'bc': 90.0, 'l4': 50.0, 'n': 402, 'ok': True} for c in ('clima', 'trick_room', 'tailwind')},
            'h_bc1': {c: {'wr_bc': 60.0, 'wr_l4': 75.0, 'p': 0.001, 'confirma': True} for c in ('clima', 'trick_room')}}


def test_todo_cumple_se_puede_cerrar():
    txt, res = C.build(BC, None, _fb(), {'cobertura': 0.95, 'forma': 'top-p 0,9'}, 'variante x')
    assert res['cerrar'] and res['cumplen'] == res['total'] == 13
    assert 'se puede cerrar el baseline 5' in txt and 'terreno' not in txt and 'variante x' in txt


def test_un_fallo_lo_impide_y_se_lista():
    txt, res = C.build(BC, None, _fb(ok=False))
    assert not res['cerrar'] and res['cumplen'] == res['total'] - 1
    assert 'todavía no se puede cerrar' in txt and '- 4. Hábitos frente a DDQN v3' in txt


def test_sin_datos_no_cuenta_como_cumple_y_copia_rescata_clase():
    bc = {'test': {**BC['test'], 'clase=clima': {'n': 900, 'top1': 0.30}}, 'test_ppo_v4': BC['test_ppo_v4']}
    txt, res = C.build(bc, {'copias': {'clima': {'top1_copia': 0.42, 'cumple': True}}}, None)
    a3 = [r for r in res['indicadores'] if r['indicador'] == 'A3. Clase clima (top-1)'][0]
    assert a3['cumple'] is True and 'copia 42.0 %' in a3['valor']
    assert not res['cerrar'] and 'sin datos' in txt
