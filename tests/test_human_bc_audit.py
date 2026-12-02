"""Auditoría de repeticiones humanas (docs/human_bc_spec.md §2.1)."""
import gzip
import json

from showdown.human_bc import audit as A

SHOW = ('|showteam|p1|Salamence||Salamencite|Intimidate|Protect,Tailwind,DracoMeteor,HyperVoice|Modest||M|||50|]'
        'Nick|Incineroar|SitrusBerry|Intimidate|FakeOut,PartingShot,FlareBlitz,Taunt|Careful||M|||50|')
LOG = '\n'.join(['|player|p1|anon_a||1400', SHOW, SHOW.replace('|p1|', '|p2|'), '|start',
                 '|switch|p1a: Salamence|Salamence, L50, M|100/100', '|switch|p1b: Nick|Incineroar, L50, M|100/100',
                 '|switch|p2a: Salamence|Salamence, L50, M|100/100', '|turn|1',
                 '|switch|p2a: Incineroar|Incineroar, L50, M|100/100', '|turn|2', '|turn|3', '|win|anon_a'])


def test_parse_showteam_y_apodo():
    side, mons = A.parse_showteam(SHOW)
    assert side == 'p1' and len(mons) == 2
    assert mons[0]['species'] == 'Salamence' and mons[0]['item'] == 'Salamencite'
    assert mons[1]['species'] == 'Incineroar' and mons[1]['name'] == 'Nick'
    assert mons[0]['moves'] == ['Protect', 'Tailwind', 'DracoMeteor', 'HyperVoice']


def test_llevados_y_aperturas():
    bl = A.brought_and_leads(LOG)
    assert bl['p1'] == (['salamence', 'incineroar'], ['salamence', 'incineroar'])
    assert bl['p2'] == (['salamence', 'incineroar'], ['salamence'])


def test_export_y_firma():
    _s, mons = A.parse_showteam(SHOW)
    ex = A.to_export(mons)
    assert ex.startswith('Salamence @ Salamencite\nAbility: Intimidate\nLevel: 50\nModest Nature\n- Protect')
    assert A.team_sig(mons) == A.team_sig(list(reversed(mons)))


def test_vocabulario_detecta_fuera():
    voc = A.vocab()
    _s, mons = A.parse_showteam(SHOW)
    assert A.oov(mons, voc) == []
    mons[0]['moves'] = ['Protect', 'MovimientoInventado']
    assert ('movimiento', 'MovimientoInventado') in A.oov(mons, voc)


def test_auditoria_extremo_a_extremo(tmp_path):
    d = tmp_path / 'bo3'
    d.mkdir()
    recs = [{'bestof': 3, 'serie': '1', 'partida': g, 'rating_serie': 1400, 'turnos': 3, 'fin': 'normal',
             'jugadores': {'p1': 'anon_a', 'p2': 'anon_b'}, 'log': LOG} for g in (1, 2)]
    with gzip.open(d / 'replays.jsonl.gz', 'wt', encoding='utf-8') as fh:
        for r in recs:
            fh.write(json.dumps(r) + '\n')
        fh.write('{"cortada": ')  # última línea cortada: se ignora
    txt = A.audit([d], tmp_path / 'out', validate=False)
    assert '| BO3 | 2 |' in txt and 'Series: 1; con la partida 1: 100.0 %' in txt
    assert (tmp_path / 'out' / 'audit.md').exists()


def test_auditoria_tolera_archivo_en_escritura(tmp_path):
    d = tmp_path / 'bo1'
    d.mkdir()
    rec = {'turnos': 3, 'fin': 'normal', 'rating': 1600, 'jugadores': {'p1': 'a', 'p2': 'b'}, 'log': LOG}
    with gzip.open(d / 'replays.jsonl.gz', 'wt', encoding='utf-8') as fh:
        for _ in range(50):
            fh.write(json.dumps(rec) + '\n')
    raw = (d / 'replays.jsonl.gz').read_bytes()
    (d / 'replays.jsonl.gz').write_bytes(raw[:-10])
    txt = A.audit([d], tmp_path / 'out', validate=False)
    assert '| BO1 |' in txt


def test_mega_cuenta_como_base():
    log = '\n'.join(['|start', '|switch|p1a: Charizard|Charizard, L50, F|100/100', '|turn|1',
                     '|switch|p1a: Garchomp|Garchomp, L50|100/100', '|turn|2',
                     '|switch|p1a: Charizard|Charizard-Mega-Y, L50, F|50/100', '|turn|3'])
    assert A.brought_and_leads(log)['p1'][0] == ['charizard', 'garchomp']
