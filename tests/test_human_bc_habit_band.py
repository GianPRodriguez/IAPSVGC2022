"""Banda de hábitos del BC: la de §4.26 por defecto y la de la escalera (P25–P75 por jugador, §4.30)."""
import json

import pytest

from showdown.human_bc import habit_band as H


@pytest.fixture(autouse=True)
def _sin_banda(monkeypatch):
    monkeypatch.delenv('HUMAN_BC_HABIT_BAND', raising=False)


def test_banda_por_defecto_y_desde_archivo(tmp_path, monkeypatch):
    assert H.band()['protect'] == (6.0, 14.0) and H.in_band(10, 5) and not H.in_band(15, 5)
    f = tmp_path / 'b.json'
    f.write_text(json.dumps({'protect': [11, 19], 'cambios': [8, 15], 'fuente': 'escalera'}), encoding='utf-8')
    monkeypatch.setenv('HUMAN_BC_HABIT_BAND', str(f))
    assert H.band() == {'protect': (11, 19), 'cambios': (8, 15), 'fuente': 'escalera'}
    assert H.in_band(15, 9.5) and not H.in_band(10, 9.5)


def test_cuantiles_por_jugador():
    assert H.quantile([1, 2, 3, 4, 5], 0.25) == 2.0 and H.quantile([0, 10], 0.75) == 7.5
    counts = {f'j{i}': {'acciones': 100, 'protect': 10 + i, 'cambio_voluntario': i} for i in range(5)}
    counts['poco'] = {'acciones': 20, 'protect': 20, 'cambio_voluntario': 20}  # < 100 acciones: fuera de la banda
    r = H.per_player(counts)
    assert r['jugadores'] == 5 and r['jugadores_total'] == 6
    assert r['protect'] == [11.0, 13.0] and r['cambios'] == [1.0, 3.0] and r['mediana']['protect'] == 12.0
    assert r['agregado']['acciones'] == 520


def test_contador_de_la_escalera(tmp_path):
    import gzip
    log = '\n'.join(['|switch|p1a: A|A, L50|100/100', '|switch|p2a: B|B, L50|100/100', '|turn|1',
                     '|move|p1a: A|Protect|p1a', '|move|p2a: B|Tackle|p1a', '|turn|2',
                     '|switch|p1a: C|C, L50|100/100', '|move|p2a: B|Protect|p2a'])
    d = tmp_path / 'bo1'
    d.mkdir()
    with gzip.open(d / 'replays.jsonl.gz', 'wt', encoding='utf-8') as fh:
        fh.write(json.dumps({'id': 'x', 'log': log, 'jugadores': {'p1': 'u1', 'p2': 'u2'}}) + '\n')
    c = H.ladder_counts([d], None)
    assert c['u1'] == {'acciones': 2, 'protect': 1, 'cambio_voluntario': 1}
    assert c['u2'] == {'acciones': 2, 'protect': 1, 'cambio_voluntario': 0}
