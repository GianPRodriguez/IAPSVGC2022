"""Tablero de cierre del baseline 5 (BC): todos los indicadores y el veredicto (protocolo §4.26 / §4.30 / §4.31).

Pedido por el usuario (04-12-2026): un desglose completo de indicadores; si todos tienen ✅, el tablero lo dice y la
línea del BC se puede cerrar.

Indicadores:
- **Fase A** (fuera de línea, jugadores no vistos; ``elegido/bc_result.json`` y ``clases_result.json``):
  A1 top-1 ≥ 2 × azar; A2 NLL < PPO v4; A3 ninguna clase con ≥ 300 slots por debajo de 0,8 × top-1 global (o su copia
  cumple).
- **Imitación conservada** (§4.31, solo si la variante cambia cómo elige; ``--imitacion`` JSON con ``cobertura``):
  la forma de elegir conserva al menos ``COVERAGE_MIN`` de las acciones humanas de prueba.
- **Fase B** (en vivo; ``fase_b_result.json``): integridad; criterio 4 (hábitos frente a PPO v4 y DDQN v3, banda
  vigente); criterio 5 (plan clima / trick room / tailwind ≥ nivel 4); criterio 6 (H-BC1 en clima y trick room) y 6b
  (§4.32: H-BC1 de DDQN v3 en clima / trick room y de PPO v4 en tailwind). Con eso se completa el **nivel 1**.
- **Nivel 2** (§4.32; ``--nivel2`` JSON): PPO y DDQN entrenados con el BC en la mezcla frente al control. Sin ese JSON
  sus 7 indicadores salen sin datos y el tablero no puede decir que se cierra.

    python -m showdown.human_bc.closure_report --runs ~/iapsvgc_runs/human_bc --fase-b ~/iapsvgc_runs/human_bc/fase_b_v5 \
        [--imitacion DIR/imitacion.json] [--etiqueta "variante ..."]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MIN_SLOTS = 300
CLASS_RATIO = 0.8
RANDOM_FACTOR = 2.0
COVERAGE_MIN = 0.90
CLASSES = ('sin plan', 'clima', 'trick_room', 'tailwind', 'terreno')

Row = Tuple[str, str, str, str, Optional[bool]]  # (grupo, indicador, valor, umbral, cumple; None = sin datos)


def _pct(x: float) -> str:
    return f'{100 * x:.1f} %'


def phase_a(bc: Optional[dict], classes: Optional[dict]) -> List[Row]:
    if not bc:
        return [('Fase A', 'resultado del BC elegido', 'sin datos', '—', None)]
    t = bc['test']
    rows: List[Row] = [
        ('Fase A', 'A1. Imita mejor que el azar (top-1 en prueba)', f"{_pct(t['top1'])} (azar {_pct(t['azar'])})",
         f'≥ {RANDOM_FACTOR:g} × azar', t['top1'] >= RANDOM_FACTOR * t['azar'])]
    ref = bc.get('test_ppo_v4')
    rows.append(('Fase A', 'A2. Imita mejor que PPO v4 (NLL en prueba)',
                 f"{t['nll']:.3f}" + (f" (PPO v4 {ref['nll']:.3f})" if ref else ''), '< PPO v4',
                 (t['nll'] < ref['nll']) if ref else None))
    thr = CLASS_RATIO * t['top1']
    copies = (classes or {}).get('copias') or {}
    for c in CLASSES:
        g = t.get(f'clase={c}')
        if not g or g['n'] < MIN_SLOTS:
            continue
        ok = g['top1'] >= thr
        val = _pct(g['top1'])
        if not ok and c in copies:
            ok = bool(copies[c].get('cumple'))
            val += f" (copia {_pct(copies[c]['top1_copia'])})"
        rows.append(('Fase A', f'A3. Clase {c} (top-1)', val, f'≥ {_pct(thr)}', ok))
    return rows


NLL_MAX = 1.372  # §4.32: si cambia la red, la NLL de prueba no empeora más de 0,05 frente al BC elegido (1,322)


def imitation(imit: Optional[dict]) -> List[Row]:
    if not imit:
        return []
    rows: List[Row] = []
    if imit.get('cobertura') is not None:
        cov = float(imit['cobertura'])
        rows.append(('Imitación', f"Cobertura de las acciones humanas ({imit.get('forma', 'forma de elegir')})",
                     _pct(cov), f'≥ {_pct(COVERAGE_MIN)}', cov >= COVERAGE_MIN))
    if imit.get('nll_prueba') is not None:
        nll = float(imit['nll_prueba'])
        rows.append(('Imitación', f"NLL de prueba del modelo nuevo ({imit.get('modelo', 'modelo')})", f'{nll:.3f}',
                     f'≤ {NLL_MAX:.3f}', nll <= NLL_MAX))
    return rows


def phase_b(fb: Optional[dict]) -> List[Row]:
    if not fb:
        return [('Fase B', 'resultado de la fase B', 'sin datos', '—', None)]
    rows: List[Row] = []
    g = fb.get('integridad') or {}
    rows.append(('Fase B', 'Integridad (excepciones del BC)', f"{g.get('excepciones', '—')} de {g.get('decisiones', '—')}",
                 '≤ 1 %', g.get('ok')))
    hb = fb.get('banda_habitos') or {'protect': [6, 14], 'cambios': [3, 9], 'fuente': '§4.26'}
    band = f"Protect {hb['protect'][0]:g}–{hb['protect'][1]:g} %, cambios {hb['cambios'][0]:g}–{hb['cambios'][1]:g} %"
    for fam, name in (('ppo', 'PPO v4'), ('ddqn', 'DDQN v3')):
        h = (fb.get('habitos') or {}).get(fam)
        rows.append(('Fase B', f'4. Hábitos frente a {name} (Protect / cambios)',
                     f"{h['protect']:.1f} / {h['cambio_voluntario']:.1f} %" if h else 'sin datos', band,
                     h.get('banda') if h else None))
    for c in ('clima', 'trick_room', 'tailwind'):
        p = (fb.get('planes') or {}).get(c)
        rows.append(('Fase B', f'5. Activa el plan: {c}', f"{p['bc']:.1f} %" if p else 'sin datos',
                     f"≥ nivel 4 ({p['l4']:.1f} %)" if p else '≥ nivel 4', p.get('ok') if p else None))
    for c in ('clima', 'trick_room'):
        m = (fb.get('h_bc1') or {}).get(c)
        rows.append(('Fase B', f'6. H-BC1 {c}: PPO v4 gana al BC / al nivel 4',
                     f"{m['wr_bc']:.1f} / {m['wr_l4']:.1f} % (p = {m['p']:.4f})" if m else 'sin datos',
                     'menos contra el BC, p < 0,05', m.get('confirma') if m else None))
    # Nivel 1 ampliado (§4.32): el rival tiene que ser difícil para las dos familias y en tailwind.
    for key, name in (('ddqn:clima', 'DDQN v3 clima'), ('ddqn:trick_room', 'DDQN v3 trick_room'),
                      ('ppo:tailwind', 'PPO v4 tailwind')):
        m = (fb.get('h_bc1_amp') or {}).get(key)
        rows.append(('Fase B', f'6b. H-BC1 {name}: gana al BC / al nivel 4',
                     f"{m['wr_bc']:.1f} / {m['wr_l4']:.1f} % (p = {m['p']:.4f})" if m else 'sin datos',
                     'menos contra el BC, p < 0,05', m.get('confirma') if m else None))
    return rows


# Nivel 2 (§4.32): el objetivo. PPO / DDQN entrenados con el BC en la mezcla frente al control sin él.
LEVEL2 = (
    ('N2a', 'PPO: mejora contra arquetipos (rivales no vistos al entrenar)', 'brazo BC > control, p < 0,05'),
    ('N2a', 'DDQN: mejora contra arquetipos (rivales no vistos al entrenar)', 'brazo BC > control, p < 0,05'),
    ('N2b', 'PPO: sin retroceso general (3 heurísticas + nivel 3)', 'no inferior, margen −1,5 pts'),
    ('N2b', 'DDQN: sin retroceso general (3 heurísticas + nivel 3)', 'no inferior, margen −1,5 pts'),
    ('N2c', 'PPO: series BO3 contra arquetipos', 'brazo BC ≥ control (cota inferior > −1,5 pts)'),
    ('N2c', 'DDQN: series BO3 contra arquetipos', 'brazo BC ≥ control (cota inferior > −1,5 pts)'),
    ('N2d', 'Contra personas con arquetipos en la web (BO3)', '≥ 20 series y más series ganadas que el agente anterior'),
)


def level2(n2: Optional[dict]) -> List[Row]:
    got = {r['indicador']: r for r in (n2 or {}).get('indicadores') or []}
    rows: List[Row] = []
    for _id, ind, thr in LEVEL2:
        r = got.get(ind)
        rows.append(('Nivel 2', ind, r['valor'] if r else 'sin datos', thr, r.get('cumple') if r else None))
    return rows


def build(bc: Optional[dict], classes: Optional[dict], fb: Optional[dict], imit: Optional[dict] = None,
          label: str = '', n2: Optional[dict] = None, with_level2: bool = True) -> Tuple[str, dict]:
    rows = phase_a(bc, classes) + imitation(imit) + phase_b(fb) + (level2(n2) if with_level2 else [])
    mark = {True: '✅', False: '❌', None: '⚪ sin datos'}
    L = ['# Tablero de cierre del baseline 5 (BC)' + (f' — {label}' if label else ''), '',
         '| Grupo | Indicador | Valor | Umbral | Cumple |', '|---|---|---|---|---|']
    for grp, ind, val, thr, ok in rows:
        L.append(f'| {grp} | {ind} | {val} | {thr} | {mark[ok]} |')
    fails = [ind for _g, ind, _v, _t, ok in rows if ok is not True]
    n_ok = sum(1 for r in rows if r[4] is True)
    lvl1 = [r for r in rows if r[0] != 'Nivel 2']
    ok1 = all(r[4] is True for r in lvl1)
    L += ['', f"Nivel 1 (rival válido): {sum(1 for r in lvl1 if r[4] is True)} de {len(lvl1)} "
              f"{'✅' if ok1 else '❌'}."]
    if with_level2:
        lvl2 = [r for r in rows if r[0] == 'Nivel 2']
        L.append(f"Nivel 2 (objetivo: PPO / DDQN dejan de perder contra arquetipos): "
                 f"{sum(1 for r in lvl2 if r[4] is True)} de {len(lvl2)} {'✅' if all(r[4] is True for r in lvl2) else '❌'}.")
    L.append('')
    if not fails:
        L.append(f'**✅ Los {len(rows)} indicadores cumplen: se puede cerrar el baseline 5 (BC).**')
    else:
        L.append(f'**❌ Cumplen {n_ok} de {len(rows)} indicadores: todavía no se puede cerrar el baseline 5.** Falta:')
        L += [f'- {f}' for f in fails]
    res = {'indicadores': [{'grupo': g, 'indicador': i, 'valor': v, 'umbral': t, 'cumple': ok}
                           for g, i, v, t, ok in rows],
           'cumplen': n_ok, 'total': len(rows), 'nivel_1': ok1, 'cerrar': not fails}
    return '\n'.join(L) + '\n', res


def _load(p: Optional[Path]) -> Optional[dict]:
    if p is None or not p.is_file():
        return None
    return json.loads(p.read_text(encoding='utf-8'))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', type=Path, required=True, help='carpeta del BC (elegido/, clases_result.json)')
    ap.add_argument('--fase-b', type=Path, required=True, help='carpeta con fase_b_result.json')
    ap.add_argument('--imitacion', type=Path, default=None)
    ap.add_argument('--etiqueta', default='')
    ap.add_argument('--nivel2', type=Path, default=None, help='JSON del nivel 2 (entrenamiento con el BC)')
    ap.add_argument('--out', type=Path, default=None, help='carpeta del tablero (por defecto, la de --fase-b)')
    ap.add_argument('--bc-result', type=Path, default=None,
                    help='bc_result.json del modelo evaluado (paso 3, §4.32); por defecto RUNS/elegido/bc_result.json')
    a = ap.parse_args(argv)
    runs = a.runs.expanduser()
    txt, res = build(_load(a.bc_result.expanduser() if a.bc_result else runs / 'elegido' / 'bc_result.json'), _load(runs / 'clases_result.json'),
                     _load(a.fase_b.expanduser() / 'fase_b_result.json'), _load(a.imitacion), a.etiqueta,
                     _load(a.nivel2))
    out = (a.out or a.fase_b).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tablero_cierre.md').write_text(txt, encoding='utf-8')
    (out / 'tablero_cierre.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
