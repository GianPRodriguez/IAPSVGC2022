"""Informe de la sonda auxiliar de la fase 3 (protocolo §4.24, H-M1): ¿la red del brazo M usa la memoria de serie?

Lee ``<OUT>/diag/aux_<fam>_M_s<k>.json`` (``policy_diag --series --aux``) y compara el acierto de la cabeza
auxiliar en la **partida 1** con el de las **partidas 2–3**. La memoria solo tiene información desde la partida 2.

La fila clave es **traído, oculto, primera decisión**: si el rival trajo cada Pokémon que todavía no apareció en
combate, en la primera decisión de la partida. Ahí el campo no dice nada; la respuesta solo puede salir de la hoja
abierta (partida 1) o, además, de la memoria (partidas 2–3). La tasa base es la de la clase mayoritaria en el mismo
bucket.

H-M1 (§4.24) se cumple si en las partidas 2–3 el acierto de «traído» supera el 80 % y supera al de la partida 1.
Es descriptivo, no confirmatorio.

    python scripts/analysis/aux_probe_report.py <OUT>     # escribe <OUT>/aux_probe_report.md
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.l3_report import FAMS, SEEDS  # noqa: E402

FOE_NAMES = {'greedy_joint': 'joint', 'greedy_joint_arq3': 'nivel 3', 'greedy_joint_arq4': 'nivel 4'}
ROWS = (('traido_oculto', 'primera', 'Traído, oculto, primera decisión (clave)'),
        ('traido_oculto', 'todas', 'Traído, oculto, todas las decisiones'),
        ('traido', 'todas', 'Traído, todos los bloques, todas las decisiones'),
        ('abrio', 'todas', 'Abrió, todas las decisiones'))
FIELDS = ('n', 'aciertos', 'positivos', 'brier')


def _load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def collect(diag: Path, fam: str, foe: Optional[str] = None) -> Dict[tuple, Dict[str, float]]:
    """{(bucket, momento, tipo): suma de campos} sobre las 3 semillas (todas los rivales si foe es None)."""
    acc: Dict[tuple, Dict[str, float]] = defaultdict(lambda: dict.fromkeys(FIELDS, 0.0))
    for k in SEEDS:
        d = _load(diag / f'aux_{fam}_M_s{k}.json') or {}
        aux = d.get('aux') or {}
        parts = [aux.get('total') or {}] if foe is None else [(aux.get('por_rival') or {}).get(foe) or {}]
        for summ in parts:
            for b, ms in summ.items():
                for m, ks in ms.items():
                    for kind, v in ks.items():
                        for f in FIELDS:
                            acc[(b, m, kind)][f] += float(v.get(f, 0.0))
    return acc


def _cell(d: Optional[Dict[str, float]]) -> str:
    if not d or not d['n']:
        return '—'
    acc = 100 * d['aciertos'] / d['n']
    pos = d['positivos'] / d['n']
    base = 100 * max(pos, 1 - pos)
    return f"{acc:.1f} % (base {base:.1f} %, n={int(d['n'])})"


def _acc(d: Optional[Dict[str, float]]) -> Optional[float]:
    return (100 * d['aciertos'] / d['n']) if d and d['n'] else None


def build(out: Path) -> str:
    diag = out / 'diag'
    L = ['# Sonda auxiliar de la fase 3: ¿el brazo M usa la memoria de serie? (protocolo §4.24, H-M1)', '',
         'Acierto de la cabeza auxiliar (umbral 0,5) en la partida 1 frente a las partidas 2–3 de la serie. La memoria '
         'solo tiene información desde la partida 2. Fila clave: «traído, oculto, primera decisión», donde el campo no '
         'revela nada. Entre paréntesis, la tasa base de la clase mayoritaria y n.', '']
    verdict = []
    for fam in FAMS:
        tot = collect(diag, fam)
        if not tot:
            L += [f'## {fam.upper()}', '', 'Sin datos.', '']
            continue
        L += [f'## {fam.upper()} (3 semillas, todos los rivales)', '',
              '| Medida | Partida 1 | Partidas 2–3 | Δ |', '|---|---|---|---|']
        for kind, m, name in ROWS:
            a, b = tot.get(('1', m, kind)), tot.get(('2-3', m, kind))
            ia, ib = _acc(a), _acc(b)
            delta = '—' if ia is None or ib is None else f'{ib - ia:+.1f} pts'
            L.append(f'| {name} | {_cell(a)} | {_cell(b)} | {delta} |')
        L += ['', '| Rival | Clave: partida 1 | Clave: partidas 2–3 | Δ |', '|---|---|---|---|']
        for foe, nm in FOE_NAMES.items():
            t = collect(diag, fam, foe)
            a, b = t.get(('1', 'primera', 'traido_oculto')), t.get(('2-3', 'primera', 'traido_oculto'))
            ia, ib = _acc(a), _acc(b)
            delta = '—' if ia is None or ib is None else f'{ib - ia:+.1f} pts'
            L.append(f'| {nm} | {_cell(a)} | {_cell(b)} | {delta} |')
        L.append('')
        t1, t23 = _acc(tot.get(('1', 'todas', 'traido'))), _acc(tot.get(('2-3', 'todas', 'traido')))
        k1, k23 = _acc(tot.get(('1', 'primera', 'traido_oculto'))), _acc(tot.get(('2-3', 'primera', 'traido_oculto')))
        ok = t1 is not None and t23 is not None and t23 > 80 and t23 > t1
        verdict.append(f"- **{fam.upper()}:** traído {'—' if t1 is None else f'{t1:.1f}'} % en la partida 1 frente a "
                       f"{'—' if t23 is None else f'{t23:.1f}'} % en las 2–3; clave "
                       f"{'—' if k1 is None else f'{k1:.1f}'} → {'—' if k23 is None else f'{k23:.1f}'} %. "
                       f"H-M1 {'**se cumple**' if ok else 'no se cumple'}.")
    L += ['## Lectura (descriptiva)', ''] + verdict + [
        '', 'Si la fila clave sube de la partida 1 a las 2–3, la red usa la memoria para anticipar qué traerá el rival. '
        'Si no sube, el acierto global del entrenamiento viene de lo que el campo revela dentro de la partida.']
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    txt = build(out)
    (out / 'aux_probe_report.md').write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
