"""Diagnóstico de Trick Room (protocolo §4.28): ¿el BC lo usa cuando puede, como los humanos?

Misma medida para los dos lados (``context_diag.tr_opportunities`` sobre el protocolo crudo):
- **Humanos:** las repeticiones de la escalera (todas las perspectivas humanas), por clase del equipo propio.
- **Rivales en vivo:** archivos de ``policy_diag --context`` (campo ``tr_oportunidades``), lado ``rival``, una
  carpeta por variante (``t0_bc``, ``t10_bc``, ``t0_arq``, ``ref_l4``...).

Métricas, sobre los equipos de la clase trick room:
- **llega al campo:** partidas en que alguna vez tuvo en el campo a quien lo pone, con TR sin activar;
- **lo intenta en la partida:** de esas, las partidas con al menos un intento;
- **por turno:** intentos / oportunidades en que podía actuar (se descuentan los ``|cant|``);
- **en el turno 1:** intentos / oportunidades del turno 1.

    python -m showdown.human_bc.tr_diag --out DIR --replays ~/iapsvgc_data/human_replays/bo3 ... \
        --bots ~/iapsvgc_data/human_replays/audit/bots.json --runs DIR_DIAG
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

KEYS = ('oportunidades', 'intentos', 'no_pudo', 'oportunidades_t1', 'intentos_t1', 'partidas_con_oportunidad',
        'partidas_con_intento', 'sin_hoja')
TR = 'trick_room'


def add(acc: Counter, r: Dict[str, int]) -> None:
    acc['partidas'] += 1
    for k in KEYS:
        acc[k] += int(r.get(k, 0) or 0)


def rates(c: Counter) -> Dict[str, Optional[float]]:
    def pct(a, b):
        return 100.0 * a / b if b else None
    return {'partidas': c['partidas'], 'sin_hoja': c['sin_hoja'],
            'llega_al_campo': pct(c['partidas_con_oportunidad'], c['partidas'] - c['sin_hoja']),
            'intenta_en_partida': pct(c['partidas_con_intento'], c['partidas_con_oportunidad']),
            'por_turno': pct(c['intentos'], c['oportunidades'] - c['no_pudo']),
            'turno_1': pct(c['intentos_t1'], c['oportunidades_t1']),
            'oportunidades': c['oportunidades'], 'oportunidades_t1': c['oportunidades_t1']}


def humans(dirs: List[Path], bots_path: Optional[Path]) -> Dict[str, Counter]:
    from showdown.human_bc.audit import iter_records, plan_class, teams_of
    from showdown.human_bc.convert import perspectives
    from showdown.rl.context_diag import tr_opportunities
    bots = json.loads(bots_path.read_text(encoding='utf-8')) if bots_path and bots_path.exists() else None
    acc: Dict[str, Counter] = defaultdict(Counter)
    for rec in iter_records(dirs):
        log = rec.get('log') or ''
        msgs = [ln.split('|') for ln in log.split('\n')]
        tms = teams_of(log)
        for role in perspectives(rec, bots):
            cls = plan_class(tms.get(role) or [])
            r = tr_opportunities(msgs, role)
            add(acc[cls], r)
            add(acc['todas'], r)
    return acc


def live(runs: Path) -> Dict[str, Counter]:
    """Carpeta por variante → acumulado del lado rival en las partidas de clase trick room."""
    acc: Dict[str, Counter] = defaultdict(Counter)
    for f in sorted(glob.glob(str(runs / '*' / '*.json'))):
        name = Path(f).parent.name
        try:
            d = json.loads(Path(f).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        for g in d.get('partidas') or []:
            tro = (g.get('tr_oportunidades') or {}).get('rival')
            if tro is None or (g.get('clase') or TR) != TR:
                continue
            add(acc[name], tro)
    return acc


def _f(x: Optional[float]) -> str:
    return '—' if x is None else f'{x:.1f} %'


def table(rows: Dict[str, Dict], order: List[str]) -> List[str]:
    L = ['| Quién | Partidas | Llega al campo | Lo intenta en la partida | Por turno | En el turno 1 | Oportunidades |',
         '|---|---|---|---|---|---|---|']
    for n in order:
        if n not in rows:
            continue
        r = rows[n]
        L.append(f"| {n} | {r['partidas']} | {_f(r['llega_al_campo'])} | {_f(r['intenta_en_partida'])} | "
                 f"{_f(r['por_turno'])} | {_f(r['turno_1'])} | {r['oportunidades']} |")
    return L


LIVE_ORDER = ('ref_l4', 't0_bc', 't10_bc', 't0_arq', 't0_bc_greedy')


def build(h: Dict[str, Counter], lv: Dict[str, Counter]) -> tuple:
    rows = {}
    if TR in h:
        rows['humanos (escalera), equipos trick room'] = rates(h[TR])
    if 'todas' in h:
        rows['humanos (escalera), todos los equipos'] = rates(h['todas'])
    names = {'ref_l4': 'nivel 4 (referencia)'}
    for n, c in lv.items():
        rows[names.get(n, f'BC {n}')] = rates(c)
    order = [k for k in rows if k.startswith('humanos')] + \
        [names.get(n, f'BC {n}') for n in LIVE_ORDER if n in lv] + \
        sorted(names.get(n, f'BC {n}') for n in lv if n not in LIVE_ORDER)
    L = ['# Diagnóstico de Trick Room (protocolo §4.28)', '',
         'Equipos de la clase trick room. Misma medida en las repeticiones humanas y en las partidas en vivo '
         '(`context_diag.tr_opportunities`). Oportunidad = turno que empieza sin Trick Room activo y con quien lo pone '
         'en el campo. "Por turno" descuenta los turnos en que no pudo actuar (`|cant|`).', '']
    L += table(rows, order)
    sh = {k: r['sin_hoja'] for k, r in rows.items() if r['sin_hoja']}
    if sh:
        L += ['', f'Aviso: partidas sin hoja (`|showteam|`) del lado medido, excluidas de "llega al campo": {sh}.']
    return '\n'.join(L) + '\n', rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--replays', type=Path, nargs='*', default=[])
    ap.add_argument('--bots', type=Path, default=None)
    ap.add_argument('--runs', type=Path, default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    hc = a.out / 'humanos_tr.json'
    if a.replays:
        h = humans(a.replays, a.bots)
        hc.write_text(json.dumps({k: dict(v) for k, v in h.items()}, ensure_ascii=False, indent=1), encoding='utf-8')
    elif hc.exists():
        h = {k: Counter(v) for k, v in json.loads(hc.read_text(encoding='utf-8')).items()}
    else:
        h = {}
    lv = live(a.runs) if a.runs else {}
    txt, rows = build(h, lv)
    (a.out / 'tr_diag.md').write_text(txt, encoding='utf-8')
    (a.out / 'tr_diag.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
