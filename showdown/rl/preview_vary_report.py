"""Informe de §4.73, paso 2: vista previa fija frente a variarla entre partidas (``sorteo`` y ``cambia``), en series BO3.

``<root>/series/<rival>_<brazo>_own<k>.jsonl`` (``preview_punish series``). Los brazos juegan los mismos enfrentamientos y
semillas. Diferencias pareadas por serie; intervalos remuestreando enfrentamientos dentro de cada equipo propio.

- **R-V0 (la prueba sirve):** con la fija se ganan menos series contra ``castiga`` que contra ``quieto``: cota inferior de un
  lado del 95 % > 0. Si no, nadie castiga repetir y no se adopta nada.
- **R-V1 (mejora):** más series que ``fija`` contra ``castiga``, un lado, Holm (m = 2, α = 0,05), y sin perder contra ``humano``
  (diferencia ≥ 0).
- **R-V2 (sin retroceso):** contra ``quieto``, cota inferior > −1,5 puntos.
Se adopta el que pase R-V1 y R-V2 (con R-V0); si pasan los dos, el que más gane contra ``castiga``.

    python -m showdown.rl.preview_vary_report DIR   → vary.md / vary.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

from showdown.human_bc.bc_pretrain_report import holm

ARMS = ('sorteo', 'cambia')
FOES = ('castiga', 'humano', 'quieto')
MARGIN = 1.5


def read(root: Path, foe: str, arm: str, owns: int = 5) -> List[dict]:
    out = []
    for k in range(owns):
        for line in (root / 'series' / f'{foe}_{arm}_own{k}.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip().endswith(']}'):
                out.append(json.loads(line))
    return out


def won(rows: List[dict]) -> Dict[tuple, int]:
    """{(enfrentamiento, serie): 1 si F ganó dos partidas}. Las series cortadas no cuentan."""
    out = {}
    for r in rows:
        w, l = (sum(g['res'] == q for g in r['partidas']) for q in ('win', 'loss'))
        if max(w, l) >= 2:
            out[r['duelo'], r['serie']] = int(w >= 2)
    return out


def paired(a: Dict[tuple, int], b: Dict[tuple, int], reps: int = 10_000, seed: int = 0) -> dict:
    """b − a en puntos, por serie y con remuestreo de enfrentamientos dentro de cada equipo propio (duelo // 100)."""
    ks = sorted(a.keys() & b.keys())
    by: Dict[int, List[int]] = defaultdict(list)
    for k in ks:
        by[k[0]].append(b[k] - a[k])
    groups: Dict[int, List[list]] = defaultdict(list)
    for d, v in by.items():
        groups[d // 100].append(v)
    rng, num, den = np.random.default_rng(seed), np.zeros(reps), np.zeros(reps)
    for v in groups.values():
        s, n = np.array([sum(x) for x in v], float), np.array([len(x) for x in v], float)
        ix = rng.integers(0, len(v), (reps, len(v)))
        num += s[ix].sum(1)
        den += n[ix].sum(1)
    bt, dif = 100 * num / den, 100 * float(np.mean([b[k] - a[k] for k in ks]))
    return {'series': len(ks), 'duelos': len(by), 'antes': 100 * float(np.mean([a[k] for k in ks])), 'despues': 100 * float(np.mean([b[k] for k in ks])),
            'dif': dif, 'lo': float(np.quantile(bt, .025)), 'hi': float(np.quantile(bt, .975)), 'cota': float(np.quantile(bt, .05)),
            'p': float((1 + (bt <= 0).sum()) / (reps + 1))}


def habits(rows: List[dict]) -> dict:
    rep = [set(x['formacion'][:2]) == set(y['formacion'][:2]) for r in rows for x, y in zip(r['partidas'], r['partidas'][1:]) if x['res'] == 'loss']
    pct = lambda v: 100 * sum(v) / len(v) if v else None  # noqa: E731
    return {'repite_tras_perder': pct(rep), 'n_repite': len(rep),
            'partidas': {k: pct([r['partidas'][k - 1]['res'] == 'win' for r in rows if len(r['partidas']) >= k]) for k in (1, 2, 3)}}


def build(root: Path, owns: int = 5) -> dict:
    data = {(f, a): read(root, f, a, owns) for f in FOES for a in ('fija',) + ARMS}
    win = {k: won(v) for k, v in data.items()}
    r: dict = {'validez': paired(win['castiga', 'fija'], win['quieto', 'fija']),
               'brazos': {a: {f: paired(win[f, 'fija'], win[f, a]) for f in FOES} for a in ARMS},
               'habitos': {f'{f}|{a}': habits(v) for (f, a), v in data.items()}}
    r['R-V0'] = r['validez']['cota'] > 0
    h = holm({a: b['castiga']['p'] for a, b in r['brazos'].items()})
    for a, b in r['brazos'].items():
        b['p_holm'] = h[a]['p_holm']
        b['R-V1'] = bool(h[a]['pasa'] and b['castiga']['dif'] > 0 and b['humano']['dif'] >= 0)
        b['R-V2'] = bool(b['quieto']['cota'] > -MARGIN)
    ok = [a for a in ARMS if r['R-V0'] and r['brazos'][a]['R-V1'] and r['brazos'][a]['R-V2']]
    r['adopta'] = max(ok, key=lambda a: r['brazos'][a]['castiga']['dif']) if ok else 'fija'
    return r


def markdown(r: dict) -> str:
    name = {'castiga': 'Castiga repetir', 'humano': 'Se adapta como los humanos', 'quieto': 'No se adapta'}
    t = lambda v: '✅' if v else '❌'  # noqa: E731
    v = r['validez']
    L = ['# Variar la formación entre partidas (protocolo §4.73, paso 2)', '',
         f'R-V0 {t(r["R-V0"])}: con la fija F gana el {v["antes"]:.1f} % de las series contra el que castiga y el {v["despues"]:.1f} % contra el que no se '
         f'adapta (diferencia {v["dif"]:+.1f} [{v["lo"]:+.1f}, {v["hi"]:+.1f}]).', '',
         '| Brazo | Rival | Series | Fija | Brazo | Diferencia [IC 95 %] | Cota inferior de un lado |', '|---|---|---|---|---|---|---|']
    for a, b in r['brazos'].items():
        for f in FOES:
            x = b[f]
            L.append(f'| {a} | {name[f]} | {x["series"]} | {x["antes"]:.1f} % | {x["despues"]:.1f} % | {x["dif"]:+.1f} [{x["lo"]:+.1f}, {x["hi"]:+.1f}] | {x["cota"]:+.1f} |')
    L += ['', '| Brazo | p con Holm | R-V1 (mejora) | R-V2 (sin retroceso) |', '|---|---|---|---|']
    L += [f'| {a} | {b["p_holm"]:.4f} | {t(b["R-V1"])} | {t(b["R-V2"])} |' for a, b in r['brazos'].items()]
    L += ['', f'Se adopta: {r["adopta"]}.', '', '| Rival y brazo (descriptivo) | Repite la pareja tras perder | Partida 1 | Partida 2 | Partida 3 |', '|---|---|---|---|---|']
    f1 = lambda v: '—' if v is None else f'{v:.1f} %'  # noqa: E731
    L += [f'| {k.replace("|", ", ")} | {f1(h["repite_tras_perder"])} de {h["n_repite"]} | ' + ' | '.join(f1(h['partidas'][i]) for i in (1, 2, 3)) + ' |'
          for k, h in r['habitos'].items()]
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    root = Path((argv or sys.argv[1:])[0])
    r = build(root)
    (root / 'vary.json').write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf-8')
    (root / 'vary.md').write_text(markdown(r), encoding='utf-8')
    print(markdown(r))
    return 0


if __name__ == '__main__':
    sys.exit(main())
