"""Informe de §4.73, paso 2: vista previa fija frente a variarla entre partidas (``sorteo`` y ``cambia``), en series BO3.

``<root>/diag/<rival>_<brazo>_<clase>.json`` (policy_diag --series --paired). Los brazos juegan las mismas series.

- **R-V0 (la prueba sirve):** con la vista previa fija se ganan menos series contra ``adapta`` que contra ``quieto``, en las
  mismas series (McNemar de un lado, p < 0,05). Si no, nadie castiga repetir y no se adopta nada.
- **R-V1 (mejora):** gana más series que ``fija`` contra los rivales que se adaptan (``adapta`` y ``humano`` juntos): McNemar de
  un lado con Holm (m = 2, α = 0,05), y a favor contra los dos.
- **R-V2 (sin retroceso):** contra el rival que no se adapta (``quieto``), cota inferior pareada > −1,5 puntos.
Se adopta el que pase las dos; si pasan los dos, el que más gane contra los que se adaptan.

    python -m showdown.rl.preview_vary_report DIR   → vary.md / vary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from showdown.human_bc.bc_pretrain_report import holm
from showdown.human_bc.level2_report import mcnemar_better, paired_lower

ARMS = ('sorteo', 'cambia')
FOES = ('adapta', 'humano', 'quieto')
CLASSES = ('clima', 'sin_plan', 'tailwind', 'terreno', 'trick_room')
MARGIN = 1.5


def read(root: Path, foe: str, arm: str) -> List[dict]:
    out = []
    for c in CLASSES:
        d = json.loads((root / 'diag' / f'{foe}_{arm}_{c}.json').read_text(encoding='utf-8'))
        out += [{**p, 'clase': c} for p in d['partidas']]
    return out


def series(games: List[dict]) -> Dict[tuple, int]:
    """{(clase, serie): 1 si se ganaron dos partidas}. Las series cortadas (sin dos victorias de nadie) no cuentan."""
    n: Dict[tuple, List[int]] = {}
    for g in games:
        k = n.setdefault((g['clase'], g['serie']), [0, 0])
        k[0] += g['res'] == 'win'
        k[1] += g['res'] == 'loss'
    return {k: int(w >= 2) for k, (w, l) in n.items() if max(w, l) >= 2}


def habits(games: List[dict]) -> dict:
    """Repite la pareja tras perder, y victorias por partida de la serie."""
    by: Dict[tuple, Dict[int, dict]] = {}
    for g in games:
        by.setdefault((g['clase'], g['serie']), {})[int(g['partida'])] = g
    rep = [set(s[k]['formacion'][:2]) == set(s[k + 1]['formacion'][:2]) for s in by.values() for k in (1, 2)
           if k in s and k + 1 in s and s[k]['res'] == 'loss']
    wr = lambda k: [g['res'] == 'win' for g in games if int(g['partida']) == k]  # noqa: E731
    pct = lambda v: 100 * sum(v) / len(v) if v else None  # noqa: E731
    return {'repite_tras_perder': pct(rep), 'n_repite': len(rep), 'partidas': {k: pct(wr(k)) for k in (1, 2, 3)}}


def build(root: Path) -> dict:
    data = {(f, a): read(root, f, a) for f in FOES for a in ('fija',) + ARMS}
    win = {k: series(v) for k, v in data.items()}
    r: dict = {'brazos': {}, 'habitos': {f'{f}|{a}': habits(v) for (f, a), v in data.items()}}

    def pairs(foes, arm) -> List[Tuple[int, int]]:
        return [(win[f, 'fija'][k], win[f, arm][k]) for f in foes for k in sorted(win[f, 'fija'].keys() & win[f, arm].keys())]
    same = [(win['adapta', 'fija'][k], win['quieto', 'fija'][k]) for k in sorted(win['adapta', 'fija'].keys() & win['quieto', 'fija'].keys())]
    r['validez'] = mcnemar_better(same)      # ¿se le gana más al que no se adapta?
    r['R-V0'] = bool(r['validez']['p'] < .05)
    for a in ARMS:
        r['brazos'][a] = {'adaptan': {**mcnemar_better(pairs(FOES[:2], a)), **paired_lower(pairs(FOES[:2], a))},
                          **{f: paired_lower(pairs((f,), a)) for f in FOES}}
    h = holm({a: r['brazos'][a]['adaptan']['p'] for a in ARMS})
    for a, b in r['brazos'].items():
        b['p_holm'] = h[a]['p_holm']
        b['R-V1'] = bool(b['p_holm'] < .05 and b['adapta']['diff'] > 0 and b['humano']['diff'] > 0)
        b['R-V2'] = bool(b['quieto']['cota'] > -MARGIN)
    ok = [a for a in ARMS if r['R-V0'] and r['brazos'][a]['R-V1'] and r['brazos'][a]['R-V2']]
    r['adopta'] = max(ok, key=lambda a: r['brazos'][a]['adaptan']['diff']) if ok else 'fija'
    return r


def markdown(r: dict) -> str:
    name = {'adapta': 'Se adapta: responde a lo que llevamos antes', 'humano': 'Se adapta como los humanos', 'quieto': 'No se adapta'}
    t = lambda v: '✅' if v else '❌'  # noqa: E731
    L = ['# Variar la formación entre partidas (protocolo §4.73, paso 2)', '', '| Brazo | Rival | Series pareadas | Fija | Brazo | Diferencia | Cota inferior de un lado |', '|---|---|---|---|---|---|---|']
    for a, b in r['brazos'].items():
        for k in ('adaptan',) + FOES:
            x = b[k]
            L.append(f'| {a} | {name.get(k, "Los dos que se adaptan")} | {x["pares"]} | {x["wr_c5"]:.1f} % | {x["wr_bc5"]:.1f} % | {x["diff"]:+.1f} | {x["cota"]:+.1f} |')
    L += ['', '| Brazo | p con Holm | R-V1 (mejora) | R-V2 (sin retroceso) |', '|---|---|---|---|']
    L += [f'| {a} | {b["p_holm"]:.4f} | {t(b["R-V1"])} | {t(b["R-V2"])} |' for a, b in r['brazos'].items()]
    v = r['validez']
    L += ['', f'R-V0 {t(r["R-V0"])}: con la fija se gana el {v["wr_c5"]:.1f} % contra el que se adapta y el {v["wr_bc5"]:.1f} % contra el que no '
          f'(p = {v["p"]:.4f}, {v["pares"]} series iguales).']
    L += ['', f'Se adopta: {r["adopta"]}.', '', '| Rival y brazo (descriptivo) | Repite la pareja tras perder | Partida 1 | Partida 2 | Partida 3 |', '|---|---|---|---|---|']
    f1 = lambda v: '—' if v is None else f'{v:.1f} %'  # noqa: E731
    for k, h in r['habitos'].items():
        L.append(f'| {k.replace("|", ", ")} | {f1(h["repite_tras_perder"])} de {h["n_repite"]} | ' + ' | '.join(f1(h['partidas'][i]) for i in (1, 2, 3)) + ' |')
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
