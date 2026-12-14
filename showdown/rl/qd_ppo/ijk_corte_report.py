"""Informe de I, J y K del corte del 20-12 (protocolo §4.55): cada QD frente a su control, en las mismas partidas.

Archivos (``<root>/diag``): ``<prefijo>_<brazo>[_<clase>].json`` de ``policy_diag``, con brazo en ``ctl``, ``i``, ``j``
y ``k`` y la misma semilla base en todos los brazos (partidas pareadas):

- ``n2amd``: ``eval_md``, por clase (clima, trick room, tailwind), rivales H 2.3 y BC;
- ``n2a``: ``eval``, por clase, mismos rivales;
- ``n2b``: ``eval``, las 3 heurísticas y el nivel 3;
- ``descmd``: ``eval_md``, clases sin regla (sin plan, terreno).

No hay regla de adopción (§4.55): todo es análisis y alimenta el FODA (``docs/foda_agentes.md``: Q-F1, Q-D1, Q-D2,
Q-O2). En cada brazo QD también se lee ``summary.json`` (celdas del archivo, reevaluación en ``val``) y
``repertorio.json``.

``python -m showdown.rl.qd_ppo.ijk_corte_report <root>`` → ``ijk.md`` / ``ijk.json`` / ``ijk.env``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc.bc12_diag import pct
from showdown.human_bc.level2_report import MARGIN, NI_FOES, mcnemar_better, paired_lower

ARMS = {'i': 'I (QD-PPO)', 'j': 'J (QD-PGA)', 'k': 'K (QD-PPGA)'}
CONTROL = 'ctl'
UNSEEN = ('mcts_h', 'human_bc')
CLASSES = ('clima', 'trick_room', 'tailwind')
EXTRA = ('sin plan', 'terreno')
Q_F1_CELLS = 20
Q_D2_PTS = 5.0
Q_O2_PTS = 3.0


def slug(cls: str) -> str:
    return cls.replace(' ', '_')


def _load(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def records(diag: Path, prefix: str, arm: str, cls: str = '') -> Dict[Tuple[str, int], dict]:
    d = _load(diag / (f'{prefix}_{arm}' + (f'_{slug(cls)}' if cls else '') + '.json')) or {}
    return {(str(g.get('rival')), int(g.get('g', -1))): g for g in d.get('partidas') or []}


def pairs(diag: Path, prefix: str, arm: str, classes: Sequence[str], foes: Sequence[str]) -> List[Tuple[dict, dict, str]]:
    """[(control, QD, clase)] de las mismas partidas."""
    out = []
    for c in classes:
        a, b = records(diag, prefix, CONTROL, c), records(diag, prefix, arm, c)
        out += [(a[k], b[k], c) for k in sorted(set(a) & set(b), key=str) if k[0] in foes]
    return out


def wins(pr) -> List[Tuple[int, int]]:
    return [(int(p[0].get('res') == 'win'), int(p[1].get('res') == 'win')) for p in pr]


def cell(pr) -> dict:
    w = wins(pr)
    eff = AB.boot_effect(w)[0]
    return {'n': len(w), 'control': pct(sum(x for x, _ in w), len(w)), 'qd': pct(sum(y for _, y in w), len(w)),
            'diff': eff['diff'], 'lo': eff['lo'], 'hi': eff['hi']}


def groups(diag: Path, arm: str) -> Dict[str, List[tuple]]:
    """Las comparaciones de un brazo: total por grupo y cada clase."""
    g: Dict[str, List[tuple]] = {
        'n2amd': pairs(diag, 'n2amd', arm, CLASSES, UNSEEN),
        'n2a': pairs(diag, 'n2a', arm, CLASSES, UNSEEN),
        'n2b': pairs(diag, 'n2b', arm, ('',), NI_FOES),
        'descmd': pairs(diag, 'descmd', arm, EXTRA, UNSEEN),
    }
    for prefix in ('n2amd', 'n2a'):
        for c in CLASSES:
            g[f'{prefix}|{c}'] = [p for p in g[prefix] if p[2] == c]
    for c in EXTRA:
        g[f'descmd|{c}'] = [p for p in g['descmd'] if p[2] == c]
    return g


def arm_summary(root: Path, arm: str) -> dict:
    s = _load(root / arm / 'summary.json') or {}
    rep = _load(root / arm / 'repertorio.json') or {}
    best = s.get('best_reeval') or {}
    return {'cells': s.get('cells'), 'coverage': s.get('coverage'), 'best_reeval': best,
            'especialistas': sorted(c for c, v in rep.items() if c != 'defecto' and isinstance(v, dict)
                                    and v.get('archivo', 'best_elite.pt') != 'best_elite.pt'),
            'repertorio': rep}


def foda(root: Path, diag: Path, arm: str, g: Dict[str, List[tuple]]) -> dict:
    """Indicadores de ``foda_agentes.md`` §4 (familia QD) para un brazo."""
    s = arm_summary(root, arm)
    ev = cell(g['n2a'] + g['n2b'])   # Q-D1: QD − control en `eval`
    own = [(int(p[1].get('res') == 'win'),) for p in g['n2b']]
    eval_wr = pct(sum(x for (x,) in own), len(own))
    val_wr = 100.0 * float(s['best_reeval'].get('win_rate', float('nan'))) if s['best_reeval'] else float('nan')
    classes = (s['best_reeval'] or {}).get('classes') or {}
    o2 = {}
    for c, v in ((s['repertorio'] or {}).items()):
        if c == 'defecto' or not isinstance(v, dict) or 'win_rate_ronda2' not in v:
            continue
        o2[c] = 100.0 * (float(v['win_rate_ronda2']) - float(v['win_rate_unico_ronda2']))
    return {
        'Q-F1': {'celdas': s['cells'], 'cumple': bool(s['cells'] is not None and s['cells'] > Q_F1_CELLS)},
        'Q-D1': {**ev, 'cumple': bool(ev['n'] and ev['diff'] <= 0)},
        'Q-D2': {'val': val_wr, 'eval_n2b': eval_wr, 'brecha': val_wr - eval_wr,
                 'cumple': bool(val_wr == val_wr and eval_wr == eval_wr and val_wr - eval_wr > Q_D2_PTS),
                 'nota': 'val = parte general de la elección (heurísticas, equipos val); eval = N2b'},
        'Q-O2': {'por_clase': o2, 'clases_val': {c: 100.0 * float(v.get('win_rate', 0)) for c, v in classes.items()},
                 'cumple': any(d > Q_O2_PTS for d in o2.values())},
    }


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    data: dict = {'brazos': {}}
    L = ['# I, J y K en el corte del 20-12 (protocolo §4.55)', '',
         'Cada QD frente a su control (el F del corte con los mismos pasos, sin archivo), en las mismas partidas. '
         'Sin regla de adopción: todo es análisis y alimenta el FODA.', '']
    for arm, title in ARMS.items():
        g = groups(diag, arm)
        if not any(g[k] for k in ('n2amd', 'n2a', 'n2b')):
            L += [f'## {title}', '', 'Sin datos.', '']
            continue
        cells = {k: cell(v) for k, v in g.items() if v}
        r1 = mcnemar_better(wins(g['n2amd'])) if g['n2amd'] else {}
        lo_a = paired_lower(wins(g['n2a'])) if g['n2a'] else {}
        lo_b = paired_lower(wins(g['n2b'])) if g['n2b'] else {}
        f = foda(root, diag, arm, g)
        s = arm_summary(root, arm)
        data['brazos'][arm] = {'celdas': cells, 'mejora_n2amd': r1, 'cota_n2a': lo_a, 'cota_n2b': lo_b, 'foda': f,
                               'archivo': {k: s[k] for k in ('cells', 'coverage', 'especialistas')}}
        L += [f'## {title}', '',
              f"Archivo: {s['cells']} celdas; especialistas por arquetipo: {', '.join(s['especialistas']) or 'ninguno'}.", '',
              '| Grupo | Pares | Control | QD | Diferencia (IC 95 %) |', '|---|---|---|---|---|']
        for k, v in cells.items():
            L.append(f"| {k} | {v['n']} | {v['control']:.1f} % | {v['qd']:.1f} % | "
                     f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] |")
        if r1:
            L += ['', f"Mejora en `eval_md` (McNemar de un lado, descriptivo): b/c = {r1.get('b')}/{r1.get('c')}, "
                      f"p = {r1.get('p', float('nan')):.4f}."]
        for name, lo in (('N2a', lo_a), ('N2b', lo_b)):
            if lo:
                L.append(f"Sin retroceso en {name} (cota > {MARGIN}): cota {lo.get('cota', float('nan')):+.1f} → "
                         f"{'sí' if lo.get('cota', -99) > MARGIN else 'no'}.")
        L += ['', '| FODA | Indicador | Cumple el criterio |', '|---|---|---|',
              f"| Q-F1 | {f['Q-F1']['celdas']} celdas (> {Q_F1_CELLS}) | {'sí' if f['Q-F1']['cumple'] else 'no'} |",
              f"| Q-D1 | QD − control en `eval` {f['Q-D1']['diff']:+.1f} [{f['Q-D1']['lo']:+.1f}, {f['Q-D1']['hi']:+.1f}] "
              f"(≤ 0) | {'sí' if f['Q-D1']['cumple'] else 'no'} |",
              f"| Q-D2 | `val` {f['Q-D2']['val']:.1f} % − `eval` N2b {f['Q-D2']['eval_n2b']:.1f} % = "
              f"{f['Q-D2']['brecha']:+.1f} (> {Q_D2_PTS:g}) | {'sí' if f['Q-D2']['cumple'] else 'no'} |",
              f"| Q-O2 | ronda 2 por clase: "
              + (', '.join(f'{c} {d:+.1f}' for c, d in f['Q-O2']['por_clase'].items()) or '—')
              + f" (> {Q_O2_PTS:g} en alguna) | {'sí' if f['Q-O2']['cumple'] else 'no'} |", '']
    L += ['Los veredictos del FODA (validada / refutada / sin evidencia) se escriben al documentar la fase, con los '
          'intervalos de esta tabla (`foda_agentes.md` §2).', '']
    return '\n'.join(L), data


def env_lines(root: Path) -> List[str]:
    """Checkpoints para la Conclusión: la élite desplegada de cada QD y su repertorio (si tiene especialistas)."""
    L = ['# Corte 20-12, I/J/K (protocolo 4.55): élite desplegada y repertorio por arquetipo de cada QD.']
    for arm in ARMS:
        L.append(f'IJK_{arm.upper()}_CK={root / arm / "best_elite.pt"}')
        L.append(f'IJK_{arm.upper()}_REP={root / arm / "repertorio.json"}')
    L.append(f'IJK_CTL_CK={root / CONTROL / "final.pt"}')
    return L


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__)
        return 2
    root = Path(args[0])
    text, data = build(root)
    (root / 'ijk.md').write_text(text, encoding='utf-8')
    (root / 'ijk.json').write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    (root / 'ijk.env').write_text('\n'.join(env_lines(root)) + '\n', encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
