"""Informe de BC10 (protocolo §4.42, opción D): BC6TR (BC6T + currículo de trick room) frente a BC6T. Solo PPO.

6 corridas por brazo (semillas de entrenamiento 0, 1, 2, 10, 11, 12), todas evaluadas de nuevo en esta corrida.
- **R-D1 (objetivo):** N2a solo en la clase trick room: McNemar unilateral p < 0,05.
- **R-D2 (sin retroceso):** N2a en las 3 clases, cota inferior 95 % > −1,5 pts, **y** N2b cota > −1,5 pts.
- BC6TR mejora si se cumplen R-D1 y R-D2. Secundarias: N2a 3 clases (p < 0,05), N2c (cota > −1,5), por clase.
- **R-D3 (pregunta del baseline 5: ¿entrenar con el BC mejora a PPO ante arquetipos?):** C5 → BC6TR, N2a 3 clases
  McNemar unilateral p < 0,05 **y** N2b cota > −1,5 pts; también por clase y N2c.
- Mecanismo (descriptivo, contra `htr_arq` en trick room): ``tr_phase``.

``python -m showdown.human_bc.bc10_report <root>`` → ``bc10.md`` / ``bc10.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import level2_report as L2
from showdown.human_bc import tr_phase as TP
from showdown.human_bc.bc7_report import CLASSES, UNSEEN, win_pairs
from showdown.human_bc.level2_report import ALPHA, MARGIN, NI_FOES, mcnemar_better, paired_lower

SEEDS = (0, 1, 2, 10, 11, 12)
A, B = 'BC6T', 'BC6TR'


def series_pairs(diag: Path):
    out = []
    for s in SEEDS:
        for c in CLASSES:
            ga = L2.series(L2._load(diag / f'n2c_ppo_{A}_s{s}_{c}.json'))
            gb = L2.series(L2._load(diag / f'n2c_ppo_{B}_s{s}_{c}.json'))
            out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in UNSEEN]
    return out


def mechanism(root: Path) -> dict:
    res = {}
    for arm in (A, B):
        games = []
        for s in SEEDS:
            games += [g for g in TP.load(root / 'replays' / f'replays_ppo_{arm}_s{s}_trick_room.jsonl')
                      if g['rival'] == 'human_bc']
        res[arm] = TP.summarize(games) if games else {}
    return res


def vs_c5(diag: Path) -> dict:
    pr = win_pairs(diag, 'n2a', 'C5', B, UNSEEN, CLASSES, SEEDS)
    m = mcnemar_better(pr)
    eff, _ = AB.boot_effect(pr)
    nb = paired_lower(win_pairs(diag, 'n2b', 'C5', B, NI_FOES, ('',), SEEDS))
    sc = []
    for s in SEEDS:
        for c in CLASSES:
            ga = L2.series(L2._load(diag / f'n2c_ppo_C5_s{s}_{c}.json'))
            gb = L2.series(L2._load(diag / f'n2c_ppo_{B}_s{s}_{c}.json'))
            sc += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in UNSEEN]
    return {'N2a': m, 'efecto': eff, 'N2b': nb, 'N2c': paired_lower(sc),
            'cumple': bool(m['pares'] and m['p'] < ALPHA and nb['pares'] and nb['cota'] > MARGIN),
            'por_clase': {c: AB.boot_effect(win_pairs(diag, 'n2a', 'C5', B, UNSEEN, (c,), SEEDS))[0] for c in CLASSES},
            'BC6T_vs_C5': AB.boot_effect(win_pairs(diag, 'n2a', 'C5', A, UNSEEN, CLASSES, SEEDS))[0]}


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    tr_pairs = win_pairs(diag, 'n2a', A, B, UNSEEN, ('trick_room',), SEEDS)
    all_pairs = win_pairs(diag, 'n2a', A, B, UNSEEN, CLASSES, SEEDS)
    d1 = mcnemar_better(tr_pairs)
    d1_eff, _ = AB.boot_effect(tr_pairs)
    d2a = paired_lower(all_pairs)
    d2b = paired_lower(win_pairs(diag, 'n2b', A, B, NI_FOES, ('',), SEEDS))
    ok1 = bool(d1['pares'] and d1['p'] < ALPHA)
    ok2 = bool(d2a['pares'] and d2a['cota'] > MARGIN and d2b['pares'] and d2b['cota'] > MARGIN)
    allm = mcnemar_better(all_pairs)
    all_eff, _ = AB.boot_effect(all_pairs)
    n2c = paired_lower(series_pairs(diag))
    per_class = {c: AB.boot_effect(win_pairs(diag, 'n2a', A, B, UNSEEN, (c,), SEEDS))[0] for c in CLASSES}
    cells = {f'{f}|{c}': mcnemar_better(win_pairs(diag, 'n2a', A, B, (f,), (c,), SEEDS)) for f in UNSEEN for c in CLASSES}
    per_run = {s: mcnemar_better(win_pairs(diag, 'n2a', A, B, UNSEEN, ('trick_room',), (s,))) for s in SEEDS}
    mech = mechanism(root)
    d3 = vs_c5(diag)
    res = {'R_D3': d3, 'R_D1': {**d1, 'efecto': d1_eff, 'cumple': ok1}, 'R_D2': {'N2a_3_clases': d2a, 'N2b': d2b, 'cumple': ok2},
           'mejora': ok1 and ok2, 'N2a_3_clases': {**allm, 'efecto': all_eff, 'cumple': bool(allm['pares'] and allm['p'] < ALPHA)},
           'N2c': {**n2c, 'cumple': bool(n2c['pares'] and n2c['cota'] > MARGIN)}, 'por_clase': per_class,
           'por_celda': cells, 'trick_room_por_corrida': per_run, 'mecanismo': mech}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    L = ['# BC10 (protocolo §4.42, opción D): BC6TR (currículo de TR) frente a BC6T, 6 corridas', '',
         '| Regla | Pares | BC6T | BC6TR | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
         f"| **R-D1: N2a trick room** | {d1['pares']} | {pc(d1['wr_c5'])} | {pc(d1['wr_bc5'])} | {f1(d1_eff['diff'])} "
         f"[{f1(d1_eff['lo'])}, {f1(d1_eff['hi'])}] | McNemar b/c = {d1['b']}/{d1['c']}, p = {d1['p']:.4f} | {mk(ok1)} |",
         f"| **R-D2: N2a 3 clases sin retroceso** | {d2a['pares']} | {pc(d2a.get('wr_c5', float('nan')))} | "
         f"{pc(d2a.get('wr_bc5', float('nan')))} | {f1(d2a['diff'])} | cota {f1(d2a['cota'])} > −1,5 | "
         f"{mk(d2a['pares'] and d2a['cota'] > MARGIN)} |",
         f"| **R-D2: N2b sin retroceso** | {d2b['pares']} | {pc(d2b.get('wr_c5', float('nan')))} | "
         f"{pc(d2b.get('wr_bc5', float('nan')))} | {f1(d2b['diff'])} | cota {f1(d2b['cota'])} > −1,5 | "
         f"{mk(d2b['pares'] and d2b['cota'] > MARGIN)} |",
         f"| N2a 3 clases mejora (secundaria) | {allm['pares']} | {pc(allm['wr_c5'])} | {pc(allm['wr_bc5'])} | "
         f"{f1(all_eff['diff'])} [{f1(all_eff['lo'])}, {f1(all_eff['hi'])}] | p = {allm['p']:.4f} | "
         f"{mk(res['N2a_3_clases']['cumple'])} |",
         f"| N2c series (secundaria) | {n2c['pares']} | {pc(n2c.get('wr_c5', float('nan')))} | "
         f"{pc(n2c.get('wr_bc5', float('nan')))} | {f1(n2c['diff'])} | cota {f1(n2c['cota'])} > −1,5 | "
         f"{mk(res['N2c']['cumple'])} |", '',
         f"**BC6TR mejora (R-D1 y R-D2): {'sí' if res['mejora'] else 'no'}.**", '',
         '## R-D3: C5 → BC6TR (¿entrenar con el BC mejora a PPO ante arquetipos?)', '',
         '| Indicador | Pares | C5 | BC6TR | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
         f"| N2a 3 clases | {d3['N2a']['pares']} | {pc(d3['N2a']['wr_c5'])} | {pc(d3['N2a']['wr_bc5'])} | "
         f"{f1(d3['efecto']['diff'])} [{f1(d3['efecto']['lo'])}, {f1(d3['efecto']['hi'])}] | p = {d3['N2a']['p']:.4f} | "
         f"{mk(d3['N2a']['pares'] and d3['N2a']['p'] < ALPHA)} |",
         f"| N2b | {d3['N2b']['pares']} | {pc(d3['N2b'].get('wr_c5', float('nan')))} | "
         f"{pc(d3['N2b'].get('wr_bc5', float('nan')))} | {f1(d3['N2b']['diff'])} | cota {f1(d3['N2b']['cota'])} > −1,5 | "
         f"{mk(d3['N2b']['pares'] and d3['N2b']['cota'] > MARGIN)} |",
         f"| N2c (descriptivo) | {d3['N2c']['pares']} | {pc(d3['N2c'].get('wr_c5', float('nan')))} | "
         f"{pc(d3['N2c'].get('wr_bc5', float('nan')))} | {f1(d3['N2c']['diff'])} | cota {f1(d3['N2c']['cota'])} | — |", '',
         f"**R-D3: {'se cumple' if d3['cumple'] else 'no se cumple'}.** Por clase (C5 → BC6TR): " +
         '; '.join(f"{c} {f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]" for c, e in d3['por_clase'].items()) +
         f". Referencia C5 → BC6T (misma corrida): {f1(d3['BC6T_vs_C5']['diff'])} "
         f"[{f1(d3['BC6T_vs_C5']['lo'])}, {f1(d3['BC6T_vs_C5']['hi'])}].", '',
         '| Clase | Efecto (IC 95 %) |', '|---|---|']
    for c, e in per_class.items():
        L.append(f"| {c} | {f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}] |")
    L += ['', '| Rival × clase | ' + ' | '.join(cells) + ' |', '|---|' + '---|' * len(cells),
          '| BC6TR − BC6T | ' + ' | '.join(f1(v['wr_bc5'] - v['wr_c5']) for v in cells.values()) + ' |', '',
          '| Trick room por corrida | ' + ' | '.join(f's{s}' for s in SEEDS) + ' |', '|---|' + '---|' * len(SEEDS),
          '| BC6T → BC6TR | ' + ' | '.join(f"{pc(v['wr_c5'])} → {pc(v['wr_bc5'])}" for v in per_run.values()) + ' |',
          '', '## Mecanismo contra `htr_arq` en trick room (descriptivo)', '',
          '| Medida | BC6T | BC6TR | Dirección esperada |', '|---|---|---|---|']
    ma, mb = mech.get(A) or {}, mech.get(B) or {}
    rows = [('Victoria', 'win', None, '↑'), ('Fake Out t1 al que pone (si puede)', 'fakeout_al_que_pone_si_puede', None, '↑'),
            ('Fake Out t1 (si puede)', 'fakeout_t1_si_puede', None, '↑'),
            ('Durante TR: % ataques al que lo pone', 'pct_ataques_al_que_pone', 'durante', '↓'),
            ('Durante TR: % prioridad', 'pct_prioridad', 'durante', '↑'),
            ('Durante TR: % Protect', 'pct_protect', 'durante', '↓'),
            ('Durante TR: daño a los demás / partida', 'dano_a_los_demas', 'durante', '↑'),
            ('Último turno de TR: % ataques al que lo pone', 'pct_ataques_al_que_pone', 'final', '↑'),
            ('TR activado en el turno 1', 'tr_turno1', None, '↓')]
    for lab, k, ph, d in rows:
        va = (ma.get(ph) or {}).get(k, float('nan')) if ph else ma.get(k, float('nan'))
        vb = (mb.get(ph) or {}).get(k, float('nan')) if ph else mb.get(k, float('nan'))
        fmt = (lambda v: '—' if v != v else f'{v:.0f}') if 'dano' in k else pc  # noqa: E731
        L.append(f'| {lab} | {fmt(va)} | {fmt(vb)} | {d} |')
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc10.md').write_text(txt, encoding='utf-8')
    (root / 'bc10.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
