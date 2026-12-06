"""Informe de BC11 (protocolo §4.43): BC6TW (BC6T + compañero BC con regla de plan de tailwind) frente a BC6T. Solo PPO.

6 corridas por brazo (semillas de entrenamiento 0, 1, 2, 10, 11, 12), las tres recetas evaluadas de nuevo en esta corrida.
- **R-W1 (objetivo, Holm sobre 2 pruebas):** clase tailwind, McNemar unilateral BC6T → BC6TW:
  - R-W1a: N2a de siempre (H 2.3 + ``htr_arq``);
  - R-W1b: contra ``htw_arq`` (``htr_arq`` con ``HUMAN_BC_PLAN=trtw``: el rival sí pone su tailwind).
  Se cumple si al menos una se rechaza con Holm (α = 0,05).
- **R-W2 (sin retroceso):** N2a en las 3 clases, cota inferior 95 % > −1,5 pts, **y** N2b cota > −1,5 pts.
- BC6TW mejora si se cumplen R-W1 y R-W2. Secundarias: N2a 3 clases (p < 0,05), N2c (cota > −1,5).
- **R-W3 (pregunta del baseline 5):** C5 → BC6TW, N2a 3 clases McNemar unilateral p < 0,05 **y** N2b cota > −1,5 pts.
- Comprobación de la regla: tailwind rival activado contra ``htw_arq`` (≥ 60 % de las partidas) y decisiones forzadas.
- Mecanismo (descriptivo): ``plan_phase`` en la clase tailwind contra ``htr_arq`` y ``htw_arq``.

``python -m showdown.human_bc.bc11_report <root>`` → ``bc11.md`` / ``bc11.json``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import level2_report as L2
from showdown.human_bc import plan_phase as PP
from showdown.human_bc.bc7_report import CLASSES, UNSEEN, win_pairs
from showdown.human_bc.level2_report import ALPHA, MARGIN, NI_FOES, mcnemar_better, paired_lower

SEEDS = (0, 1, 2, 10, 11, 12)
C, A, B = 'C5', 'BC6T', 'BC6TW'
TW_FOES = ('human_bc',)  # n2tw: solo el BC con la regla trtw
ACTIVATION_MIN = 60.0  # % de partidas con tailwind rival contra htw_arq (comprobación de la regla)


def holm(ps: dict, alpha: float = ALPHA) -> dict:
    """Holm escalonado; devuelve {nombre: rechaza}."""
    out, k = {}, len(ps)
    for i, (name, p) in enumerate(sorted(ps.items(), key=lambda t: (t[1] != t[1], t[1] if t[1] == t[1] else 0.0))):
        ok = p == p and p < alpha / (k - i) and all(out.values())
        out[name] = bool(ok)
    return out


def series_pairs(diag: Path, a: str, b: str):
    out = []
    for s in SEEDS:
        for c in CLASSES:
            ga = L2.series(L2._load(diag / f'n2c_ppo_{a}_s{s}_{c}.json'))
            gb = L2.series(L2._load(diag / f'n2c_ppo_{b}_s{s}_{c}.json'))
            out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in UNSEEN]
    return out


def rule_check(root: Path) -> dict:
    forced = {}
    for arm in (C, A, B):
        f = n = 0
        for s in SEEDS:
            d = L2._load(root / 'diag' / f'n2tw_ppo_{arm}_s{s}_tailwind.json') or {}
            pc = ((d.get('rival_decisiones') or {}).get('human_bc') or {}).get('plan') or {}
            f += int(pc.get('forzado', 0))
            n += int(pc.get('forzado', 0)) + int(pc.get('no_legal', 0))
        forced[arm] = {'forzado': f, 'intentos': n}
    return forced


def mechanism(root: Path) -> dict:
    res = {}
    for arm in (C, A, B):
        for tag, pref, foe in (('htr_arq', 'replays', 'human_bc'), ('htw_arq', 'replays_tw', 'human_bc')):
            games = []
            for s in SEEDS:
                games += [g for g in PP.load(root / 'replays' / f'{pref}_ppo_{arm}_s{s}_tailwind.jsonl', 'tailwind')
                          if g['rival'] == foe]
            res[f'{arm}|{tag}'] = PP.summarize(games) if games else {}
    return res


def vs_c5(diag: Path) -> dict:
    pr = win_pairs(diag, 'n2a', C, B, UNSEEN, CLASSES, SEEDS)
    m = mcnemar_better(pr)
    eff, _ = AB.boot_effect(pr)
    nb = paired_lower(win_pairs(diag, 'n2b', C, B, NI_FOES, ('',), SEEDS))
    return {'N2a': m, 'efecto': eff, 'N2b': nb, 'N2c': paired_lower(series_pairs(diag, C, B)),
            'cumple': bool(m['pares'] and m['p'] < ALPHA and nb['pares'] and nb['cota'] > MARGIN),
            'por_clase': {c: AB.boot_effect(win_pairs(diag, 'n2a', C, B, UNSEEN, (c,), SEEDS))[0] for c in CLASSES},
            'tailwind_htw': AB.boot_effect(win_pairs(diag, 'n2tw', C, B, TW_FOES, ('tailwind',), SEEDS))[0],
            'BC6T_vs_C5': AB.boot_effect(win_pairs(diag, 'n2a', C, A, UNSEEN, CLASSES, SEEDS))[0]}


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    p1a = win_pairs(diag, 'n2a', A, B, UNSEEN, ('tailwind',), SEEDS)
    p1b = win_pairs(diag, 'n2tw', A, B, TW_FOES, ('tailwind',), SEEDS)
    m1a, m1b = mcnemar_better(p1a), mcnemar_better(p1b)
    e1a, e1b = AB.boot_effect(p1a)[0], AB.boot_effect(p1b)[0]
    hol = holm({'R_W1a': m1a['p'] if m1a['pares'] else float('nan'),
                'R_W1b': m1b['p'] if m1b['pares'] else float('nan')})
    ok1 = any(hol.values())
    all_pairs = win_pairs(diag, 'n2a', A, B, UNSEEN, CLASSES, SEEDS)
    d2a = paired_lower(all_pairs)
    d2b = paired_lower(win_pairs(diag, 'n2b', A, B, NI_FOES, ('',), SEEDS))
    ok2 = bool(d2a['pares'] and d2a['cota'] > MARGIN and d2b['pares'] and d2b['cota'] > MARGIN)
    allm = mcnemar_better(all_pairs)
    all_eff = AB.boot_effect(all_pairs)[0]
    n2c = paired_lower(series_pairs(diag, A, B))
    per_class = {c: AB.boot_effect(win_pairs(diag, 'n2a', A, B, UNSEEN, (c,), SEEDS))[0] for c in CLASSES}
    cells = {f'{f}|{c}': mcnemar_better(win_pairs(diag, 'n2a', A, B, (f,), (c,), SEEDS)) for f in UNSEEN for c in CLASSES}
    per_run = {s: mcnemar_better(win_pairs(diag, 'n2tw', A, B, TW_FOES, ('tailwind',), (s,))) for s in SEEDS}
    mech = mechanism(root)
    chk = rule_check(root)
    act = {arm: (mech.get(f'{arm}|htw_arq') or {}).get('plan_activado', float('nan')) for arm in (C, A, B)}
    act_ok = all(v == v and v >= ACTIVATION_MIN for v in act.values())
    d3 = vs_c5(diag)
    res = {'R_W1': {'a': {**m1a, 'efecto': e1a}, 'b': {**m1b, 'efecto': e1b}, 'holm': hol, 'cumple': ok1},
           'R_W2': {'N2a_3_clases': d2a, 'N2b': d2b, 'cumple': ok2}, 'mejora': ok1 and ok2, 'R_W3': d3,
           'N2a_3_clases': {**allm, 'efecto': all_eff, 'cumple': bool(allm['pares'] and allm['p'] < ALPHA)},
           'N2c': {**n2c, 'cumple': bool(n2c['pares'] and n2c['cota'] > MARGIN)}, 'por_clase': per_class,
           'por_celda': cells, 'htw_por_corrida': per_run, 'mecanismo': mech,
           'regla': {'forzadas': chk, 'activado_htw': act, 'cumple': act_ok}}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    ci = lambda e: f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]"  # noqa: E731
    nan = float('nan')
    L = ['# BC11 (protocolo §4.43): BC6TW (compañero BC con regla de tailwind) frente a BC6T, 6 corridas', '',
         '| Regla | Pares | BC6T | BC6TW | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
         f"| **R-W1a: N2a tailwind (H 2.3 + `htr_arq`)** | {m1a['pares']} | {pc(m1a['wr_c5'])} | {pc(m1a['wr_bc5'])} | "
         f"{ci(e1a)} | b/c = {m1a['b']}/{m1a['c']}, p = {m1a['p']:.4f} | {mk(hol['R_W1a'])} (Holm) |",
         f"| **R-W1b: tailwind contra `htw_arq`** | {m1b['pares']} | {pc(m1b['wr_c5'])} | {pc(m1b['wr_bc5'])} | "
         f"{ci(e1b)} | b/c = {m1b['b']}/{m1b['c']}, p = {m1b['p']:.4f} | {mk(hol['R_W1b'])} (Holm) |",
         f"| **R-W2: N2a 3 clases sin retroceso** | {d2a['pares']} | {pc(d2a.get('wr_c5', nan))} | "
         f"{pc(d2a.get('wr_bc5', nan))} | {f1(d2a['diff'])} | cota {f1(d2a['cota'])} > −1,5 | "
         f"{mk(d2a['pares'] and d2a['cota'] > MARGIN)} |",
         f"| **R-W2: N2b sin retroceso** | {d2b['pares']} | {pc(d2b.get('wr_c5', nan))} | {pc(d2b.get('wr_bc5', nan))} | "
         f"{f1(d2b['diff'])} | cota {f1(d2b['cota'])} > −1,5 | {mk(d2b['pares'] and d2b['cota'] > MARGIN)} |",
         f"| N2a 3 clases mejora (secundaria) | {allm['pares']} | {pc(allm['wr_c5'])} | {pc(allm['wr_bc5'])} | "
         f"{ci(all_eff)} | p = {allm['p']:.4f} | {mk(res['N2a_3_clases']['cumple'])} |",
         f"| N2c series (secundaria) | {n2c['pares']} | {pc(n2c.get('wr_c5', nan))} | {pc(n2c.get('wr_bc5', nan))} | "
         f"{f1(n2c['diff'])} | cota {f1(n2c['cota'])} > −1,5 | {mk(res['N2c']['cumple'])} |", '',
         f"**BC6TW mejora (R-W1 y R-W2): {'sí' if res['mejora'] else 'no'}.**", '',
         '## Comprobación de la regla (`htw_arq`)', '',
         '| Brazo | Tailwind rival activado | Decisiones forzadas / intentos |', '|---|---|---|']
    for arm in (C, A, B):
        L.append(f"| {arm} | {pc(act[arm])} | {chk[arm]['forzado']} / {chk[arm]['intentos']} |")
    L += ['', f"Regla activa (≥ {ACTIVATION_MIN:.0f} % en los 3 brazos): {'sí' if act_ok else 'no'}.", '',
          '## R-W3: C5 → BC6TW (¿entrenar con el BC mejora a PPO ante arquetipos?)', '',
          '| Indicador | Pares | C5 | BC6TW | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|',
          f"| N2a 3 clases | {d3['N2a']['pares']} | {pc(d3['N2a']['wr_c5'])} | {pc(d3['N2a']['wr_bc5'])} | "
          f"{ci(d3['efecto'])} | p = {d3['N2a']['p']:.4f} | {mk(d3['N2a']['pares'] and d3['N2a']['p'] < ALPHA)} |",
          f"| N2b | {d3['N2b']['pares']} | {pc(d3['N2b'].get('wr_c5', nan))} | {pc(d3['N2b'].get('wr_bc5', nan))} | "
          f"{f1(d3['N2b']['diff'])} | cota {f1(d3['N2b']['cota'])} > −1,5 | "
          f"{mk(d3['N2b']['pares'] and d3['N2b']['cota'] > MARGIN)} |",
          f"| N2c (descriptivo) | {d3['N2c']['pares']} | {pc(d3['N2c'].get('wr_c5', nan))} | "
          f"{pc(d3['N2c'].get('wr_bc5', nan))} | {f1(d3['N2c']['diff'])} | cota {f1(d3['N2c']['cota'])} | — |", '',
          f"**R-W3: {'se cumple' if d3['cumple'] else 'no se cumple'}.** Por clase (C5 → BC6TW): " +
          '; '.join(f"{c} {ci(e)}" for c, e in d3['por_clase'].items()) +
          f"; tailwind contra `htw_arq` {ci(d3['tailwind_htw'])}. Referencia C5 → BC6T (misma corrida): "
          f"{ci(d3['BC6T_vs_C5'])}.", '',
          '| Clase (BC6T → BC6TW) | Efecto (IC 95 %) |', '|---|---|']
    for c, e in per_class.items():
        L.append(f'| {c} | {ci(e)} |')
    L += ['', '| Rival × clase | ' + ' | '.join(cells) + ' |', '|---|' + '---|' * len(cells),
          '| BC6TW − BC6T | ' + ' | '.join(f1(v['wr_bc5'] - v['wr_c5']) for v in cells.values()) + ' |', '',
          '| `htw_arq` por corrida | ' + ' | '.join(f's{s}' for s in SEEDS) + ' |', '|---|' + '---|' * len(SEEDS),
          '| BC6T → BC6TW | ' + ' | '.join(f"{pc(v['wr_c5'])} → {pc(v['wr_bc5'])}" for v in per_run.values()) + ' |',
          '', '## Mecanismo en la clase tailwind (descriptivo, `plan_phase`)', '',
          '| Medida | Rival | C5 | BC6T | BC6TW | Dirección esperada |', '|---|---|---|---|---|---|']
    rows = [('Victoria', 'win', None, '↑'), ('Tailwind rival activado', 'plan_activado', None, '—'),
            ('Fake Out t1 al que pone (si puede)', 'fakeout_t1_al_que_pone_si_puede', None, '↑'),
            ('KO al que pone en t ≤ 2', 'pone_ko_temprano', None, '↑'),
            ('Tailwind propio con el rival activo (partidas)', 'mi_tw_contra_partidas', None, '↑'),
            ('% turnos de TW rival con velocidades igualadas', 'tw_igualado', None, '↑'),
            ('Durante: % ataques al que aprovecha', 'pct_aprovecha', 'durante', '↑'),
            ('Durante: % Protect', 'pct_protect', 'durante', '—')]
    for lab, k, ph, d in rows:
        for tag in ('htr_arq', 'htw_arq'):
            vals = []
            for arm in (C, A, B):
                m = mech.get(f'{arm}|{tag}') or {}
                vals.append((m.get(ph) or {}).get(k, nan) if ph else m.get(k, nan))
            L.append(f"| {lab} | `{tag}` | {' | '.join(pc(v) for v in vals)} | {d} |")
    for tag in ('htr_arq', 'htw_arq'):
        cells_w = []
        for arm in (C, A, B):
            w = ((mech.get(f'{arm}|{tag}') or {}).get('win_si') or {}).get('plan_activado')
            cells_w.append('—' if not w else f"{pc(w[0])} ({w[1]}) / {pc(w[2])} ({w[3]})")
        L.append(f"| Victoria con / sin tailwind rival | `{tag}` | {' | '.join(cells_w)} | brecha ↓ |")
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc11.md').write_text(txt, encoding='utf-8')
    (root / 'bc11.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
