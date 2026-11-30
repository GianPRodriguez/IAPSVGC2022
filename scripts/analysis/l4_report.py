"""Informe del entrenamiento contra el nivel 4 (protocolo §4.23, fase 2): brazo L4 frente a C4.

Lee ``<OUT>/diag/ev_<fam>_{L4,C4,prev}_s<k>.json`` (policy_diag --context, mismas semillas por rival).

- **T4 (PPO, DDQN):** L4 − C4 contra ``greedy_joint_arq4``, McNemar pareado; superioridad, p unilateral.
- **N4 (PPO, DDQN):** no inferioridad de L4 frente a C4 contra las 3 heurísticas y el nivel 3 (H0: d ≤ −1,5 pts).
- Holm m = 4. Descriptivo: tasas por rival y semilla, y hábitos (Protect, cambios voluntarios, setup, ataques al
  Protect) contra el nivel 4, para compararlos con las personas (docs/analisis_web_y_plan_rl_v4.md).

    python scripts/analysis/l4_report.py <OUT>     # escribe <OUT>/l4_report.md
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.l3_report import FAMS, HEUR, SEEDS, _load, holm, paired, rate  # noqa: E402

L3 = 'greedy_joint_arq3'
L4 = 'greedy_joint_arq4'
NI_FOES = HEUR + (L3,)


def habits(diag: Path, fam: str, arm: str, foe: str) -> dict:
    tot = defaultdict(float)
    for k in SEEDS:
        d = _load(diag / f'ev_{fam}_{arm}_s{k}.json') or {}
        for g in d.get('partidas') or []:
            if g.get('rival') == foe:
                for key, v in ((g.get('eventos') or {}).get('nuestro') or {}).items():
                    tot[key] += float(v)
    n = tot.get('acciones', 0.0)
    return {k: (100 * tot.get(k, 0.0) / n if n else float('nan'))
            for k in ('protect', 'cambio_voluntario', 'setup', 'ataque_al_protect')}


def build(out: Path) -> str:
    diag = out / 'diag'
    rows, tests = {}, {}
    for fam in FAMS:
        rows[f'T4_{fam}'] = paired(diag, fam, 'C4', 'L4', (L4,))
        rows[f'N4_{fam}'] = paired(diag, fam, 'C4', 'L4', NI_FOES)
        if rows[f'T4_{fam}'].get('n'):
            tests[f'T4_{fam}'] = rows[f'T4_{fam}']['p_sup']
        if rows[f'N4_{fam}'].get('n'):
            tests[f'N4_{fam}'] = rows[f'N4_{fam}']['p_ni']
    hm = holm(tests) if tests else {}
    L = ['# PPO v4 / DDQN v3: entrenamiento contra el nivel 4, L4 frente a C4 (protocolo §4.23)', '',
         '| Prueba | Pares | L4 − C4 | Cota inf. 95 % | p | p Holm | Resultado |', '|---|---|---|---|---|---|---|']
    names = {'T4': 'L4 > C4 contra el nivel 4', 'N4': 'L4 no inferior a C4 contra las 3 heurísticas y el nivel 3'}
    for fam in FAMS:
        for t in ('T4', 'N4'):
            k = f'{t}_{fam}'
            r = rows[k]
            if not r.get('n'):
                L.append(f'| {t} {fam.upper()}: {names[t]} | 0 | – | – | – | – | sin datos |')
                continue
            p = r['p_sup'] if t == 'T4' else r['p_ni']
            ph, rej = hm.get(k, (float('nan'), False))
            L.append(f"| {t} {fam.upper()}: {names[t]} | {r['n']} | {100 * r['diff']:+.2f} pts | {100 * r['lo95']:+.2f} pts | "
                     f"{p:.3g} | {ph:.3g} | {'**se confirma**' if rej else 'no se confirma'} |")
    L += ['', '## Por rival y semilla (tasa de victorias)', '',
          '| Familia | Brazo | Semilla | 3 heurísticas | nivel 3 | nivel 4 |', '|---|---|---|---|---|---|']
    for fam in FAMS:
        for arm in ('prev', 'C4', 'L4'):
            for k in SEEDS:
                h, a3, a4 = (rate(diag, fam, arm, k, f) for f in (HEUR, (L3,), (L4,)))
                if h is None:
                    continue
                L.append(f"| {fam} | {arm} | s{k} | {100 * h:.1f} % | {100 * (a3 or 0):.1f} % | "
                         f"{'—' if a4 is None else f'{100 * a4:.1f} %'} |")
    L += ['', '## Hábitos contra el nivel 4 (% de las acciones)', '',
          '| Familia | Brazo | Protect | Cambio voluntario | Setup | Ataque al Protect |', '|---|---|---|---|---|---|']
    for fam in FAMS:
        for arm in ('prev', 'C4', 'L4'):
            h = habits(diag, fam, arm, L4)
            if h['protect'] != h['protect']:
                continue
            L.append(f"| {fam} | {arm} | {h['protect']:.1f} % | {h['cambio_voluntario']:.1f} % | {h['setup']:.1f} % | "
                     f"{h['ataque_al_protect']:.1f} % |")
    L += ['', 'Referencia de las personas (web, 29–30-11): Protect ~9 %, cambios ~6,5 %. PPO v3 contra personas: Protect '
          '24 %, cambios 0 %, 14 % de sus ataques al Protect.', '',
          'Decisión pre-registrada (§4.23): en cada familia donde T4 y N4 se confirman, el brazo L4 es PPO v4 / DDQN v3.']
    return '\n'.join(L) + '\n'


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    txt = build(out)
    (out / 'l4_report.md').write_text(txt, encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
