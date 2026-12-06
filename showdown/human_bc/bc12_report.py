"""Informe de BC12 (protocolo §4.44): vista previa ante trick room (parte T) y apoyo al TR en el BC (parte S). Solo PPO.

Base: BC6TR (§5.42, R-D3 ✅), 6 corridas (semillas 0, 1, 2, 10, 11, 12). Todas las evaluaciones con las mismas partidas
(semilla 17000 + 1000·índice), así que los pares se arman entre brazos de la misma corrida.

Brazos (nombre en ``diag``):
- ``BC6TR``: BC6TR con la vista previa v2.1b (referencia de las dos partes);
- ``BC6TRpvC``: BC6TR con ``pvC`` (vista previa reentrenada sin currículo; control de la parte T);
- ``BC6TRpvTR``: BC6TR con ``pvTR`` (vista previa reentrenada con ``PREVIEW_TR_CURRICULUM=0,5``);
- ``BC6TRS``: receta BC6TR con el compañero BC con ``HUMAN_BC_TR_SUPPORT=1`` (vista previa v2.1b);
- ``C5``: control sin BC (vista previa v2.1b).

Parte T (BC6TR → BC6TRpvTR): R-T1 N2a trick room p < 0,05; R-T2 sin retroceso (N2a 3 clases y N2b, cota > −1,5);
R-T3 atribución, pvC → pvTR en trick room p < 0,05. La vista previa ante TR mejora si R-T1 y R-T2.
Parte S (BC6TR → BC6TRS): R-S1 N2a trick room p < 0,05; R-S2 sin retroceso; R-S3 C5 → BC6TRS en N2a 3 clases p < 0,05
y N2b cota > −1,5. El apoyo al TR mejora si R-S1 y R-S2.
Mecanismo (descriptivo): ``tr_phase`` v2 contra ``htr_arq`` en trick room (bloqueo con / sin, traídos).

``python -m showdown.human_bc.bc12_report <root>`` → ``bc12.md`` / ``bc12.json``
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
REF, PVC, PVT, SUP, C5 = 'BC6TR', 'BC6TRpvC', 'BC6TRpvTR', 'BC6TRS', 'C5'
SLOW = ('primarina', 'gholdengo', 'rillaboom')
FAST = ('arcaninehisui', 'staraptor', 'raichu')


def series_pairs(diag: Path, a: str, b: str):
    out = []
    for s in SEEDS:
        for c in CLASSES:
            ga = L2.series(L2._load(diag / f'n2c_ppo_{a}_s{s}_{c}.json'))
            gb = L2.series(L2._load(diag / f'n2c_ppo_{b}_s{s}_{c}.json'))
            out += [(ga[k], gb[k]) for k in sorted(set(ga) & set(gb), key=str) if k[0] in UNSEEN]
    return out


def compare(diag: Path, a: str, b: str) -> dict:
    """Comparación pareada a → b: trick room, 3 clases, N2b, N2c y por clase."""
    tr = win_pairs(diag, 'n2a', a, b, UNSEEN, ('trick_room',), SEEDS)
    al = win_pairs(diag, 'n2a', a, b, UNSEEN, CLASSES, SEEDS)
    m_tr, m_al = mcnemar_better(tr), mcnemar_better(al)
    lo_al, nb = paired_lower(al), paired_lower(win_pairs(diag, 'n2b', a, b, NI_FOES, ('',), SEEDS))
    return {'tr': {**m_tr, 'efecto': AB.boot_effect(tr)[0], 'cumple': bool(m_tr['pares'] and m_tr['p'] < ALPHA)},
            'tres': {**m_al, 'efecto': AB.boot_effect(al)[0], 'cumple': bool(m_al['pares'] and m_al['p'] < ALPHA)},
            'sin_retroceso': {'N2a': lo_al, 'N2b': nb,
                              'cumple': bool(lo_al['pares'] and lo_al['cota'] > MARGIN and nb['pares'] and nb['cota'] > MARGIN)},
            'N2b': nb, 'N2c': paired_lower(series_pairs(diag, a, b)),
            'por_clase': {c: AB.boot_effect(win_pairs(diag, 'n2a', a, b, UNSEEN, (c,), SEEDS))[0] for c in CLASSES},
            'por_celda': {f'{f}|{c}': AB.boot_effect(win_pairs(diag, 'n2a', a, b, (f,), (c,), SEEDS))[0]
                          for f in UNSEEN for c in CLASSES}}


def mechanism(root: Path, arms) -> dict:
    res = {}
    for arm in arms:
        games = []
        for s in SEEDS:
            games += [g for g in TP.load(root / 'replays' / f'replays_ppo_{arm}_s{s}_trick_room.jsonl')
                      if g['rival'] == 'human_bc']
        if not games:
            res[arm] = {}
            continue
        sm = TP.summarize(games)
        trae = sm.get('trae', {})
        pick = lambda names: sum(v for k, v in trae.items() if any(AB._same(k, n) for n in names))  # noqa: E731
        res[arm] = {'n': sm['n'], 'win': sm['win'], 'bloqueo_con': sm['bloqueo_con'], 'bloqueo_sin': sm['bloqueo_sin'],
                    'lentos_traidos': pick(SLOW) / 3.0, 'rapidos_traidos': pick(FAST) / 3.0, 'trae': trae,
                    'lideres': sm['lideres'], 'gasta_durante': sm['durante']['pct_gasta']}
    return res


def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    t = compare(diag, REF, PVT)
    t3 = compare(diag, PVC, PVT)['tr']
    s = compare(diag, REF, SUP)
    s3 = compare(diag, C5, SUP)
    s3_ok = bool(s3['tres']['cumple'] and s3['N2b']['pares'] and s3['N2b']['cota'] > MARGIN)
    mech = mechanism(root, (C5, REF, PVC, PVT, SUP))
    res = {'T': {'R_T1': t['tr'], 'R_T2': t['sin_retroceso'], 'R_T3': t3, 'mejora': t['tr']['cumple'] and t['sin_retroceso']['cumple'],
                 'detalle': t},
           'S': {'R_S1': s['tr'], 'R_S2': s['sin_retroceso'], 'R_S3': {**s3, 'cumple': s3_ok},
                 'mejora': s['tr']['cumple'] and s['sin_retroceso']['cumple'], 'detalle': s},
           'mecanismo': mech}
    pc = lambda v: '—' if v != v else f'{v:.1f} %'  # noqa: E731
    f1 = lambda v: '—' if v != v else f'{v:+.1f}'  # noqa: E731
    mk = lambda ok: '✅' if ok else '❌'  # noqa: E731
    ci = lambda e: f"{f1(e['diff'])} [{f1(e['lo'])}, {f1(e['hi'])}]"  # noqa: E731
    nan = float('nan')

    def test_row(lab, m):
        return (f"| {lab} | {m['pares']} | {pc(m['wr_c5'])} | {pc(m['wr_bc5'])} | {ci(m['efecto'])} | "
                f"b/c = {m['b']}/{m['c']}, p = {m['p']:.4f} | {mk(m['cumple'])} |")

    def bound_row(lab, m):
        return (f"| {lab} | {m['pares']} | {pc(m.get('wr_c5', nan))} | {pc(m.get('wr_bc5', nan))} | {f1(m['diff'])} | "
                f"cota {f1(m['cota'])} > −1,5 | {mk(m['pares'] and m['cota'] > MARGIN)} |")

    head = ['| Regla | Pares | A | B | Diferencia (IC 95 %) | Prueba | Cumple |', '|---|---|---|---|---|---|---|']
    L = ['# BC12 (protocolo §4.44): vista previa ante TR y apoyo al TR en el BC, 6 corridas', '',
         '## Parte T: vista previa ante trick room (BC6TR con v2.1b → con pvTR)', ''] + head + [
        test_row('**R-T1: N2a trick room**', t['tr']),
        bound_row('**R-T2: N2a 3 clases sin retroceso**', t['sin_retroceso']['N2a']),
        bound_row('**R-T2: N2b sin retroceso**', t['sin_retroceso']['N2b']),
        test_row('R-T3: atribución, pvC → pvTR en trick room', t3),
        test_row('N2a 3 clases mejora (secundaria)', t['tres']),
        bound_row('N2c (secundaria)', t['N2c']), '',
        f"**Vista previa ante TR mejora (R-T1 y R-T2): {'sí' if res['T']['mejora'] else 'no'}.** Por clase: " +
        '; '.join(f'{c} {ci(e)}' for c, e in t['por_clase'].items()) + '.', '',
        '## Parte S: apoyo al TR en el BC (BC6TR → BC6TRS)', ''] + head + [
        test_row('**R-S1: N2a trick room**', s['tr']),
        bound_row('**R-S2: N2a 3 clases sin retroceso**', s['sin_retroceso']['N2a']),
        bound_row('**R-S2: N2b sin retroceso**', s['sin_retroceso']['N2b']),
        test_row('N2a 3 clases mejora (secundaria)', s['tres']),
        bound_row('N2c (secundaria)', s['N2c']), '',
        f"**Apoyo al TR mejora (R-S1 y R-S2): {'sí' if res['S']['mejora'] else 'no'}.** Por clase: " +
        '; '.join(f'{c} {ci(e)}' for c, e in s['por_clase'].items()) + '.', '',
        '### R-S3: C5 → BC6TRS (¿entrenar con el BC mejora a PPO ante arquetipos?)', ''] + head + [
        test_row('N2a 3 clases', s3['tres']), bound_row('N2b', s3['N2b']), bound_row('N2c (descriptivo)', s3['N2c']), '',
        f"**R-S3: {'se cumple' if s3_ok else 'no se cumple'}.** Por clase: " +
        '; '.join(f'{c} {ci(e)}' for c, e in s3['por_clase'].items()) + '.', '',
        '## Mecanismo contra `htr_arq` en trick room (descriptivo, `tr_phase` v2)', '',
        '| Brazo | n | Victoria | Victoria con / sin bloqueo | KO al que pone antes del TR (sin bloqueo) | '
        'Fake Out t1 si puede (sin bloqueo) | Lentos traídos (Primarina, Gholdengo, Rillaboom) | '
        'Rápidos traídos (Arcanine, Staraptor, Raichu) | % gasta turno durante el TR |', '|---|---|---|---|---|---|---|---|---|']
    for arm, m in mech.items():
        if not m:
            L.append(f'| {arm} | 0 | — | — | — | — | — | — | — |')
            continue
        bc, bs = m['bloqueo_con'], m['bloqueo_sin']
        L.append(f"| {arm} | {m['n']} | {pc(m['win'])} | {pc(bc['win'])} / {pc(bs['win'])} | {pc(bs['pone_ko_antes_tr'])} | "
                 f"{pc(bs['fakeout_t1_si_puede'])} | {pc(m['lentos_traidos'])} | {pc(m['rapidos_traidos'])} | "
                 f"{pc(m['gasta_durante'])} |")
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc12.md').write_text(txt, encoding='utf-8')
    (root / 'bc12.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
