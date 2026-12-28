"""Informe de §4.61: F' + 1M pasos con el BC al 50 % (``bch``) frente al mosaico de siempre, BC al 25 % (``ctl``).

``<root>/s<k>/diag`` guarda las evaluaciones pareadas de cada semilla de entrenamiento (0, 1, 2), como §4.56.

- **R-FB1 (mejora):** bch > ctl en N2a ``eval_md`` (McNemar de un lado, α = 0,05, semillas juntas) y a favor en al menos
  2 de las 3 semillas.
- **R-FB2 (sin retroceso):** cota inferior pareada > −1,5 pts en N2b y en N2a ``eval``.
- **Adopción:** las dos.

§4.63 usa las mismas reglas (R-FA1, R-FA2) con el brazo ``anc``: el mismo mosaico y el imitador humano como freno.
§4.68 también (R-FL1, R-FL2) con el brazo ``liga``: la mezcla con copias anteriores de F, y dos medidas descriptivas,
los cambios voluntarios por partida y el resultado contra el F de partida.
§4.69 también (R-OB1, R-OB2) con el brazo ``tac``: F con el bloque táctico en la entrada, y las mismas dos descriptivas.
§4.65 también (R-EN1, R-EN2) con el brazo ``n3``: E con retornos de 3 pasos frente a E con 1 paso.

§4.72 también (R-AR1, R-AR2) con el brazo ``cls``: el rival BC usa una copia afinada por arquetipo.

§4.71 compara dos brazos de recompensa con el mismo control: ``g99`` (R-RG1, R-RG2) y ``fin`` (R-RF1, R-RF2), con Holm entre
las dos pruebas de mejora. Si pasan los dos, sigue el que más gana en N2a ``eval_md``.

``python -m showdown.rl.f_bc_report <root> [bch|anc|liga|tac|cls]`` → ``f_bc.md`` / ``f_bc.json``
``python -m showdown.rl.f_bc_report <root> g99,fin`` → lo mismo con los dos brazos
``python -m showdown.rl.f_bc_report <root> g99,fin g99`` → lo mismo si en la revisión solo siguió ``g99`` (vacío = ninguno)
``python -m showdown.rl.f_bc_report vistazo <root> <brazos>`` → revisión tras 2 semillas (§4.74): brazos que siguen (stdout)
``python -m showdown.rl.f_bc_report next <root> <brazo> <F actual> <mosaico del control>`` → ``f_next.env`` (stdout)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional, Tuple

from showdown.human_bc.level2_report import MARGIN, mcnemar_better, paired_lower
from showdown.rl.qd_ppo import ijk_corte_report as R

SEEDS = (0, 1, 2)
LOOK_SEEDS = SEEDS[:2]   # §4.74: revisión tras las dos primeras semillas
# §4.71: opciones de recompensa que heredan los dos brazos de lo que venga después (F ya terminó la bajada: sin premios desde el inicio)
REWARD = {'g99': "F_RW='--gamma 0.99'\n", 'fin': "F_RW='--dense-until 0.000001'\n"}
# brazo -> (título, columna control, columna brazo, texto de la adopción)
ARMS = {'bch': ("F' con el BC al 50 % frente al 25 % (protocolo §4.61)", 'BC 25 %', 'BC 50 %', 'el mosaico con BC al 50 %'),
        'anc': ("F' con el imitador humano como ancla (protocolo §4.63)", 'Sin ancla', 'Con ancla', 'el ancla humana'),
        'liga': ('F con autojuego y rivales mixtos (protocolo §4.68)', 'Mezcla vigente', 'Mezcla con autojuego',
                 'la mezcla con autojuego'),
        'tac': ('F con entradas nuevas (protocolo §4.69)', 'Entradas de siempre', 'Con el bloque táctico', 'el bloque táctico'),
        'g99': ('F con descuento 0,99 (protocolo §4.71)', 'Descuento 0,95', 'Descuento 0,99', 'el descuento de 0,99'),
        'fin': ('F con premios intermedios que bajan a 0 (protocolo §4.71)', 'Recompensa de siempre', 'Premios que bajan',
                'la recompensa con premios que bajan'),
        'cls': ('F con un BC por arquetipo como rival (protocolo §4.72)', 'BC global', 'BC por arquetipo', 'el BC por arquetipo'),
        'n3': ('E con retornos de 3 pasos (protocolo §4.65)', '1 paso', '3 pasos', 'el retorno de 3 pasos')}
TAGS = {'bch': 'R-FB', 'anc': 'R-FA', 'liga': 'R-FL', 'tac': 'R-OB', 'g99': 'R-RG', 'fin': 'R-RF', 'cls': 'R-AR', 'n3': 'R-EN'}


def switches(root: Path, arm: str) -> Optional[float]:
    """Cambios voluntarios por partida en N2a ``eval_md`` (None si los informes no traen decisiones)."""
    n = games = 0
    for f in sorted(root.glob(f's*/diag/n2amd_{arm}_*.json')):
        d = json.loads(f.read_text(encoding='utf-8'))
        if 'por_rival' not in d:
            return None
        n += sum(int(c.get('cambio_voluntario', 0)) for c in d['por_rival'].values())
        games += len(d['partidas'])
    return n / games if games else None


def head_to_head(root: Path, arm: str) -> Optional[Tuple[int, int]]:
    """(ganadas, jugadas) contra el F de partida, con las semillas juntas."""
    g = [p for f in sorted(root.glob(f's*/diag/h2h_{arm}.json'))
         for p in json.loads(f.read_text(encoding='utf-8'))['partidas']]
    return (sum(p['res'] == 'win' for p in g), len(g)) if g else None


def build(root: Path, arm: str = 'bch') -> Tuple[str, dict]:
    title, c0, c1, what = ARMS[arm]
    tag = TAGS[arm]
    by_seed = [R.groups(root / f's{s}' / 'diag', arm) for s in SEEDS]
    for s, g in zip(SEEDS, by_seed):
        if not all(g[k] for k in ('n2amd', 'n2a', 'n2b')):
            raise FileNotFoundError(f'semilla {s}: faltan evaluaciones pareadas en {root}/s{s}/diag')
    g = {k: [p for x in by_seed for p in x[k]] for k in by_seed[0]}
    for k in ('n2amd', 'n2a'):   # solo H: htr_md también es un BC y podría favorecer al brazo con más BC
        g[f'{k}|solo H'] = [p for s in SEEDS for p in R.pairs(root / f's{s}' / 'diag', k, arm, R.CLASSES, ('mcts_h',))]
    cells = {k: R.cell(v) for k, v in g.items() if v}
    seeds = [R.cell(x['n2amd'])['diff'] for x in by_seed]
    r1 = mcnemar_better(R.wins(g['n2amd']))
    lo_b, lo_a = paired_lower(R.wins(g['n2b'])), paired_lower(R.wins(g['n2a']))
    fb1 = bool(r1['p'] < 0.05 and sum(x > 0 for x in seeds) >= 2)
    fb2 = bool(lo_b['cota'] > MARGIN and lo_a['cota'] > MARGIN)
    data = {'celdas': cells, 'n2amd_por_semilla': seeds, 'mejora': r1, 'cota_n2b': lo_b, 'cota_n2a': lo_a,
            'brazo': arm, 'R-FB1': fb1, 'R-FB2': fb2, 'adopta': fb1 and fb2}
    L = [f'# {title}', '', f'| Grupo | Pares | {c0} | {c1} | Diferencia (IC 95 %) |', '|---|---|---|---|---|']
    L += [f"| {k} | {v['n']} | {v['control']:.1f} % | {v['qd']:.1f} % | {v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}] |"
          for k, v in cells.items()]
    sw = {a: switches(root, a) for a in ('ctl', arm)}
    hh = {a: head_to_head(root, a) for a in ('ctl', arm)}
    data['cambios_por_partida'], data['contra_F_de_partida'] = sw, hh
    if None not in sw.values() or None not in hh.values():
        L += ['', f'| Descriptivo (no decide) | {c0} | {c1} |', '|---|---|---|']
    if None not in sw.values():
        L.append(f"| Cambios voluntarios por partida | {sw['ctl']:.2f} | {sw[arm]:.2f} |")
    if None not in hh.values():
        L.append('| Gana al F de partida | ' + ' | '.join(f'{100 * w / n:.1f} % (n = {n})' for w, n in (hh['ctl'], hh[arm])) + ' |')
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L += ['', '| Regla | Indicador | Resultado |', '|---|---|---|',
          f"| {tag}1 | p = {r1['p']:.4f}; por semilla {', '.join(f'{x:+.1f}' for x in seeds)} | {ok(fb1)} |",
          f"| {tag}2 | cota N2b {lo_b['cota']:+.1f}, N2a {lo_a['cota']:+.1f} (> {MARGIN}) | {ok(fb2)} |", '',
          f"Decisión: {'se adopta ' + what if data['adopta'] else 'no se adopta'}.", '']
    return '\n'.join(L), data


def look(root: Path, arms: Tuple[str, ...]) -> Tuple[str, dict]:
    """Revisión de §4.74: con 2 semillas, sigue el brazo que gana más que el control en N2a ``eval_md`` (diferencia > 0).

    Solo puede parar, nunca adoptar: no aumenta la probabilidad de adoptar algo que no mejora.
    """
    out = {}
    for a in arms:
        by = [R.pairs(root / f's{s}' / 'diag', 'n2amd', a, R.CLASSES, R.UNSEEN) for s in LOOK_SEEDS]
        if not all(by) or len({len(x) for x in by}) != 1:
            raise FileNotFoundError(f'{a}: evaluaciones pareadas incompletas en {root}')
        c = R.cell([p for x in by for p in x])
        out[a] = {**c, 'por_semilla': [R.cell(x)['diff'] for x in by], 'sigue': c['diff'] > 0}
    L = ['# Revisión tras 2 semillas (protocolo §4.74)', '',
         '| Brazo | Pares | Control | Brazo nuevo | Diferencia (IC 95 %) | Por semilla | ¿Sigue? |', '|---|---|---|---|---|---|---|']
    L += [f"| {a} | {c['n']} | {c['control']:.1f} % | {c['qd']:.1f} % | {c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] | "
          f"{', '.join(f'{x:+.1f}' for x in c['por_semilla'])} | {'sí' if c['sigue'] else 'no'} |" for a, c in out.items()]
    return '\n'.join(L + ['']), {'brazos': out, 'siguen': [a for a in arms if out[a]['sigue']]}


def stopped(root: Path, arms: Tuple[str, ...]) -> Tuple[str, dict]:
    """Informe cuando ningún brazo pasa la revisión: no se adopta nada y F sigue igual."""
    d = json.loads((root / 'vistazo.json').read_text(encoding='utf-8'))
    if d['siguen'] or set(d['brazos']) != set(arms):
        raise ValueError(f'la revisión no paró todos los brazos: {d["siguen"]}')
    md = (root / 'vistazo.md').read_text(encoding='utf-8')
    return md + '\nDecisión: no se adopta (parada temprana).\n', {
        'parada': True, 'vistazo': d['brazos'], 'brazo': None, 'adopta': False, 'R-FB1': False, 'R-FB2': None}


def build_many(root: Path, arms: Tuple[str, ...], kept: Optional[Tuple[str, ...]] = None) -> Tuple[str, dict]:
    """Varios brazos contra el mismo control: Holm en la prueba de mejora; el resto de las reglas, como ``build``.

    ``kept``: los que pasaron la revisión de §4.74. Los parados cuentan en Holm con p = 1.
    """
    from showdown.human_bc.bc_pretrain_report import holm
    kept = arms if kept is None else kept
    res = {a: build(root, a) for a in kept}
    h = holm({a: res[a][1]['mejora']['p'] if a in res else 1.0 for a in arms})
    L, out = [], {}
    for a in kept:
        md, d = res[a]
        d['p_holm'] = h[a]['p_holm']
        d['R-FB1'] = bool(h[a]['pasa'] and sum(x > 0 for x in d['n2amd_por_semilla']) >= 2)
        d['adopta'] = d['R-FB1'] and d['R-FB2']
        out[a] = d
        L += [md.rsplit('| Regla |', 1)[0].rstrip(), '']
    L += ['## Decisión (Holm, m = %d)' % len(arms), '', '| Brazo | p | p Holm | Mejora | Sin retroceso | Se adopta |', '|---|---|---|---|---|---|']
    ok = lambda b: '✅' if b else '❌'  # noqa: E731
    L += [f"| {a} | {d['mejora']['p']:.4f} | {d['p_holm']:.4f} | {TAGS[a]}1 {ok(d['R-FB1'])} | {TAGS[a]}2 {ok(d['R-FB2'])} | {ok(d['adopta'])} |"
          for a, d in out.items()]
    L += [f'| {a} | — | — | parado en la revisión (§4.74) | — | ❌ |' for a in arms if a not in kept]
    win = [a for a in kept if out[a]['adopta']]
    best = max(win, key=lambda a: out[a]['celdas']['n2amd']['diff']) if win else None
    L += ['', f'Sigue: {ARMS[best][3] if best else "la recompensa de siempre"}.', '']
    return '\n'.join(L), {'brazos': out, 'brazo': best, 'adopta': bool(best), 'parados': [a for a in arms if a not in kept],
                          'R-FB1': {a: d['R-FB1'] for a, d in out.items()}, 'R-FB2': {a: d['R-FB2'] for a, d in out.items()}}


def next_env(root: Path, arm: str, f_now: str, mosaic: str) -> str:
    """F y mosaico que usa lo que viene después. La semilla se elige por el puntaje de validación del entrenador."""
    # 'liga' no se hereda como mosaico: solo la entiende train2 --control; I/J/K siguen con el anterior.
    d = json.loads((root / 'f_bc.json').read_text(encoding='utf-8'))
    if not d['adopta']:
        return f'F_CK={f_now}\nMOS={mosaic}\n'
    if ',' in arm:
        arm = d['brazo']
    val = {s: json.loads((root / f's{s}' / arm / 'summary.json').read_text(encoding='utf-8'))['reeval'][0]['score'] for s in SEEDS}
    best = max(SEEDS, key=lambda s: val[s])
    return f"F_CK={root}/s{best}/{arm}/final.pt\nMOS={'humano' if arm == 'bch' else mosaic}\n" + REWARD.get(arm, '')


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a[0] == 'next':
        print(next_env(Path(a[1]), a[2], a[3], a[4]), end='')
        return 0
    if a[0] == 'vistazo':
        root = Path(a[1])
        md, data = look(root, tuple(a[2].split(',')))
        (root / 'vistazo.md').write_text(md, encoding='utf-8')
        (root / 'vistazo.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        print(' '.join(data['siguen']))
        return 0
    root = Path(a[0])
    arm = a[1] if len(a) > 1 else 'bch'
    arms = tuple(arm.split(','))
    kept = arms if len(a) < 3 else tuple(x for x in a[2].split(',') if x)
    if not set(kept) <= set(arms):
        raise ValueError(f'brazos desconocidos: {kept}')
    md, data = stopped(root, arms) if not kept else build_many(root, arms, kept) if len(arms) > 1 else build(root, arm)
    (root / 'f_bc.md').write_text(md, encoding='utf-8')
    (root / 'f_bc.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
