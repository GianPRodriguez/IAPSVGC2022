"""Informe de ``ladder_switches``: cambios claramente mejores, qué hizo cada lado y cuánto reacciona la red (solo agregados).

    python scripts/online/ladder_switches_report.py x.npz [--human hum.npy]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from showdown.human_bc.switch_value import FIELD, action, options  # noqa: E402

H = ('puede', 'peligro', 'claro', 'amplio', 'accion', 'rating', 'gano', 'turno', 'grupo', 'partida', 'vivos', 'vivos_r', 'vida', 'vida_r', 'hueco',
     'amenaza', 'amenaza_banca')
SITS = (('Cualquier turno en que podía cambiar', lambda d: d['puede']), ('Sin peligro de caer', lambda d: d['puede'] & ~d['peligro']),
        ('En peligro, sin cambio claro', lambda d: d['peligro'] & ~d['claro']), ('**Cambio claramente mejor**', lambda d: d['claro']),
        ('Cambio mejor, criterio amplio', lambda d: d['amplio']))


def table(z) -> dict:
    """Una fila por hueco y decisión."""
    obs = z['obs'].astype(np.float32)
    F, m = obs[:, FIELD:FIELD + 48], z['meta']
    parts = []
    for s, o in enumerate(options(obs, z['m0'], z['m1'])):
        parts.append({**o, 'accion': action(z[f'y{s}'], obs, s, 24), 'agente': m[:, 0], 'yo': m[:, 1] == 1, 'turno': m[:, 3], 'gano': m[:, 4],
                      'grupo': m[:, 6], 'partida': m[:, 5] * 10 + m[:, 2], 'cae': m[:, 7 + s] == 1, 'prob': z['prob'][:, s],
                      'vivos': F[:, 28], 'vivos_r': F[:, 30], 'vida': F[:, 29], 'vida_r': F[:, 31], 'hueco': np.full(len(obs), s)})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def human(path: str) -> dict:
    a = np.load(path)
    d = {k: a[:, i] for i, k in enumerate(H)}
    for k in ('puede', 'peligro', 'claro', 'amplio'):
        d[k] = d[k] > 0
    d['partida'] = np.unique(np.column_stack([d['partida'], d['grupo']]), axis=0, return_inverse=True)[1].reshape(-1)   # cada jugador aparte
    return d


def boot(num, den, group, reps=2000, seed=0):
    """Proporción (%) e IC 95 % remuestreando grupos (jugadores)."""
    u, g = np.unique(group, return_inverse=True)
    a, b = np.bincount(g, num, len(u)), np.bincount(g, den, len(u))
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), reps)
    r = (w @ a) / np.maximum(w @ b, 1e-9)
    return 100 * a.sum() / max(b.sum(), 1), 100 * np.quantile(r, .025), 100 * np.quantile(r, .975)


def fmt(t):
    return f'{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]'


def share(d, sel, what):
    return fmt(boot(what[sel].astype(float), np.ones(int(sel.sum())), d['grupo'][sel])) if sel.sum() else '—'


def win_effect(d, sel) -> str:
    """Diferencia de victorias entre cambiar y no cambiar en la misma situación, ajustada por la ventaja y el turno (mínimos cuadrados)."""
    ok = sel & (d['gano'] >= 0)
    if ok.sum() < 100:
        return '—'
    sw = (d['accion'][ok] == 1).astype(float)
    X = np.column_stack([sw, np.ones(ok.sum()), d['vivos'][ok], d['vivos_r'][ok], d['vida'][ok], d['vida_r'][ok], np.minimum(d['turno'][ok], 8)]).astype(float)
    y, g = d['gano'][ok].astype(float), np.unique(d['grupo'][ok], return_inverse=True)[1]
    k = g.max() + 1
    XX = np.zeros((k, 7, 7))
    np.add.at(XX, g, X[:, :, None] * X[:, None, :])
    Xy = np.zeros((k, 7))
    np.add.at(Xy, g, X * y[:, None])
    fit = lambda w: np.linalg.lstsq(np.tensordot(w, XX, 1), w @ Xy, rcond=None)[0][0]  # noqa: E731
    rng = np.random.default_rng(0)
    b = [fit(np.bincount(rng.integers(0, k, k), minlength=k).astype(float)) for _ in range(500)]
    return f'{100 * fit(np.ones(k)):+.1f} [{100 * np.quantile(b, .025):+.1f}, {100 * np.quantile(b, .975):+.1f}]'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('npz')
    ap.add_argument('--human')
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding='utf-8')
    d = table(np.load(a.npz))
    who = [('Agente', d, d['yo']), ('Rival del ladder', d, ~d['yo'])]
    if a.human:
        h = human(a.human)
        who += [('Humanos M-D del BC', h, np.ones(len(h['puede']), bool))]
    games = {n: len(np.unique(x['partida'][s])) for n, x, s in who}
    L = ['| Situación (por Pokémon activo y turno) | ' + ' | '.join(f'{n}: por partida' for n, _, _ in who) + ' |', '|---|' + '---|' * len(who)]
    for t, f in SITS:
        L.append(f'| {t} | ' + ' | '.join(f'{(f(x) & s).sum() / games[n]:.2f}' for n, x, s in who) + ' |')
    L.append('| Partidas | ' + ' | '.join(str(games[n]) for n, _, _ in who) + ' |')
    L.append('| Partidas con al menos un cambio claro | ' + ' | '.join(f"{100 * len(np.unique(x['partida'][s & x['claro']])) / games[n]:.0f} %" for n, x, s in who) + ' |')
    L += ['', '| Cambió, % de las veces | ' + ' | '.join(n for n, _, _ in who) + ' |', '|---|' + '---|' * len(who)]
    for t, f in SITS:
        L.append(f'| {t} | ' + ' | '.join(share(x, f(x) & s, x['accion'] == 1) for n, x, s in who) + ' |')
    L += ['', '| Con un cambio claramente mejor, hizo | ' + ' | '.join(n for n, _, _ in who) + ' |', '|---|' + '---|' * len(who)]
    for v, t in ((1, 'Cambiar'), (2, 'Protect'), (0, 'Atacar u otro movimiento'), (3, 'No llegó a actuar')):
        L.append(f'| {t} | ' + ' | '.join(share(x, x['claro'] & s, x['accion'] == v) for n, x, s in who) + ' |')
    L += ['', '| El activo cayó ese turno, % | Agente | Rival del ladder |', '|---|---|---|']
    stay = d['accion'] != 1
    for t, sel in (('En peligro con cambio claro, y se quedó', d['claro'] & stay), ('Lo mismo, sin contar Protect', d['claro'] & stay & (d['accion'] != 2)),
                   ('En peligro sin cambio claro, y se quedó', d['peligro'] & ~d['claro'] & stay), ('Sin peligro de uno solo, pero sí de los dos juntos, y se quedó', d['doble'] & stay),
                   ('Sin ningún peligro, y se quedó', d['puede'] & ~d['peligro'] & ~d['doble'] & stay),
                   ('Con cambio claro, y cambió (cae el que entra)', d['claro'] & ~stay)):
        L.append(f'| {t} | {share(d, sel & d["yo"], d["cae"])} | {share(d, sel & ~d["yo"], d["cae"])} |')
    n_t = {w: len(np.unique(d['partida'][d['yo'] == w])) for w in (True, False)}
    L.append(f"| Caídas por partida en ese caso de los dos juntos | {(d['doble'] & stay & d['cae'] & d['yo']).sum() / n_t[True]:.2f} | {(d['doble'] & stay & d['cae'] & ~d['yo']).sum() / n_t[False]:.2f} |")
    L.append(f"| Caídas por partida con cambio claro ignorado | {(d['claro'] & stay & d['cae'] & d['yo']).sum() / n_t[True]:.2f} | {(d['claro'] & stay & d['cae'] & ~d['yo']).sum() / n_t[False]:.2f} |")
    L += ['', '| Ganar tras cambiar frente a quedarse, puntos ajustados por ventaja | ' + ' | '.join(n for n, _, _ in who) + ' |', '|---|' + '---|' * len(who)]
    for t, f in SITS[2:]:
        L.append(f'| {t} | ' + ' | '.join(win_effect(x, f(x) & s) for n, x, s in who) + ' |')
    if np.isfinite(d['prob']).any():
        L += ['', '| Probabilidad de cambiar que da la red, % | ' + ' | '.join(f"{x}'" for x in 'FIJK') + ' |', '|---|---|---|---|---|']
        for t, f in SITS:
            L.append(f'| {t} | ' + ' | '.join(f"{100 * np.nanmean(d['prob'][f(d) & d['yo'] & (d['agente'] == i)]):.1f}" for i in range(4)) + ' |')
    top = [g for g, _ in sorted(((g, len(np.unique(d['partida'][d['grupo'] == g]))) for g in np.unique(d['grupo'])), key=lambda t: -t[1])[:3]]
    r = ~np.isin(d['grupo'], top)
    L += ['', f"Sin los 3 rivales más repetidos ({len(np.unique(d['partida'][r]))} partidas), con cambio claro cambió: agente "
              f"{share(d, d['claro'] & d['yo'] & r, d['accion'] == 1)}, rival {share(d, d['claro'] & ~d['yo'] & r, d['accion'] == 1)}."]
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    sys.exit(main())
