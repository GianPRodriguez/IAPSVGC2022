"""Diagnóstico del nivel 2 (protocolo §4.36): por qué el BC en la mezcla no mejora contra arquetipos.

Lee lo que dejó el nivel 2 en ``DIR`` (``~/iapsvgc_runs/bc_nivel2``):
- ``<fam>_<brazo>_s<k>/train_meta.json`` y ``train_metrics.jsonl`` (D1, D5 logs);
- ``<fam>_<brazo>_s<k>.txt`` (``wr_human_`` de DDQN, D5);
- ``diag/n2a_*``, ``diag/desc_*`` (D1 activación, D2, D3, D7);
- ``curva/*.json`` (D5, partidas nuevas contra ``k_tr_arq``) y ``obs/*.json`` (D6).
Escribe ``diagnostico.json`` y ``diagnostico.md``.

    python -m showdown.human_bc.level2_diag ~/iapsvgc_runs/bc_nivel2
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from showdown.human_bc.level2_report import FAMS, SEEDS, UNSEEN, _load, arms, games, mcnemar_better, pairs, paired_lower

CLASSES = ('clima', 'trick_room', 'tailwind')
ACT_KEY = {'clima': 'clima_activado', 'trick_room': 'trick_room_activado', 'tailwind': 'tailwind_activado'}
Z95_2 = 1.959963984540054
Z95_1 = 1.6448536269514722
Z80 = 0.8416212335729143
CURVE_CKPTS = ('ini', 'phase0', 's250k', 's500k', 's750k', 'final')
EASY = 0.70
DOSE_REL = 0.25
DOSE_ABS = 0.05
PREVIEW_MIN_N = 30
PREVIEW_GAP = 10.0
POWER_EFFECT = 3.0
BOOT = 2000


# --------------------------------------------------------------------------- #
# utilidades estadísticas
# --------------------------------------------------------------------------- #

def paired_ci(pr: Sequence[Tuple[int, int]], z: float = Z95_2) -> dict:
    """Diferencia pareada (segundo − primero) en pts con IC bilateral."""
    n = len(pr)
    if not n:
        return {'n': 0, 'a': float('nan'), 'b': float('nan'), 'diff': float('nan'), 'lo': float('nan'),
                'hi': float('nan')}
    n10 = sum(1 for x, y in pr if y and not x)
    n01 = sum(1 for x, y in pr if x and not y)
    d = (n10 - n01) / n
    se = math.sqrt(max(0.0, n10 + n01 - (n10 - n01) ** 2 / n)) / n
    return {'n': n, 'a': 100.0 * sum(x for x, _ in pr) / n, 'b': 100.0 * sum(y for _, y in pr) / n,
            'diff': 100 * d, 'lo': 100 * (d - z * se), 'hi': 100 * (d + z * se), 'discordantes': (n10 + n01) / n}


def chi2_test(table: List[List[int]]) -> Tuple[float, float]:
    rows = [r for r in table if sum(r) > 0]
    cols = [j for j in range(len(rows[0]) if rows else 0) if sum(r[j] for r in rows) > 0]
    if len(rows) < 2 or len(cols) < 2:
        return float('nan'), float('nan')
    from scipy.stats import chi2_contingency
    chi, p, _dof, _e = chi2_contingency([[r[j] for j in cols] for r in rows])
    return float(chi), float(p)


def mutual_info(table: List[List[int]]) -> float:
    n = sum(map(sum, table))
    if not n:
        return float('nan')
    rs = [sum(r) for r in table]
    cs = [sum(r[j] for r in table) for j in range(len(table[0]))]
    mi = 0.0
    for i, r in enumerate(table):
        for j, x in enumerate(r):
            if x:
                mi += x / n * math.log2(x * n / (rs[i] * cs[j]))
    return mi


# --------------------------------------------------------------------------- #
# D1. Dosis efectiva
# --------------------------------------------------------------------------- #

def episodes(run_dir: Path) -> Dict[str, int]:
    meta = _load(run_dir / 'train_meta.json') or {}
    tot: Counter = Counter()
    for ph in meta.get('phase_log') or []:
        tot.update({k: int(v) for k, v in (ph.get('ep_counts') or {}).items()})
    return dict(tot)


def class_mix() -> Dict[str, Dict[str, float]]:
    """P(clase del equipo rival | rival) en el entrenamiento (como lo elige ``pokeenv_backend``)."""
    from showdown.human_bc.foe import human_team_prob
    from showdown.human_bc.teams import human_teams
    from showdown.rl.foe_pool import _plan_class, arq4_weights, base_pool, training_split
    pool = base_pool(training_split())

    def dist(teams, w=None) -> Dict[str, float]:
        w = w or [1.0] * len(teams)
        acc: Dict[str, float] = defaultdict(float)
        for tm, x in zip(teams, w):
            acc[_plan_class(tm)] += x
        s = sum(acc.values()) or 1.0
        return {k: v / s for k, v in acc.items()}
    uni = dist(pool)
    hum = dist(human_teams())
    p = human_team_prob()
    bc = {k: p * hum.get(k, 0.0) + (1 - p) * uni.get(k, 0.0) for k in set(uni) | set(hum)}
    return {'uniforme': uni, 'human_bc': bc, 'greedy_joint_arq4': dist(pool, arq4_weights(pool)),
            'humanos': hum, 'p_humano': p}


def activation(diag: Path) -> Dict[str, Dict[str, Optional[float]]]:
    """P(el rival activa su plan | clase) medida en las partidas descriptivas del nivel 2 (los dos brazos)."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for foe in ('human_bc', 'greedy_joint_arq4'):
        out[foe] = {}
        for cls in CLASSES:
            n = k = 0
            for f in diag.glob(f'desc_*_{cls}.json'):
                for g in (_load(f) or {}).get('partidas') or []:
                    if g.get('rival') != foe:
                        continue
                    n += 1
                    k += int(((g.get('eventos') or {}).get('rival') or {}).get(ACT_KEY[cls], 0) > 0)
            out[foe][cls] = k / n if n else None
    return out


def dose(root: Path, mix: Dict[str, Dict[str, float]], act: Dict[str, Dict[str, Optional[float]]]) -> dict:
    """Partidas de entrenamiento con el plan rival activo, por familia, brazo y clase (cota baja / alta)."""
    res: dict = {}
    for fam, _name in FAMS:
        res[fam] = {}
        for arm in arms():
            acc = {cls: [0.0, 0.0] for cls in CLASSES}
            tot = 0
            n_runs = 0
            for s in SEEDS:
                ep = episodes(root / f'{fam}_{arm}_s{s}')
                if not ep:
                    continue
                n_runs += 1
                tot += sum(ep.values())
                for cls in CLASSES:
                    for foe, n in ep.items():
                        if foe == 'human_bc':
                            lo = hi = n * mix['human_bc'].get(cls, 0.0) * (act['human_bc'][cls] or 0.0)
                        elif foe == 'greedy_joint_arq4':
                            lo = hi = n * mix['greedy_joint_arq4'].get(cls, 0.0) * (act['greedy_joint_arq4'][cls] or 0.0)
                        elif foe == 'greedy_joint_arq3':  # sin medición: entre 0 y la tasa del nivel 4
                            lo, hi = 0.0, n * mix['uniforme'].get(cls, 0.0) * (act['greedy_joint_arq4'][cls] or 0.0)
                        else:
                            lo = hi = 0.0
                        acc[cls][0] += lo
                        acc[cls][1] += hi
            res[fam][arm] = {'corridas': n_runs, 'episodios': tot / max(1, n_runs),
                             'activas': {c: [v / max(1, n_runs) for v in acc[c]] for c in CLASSES}}
        c5, b5 = (res[fam].get(x) for x in arms())
        if c5 and b5 and c5['corridas'] and b5['corridas']:
            inc = {}
            for cls in CLASSES:
                (clo, chi), (blo, bhi) = c5['activas'][cls], b5['activas'][cls]
                # incremento relativo con la cota baja de los dos y con la alta de los dos
                inc[cls] = [(blo - clo) / clo if clo else float('inf'), (bhi - chi) / chi if chi else float('inf')]
            add = [sum(b5['activas'][c][i] - c5['activas'][c][i] for c in CLASSES) / b5['episodios']
                   for i in (0, 1)]
            verdict = [all(inc[c][i] < DOSE_REL for c in CLASSES) or add[i] < DOSE_ABS for i in (0, 1)]
            res[fam]['incremento_relativo'] = inc
            res[fam]['incremento_sobre_episodios'] = add
            res[fam]['insuficiente'] = (True if all(verdict) else False if not any(verdict) else None)
    return res


# --------------------------------------------------------------------------- #
# D2. Contrajuego
# --------------------------------------------------------------------------- #

def _act_reader(d: Optional[dict]) -> Dict[Tuple[str, int], int]:
    out = {}
    for g in (d or {}).get('partidas') or []:
        cls = g.get('clase')
        if cls in ACT_KEY:
            out[(g.get('rival'), int(g.get('g', -1)))] = int(
                ((g.get('eventos') or {}).get('rival') or {}).get(ACT_KEY[cls], 0) > 0)
    return out


def _ctx_units(diag: Path, prefix: str, fam: str) -> List[Tuple[dict, dict]]:
    """Unidades (semilla, clase) con el bloque de contexto de C5 y de BC5."""
    out = []
    for s in SEEDS:
        for c in CLASSES:
            ca, cb = arms()
            a = (_load(diag / f'{prefix}_{fam}_{ca}_s{s}_{c}.json') or {}).get('contexto')
            b = (_load(diag / f'{prefix}_{fam}_{cb}_s{s}_{c}.json') or {}).get('contexto')
            if a and b:
                out.append((a, b))
    return out


def _ratio(units, arm: int, ctx: str, num: str, den: str) -> float:
    n = sum(float((u[arm].get(ctx) or {}).get(num, 0)) for u in units)
    d = sum(float((u[arm].get(ctx) or {}).get(den, 0)) for u in units)
    return n / d if d else float('nan')


def boot_diff(units, ctx: str, num: str, den: str, seed: int = 0) -> dict:
    import numpy as np
    a, b = _ratio(units, 0, ctx, num, den), _ratio(units, 1, ctx, num, den)
    if not units or a != a or b != b:
        return {'unidades': len(units), 'c5': a, 'bc5': b, 'diff': float('nan'), 'lo': float('nan'),
                'hi': float('nan')}
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(BOOT):
        idx = rng.integers(0, len(units), len(units))
        u = [units[i] for i in idx]
        x, y = _ratio(u, 0, ctx, num, den), _ratio(u, 1, ctx, num, den)
        if x == x and y == y:
            ds.append(y - x)
    lo, hi = (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))) if ds else (float('nan'),) * 2
    return {'unidades': len(units), 'c5': a, 'bc5': b, 'diff': b - a, 'lo': lo, 'hi': hi}


def win_by_activation(diag: Path, fam: str, prefix: str = 'n2a') -> Dict[str, Dict[str, List[int]]]:
    out: Dict[str, Dict[str, List[int]]] = {}
    for arm in arms():
        acc = {'con_plan': [0, 0], 'sin_plan': [0, 0]}
        for f in diag.glob(f'{prefix}_{fam}_{arm}_s*_*.json'):
            for g in (_load(f) or {}).get('partidas') or []:
                cls = g.get('clase')
                if cls not in ACT_KEY or g.get('rival') not in UNSEEN:
                    continue
                on = ((g.get('eventos') or {}).get('rival') or {}).get(ACT_KEY[cls], 0) > 0
                k = 'con_plan' if on else 'sin_plan'
                acc[k][0] += int(g.get('res') == 'win')
                acc[k][1] += 1
        out[arm] = acc
    return out


def counterplay(diag: Path) -> dict:
    res: dict = {}
    for fam, _name in FAMS:
        r: dict = {}
        r['D2a'] = paired_ci(pairs(diag, 'n2a', fam, CLASSES, _act_reader, UNSEEN))
        r['D2a_por_clase'] = {c: paired_ci(pairs(diag, 'n2a', fam, (c,), _act_reader, UNSEEN)) for c in CLASSES}
        r['D2a_k_tr_arq'] = paired_ci(pairs(diag, 'desc', fam, CLASSES, _act_reader, ('human_bc',)))
        units = _ctx_units(diag, 'n2a', fam)
        r['D2b'] = {ctx: boot_diff(units, ctx, 'al_que_activa_trick_room', 'esperado_trick_room')
                    for ctx in ('rival_puede_trick_room', 'turno_1')}
        r['D2c'] = boot_diff(units, 'rival_trick_room', 'protect', 'decisiones')
        r['D2d'] = win_by_activation(diag, fam)
        good = (r['D2a']['hi'] < 0) or any(v['lo'] > 0 for v in r['D2b'].values()) or (r['D2c']['lo'] > 0)
        r['hubo_contrajuego'] = bool(good)
        res[fam] = r
    return res


# --------------------------------------------------------------------------- #
# D3. Vista previa frente a combate
# --------------------------------------------------------------------------- #

def lead(form: str) -> Optional[str]:
    return ''.join(sorted(form[:2])) if form and len(form) >= 2 else None


def preview(diag: Path) -> dict:
    res: dict = {}
    same = tot = 0
    for fam, _ in FAMS:
        for s in SEEDS:
            for c in CLASSES:
                ca, cb = arms()
                a = {(g.get('rival'), g.get('g')): g.get('formacion')
                     for g in (_load(diag / f'n2a_{fam}_{ca}_s{s}_{c}.json') or {}).get('partidas') or []}
                b = {(g.get('rival'), g.get('g')): g.get('formacion')
                     for g in (_load(diag / f'n2a_{fam}_{cb}_s{s}_{c}.json') or {}).get('partidas') or []}
                for k in set(a) & set(b):
                    if a[k] and b[k]:
                        tot += 1
                        same += int(a[k] == b[k])
    res['D3a'] = {'pares': tot, 'misma_formacion': 100.0 * same / tot if tot else float('nan')}
    # D3b: abridores por clase (todas las partidas N2a, las dos familias y brazos; vista previa común).
    by_cls: Dict[str, Counter] = {c: Counter() for c in CLASSES}
    rows: Dict[Tuple[str, str], Dict[str, List[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for f in diag.glob('n2a_*.json'):
        fam = f.name.split('_')[1]
        for g in (_load(f) or {}).get('partidas') or []:
            c, ld = g.get('clase'), lead(g.get('formacion') or '')
            if c not in by_cls or not ld:
                continue
            by_cls[c][ld] += 1
            rows[(fam, c)][ld][0] += int(g.get('res') == 'win')
            rows[(fam, c)][ld][1] += 1
    leads = sorted(set().union(*[set(v) for v in by_cls.values()]))
    table = [[by_cls[c][ld] for ld in leads] for c in CLASSES]
    chi, p = chi2_test(table)
    res['D3b'] = {'abridores': {c: dict(by_cls[c].most_common(5)) for c in CLASSES}, 'chi2': chi, 'p': p,
                  'info_mutua_bits': mutual_info(table) if leads else float('nan'),
                  'distintos': {c: len(by_cls[c]) for c in CLASSES}}
    d3c: dict = {}
    cand = False
    for (fam, c), lr in sorted(rows.items()):
        big = {ld: v for ld, v in lr.items() if v[1] >= PREVIEW_MIN_N}
        if len(big) < 2:
            d3c[f'{fam}_{c}'] = {'abridores_con_n': len(big), 'p': float('nan')}
            continue
        chi_c, p_c = chi2_test([[v[0], v[1] - v[0]] for v in big.values()])
        most = max(big, key=lambda k: big[k][1])
        best = max(big, key=lambda k: big[k][0] / big[k][1])
        gap = 100.0 * (big[best][0] / big[best][1] - big[most][0] / big[most][1])
        d3c[f'{fam}_{c}'] = {'abridores_con_n': len(big), 'p': p_c, 'mas_usado': most,
                             'wr_mas_usado': 100.0 * big[most][0] / big[most][1], 'mejor': best,
                             'wr_mejor': 100.0 * big[best][0] / big[best][1], 'brecha': gap,
                             'n_mas_usado': big[most][1], 'n_mejor': big[best][1]}
        cand |= (p_c == p_c and p_c < 0.05 and gap >= PREVIEW_GAP)
    res['D3c'] = d3c
    res['candidata'] = bool(cand)
    return res


# --------------------------------------------------------------------------- #
# D5. Curva contra el compañero
# --------------------------------------------------------------------------- #

def _curve_games(cdir: Path, fam: str, tag: str, s: int) -> Dict[Tuple[str, int], int]:
    out = {}
    for c in CLASSES:
        for (rv, g), w in games(_load(cdir / f'{fam}_{tag}_s{s}_{c}.json')).items():
            out[(c, g)] = w
    return out


def curve(root: Path) -> dict:
    cdir = root / 'curva'
    res: dict = {}
    for fam, _ in FAMS:
        r: dict = {'por_paso': {}}
        for arm in arms():
            r['por_paso'][arm] = {}
            for ck in CURVE_CKPTS:
                tag = 'ini' if ck == 'ini' else f'{arm}_{ck}'
                w = [x for s in SEEDS for x in _curve_games(cdir, fam, tag, s).values()]
                r['por_paso'][arm][ck] = {'n': len(w), 'wr': 100.0 * sum(w) / len(w) if w else float('nan')}

        def pr(tag_a, tag_b):
            out = []
            for s in SEEDS:
                a, b = _curve_games(cdir, fam, tag_a, s), _curve_games(cdir, fam, tag_b, s)
                out += [(a[k], b[k]) for k in sorted(set(a) & set(b))]
            return out
        ca, cb = arms()
        r['ganancia'] = {arm: paired_ci(pr('ini', f'{arm}_final')) for arm in (ca, cb)}
        r['dif_ganancias'] = paired_ci(pr(f'{ca}_final', f'{cb}_final'))  # el inicio es común a los dos brazos
        ini = r['por_paso'][ca]['ini']['wr']
        r['compañero_facil'] = bool(ini == ini and ini >= 100 * EASY)
        r['no_aprende'] = bool(r['dif_ganancias']['n'] and not r['dif_ganancias']['lo'] > 0)
        res[fam] = r
    return res


def training_logs(root: Path) -> dict:
    out: dict = {'ddqn_wr_human': {}, 'ppo_fase0': {}}
    for s in SEEDS:
        txt = root / f'ddqn_BC5_s{s}.txt'
        if txt.is_file():
            xs = [float(x) for x in re.findall(r'wr_human_=([0-9.]+)', txt.read_text(encoding='utf-8', errors='replace'))]
            if xs:
                k = max(1, len(xs) // 10)
                out['ddqn_wr_human'][f's{s}'] = {'inicio': sum(xs[:k]) / k, 'final': sum(xs[-k:]) / k, 'n': len(xs)}
        m = root / f'ppo_BC5_s{s}' / 'train_metrics.jsonl'
        if m.is_file():
            ups = []
            for line in m.read_text(encoding='utf-8').splitlines():
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get('kind') == 'update' and int(d.get('step', 0)) <= 50_000:
                    wr = (d.get('series') or {}).get('wr_partida_1')
                    if wr is not None:
                        ups.append(float(wr))
            if ups:
                out['ppo_fase0'][f's{s}'] = {'inicio': ups[0], 'final': ups[-1], 'n': len(ups)}
    return out


# --------------------------------------------------------------------------- #
# D6 y D7
# --------------------------------------------------------------------------- #

def obs_checks(root: Path) -> dict:
    from showdown.human_bc.obs_check import summarize
    tot: Counter = Counter()
    files = sorted((root / 'obs').glob('*.json'))
    for f in files:
        tot.update(((_load(f) or {}).get('obs_check') or {}).get('conteos') or {})
    s = summarize(dict(tot))
    fails = [k for k, v in s['cumple'].items() if not v and not k.startswith('turnos_terreno')]
    # Señales del bloque de plan del BC que la obs de PPO / DDQN no trae (juicio declarado, §4.36 D6).
    missing = ['clase de plan del equipo rival y su encaje (lo infiere desde la hoja abierta)',
               'quién del rival activa el plan y si ya lo intentó (el BC lo recibe explícito)']
    if 'plan_rival_clase' in s['coincidencia']:  # §4.37: la obs trae el bloque de plan del rival
        missing = []
    if any(k.startswith('turnos_') and k != 'turnos_terreno' and not v for k, v in s['cumple'].items()):
        missing.insert(0, 'turnos restantes de trick room / clima / tailwind (la obs los define pero llegan en 0)')
    return {'archivos': len(files), **s, 'fallan': fails, 'senales_faltantes': missing,
            'falta_observacion': bool(fails)}


def power(root: Path) -> dict:
    diag = root / 'diag'
    from showdown.human_bc.level2_report import NI_FOES, series
    res: dict = {}
    for fam, _ in FAMS:
        r = {}
        for key, pr in (('N2a', pairs(diag, 'n2a', fam, CLASSES, games, UNSEEN)),
                        ('N2b', pairs(diag, 'n2b', fam, ('',), games, NI_FOES)),
                        ('N2c', pairs(diag, 'n2c', fam, CLASSES, series, UNSEEN))):
            ci = paired_ci(pr)
            n, pd = ci['n'], ci.get('discordantes', float('nan'))
            mde = 100 * (Z95_1 + Z80) * math.sqrt(pd / n) if n else float('nan')
            need = {f'{e:g}': (math.ceil(((Z95_1 + Z80) ** 2) * pd / (e / 100) ** 2) if n else None) for e in (2.0, 3.0)}
            r[key] = {**ci, 'efecto_minimo_detectable': mde, 'n_necesario': need}
        r['falta_poder'] = bool(r['N2a']['n'] and r['N2a']['hi'] >= POWER_EFFECT)
        res[fam] = r
    return res


# --------------------------------------------------------------------------- #
# informe
# --------------------------------------------------------------------------- #

def build(root: Path) -> Tuple[str, dict]:
    diag = root / 'diag'
    try:
        mix = class_mix()
    except Exception as e:  # noqa: BLE001
        mix = {'error': str(e), 'uniforme': {}, 'human_bc': {}, 'greedy_joint_arq4': {}}
    act = activation(diag)
    res = {'D1': {'mezcla_de_clases': mix, 'activacion': act, 'dosis': dose(root, mix, act)},
           'D2': counterplay(diag), 'D3': preview(diag), 'D5': curve(root), 'D5_logs': training_logs(root),
           'D6': obs_checks(root), 'D7': power(root)}
    f1 = lambda v: '—' if v is None or v != v else f'{v:.1f}'  # noqa: E731
    pc = lambda v: '—' if v is None or v != v else f'{100 * v:.1f} %'  # noqa: E731
    A, B = arms()
    L = [f'# Diagnóstico del nivel 2 (protocolo §4.36): {B} frente a {A}', '']
    # D1
    L += ['## D1. Dosis efectiva de arquetipos en el entrenamiento', '',
          '| Rival | clima | trick room | tailwind |', '|---|---|---|---|']
    for k in ('uniforme', 'human_bc', 'greedy_joint_arq4'):
        m = mix.get(k) or {}
        L.append(f'| P(clase) {k} | ' + ' | '.join(pc(m.get(c)) for c in CLASSES) + ' |')
    for foe in ('human_bc', 'greedy_joint_arq4'):
        L.append(f'| P(activa) {foe} | ' + ' | '.join(pc(act[foe][c]) for c in CLASSES) + ' |')
    L += ['', '| Familia | Brazo | Episodios por corrida | Partidas con el plan activo: clima | trick room | tailwind |',
          '|---|---|---|---|---|---|']
    for fam, name in FAMS:
        for arm in arms():
            d = res['D1']['dosis'][fam].get(arm) or {}
            if not d.get('corridas'):
                continue
            cells = [f'{a:.0f}' if abs(a - b) < 0.5 else f'{a:.0f}–{b:.0f}' for a, b in
                     (d['activas'][c] for c in CLASSES)]
            L.append(f"| {name} | {arm} | {d['episodios']:.0f} | " + ' | '.join(cells) + ' |')
        dd = res['D1']['dosis'][fam]
        if 'incremento_relativo' in dd:
            inc = dd['incremento_relativo']
            L.append(f"| {name} | incremento {B} | {pc(dd['incremento_sobre_episodios'][0])}–"
                     f"{pc(dd['incremento_sobre_episodios'][1])} de los episodios | "
                     + ' | '.join(f'{pc(inc[c][1])}–{pc(inc[c][0])}' for c in CLASSES) + ' |')
    L += ['', 'Cota baja: el nivel 3 nunca activa planes; cota alta: los activa como el nivel 4 (sin medición propia).',
          '', '**Dosis insuficiente:** ' + ', '.join(
              f"{name} {'sí' if res['D1']['dosis'][fam].get('insuficiente') else 'no' if res['D1']['dosis'][fam].get('insuficiente') is False else 'indeterminado'}"
              for fam, name in FAMS), '']
    # D2
    L += [f'## D2. Contrajuego ({B} − {A}, partidas N2a)', '',
          f'| Familia | Métrica | {A} | {B} | Diferencia | IC 95 % |', '|---|---|---|---|---|---|']
    for fam, name in FAMS:
        r = res['D2'][fam]
        a = r['D2a']
        L.append(f"| {name} | D2a rival activa su plan (%) | {f1(a['a'])} | {f1(a['b'])} | {f1(a['diff'])} pts | "
                 f"[{f1(a['lo'])}, {f1(a['hi'])}] |")
        for ctx, v in r['D2b'].items():
            L.append(f"| {name} | D2b foco en quien pone TR ({ctx}) | {v['c5']:.2f} | {v['bc5']:.2f} | "
                     f"{v['diff']:+.2f} | [{v['lo']:+.2f}, {v['hi']:+.2f}] |")
        v = r['D2c']
        L.append(f"| {name} | D2c Protect con TR rival | {pc(v['c5'])} | {pc(v['bc5'])} | {pc(v['diff'])} | "
                 f"[{pc(v['lo'])}, {pc(v['hi'])}] |")
        k = r['D2a_k_tr_arq']
        L.append(f"| {name} | D2a contra `k_tr_arq` (descriptivo) | {f1(k['a'])} | {f1(k['b'])} | {f1(k['diff'])} pts | "
                 f"[{f1(k['lo'])}, {f1(k['hi'])}] |")
    L += ['', '| Familia | Brazo | Victoria con el plan rival activo | sin él |', '|---|---|---|---|']
    for fam, name in FAMS:
        for arm, acc in res['D2'][fam]['D2d'].items():
            w = lambda x: f'{100 * x[0] / x[1]:.1f} % ({x[1]})' if x[1] else '—'  # noqa: E731
            L.append(f"| {name} | {arm} | {w(acc['con_plan'])} | {w(acc['sin_plan'])} |")
    L += ['', '**Hubo contrajuego:** ' + ', '.join(
        f"{name} {'sí' if res['D2'][fam]['hubo_contrajuego'] else 'no'}" for fam, name in FAMS), '']
    # D3
    d3 = res['D3']
    L += ['## D3. Vista previa frente a combate', '',
          f"- D3a: misma formación en {f1(d3['D3a']['misma_formacion'])} % de {d3['D3a']['pares']} pares {A} / {B}.",
          f"- D3b: abridores distintos por clase {d3['D3b']['distintos']}; χ² clase × abridores p = "
          f"{d3['D3b']['p']:.4f}; información mutua {d3['D3b']['info_mutua_bits']:.3f} bits.",
          f"- Abridores más usados: {d3['D3b']['abridores']}", '',
          '| Familia y clase | Más usado (wr, n) | Mejor con n ≥ 30 (wr, n) | Brecha | p |', '|---|---|---|---|---|']
    for k, v in d3['D3c'].items():
        if 'mas_usado' not in v:
            L.append(f'| {k} | menos de 2 abridores con n ≥ 30 | | | |')
            continue
        L.append(f"| {k} | {v['mas_usado']} ({v['wr_mas_usado']:.1f} %, {v['n_mas_usado']}) | {v['mejor']} "
                 f"({v['wr_mejor']:.1f} %, {v['n_mejor']}) | {v['brecha']:+.1f} pts | {v['p']:.4f} |")
    L += ['', f"**La vista previa es candidata:** {'sí' if d3['candidata'] else 'no'}", '']
    # D5
    L += ['## D5. Curva contra el compañero (`k_tr_arq`, 30 partidas × 3 clases × 3 semillas)', '',
          '| Familia | Brazo | ' + ' | '.join(CURVE_CKPTS) + ' |', '|---|---|' + '---|' * len(CURVE_CKPTS)]
    for fam, name in FAMS:
        for arm in arms():
            row = res['D5'][fam]['por_paso'][arm]
            L.append(f'| {name} | {arm} | ' + ' | '.join(
                f"{f1(row[c]['wr'])} %" if row[c]['n'] else '—' for c in CURVE_CKPTS) + ' |')
    L += ['', f'| Familia | Ganancia {A} | Ganancia {B} | {B} − {A} (IC 95 %) | Compañero fácil | No aprende |',
          '|---|---|---|---|---|---|']
    for fam, name in FAMS:
        r = res['D5'][fam]
        g = r['ganancia']
        dg = r['dif_ganancias']
        L.append(f"| {name} | {f1(g[A]['diff'])} pts | {f1(g[B]['diff'])} pts | {f1(dg['diff'])} "
                 f"[{f1(dg['lo'])}, {f1(dg['hi'])}] | {'sí' if r['compañero_facil'] else 'no'} | "
                 f"{'sí' if r['no_aprende'] else 'no'} |")
    lg = res['D5_logs']
    L += ['', f"Logs: DDQN `wr_human_` (inicio → final) {json.dumps(lg['ddqn_wr_human'])}; "
              f"PPO fase 0 `wr_partida_1` {json.dumps(lg['ppo_fase0'])}.", '']
    # D6
    d6 = res['D6']
    L += ['## D6. Qué ve el agente', '', f"Comprobación en vivo: {d6['archivos']} archivos, "
          f"{d6['conteos'].get('decisiones', 0)} decisiones.", '', '| Comprobación | Coincidencia | Cumple |',
          '|---|---|---|']
    for k, v in d6['coincidencia'].items():
        L.append(f"| {k} | {pc(v)} | {'✅' if d6['cumple'][k] else '❌'} |")
    for k, v in d6['turnos_llenos_con_efecto'].items():
        L.append(f"| turnos de {k} llenos con el efecto activo | {pc(v)} | "
                 f"{'✅' if d6['cumple']['turnos_' + k] else '❌'} |")
    L += ['', 'Señales del plan que la obs no trae: ' + '; '.join(d6['senales_faltantes']) + '.', '',
          f"**Falta observación:** {'sí' if d6['falta_observacion'] else 'no'}", '']
    # D7
    L += ['## D7. Poder estadístico', '',
          '| Familia | Prueba | Pares | Diferencia | IC 95 % | Efecto mínimo detectable | n para 2 / 3 pts |',
          '|---|---|---|---|---|---|---|']
    for fam, name in FAMS:
        for key in ('N2a', 'N2b', 'N2c'):
            v = res['D7'][fam][key]
            L.append(f"| {name} | {key} | {v['n']} | {f1(v['diff'])} pts | [{f1(v['lo'])}, {f1(v['hi'])}] | "
                     f"{f1(v['efecto_minimo_detectable'])} pts | {v['n_necesario']['2']} / {v['n_necesario']['3']} |")
    L += ['', '**Falta poder:** ' + ', '.join(
        f"{name} {'sí' if res['D7'][fam]['falta_poder'] else 'no'}" for fam, name in FAMS), '']
    # síntesis
    causes = []
    for fam, name in FAMS:
        if res['D1']['dosis'][fam].get('insuficiente'):
            causes.append(f'dosis insuficiente ({name})')
        if res['D5'][fam]['compañero_facil']:
            causes.append(f'compañero fácil ({name})')
        if res['D5'][fam]['no_aprende']:
            causes.append(f'no aprende del compañero ({name})')
        elif res['D5'][fam]['dif_ganancias']['n']:
            causes.append(f'aprende pero no transfiere ({name})')
        if res['D7'][fam]['falta_poder']:
            causes.append(f'falta poder ({name})')
    if d3['candidata']:
        causes.append('vista previa')
    if d6['falta_observacion']:
        causes.append('observación')
    res['causas'] = causes
    L += ['## Síntesis', '', 'Causas declaradas por las reglas de §4.36: ' + ('; '.join(causes) or 'ninguna') + '.']
    return '\n'.join(L) + '\n', res


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'diagnostico.md').write_text(txt, encoding='utf-8')
    (root / 'diagnostico.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str),
                                           encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
