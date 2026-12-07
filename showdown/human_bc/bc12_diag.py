"""Diagnóstico de BC12 (§5.44) con las repeticiones existentes (descriptivo, post hoc; no decide nada).

Hipótesis a revisar (respuesta al usuario del 07-12-2026):
- H1: más trick room en el entrenamiento desplaza el aprendizaje de clima (las dos partes pierden más en clima).
- H2/H3: la vista previa nueva le entrega al combate formaciones distintas y ahí se pierde (`pvTR`, `pvC`).
- H4: el apoyo al TR del compañero cambia el juego contra el que pone el TR y no sirve contra un rival sin apoyo.

Secciones:
1. Formaciones (parte T): % de partidas pareadas (mismo equipo rival y semilla) con otra formación que v2.1b, y
   victoria en las partidas con la misma y con otra formación.
2. Especies traídas y de entrada por clase (cambios de ≥ 5 pts frente a BC6TR).
3. Trick room contra `htr_arq` por bloqueo (parte S y T): conducta (`tr_phase`) y pares discordantes.
4. Clima (`plan_phase`): victoria según el clima rival, ataques debilitados / potenciados, Protect y cambios.
5. Efecto por rival × clase (de ``bc12.json``).

``python -m showdown.human_bc.bc12_diag <root>`` → ``<root>/bc12_diag.md`` (lee ``<root>/replays`` y ``bc12.json``)
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from showdown.human_bc import bc6_ab as AB
from showdown.human_bc import plan_phase as PP
from showdown.human_bc import tr_phase as TP

SEEDS = (0, 1, 2, 10, 11, 12)
CLASSES = ('clima', 'trick_room', 'tailwind')
REF = 'BC6TR'
ARMS = ('C5', 'BC6TR', 'BC6TRpvC', 'BC6TRpvTR', 'BC6TRS')


def _recs(root: Path, arm: str, s: int, c: str) -> Dict[Tuple[str, int], dict]:
    out = {}
    p = root / 'replays' / f'replays_ppo_{arm}_s{s}_{c}.jsonl'
    try:
        lines = p.read_text(encoding='utf-8').splitlines()
    except OSError:
        return out
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        out[(str(r.get('rival')), int(r.get('g', -1)))] = r
    return out


def lineup(rec: dict) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(especies de entrada, especies traídas) del lado propio."""
    side = str(rec.get('rol') or 'p1')
    lead, brought, started = [], [], False
    for m in rec.get('msgs') or []:
        if len(m) < 2:
            continue
        if m[1] == 'turn':
            started = True
        if m[1] in ('switch', 'drag') and len(m) > 3 and str(m[2]).startswith(side):
            sp = AB._id(str(m[3]).split(',')[0])
            if sp not in brought:
                brought.append(sp)
            if not started and sp not in lead:
                lead.append(sp)
    return tuple(sorted(lead)), tuple(sorted(brought))


def win(rec: dict) -> int:
    return int(rec.get('res') == 'win')


def pct(a, b) -> float:
    return 100.0 * a / b if b else float('nan')


def section_lineups(root: Path) -> Tuple[List[str], dict]:
    L = ['## 1. Formaciones: ¿la pérdida está donde la vista previa cambió de formación?', '',
         'Pares por partida (mismo equipo rival, misma semilla, mismo rival). "Otra" = otra formación o abridores que '
         'BC6TR (v2.1b).', '',
         '| Brazo | Clase | Pares | % otra formación | Victoria misma (BC6TR / brazo) | Victoria otra (BC6TR / brazo) |',
         '|---|---|---|---|---|---|']
    res = {}
    for arm in ('BC6TRpvC', 'BC6TRpvTR', 'BC6TRS'):
        for c in CLASSES:
            same = [0, 0, 0]
            diff = [0, 0, 0]
            for s in SEEDS:
                a, b = _recs(root, REF, s, c), _recs(root, arm, s, c)
                for k in set(a) & set(b):
                    ra, rb = a[k], b[k]
                    d = (str(ra.get('formacion')) != str(rb.get('formacion'))) or lineup(ra)[0] != lineup(rb)[0]
                    t = diff if d else same
                    t[0] += 1
                    t[1] += win(ra)
                    t[2] += win(rb)
            n = same[0] + diff[0]
            res[f'{arm}|{c}'] = {'pares': n, 'otra': diff[0], 'misma': same, 'distinta': diff}
            L.append(f'| {arm} | {c} | {n} | {pct(diff[0], n):.1f} % | {pct(same[1], same[0]):.1f} / '
                     f'{pct(same[2], same[0]):.1f} % (n = {same[0]}) | {pct(diff[1], diff[0]):.1f} / '
                     f'{pct(diff[2], diff[0]):.1f} % (n = {diff[0]}) |')
    return L, res


def section_species(root: Path) -> Tuple[List[str], dict]:
    L = ['', '## 2. Especies traídas y de entrada por clase (% de partidas; cambios ≥ 5 pts frente a BC6TR)', '']
    res = {}
    for c in CLASSES:
        tab = {}
        for arm in ARMS:
            br, ld, n = Counter(), Counter(), 0
            for s in SEEDS:
                for r in _recs(root, arm, s, c).values():
                    lead, brought = lineup(r)
                    n += 1
                    br.update(brought)
                    ld.update(lead)
            tab[arm] = {'n': n, 'trae': {k: pct(v, n) for k, v in br.items()}, 'entra': {k: pct(v, n) for k, v in ld.items()}}
        res[c] = tab
        L += [f'### {c}', '', '| Brazo | Trae (cambio frente a BC6TR) | De entrada (cambio frente a BC6TR) |', '|---|---|---|']
        ref = tab[REF]
        for arm in ARMS:
            if arm == REF:
                top = sorted(ref['trae'].items(), key=lambda kv: -kv[1])[:6]
                topl = sorted(ref['entra'].items(), key=lambda kv: -kv[1])[:4]
                L.append(f"| {arm} (base) | " + ', '.join(f'{k} {v:.0f}' for k, v in top) + ' | ' +
                         ', '.join(f'{k} {v:.0f}' for k, v in topl) + ' |')
                continue
            def delta(key):
                ks = set(ref[key]) | set(tab[arm][key])
                ch = [(k, tab[arm][key].get(k, 0.0) - ref[key].get(k, 0.0)) for k in ks]
                ch = sorted([x for x in ch if abs(x[1]) >= 5], key=lambda kv: -abs(kv[1]))[:6]
                return ', '.join(f'{k} {d:+.0f}' for k, d in ch) or '—'
            L.append(f'| {arm} | {delta("trae")} | {delta("entra")} |')
        L.append('')
    return L, res


def _tr_games(root: Path, arm: str) -> Dict[Tuple[int, str, int], dict]:
    out, cache, acache = {}, {}, {}
    for s in SEEDS:
        for k, rec in _recs(root, arm, s, 'trick_room').items():
            if k[0] != 'human_bc':
                continue
            team = rec.get('equipo')
            if team not in cache:
                cache[team] = AB.sheet_setters(team, 'trick_room')
                acache[team] = TP.sheet_abilities(team)
            setters = cache[team] if cache[team] is not None else AB._log_setters(rec, 'trick_room')
            out[(s,) + k] = TP.game(rec, setters, acache[team])
    return out


TR_KEYS = (('win', 'victoria'), ('tr_activado', 'TR activado'), ('tr_turno1', 'TR en t1'),
           ('pone_ko_antes_tr', 'KO al que pone antes del TR'), ('fakeout_t1_al_que_pone', 'Fake Out t1 al que pone'),
           ('doble_al_que_pone_t1', 'doble ataque t1 al que pone'), ('setter_de_entrada', 'el que pone sale de entrada'))


def section_tr(root: Path) -> Tuple[List[str], dict]:
    L = ['## 3. Trick room contra `htr_arq` (720 partidas por brazo), por bloqueo de prioridad en el turno 1', '',
         '| Brazo | Bloqueo | n | ' + ' | '.join(lab for _, lab in TR_KEYS) +
         ' | % Protect durante | Cambios durante / partida | Ataques al que pone antes (por partida) |',
         '|---|---|---|' + '---|' * (len(TR_KEYS) + 3)]
    games = {arm: _tr_games(root, arm) for arm in ARMS}
    res = {}
    for arm in ARMS:
        for tag, cond in (('con', 1), ('sin', 0)):
            gs = [g for g in games[arm].values() if g.get('bloqueo_t1') == cond]
            n = len(gs)
            m = lambda k: pct(sum(min(1, g.get(k, 0)) for g in gs), n)  # noqa: E731
            act = sum(g.get('acciones_durante', 0) for g in gs)
            row = {k: m(k) for k, _ in TR_KEYS}
            row['protect_durante'] = pct(sum(g.get('protect_durante', 0) for g in gs), act)
            row['cambios_durante'] = sum(g.get('cambios_durante', 0) for g in gs) / n if n else float('nan')
            row['ataques_pone_antes'] = sum(g.get('ataques_al_que_pone_antes', 0) for g in gs) / n if n else float('nan')
            res[f'{arm}|{tag}'] = {'n': n, **row}
            L.append(f'| {arm} | {tag} | {n} | ' + ' | '.join(f'{row[k]:.1f}' for k, _ in TR_KEYS) +
                     f" | {row['protect_durante']:.1f} | {row['cambios_durante']:.2f} | {row['ataques_pone_antes']:.2f} |")
    L += ['', '**Pares discordantes frente a BC6TR** (misma partida; "pierde" = BC6TR gana y el brazo pierde):', '',
          '| Brazo | Bloqueo | Gana el brazo / pierde el brazo | En las que pierde: TR activado (BC6TR / brazo) | '
          'KO al que pone antes del TR (BC6TR / brazo) |', '|---|---|---|---|---|']
    ref = games[REF]
    for arm in ('BC6TRS', 'BC6TRpvTR', 'BC6TRpvC'):
        for tag, cond in (('con', 1), ('sin', 0)):
            gain = lose = 0
            la = lb = ka = kb = 0
            for k, gb in games[arm].items():
                ga = ref.get(k)
                if ga is None or ga.get('bloqueo_t1') != cond:
                    continue
                if gb['win'] and not ga['win']:
                    gain += 1
                elif ga['win'] and not gb['win']:
                    lose += 1
                    la += ga.get('tr_activado', 0)
                    lb += gb.get('tr_activado', 0)
                    ka += ga.get('pone_ko_antes_tr', 0)
                    kb += gb.get('pone_ko_antes_tr', 0)
            res[f'disc|{arm}|{tag}'] = {'gana': gain, 'pierde': lose}
            L.append(f'| {arm} | {tag} | {gain} / {lose} | {pct(la, lose):.0f} / {pct(lb, lose):.0f} % | '
                     f'{pct(ka, lose):.0f} / {pct(kb, lose):.0f} % |')
    return L, res


def section_clima(root: Path) -> Tuple[List[str], dict]:
    L = ['', '## 4. Clima (`plan_phase`, H 2.3 + `htr_arq`, 1 440 partidas por brazo)', '',
         '| Brazo | Victoria | Clima rival activado | Victoria con / sin clima rival | Ataques propios debilitados por el '
         'clima | Potenciados | % Protect (antes / durante) | Cambios durante | KO dados / recibidos durante |',
         '|---|---|---|---|---|---|---|---|---|']
    res = {}
    for arm in ARMS:
        gs = []
        for s in SEEDS:
            gs += PP.load(root / 'replays' / f'replays_ppo_{arm}_s{s}_clima.jsonl', 'clima')
        if not gs:
            continue
        sm = PP.summarize(gs)
        res[arm] = sm
        w = sm['win_si']['plan_activado']
        a, d = sm['antes'], sm['durante']
        L.append(f"| {arm} | {sm['win']:.1f} % | {sm['plan_activado']:.1f} % | {w[0]:.1f} % ({w[1]}) / {w[2]:.1f} % "
                 f"({w[3]}) | {sm['debilitado']:.1f} % | {sm['potenciado']:.1f} % | {a['pct_protect']:.1f} / "
                 f"{d['pct_protect']:.1f} | {d['cambios']:.2f} | {d['ko_dado']:.2f} / {d['ko_recibido']:.2f} |")
    L += ['', '| Brazo | Lluvia (n, victoria) | Sol | Arena | Nieve |', '|---|---|---|---|---|']
    for arm, sm in res.items():
        L.append(f'| {arm} | ' + ' | '.join(f"{sm['clima_' + w]['n']}, {sm['clima_' + w]['win']:.1f} %"
                                           for w in ('lluvia', 'sol', 'arena', 'nieve')) + ' |')
    return L, res


def section_cells(root: Path) -> List[str]:
    try:
        r = json.loads((root / 'bc12.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    L = ['', '## 5. Efecto por rival × clase (de `bc12.json`, pts)', '', '| Comparación | ' +
         ' | '.join(f'{f} {c}' for f in ('mcts_h', 'human_bc') for c in CLASSES) + ' |', '|---|' + '---|' * 6]
    for part, lab in (('T', 'BC6TR → BC6TRpvTR'), ('S', 'BC6TR → BC6TRS')):
        cells = r[part]['detalle']['por_celda']
        L.append(f'| {lab} | ' + ' | '.join(f"{cells[f'{f}|{c}']['diff']:+.1f}" for f in ('mcts_h', 'human_bc')
                                            for c in CLASSES) + ' |')
    return L


def build(root: Path) -> Tuple[str, dict]:
    L = ['# Diagnóstico de BC12 con las repeticiones existentes (descriptivo, post hoc)', '']
    a, ra = section_lineups(root)
    b, rb = section_species(root)
    c, rc = section_tr(root)
    d, rd = section_clima(root)
    L += a + b + c + d + section_cells(root)
    return '\n'.join(L) + '\n', {'formaciones': ra, 'especies': rb, 'tr': rc}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    sys.stdout.reconfigure(encoding='utf-8')
    root = Path(argv[0]).expanduser()
    txt, res = build(root)
    (root / 'bc12_diag.md').write_text(txt, encoding='utf-8')
    (root / 'bc12_diag.json').write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
