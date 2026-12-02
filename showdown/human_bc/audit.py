"""Auditoría de las repeticiones humanas descargadas (docs/human_bc_spec.md §2.1). Primer paso después de la descarga.

Lee ``<dir>/replays.jsonl.gz`` de cada formato y reporta (solo agregados, sin ids):
- volumen, series (partidas por serie, % con la partida 1), rating, motivo de fin, turnos (< 3 se excluirán);
- jugadores anónimos únicos y concentración (para la división por jugador);
- **cobertura del vocabulario** de nuestras observaciones (``preview_vocab.json``: especies, objetos, habilidades;
  movimientos contra el dex): % de partidas con los dos equipos completamente dentro y tokens fuera más frecuentes;
- **arquetipo** de cada equipo (``foe_pool._plan_class``) y lo que llevan / con qué abren;
- **legalidad Reg M-C** de los equipos humanos únicos (``validate_regmc_teams.validate_exports``, sin stat points).
  Los legales se guardan en ``<salida>/human_teams.json`` (equipos sin datos de jugadores) para usarlos como equipos
  del rival BC (decisión 1 del usuario).

    python -m showdown.human_bc.audit --out ~/iapsvgc_data/human_replays/audit \
        ~/iapsvgc_data/human_replays/bo3 ~/iapsvgc_data/human_replays/bo1
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from showdown.human_bc.collect import line_type, toid  # noqa: E402

FIELDS = ('name', 'species', 'item', 'ability', 'moves', 'nature', 'evs', 'gender', 'ivs', 'shiny', 'level')


def parse_showteam(line: str) -> Tuple[str, List[dict]]:
    """``|showteam|pN|<packed>`` → (lado, [set]). Formato empaquetado de Showdown; especie vacía = nombre."""
    parts = line.split('|', 3)
    side, packed = parts[2], parts[3] if len(parts) > 3 else ''
    mons = []
    for chunk in packed.split(']'):
        if not chunk.strip():
            continue
        f = chunk.split('|')
        d = {k: (f[i] if i < len(f) else '') for i, k in enumerate(FIELDS)}
        d['species'] = d['species'] or d['name']
        d['moves'] = [m for m in d['moves'].split(',') if m]
        mons.append(d)
    return side, mons


def teams_of(log: str) -> Dict[str, List[dict]]:
    out = {}
    for ln in log.split('\n'):
        if line_type(ln) == 'showteam':
            side, mons = parse_showteam(ln)
            out[side] = mons
    return out


def brought_and_leads(log: str) -> Dict[str, Tuple[List[str], List[str]]]:
    """{lado: (especies que entraron en la partida, especies que abrieron)} desde ``|switch|``/``|drag|``."""
    seen: Dict[str, List[str]] = defaultdict(list)
    leads: Dict[str, List[str]] = defaultdict(list)
    started = False
    turn_seen = False
    for ln in log.split('\n'):
        t = line_type(ln)
        if t == 'start':
            started = True
        elif t == 'turn':
            turn_seen = True
        elif started and t in ('switch', 'drag', 'replace'):
            p = ln.split('|')
            side = p[2][:2]
            # Una Mega vuelve a entrar como «Charizard-Mega-Y»: se cuenta como su forma base.
            sp = toid(re.sub(r'-Mega(-[XYZ])?$', '', p[3].split(',')[0], flags=re.IGNORECASE))
            if sp not in seen[side]:
                seen[side].append(sp)
            if not turn_seen and sp not in leads[side]:
                leads[side].append(sp)
    return {s: (seen[s], leads[s]) for s in seen}


def iter_records(dirs: Iterable[Path]) -> Iterator[dict]:
    for d in dirs:
        p = Path(d) / 'replays.jsonl.gz'
        if not p.exists():
            continue
        with gzip.open(p, 'rt', encoding='utf-8') as fh:
            try:
                for ln in fh:
                    try:
                        yield json.loads(ln)
                    except ValueError:
                        continue  # última línea cortada si el proceso se detuvo
            except EOFError:
                continue  # archivo todavía en escritura (sin marca de fin): se usa lo leído


def to_export(mons: List[dict]) -> str:
    """Export de Showdown (sin stat points: la hoja abierta no los trae)."""
    blocks = []
    for m in mons:
        head = m['species'] + (f" @ {m['item']}" if m['item'] else '')
        L = [head, f"Ability: {m['ability']}", f"Level: {m['level'] or 50}"]
        if m['nature']:
            L.append(f"{m['nature']} Nature")
        L += [f'- {mv}' for mv in m['moves']]
        blocks.append('\n'.join(L))
    return '\n\n'.join(blocks)


def team_sig(mons: List[dict]) -> str:
    return json.dumps(sorted([toid(m['species']), toid(m['item']), toid(m['ability']),
                              sorted(toid(x) for x in m['moves'])] for m in mons))


def plan_class(mons: List[dict]) -> str:
    from showdown.rl.foe_pool import _plan_class
    meta = SimpleNamespace(mons=[SimpleNamespace(species=m['species'], ability=m['ability'], item=m['item'],
                                                 moves=tuple(m['moves'])) for m in mons])
    try:
        return _plan_class(meta)
    except Exception:  # noqa: BLE001 - especie fuera del dex
        return '?'


def vocab() -> Dict[str, set]:
    from showdown.rl.team_preview_obs import VOCAB_PATH, _dex
    v = json.loads(Path(VOCAB_PATH).read_text(encoding='utf-8'))
    dex = _dex()
    norm = lambda xs: {toid(x) for x in xs}  # noqa: E731
    return {'species': norm(v['species']), 'items': norm(v['items']), 'abilities': norm(v['abilities']),
            'moves': norm(dex.get('moves') or {})}


def species_ok(sp: str, voc: Dict[str, set]) -> bool:
    from showdown.rl import team_preview_obs as P
    if toid(sp) in voc['species']:
        return True
    ent = P.species_entry(sp)
    return bool(ent) and toid(ent[0]) in voc['species']


def oov(mons: List[dict], voc: Dict[str, set]) -> List[Tuple[str, str]]:
    bad = []
    for m in mons:
        if not species_ok(m['species'], voc):
            bad.append(('especie', m['species']))
        if m['item'] and toid(m['item']) not in voc['items']:
            bad.append(('objeto', m['item']))
        if m['ability'] and toid(m['ability']) not in voc['abilities']:
            bad.append(('habilidad', m['ability']))
        for mv in m['moves']:
            if toid(mv) not in voc['moves']:
                bad.append(('movimiento', mv))
    return bad


def pct(a, b) -> str:
    return f'{100 * a / b:.1f} %' if b else '—'


def q(xs: List[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0


def audit(dirs: List[Path], out: Path, validate: bool = True, fmt_validate: Optional[str] = None) -> str:
    out.mkdir(parents=True, exist_ok=True)
    voc = vocab()
    per_fmt: Dict[str, dict] = defaultdict(lambda: defaultdict(Counter))
    nums: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    series: Dict[str, Dict[str, set]] = defaultdict(lambda: defaultdict(set))
    players: Dict[str, Counter] = defaultdict(Counter)
    teams: Dict[str, List[dict]] = {}
    team_class: Dict[str, str] = {}
    oov_tok: Counter = Counter()
    for rec in iter_records(dirs):
        f = 'BO3' if rec.get('bestof') else 'BO1'
        C = per_fmt[f]
        C['n']['partidas'] += 1
        C['fin'][rec.get('fin', '?')] += 1
        nums[f]['turnos'].append(rec.get('turnos') or 0)
        nums[f]['rating'].append(rec.get('rating_serie') or rec.get('rating') or 0)
        if (rec.get('turnos') or 0) < 3:
            C['n']['menos_3_turnos'] += 1
        if rec.get('serie'):
            series[f][rec['serie']].add(rec.get('partida'))
        for side, pid in (rec.get('jugadores') or {}).items():
            players[f][pid] += 1
        tms = teams_of(rec['log'])
        bad_any = False
        for side, mons in tms.items():
            sig = team_sig(mons)
            if sig not in teams:
                teams[sig] = mons
                team_class[sig] = plan_class(mons)
            C['clase'][team_class[sig]] += 1
            bad = oov(mons, voc)
            if bad:
                bad_any = True
                oov_tok.update(bad)
        C['n']['vocab_completo'] += int(not bad_any)
        for side, (seen, leads) in brought_and_leads(rec['log']).items():
            C['llevados'][len(seen)] += 1
            for sp in leads[:2]:
                C['abre'][sp] += 1
            for sp in seen:
                C['uso'][sp] += 1

    L = ['# Auditoría de las repeticiones humanas (baseline 5, BC)', '',
         'Solo agregados; sin ids de partidas ni de jugadores.', '',
         '## 1. Volumen, rating, fin y turnos', '',
         '| Formato | Partidas | Rating (mín / mediana / p90) | Turnos (mediana / p10) | < 3 turnos | Abandono | Tiempo | '
         'Vocabulario completo (los dos equipos) |', '|---|---|---|---|---|---|---|---|']
    for f in sorted(per_fmt):
        C, N = per_fmt[f], per_fmt[f]['n']['partidas']
        r, t = nums[f]['rating'], nums[f]['turnos']
        L.append(f"| {f} | {N} | {min(r) if r else 0} / {statistics.median(r) if r else 0:.0f} / {q(r, 0.9):.0f} | "
                 f"{statistics.median(t) if t else 0:.0f} / {q(t, 0.1):.0f} | {pct(C['n']['menos_3_turnos'], N)} | "
                 f"{pct(C['fin']['abandono'], N)} | {pct(C['fin']['tiempo'], N)} | "
                 f"{pct(C['n']['vocab_completo'], N)} |")
    if series.get('BO3'):
        S = series['BO3']
        sizes = Counter(len(v) for v in S.values())
        with1 = sum(1 for v in S.values() if 1 in v)
        L += ['', '## 2. Series BO3', '', f'- Series: {len(S)}; con la partida 1: {pct(with1, len(S))}.',
              '- Partidas bajadas por serie: ' + ', '.join(f'{k}: {v}' for k, v in sorted(sizes.items())) + '.']
    L += ['', '## 3. Jugadores (anónimos)', '', '| Formato | Jugadores únicos | Máx. partidas de uno | '
          'Parte del 1 % más activo |', '|---|---|---|---|']
    for f in sorted(players):
        P = players[f]
        tot = sum(P.values())
        top = sum(c for _p, c in P.most_common(max(1, len(P) // 100)))
        L.append(f'| {f} | {len(P)} | {max(P.values()) if P else 0} | {pct(top, tot)} |')
    L += ['', '## 4. Arquetipos (por equipo y partida)', '', '| Clase | ' + ' | '.join(sorted(per_fmt)) + ' |',
          '|---|' + '---|' * len(per_fmt)]
    classes = sorted({c for f in per_fmt for c in per_fmt[f]['clase']})
    for c in classes:
        L.append(f'| {c} | ' + ' | '.join(pct(per_fmt[f]['clase'][c], sum(per_fmt[f]['clase'].values()))
                                          for f in sorted(per_fmt)) + ' |')
    L += ['', '## 5. Uso, aperturas y Pokémon que entran', '']
    for f in sorted(per_fmt):
        C = per_fmt[f]
        L.append(f"- **{f}**, más usados: " + ', '.join(f'{s} {c}' for s, c in C['uso'].most_common(12)) + '.')
        L.append(f"- **{f}**, más frecuentes abriendo: " + ', '.join(f'{s} {c}' for s, c in C['abre'].most_common(12))
                 + '.')
        L.append(f"- **{f}**, cuántos Pokémon distintos entran por lado: "
                 + ', '.join(f'{k}: {v}' for k, v in sorted(C['llevados'].items())) + '.')
    L += ['', '## 6. Fuera de vocabulario', '', f'- Equipos únicos: {len(teams)}.',
          '- Tokens fuera más frecuentes: ' + (', '.join(f'{k} {v} ({c})' for (k, v), c in oov_tok.most_common(20))
                                               or 'ninguno') + '.']
    legal_rows = []
    if validate and teams:
        from showdown.inference_sim.validate_regmc_teams import DEFAULT_FORMAT, validate_exports
        sigs = list(teams)
        res, probs = [], Counter()
        for i in range(0, len(sigs), 500):
            chunk = [{'name': str(j), 'text': to_export(teams[s])} for j, s in enumerate(sigs[i:i + 500], i)]
            res += validate_exports(chunk, format_id=fmt_validate or DEFAULT_FORMAT)
        ok = 0
        for r in res:
            s = sigs[int(r['name'])]
            if r.get('ok'):
                ok += 1
                legal_rows.append({'clase': team_class[s], 'mons': teams[s]})
            else:
                for p in (r.get('problems') or [])[:3]:
                    probs[p.split(':')[0][:80]] += 1
        L += ['', '## 7. Legalidad Reg M-C de los equipos humanos únicos', '',
              f'- Legales: {ok} de {len(sigs)} ({pct(ok, len(sigs))}).',
              '- Problemas más frecuentes: ' + ('; '.join(f'{p} ({c})' for p, c in probs.most_common(10))
                                                 or 'ninguno') + '.',
              '- Por clase (legales): ' + ', '.join(f'{c} {n}' for c, n in
                                                    Counter(r['clase'] for r in legal_rows).most_common()) + '.']
        (out / 'human_teams.json').write_text(json.dumps(legal_rows, ensure_ascii=False), encoding='utf-8')
    txt = '\n'.join(L) + '\n'
    (out / 'audit.md').write_text(txt, encoding='utf-8')
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-validate', action='store_true')
    ap.add_argument('dirs', nargs='+')
    a = ap.parse_args(argv)
    txt = audit([Path(os.path.expanduser(d)) for d in a.dirs], Path(os.path.expanduser(a.out)),
                validate=not a.no_validate)
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
