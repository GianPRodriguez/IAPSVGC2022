"""Foto congelada de las repeticiones M-D (docs/human_bc_spec.md §27; protocolo §4.51).

El robot espectador sigue escribiendo en ``md_live``; para que el conjunto de imitación y el pool v3 salgan de datos
fijos, esta herramienta copia lo que hay en ese momento en las fuentes (robot, BO3 y BO1 de Showdown):
- quita partidas repetidas por id (gana la primera fuente);
- une los ``bots.json``: un jugador es bot si lo dice cualquiera de las fuentes;
- escribe ``replays.jsonl.gz`` (mismos ids anónimos), ``bots.json``, ``hojas.json`` (hojas abiertas únicas con el número
  de jugadores distintos que las usó, sin ids ni nombres; se excluyen los equipos de bots) y ``snapshot.json``.

    python -m showdown.human_bc.md_snapshot --out DIR --bots a/bots.json b/bots.json -- md_live md_bo3 md_bo1
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from showdown.human_bc.audit import iter_records, team_sig, teams_of


def merge_bots(paths: List[Path]) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for p in paths:
        for pid, v in json.loads(Path(p).read_text(encoding='utf-8')).items():
            old = out.get(pid)
            if old is None:
                out[pid] = dict(v)
            else:
                old['es_bot'] = bool(old.get('es_bot') or v.get('es_bot'))
                old['verificado'] = bool(old.get('verificado') or v.get('verificado'))
                old['partidas'] = int(old.get('partidas') or 0) + int(v.get('partidas') or 0)
    return out


def snapshot(out: Path, dirs: List[Path], bot_files: List[Path]) -> dict:
    if (out / 'snapshot.json').is_file():
        raise RuntimeError(f'{out} ya tiene una foto: no se reescribe')
    out.mkdir(parents=True, exist_ok=True)
    bots = merge_bots(bot_files)
    seen, per, rat, players = set(), Counter(), [], set()
    sheets: Dict[str, dict] = {}
    users: Dict[str, set] = defaultdict(set)
    tmp = out / 'replays.jsonl.gz.tmp'
    with gzip.open(tmp, 'wt', encoding='utf-8') as fh:
        for d in dirs:
            for rec in iter_records([d]):
                if rec['id'] in seen:
                    per['repetidas'] += 1
                    continue
                seen.add(rec['id'])
                per[Path(d).name] += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
                rat.append(int(rec.get('rating_serie') or rec.get('rating') or 0))
                who = rec.get('jugadores') or {}
                players.update(who.values())
                for side, mons in teams_of(rec['log']).items():
                    pid = who.get(side)
                    if (bots.get(pid) or {}).get('es_bot'):
                        continue
                    s = team_sig(mons)
                    sheets.setdefault(s, mons)
                    users[s].add(pid)
    os.replace(tmp, out / 'replays.jsonl.gz')
    (out / 'bots.json').write_text(json.dumps(bots), encoding='utf-8')
    (out / 'hojas.json').write_text(json.dumps([{'mons': m, 'jugadores': len(users[s])} for s, m in sorted(sheets.items())],
                                               ensure_ascii=False), encoding='utf-8')
    info = {'fecha': time.strftime('%Y-%m-%d %H:%M:%S'), 'partidas': len(seen), 'por_fuente': dict(per),
            'jugadores': len(players), 'jugadores_sin_revisar_bot': len(players - set(bots)),
            'bots': sum(bool(v.get('es_bot')) for p, v in bots.items() if p in players), 'hojas_unicas': len(sheets),
            'rating_mediana': sorted(rat)[len(rat) // 2] if rat else 0}
    (out / 'snapshot.json').write_text(json.dumps(info, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--bots', nargs='+', required=True)
    ap.add_argument('dirs', nargs='+')
    a = ap.parse_args(argv)
    x = lambda p: Path(os.path.expanduser(p))  # noqa: E731
    print(json.dumps(snapshot(x(a.out), [x(d) for d in a.dirs], [x(b) for b in a.bots]), indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
