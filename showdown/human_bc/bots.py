"""Marca de bots entre los jugadores anónimos (docs/human_bc_spec.md §2.1).

El recolector anonimiza los nombres, así que para saber si un id anónimo es un bot que se declara como tal (nombre con
la palabra «bot», p. ej. «… BOT») se vuelve a bajar **una** repetición de cada jugador, se lee el nombre **solo en
memoria**, se comprueba que su id coincide (``anon_id`` con la sal local) y se guarda únicamente
``{id anónimo: es_bot}`` en ``<salida>/bots.json``. Nunca se escribe un nombre.

Limitación: un bot que no lo dice en el nombre no se detecta aquí. Por eso, además, el entrenamiento limita el peso de
cada jugador (ver la spec).

    python -m showdown.human_bc.bots --out ~/iapsvgc_data/human_replays/audit \
        ~/iapsvgc_data/human_replays/bo3 ~/iapsvgc_data/human_replays/bo1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

from showdown.human_bc import collect as C
from showdown.human_bc.audit import iter_records

BOT_RE = re.compile(r'(?:^|[^a-z])bot(?:[^a-z]|$)|bot$', re.IGNORECASE)


def looks_bot(name: str) -> bool:
    return bool(BOT_RE.search(str(name or '')))


def flag_players(dirs: List[Path], salt: bytes, pause: float = 0.5) -> Dict[str, dict]:
    first: Dict[str, tuple] = {}
    games: Dict[str, int] = {}
    for rec in iter_records(dirs):
        for side, pid in (rec.get('jugadores') or {}).items():
            games[pid] = games.get(pid, 0) + 1
            first.setdefault(pid, (rec['id'], side))
    out: Dict[str, dict] = {}
    for pid, (rid, side) in first.items():
        j = C.fetch_json(f'{C.BASE}/{rid}.json')
        time.sleep(pause)
        name = ''
        if j and j.get('log'):
            name = C.player_names(j['log'].split('\n'), j.get('players') or []).get(side, '')
        ok = bool(name) and C.anon_id(name, salt) == pid
        out[pid] = {'es_bot': bool(ok and looks_bot(name)), 'verificado': ok, 'partidas': games[pid]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--salt-dir', default=None)
    ap.add_argument('--pause', type=float, default=0.5)
    ap.add_argument('dirs', nargs='+')
    a = ap.parse_args(argv)
    dirs = [Path(os.path.expanduser(d)) for d in a.dirs]
    salt = C.load_salt(Path(os.path.expanduser(a.salt_dir)) if a.salt_dir else dirs[0].parent)
    res = flag_players(dirs, salt, a.pause)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'bots.json').write_text(json.dumps(res), encoding='utf-8')
    nb = [v for v in res.values() if v['es_bot']]
    tot = sum(v['partidas'] for v in res.values()) or 1
    print(f'[bots] jugadores={len(res)} verificados={sum(v["verificado"] for v in res.values())} '
          f'bots={len(nb)} apariciones_de_bots={100 * sum(v["partidas"] for v in nb) / tot:.1f} %', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
