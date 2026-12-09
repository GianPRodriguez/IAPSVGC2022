"""Robot espectador de Reg M-D BO3 (docs/human_bc_spec.md §26; pedido y decisiones del usuario del 09-12-2026).

Mira partidas BO3 de Reg M-D en vivo en el servidor público de Showdown, como **invitado** (sin cuenta), y guarda las
que cumplen los requisitos mínimos actuales del BC, aunque sus jugadores no suban la repetición. Corre solo, sin Claude.

Requisitos (los de la recolección M-D, más las decisiones del usuario):
- formato ``gen9championsvgc2026regmdbo3`` (solo BO3; el BO1 M-D casi nunca trae hojas abiertas, §25);
- rating **mínimo de los dos jugadores ≥ 1200**. Para entrar se exige que ambos estén en el ranking público del formato
  (500 primeros, todos ≥ 1228 el 09-12-2026: la lista de salas BO3 no trae rating). Al guardar se exige además el rating
  de las líneas ``|player|`` cuando la sala lo trae;
- **OTS desde el inicio:** ``|showteam|`` de los dos jugadores **antes del primer turno**;
- partida terminada (``|win|`` / ``|tie|``);
- sin bots declarados (nombre con «bot»): la partida se guarda, pero el id anónimo del bot va a ``bots.json`` y el
  conversor descarta su perspectiva (spec §2.1), igual que en la recolección.

Privacidad: los nombres solo existen en memoria. Cada registro se anonimiza con ``collect.anonymize`` y la **misma sal**
(``<carpeta padre de out>/.salt``), con la comprobación de residuos. En disco nunca hay nombres. ``bots.json`` guarda
solo ``{id anónimo: es_bot}``.

Salida (``--out``, p. ej. ``~/iapsvgc_data/human_replays/md_live``):
- ``replays.jsonl.gz``: un miembro gzip por partida, mismo esquema que el recolector (id sin el prefijo ``battle-``,
  igual que las repeticiones, para descartar duplicados);
- ``skipped.jsonl`` (id y motivo), ``done_ids.txt``, ``bots.json``, ``stats.json`` y ``live.log`` (con resumen diario);
- ``CAP_REACHED`` al llegar al tope de disco (``--cap-gb``, 10 GB por decisión del usuario): el robot se detiene y el
  lanzador no lo relanza. ``STOP`` (creado a mano) detiene el lanzador.

Ritmo: una consulta de la lista cada ``--every`` s, ranking cada 10 min, a lo sumo ``--max-rooms`` salas abiertas y una
entrada cada ``--join-gap`` s. Reconexión automática con espera creciente.

    python -m showdown.human_bc.live_spectator --out ~/iapsvgc_data/human_replays/md_live
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from showdown.human_bc import collect as C
from showdown.human_bc.bots import looks_bot
from showdown.human_bc.live_probe import fetch_ladder, parse_roomlist, to_id

FORMAT = 'gen9championsvgc2026regmdbo3'
MIN_RATING = 1200
URL = 'wss://sim3.psim.us/showdown/websocket'
ROOM_TIMEOUT_S = 45 * 60  # una partida de VGC no dura tanto; la sala se abandona
LADDER_EVERY_S = 600


def replay_id(room: str) -> str:
    """``battle-gen9…-123`` → ``gen9…-123`` (el id de la repetición, si alguien la sube)."""
    return room[len('battle-'):] if room.startswith('battle-') else room


def ots_from_start(lines: Iterable[str]) -> bool:
    """``|showteam|`` de p1 y p2 antes de la primera línea ``|turn|`` (y al menos un turno)."""
    seen: Set[str] = set()
    for ln in lines:
        t = C.line_type(ln)
        if t == 'showteam':
            p = ln.split('|')
            if len(p) > 3:
                seen.add(p[2])
        elif t == 'turn':
            return {'p1', 'p2'} <= seen
    return False


def ended(lines: Iterable[str]) -> bool:
    return any(C.line_type(ln) in ('win', 'tie') for ln in lines)


def dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())


def build_record(room: str, lines: List[str], salt: bytes, ladder: Dict[str, float], min_rating: int = MIN_RATING,
                 now: Optional[float] = None) -> Tuple[Optional[dict], Optional[str], Dict[str, bool]]:
    """(registro anonimizado, None, {id anónimo: es_bot}) o (None, motivo, {}). Nunca devuelve nombres."""
    if not ended(lines):
        return None, 'sin_fin', {}
    if not ots_from_start(lines):
        return None, 'sin_ots_inicio', {}
    names = C.player_names(lines)
    if not {'p1', 'p2'} <= set(names):
        return None, 'sin_jugadores', {}
    log = '\n'.join(lines)
    alines, ids, meta = C.anonymize(log, [names['p1'], names['p2']], salt)
    if C.residual_names(alines, list(names.values())):
        return None, 'residuo', {}
    # Rating por jugador: el de la línea |player| si la sala lo trae; si no, el del ranking.
    ratings = dict(meta.get('ratings') or {})
    for side in ('p1', 'p2'):
        if not ratings.get(side):
            e = ladder.get(to_id(names[side]))
            ratings[side] = int(e) if e is not None else None
    vals = [ratings.get('p1'), ratings.get('p2')]
    if min_rating <= 0:  # solo pruebas (--min-rating 0): cualquier batalla
        vals = [v or 0 for v in vals]
    if any(v is None for v in vals) or min(vals) < min_rating:
        return None, 'bajo_umbral', {}
    bots = {ids[s]: looks_bot(names[s]) for s in ('p1', 'p2')}
    meta['ratings'] = ratings
    rec = {'id': replay_id(room), 'formato': FORMAT, 'uploadtime': int(now or time.time()), 'rating': min(vals),
           'jugadores': ids, **meta, 'fuente': 'espectador', 'log': '\n'.join(alines)}
    return rec, None, bots


class Spectator:
    def __init__(self, out: Path, salt: bytes, every: float, max_rooms: int, join_gap: float, cap_gb: float,
                 known_dirs: List[Path], url: str = URL, min_rating: int = MIN_RATING):
        self.out, self.salt, self.url, self.min_rating = out, salt, url, int(min_rating)
        self.every, self.max_rooms, self.join_gap = every, max_rooms, join_gap
        self.cap_bytes = int(cap_gb * 2 ** 30)
        self.rooms: Dict[str, dict] = {}  # sala abierta → {'t0', 'lines'}
        self.done: Set[str] = set()  # ids de repetición ya resueltos (guardados, descartados o conocidos)
        self.pending_join: List[str] = []
        self.leave: List[str] = []
        self.last_list = {'salas': 0, 'cumplen': 0}
        self.status_t = 0.0
        self.ladder: Dict[str, float] = {}
        self.ladder_t = 0.0
        self.stop = False
        self.bots = self._load_json(out / 'bots.json', {})
        self.stats = self._load_json(out / 'stats.json', {'guardadas': 0, 'descartes': {}, 'por_dia': {}})
        for d in [out] + known_dirs:
            f = d / 'done_ids.txt'
            if f.exists():
                self.done.update(x.strip() for x in f.read_text(encoding='utf-8').splitlines() if x.strip())
        self._day = time.strftime('%Y-%m-%d')

    @staticmethod
    def _load_json(p: Path, default):
        try:
            return json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return default

    def log(self, msg: str) -> None:
        with open(self.out / 'live.log', 'a', encoding='utf-8') as fh:
            fh.write(f"{time.strftime('%F %T')} {msg}\n")

    # ------------------------------------------------------------------ guardado
    def _mark_done(self, rid: str) -> None:
        self.done.add(rid)
        with open(self.out / 'done_ids.txt', 'a', encoding='utf-8') as fh:
            fh.write(rid + '\n')

    def _count(self, key: str) -> None:
        day = time.strftime('%Y-%m-%d')
        if day != self._day:
            d = self.stats['por_dia'].get(self._day, {})
            self.log(f"resumen {self._day}: guardadas {d.get('guardadas', 0)}, descartes "
                     f"{ {k: v for k, v in d.items() if k != 'guardadas'} }; total guardadas {self.stats['guardadas']}")
            self._day = day
        pd = self.stats['por_dia'].setdefault(day, {})
        pd[key] = pd.get(key, 0) + 1
        if key == 'guardadas':
            self.stats['guardadas'] += 1
        else:
            self.stats['descartes'][key] = self.stats['descartes'].get(key, 0) + 1
        (self.out / 'stats.json').write_text(json.dumps(self.stats, indent=1), encoding='utf-8')

    def finish_room(self, room: str, reason: Optional[str] = None) -> None:
        st = self.rooms.pop(room, None)
        rid = replay_id(room)
        if st is None or rid in self.done:
            return
        rec, why, bots = (None, reason, {}) if reason else build_record(room, st['lines'], self.salt, self.ladder,
                                                                           self.min_rating)
        if rec is None:
            with open(self.out / 'skipped.jsonl', 'a', encoding='utf-8') as fh:
                fh.write(json.dumps({'id': rid, 'motivo': why}) + '\n')
            self._mark_done(rid)
            self._count(why or 'otro')
            return
        if dir_bytes(self.out) >= self.cap_bytes:
            (self.out / 'CAP_REACHED').write_text(time.strftime('%F %T') + '\n', encoding='utf-8')
            self.log(f'tope de disco alcanzado ({self.cap_bytes / 2 ** 30:.0f} GB): el robot se detiene')
            self.stop = True
            return
        with gzip.open(self.out / 'replays.jsonl.gz', 'at', encoding='utf-8') as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
        for pid, is_bot in bots.items():
            b = self.bots.setdefault(pid, {'es_bot': False, 'verificado': True, 'partidas': 0})
            b['es_bot'] = b['es_bot'] or bool(is_bot)
            b['partidas'] += 1
        (self.out / 'bots.json').write_text(json.dumps(self.bots), encoding='utf-8')
        self._mark_done(rid)
        self._count('guardadas')

    # ------------------------------------------------------------------ protocolo
    def on_message(self, raw: str) -> None:
        lines = raw.split('\n')
        room = ''
        if lines and lines[0].startswith('>'):
            room, lines = lines[0][1:].strip(), lines[1:]
        if room in self.rooms:
            st = self.rooms[room]
            for ln in lines:
                if ln.startswith('|init|') or ln.startswith('|title|'):
                    continue
                if ln.startswith('|deinit') or ln.startswith('|noinit|'):
                    self.finish_room(room, 'sala_cerrada' if not ended(st['lines']) else None)
                    return
                st['lines'].append(ln)
            if ended(st['lines']):
                self.finish_room(room)
                self.leave.append(room)
            return
        for ln in lines:
            if ln.startswith('|queryresponse|roomlist|'):
                rooms = parse_roomlist(ln[len('|queryresponse|roomlist|'):], self.ladder)
                self.last_list = {'salas': len(rooms),
                                  'cumplen': sum(1 for e in rooms.values() if self._ok(e))}
                for r, e in rooms.items():
                    if (FORMAT in r and self._ok(e) and r not in self.rooms
                            and replay_id(r) not in self.done and r not in self.pending_join):
                        self.pending_join.append(r)

    def _ok(self, e: Optional[int]) -> bool:
        return self.min_rating <= 0 or (e is not None and e >= self.min_rating)

    async def _reader(self, ws):
        async for raw in ws:
            self.on_message(raw)

    async def session(self) -> None:
        import websockets
        self.leave = []
        async with websockets.connect(self.url, max_size=None, ping_interval=30, ping_timeout=60) as ws:
            reader = asyncio.create_task(self._reader(ws))
            self.log('conectado como invitado')
            try:
                last_list = 0.0
                while not self.stop:
                    now = time.time()
                    if reader.done():
                        reader.result()  # propaga la desconexión
                    if now - self.ladder_t > LADDER_EVERY_S:
                        try:
                            self.ladder = await asyncio.to_thread(fetch_ladder, FORMAT)
                            self.ladder_t = now
                        except Exception as exc:  # noqa: BLE001
                            self.log(f'ranking no disponible: {exc}'[:160])
                            self.ladder_t = now - LADDER_EVERY_S + 60
                    while self.leave:
                        await ws.send(f'|/leave {self.leave.pop()}')
                    for r, st in list(self.rooms.items()):
                        if now - st['t0'] > ROOM_TIMEOUT_S:
                            self.finish_room(r, 'sin_fin')
                            await ws.send(f'|/leave {r}')
                    if self.pending_join and len(self.rooms) < self.max_rooms:
                        r = self.pending_join.pop(0)
                        if replay_id(r) not in self.done and r not in self.rooms:
                            self.rooms[r] = {'t0': now, 'lines': []}
                            await ws.send(f'|/join {r}')
                    if now - self.status_t >= 600:
                        self.status_t = now
                        self.log(f"estado: salas abiertas {len(self.rooms)}, en espera {len(self.pending_join)}, "
                                 f"lista {self.last_list['salas']} (cumplen {self.last_list['cumplen']}), "
                                 f"ranking {len(self.ladder)}, guardadas {self.stats['guardadas']}")
                    if now - last_list >= self.every:
                        await ws.send(f'|/cmd roomlist {FORMAT},none,')
                        last_list = now
                    await asyncio.sleep(self.join_gap)
            finally:
                reader.cancel()

    async def run(self) -> None:
        backoff = 10.0
        while not self.stop:
            t0 = time.time()
            try:
                await self.session()
            except Exception as exc:  # noqa: BLE001 - red: se reconecta
                self.log(f'desconexión: {type(exc).__name__}: {exc}'[:200])
            # Las salas abiertas se pierden al desconectar; vuelven a entrar desde la lista (el registro llega completo).
            self.rooms.clear()
            self.pending_join.clear()
            if self.stop:
                break
            backoff = 10.0 if time.time() - t0 > 600 else min(backoff * 2, 600.0)
            await asyncio.sleep(backoff)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--salt-dir', default=None, help='carpeta de la sal (defecto: la carpeta padre de --out)')
    ap.add_argument('--known', nargs='*', default=None,
                    help='carpetas con done_ids.txt ya recolectadas (defecto: md_bo3 junto a --out)')
    ap.add_argument('--every', type=float, default=60.0)
    ap.add_argument('--max-rooms', type=int, default=20)
    ap.add_argument('--join-gap', type=float, default=2.0)
    ap.add_argument('--cap-gb', type=float, default=10.0)
    ap.add_argument('--min-rating', type=int, default=MIN_RATING, help='solo pruebas: 0 = cualquier batalla')
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'CAP_REACHED').exists():
        print('tope de disco ya alcanzado (CAP_REACHED): nada que hacer', flush=True)
        return 0
    salt = C.load_salt(Path(os.path.expanduser(a.salt_dir)) if a.salt_dir else out.parent)
    known = [Path(os.path.expanduser(k)) for k in a.known] if a.known is not None else [out.parent / 'md_bo3']
    sp = Spectator(out, salt, a.every, a.max_rooms, a.join_gap, a.cap_gb, known, min_rating=a.min_rating)
    sp.log(f'inicio: formato {FORMAT}, rating mínimo {a.min_rating}, tope {a.cap_gb:g} GB, '
           f'{len(sp.done)} ids conocidos, {sp.stats["guardadas"]} guardadas antes')
    asyncio.run(sp.run())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
