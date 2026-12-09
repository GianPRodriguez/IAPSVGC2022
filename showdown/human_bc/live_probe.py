"""Sonda de solo lectura para el robot espectador de Reg M-D (pedido del usuario del 09-12-2026).

Pregunta: ¿cuántas batallas M-D que cumplen los umbrales actuales se juegan por hora en el servidor público de
Showdown, y un espectador invitado (sin cuenta) recibe el registro completo con las hojas abiertas?

- Conexión de invitado, sin login. Cada ``--every`` s pide ``/cmd roomlist`` de cada formato y anota el id de sala y el
  rating mínimo (``minElo``). **No guarda nombres de jugadores ni registros de partidas.**
- BO3: la lista no trae ``minElo``. La sala cumple si **los dos** jugadores están en el ranking público del formato
  (500 primeros, todos ≥ 1228 el 09-12-2026). Los nombres solo se cruzan en memoria con el ranking.
- Tasa: batallas **nuevas** por hora (las de la primera consulta ya estaban en curso y no cuentan).
- Entra como espectador a lo sumo a ``--join`` batallas que cumplen el umbral (primero BO3). Anota si el registro trae
  ``|showteam|`` de los dos lados **antes del primer turno** (OTS desde el inicio), ``|turn|`` y el final, y sale.
- Ritmo bajo: una consulta por formato por ciclo y una sala abierta a la vez.

``python -m showdown.human_bc.live_probe --minutes 30 --out probe.json``
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Dict, Optional

FORMATS = {'gen9championsvgc2026regmdbo3': 1200, 'gen9championsvgc2026regmd': 1400}
URL = 'wss://sim3.psim.us/showdown/websocket'
LADDER = 'https://pokemonshowdown.com/ladder/{}.json'
NO_MINELO = {'gen9championsvgc2026regmdbo3'}  # la lista no trae rating: se usa el ranking


def to_id(name) -> str:
    return ''.join(c for c in str(name or '').lower() if c.isalnum())


def fetch_ladder(fmt: str) -> Dict[str, float]:
    """{userid: elo} del ranking público del formato (500 primeros)."""
    import urllib.request
    req = urllib.request.Request(LADDER.format(fmt), headers={'User-Agent': 'iapsvgc-research-probe'})
    d = json.load(urllib.request.urlopen(req, timeout=30))
    rows = d.get('toplist') if isinstance(d, dict) else d
    return {str(r.get('userid')): float(r.get('elo') or 0) for r in rows or []}


def parse_roomlist(payload: str, ladder: Optional[Dict[str, float]] = None) -> Dict[str, Optional[int]]:
    """``{"rooms": {"battle-…": {"p1": …, "p2": …, "minElo": n}}}`` → {id de sala: rating mínimo} (sin nombres).

    Sin ``minElo`` y con ``ladder``: el mínimo de los dos jugadores en el ranking (None si alguno no está)."""
    try:
        rooms = json.loads(payload).get('rooms') or {}
    except ValueError:
        return {}
    out = {}
    for rid, r in rooms.items():
        r = r if isinstance(r, dict) else {}
        e = r.get('minElo')
        try:
            out[str(rid)] = int(e) if e not in (None, '') else None
        except (TypeError, ValueError):
            out[str(rid)] = None
        if out[str(rid)] is None and ladder:
            a, b = ladder.get(to_id(r.get('p1'))), ladder.get(to_id(r.get('p2')))
            out[str(rid)] = int(min(a, b)) if a is not None and b is not None else None
    return out


def room_format(rid: str) -> str:
    """Formato a partir del id de sala (``battle-<formato>-<n>`` o con prefijos de serie)."""
    for f in sorted(FORMATS, key=len, reverse=True):
        if f in rid:
            return f
    return ''


class Probe:
    def __init__(self, minutes: float, every: float, join: int):
        self.deadline = time.time() + 60.0 * minutes
        self.every, self.join_max = every, join
        self.seen: Dict[str, dict] = {}  # id de sala → {formato, minElo, primera, ultima}
        self.queries = {f: 0 for f in FORMATS}
        self.answers = {f: 0 for f in FORMATS}
        self.joined: Dict[str, dict] = {}
        self.cur_room: Optional[str] = None
        self.errors: list = []
        self.challstr = False
        self.ladders: Dict[str, Dict[str, float]] = {}
        self.cycle = 0
        self.to_leave: list = []

    async def run(self):
        import websockets
        async with websockets.connect(URL, max_size=None, ping_interval=30) as ws:
            reader = asyncio.create_task(self._reader(ws))
            try:
                while time.time() < self.deadline:
                    if self.cycle % 10 == 0:
                        for f in NO_MINELO:
                            try:
                                self.ladders[f] = fetch_ladder(f)
                            except Exception as exc:  # noqa: BLE001
                                self.errors.append(f'ranking {f}: {exc}'[:120])
                    self.cycle += 1
                    for f in FORMATS:
                        await ws.send(f'|/cmd roomlist {f},none,')
                        self.queries[f] += 1
                        await asyncio.sleep(2.0)
                    while self.to_leave:
                        await ws.send(f'|/leave {self.to_leave.pop()}')
                    await self._maybe_join(ws)
                    await asyncio.sleep(self.every)
                if self.cur_room:
                    await ws.send(f'|/leave {self.cur_room}')
            finally:
                reader.cancel()

    async def _maybe_join(self, ws):
        if self.cur_room and time.time() - self.joined[self.cur_room]['t0'] > 1800:
            await ws.send(f'|/leave {self.cur_room}')
            self.cur_room = None
        if self.cur_room or len(self.joined) >= self.join_max:
            return
        order = sorted(self.seen.items(), key=lambda kv: kv[1]['formato'] not in NO_MINELO)
        for rid, s in order:
            if rid not in self.joined and s['minElo'] is not None and s['minElo'] >= FORMATS[s['formato']]:
                self.joined[rid] = {'t0': time.time(), 'showteam_p1': False, 'showteam_p2': False, 'poke': 0,
                                    'turnos': 0, 'fin': False, 'lineas': 0, 'formato': s['formato'],
                                    'ots_antes_turno1': False}
                self.cur_room = rid
                await ws.send(f'|/join {rid}')
                return

    async def _reader(self, ws):
        async for raw in ws:
            room = ''
            lines = raw.split('\n')
            if lines and lines[0].startswith('>'):
                room, lines = lines[0][1:].strip(), lines[1:]
            for ln in lines:
                self._line(room, ln)

    def _line(self, room: str, ln: str):
        if ln.startswith('|challstr|'):
            self.challstr = True
            return
        if ln.startswith('|queryresponse|roomlist|'):
            payload = ln[len('|queryresponse|roomlist|'):]
            ladder = None
            for f in NO_MINELO:
                if f in payload:
                    ladder = self.ladders.get(f)
            rooms = parse_roomlist(payload, ladder)
            now = time.time()
            for rid, e in rooms.items():
                f = room_format(rid)
                if not f:
                    continue
                s = self.seen.setdefault(rid, {'formato': f, 'minElo': e, 'primera': now, 'ultima': now,
                                               'nueva': self.cycle > 1})
                s['ultima'] = now
                if e is not None:
                    s['minElo'] = e
            for f in {room_format(r) for r in rooms} - {''}:
                self.answers[f] += 1
            return
        if ln.startswith('|popup|') or ln.startswith('|error|') or ln.startswith('|noinit|'):
            self.errors.append(ln[:120])
            return
        j = self.joined.get(room)
        if j is None:
            return
        j['lineas'] += 1
        if ln.startswith('|showteam|p1|'):
            j['showteam_p1'] = True
        elif ln.startswith('|showteam|p2|'):
            j['showteam_p2'] = True
        elif ln.startswith('|poke|'):
            j['poke'] += 1
        elif ln.startswith('|turn|'):
            if j['turnos'] == 0:
                j['ots_antes_turno1'] = j['showteam_p1'] and j['showteam_p2']
            j['turnos'] += 1
        elif ln.startswith('|win|') or ln == '|tie':
            j['fin'] = True
            j['dur_espera_s'] = round(time.time() - j['t0'])
            if self.cur_room == room:
                self.cur_room = None
                self.to_leave.append(room)

    def summary(self, minutes: float) -> dict:
        res = {'minutos': minutes, 'consultas': self.queries, 'conexion_invitado_ok': self.challstr,
               'errores': self.errors[:10], 'por_formato': {}, 'espectador': {}}
        for f, thr in FORMATS.items():
            rooms = [s for s in self.seen.values() if s['formato'] == f]
            ok = [s for s in rooms if s['minElo'] is not None and s['minElo'] >= thr]
            new = [s for s in rooms if s.get('nueva')]
            new_ok = [s for s in ok if s.get('nueva')]
            span = max(minutes - 2.0 * self.every / 60.0, 1e-9)  # tiempo tras la primera consulta
            res['por_formato'][f] = {
                'umbral': thr, 'batallas_vistas': len(rooms), 'cumplen_umbral': len(ok),
                'nuevas': len(new), 'nuevas_cumplen': len(new_ok),
                'nuevas_por_hora': round(len(new) * 60.0 / span, 1),
                'nuevas_cumplen_por_hora': round(len(new_ok) * 60.0 / span, 1),
                'ranking_jugadores': len(self.ladders.get(f, {})) or None,
                'minElo_max': max((s['minElo'] for s in rooms if s['minElo'] is not None), default=None),
                'sin_minElo': sum(1 for s in rooms if s['minElo'] is None),
                'ejemplo_id_sala': next(iter(r for r, s in self.seen.items() if s['formato'] == f), None)}
        res['espectador'] = {f'sala_{k}': {kk: v for kk, v in j.items() if kk != 't0'}
                             for k, j in enumerate(self.joined.values())}
        return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--minutes', type=float, default=30.0)
    ap.add_argument('--every', type=float, default=60.0)
    ap.add_argument('--join', type=int, default=3)
    ap.add_argument('--out', default='live_probe.json')
    a = ap.parse_args(argv)
    p = Probe(a.minutes, a.every, a.join)
    t0 = time.time()
    try:
        asyncio.run(p.run())
    except Exception as exc:  # noqa: BLE001 - la sonda informa el fallo de red en el json
        p.errors.append(f'conexion: {type(exc).__name__}: {exc}'[:200])
    res = p.summary((time.time() - t0) / 60.0)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
