"""Recolector de repeticiones humanas para el baseline 5 (BC), docs/human_bc_spec.md §2.

Dos fases, reanudables:
1. **Índice:** recorre ``search.json?format=<fmt>&before=<uploadtime>`` hasta agotar el archivo (o ``--max-pages``)
   y guarda id, fecha y rating de las repeticiones con rating >= ``--min-rating``. No guarda nombres.
2. **Descarga:** baja ``/<id>.json`` de cada repetición del índice que falte, exige ``|showteam|`` de los dos
   jugadores (OTS), la **anonimiza** y la agrega a ``replays.jsonl.gz``. Las descartadas van a ``skipped.jsonl``
   con el motivo.

Anonimización: cada nombre de jugador se cambia por ``anon_<hmac-sha256(sal, toid(nombre))[:12]>`` (la sal es
local, en ``<carpeta padre de out>/.salt``, compartida por BO1 y BO3, y nunca se sube). Se eliminan las líneas de chat / entrada / salida / html / raw /
inactividad y el avatar; las demás líneas que mencionen al jugador se reescriben. El mismo jugador recibe el mismo
id en todas sus partidas, para poder dividir por jugador.

    python -m showdown.human_bc.collect --out ~/iapsvgc_data/human_replays/bo3 \
        --format gen9championsvgc2026regmcbo3 --min-rating 1300
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

BASE = 'https://replay.pokemonshowdown.com'
USER_AGENT = 'replay-stats-research/0.1'
PAGE = 51  # el servidor devuelve 51 filas si hay más páginas
DROP_TYPES = frozenset({'j', 'J', 'join', 'l', 'L', 'leave', 'n', 'N', 'name', 'c', 'c:', 'chat', 'html', 'uhtml',
                        'uhtmlchange', 'raw', 'inactive', 'inactiveoff', 'b', 'battle', 'unlink', 'hidelines',
                        'tempnotify', 'tempnotifyoff', 'notify', 'bigerror', 'error', 'debug', 'message'})
BESTOF_RE = re.compile(r'Game\s*(\d+)</strong>\s*of\s*<a href="/game-bestof(\d+)-[a-z0-9]+-(\d+)"')


def toid(name: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(name or '').lower())


def anon_id(name: str, salt: bytes) -> str:
    return 'anon_' + hmac.new(salt, toid(name).encode(), hashlib.sha256).hexdigest()[:12]


def line_type(line: str) -> str:
    parts = line.split('|')
    return parts[1] if line.startswith('|') and len(parts) > 1 else ''


def player_names(lines: Iterable[str], listed: Iterable[str] = ()) -> Dict[str, str]:
    """{lado: nombre} desde las líneas ``|player|pN|nombre|...`` (o, si faltan, la lista del índice)."""
    out: Dict[str, str] = {}
    for ln in lines:
        p = ln.split('|')
        if line_type(ln) == 'player' and len(p) > 3 and p[3].strip():
            out[p[2]] = p[3]
    for i, nm in enumerate(listed):
        out.setdefault(f'p{i + 1}', nm)
    return out


def series_info(lines: Iterable[str]) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """(id de serie, número de partida, largo de la serie) desde ``|uhtml|bestof|``; None en BO1."""
    for ln in lines:
        if line_type(ln) == 'uhtml' and '|bestof|' in ln:
            m = BESTOF_RE.search(ln)
            if m:
                return m.group(3), int(m.group(1)), int(m.group(2))
    return None, None, None


def has_ots(lines: Iterable[str]) -> bool:
    sides = {ln.split('|')[2] for ln in lines if line_type(ln) == 'showteam' and len(ln.split('|')) > 3}
    return {'p1', 'p2'} <= sides


def anonymize(log: str, listed: Iterable[str], salt: bytes) -> Tuple[List[str], Dict[str, str], dict]:
    """Devuelve (líneas anonimizadas, {lado: id anónimo}, metadatos extraídos antes de borrar líneas)."""
    lines = log.split('\n')
    names = player_names(lines, listed)
    sid, game, bestof = series_info(lines)
    ids = {side: anon_id(nm, salt) for side, nm in names.items()}
    ratings: Dict[str, Optional[int]] = {}
    by_id = {toid(nm): ids[side] for side, nm in names.items() if toid(nm)}
    end_reason = None
    out: List[str] = []
    for ln in lines:
        t = line_type(ln)
        if t == '-message':
            low = ln.lower()
            if 'forfeit' in low:
                end_reason = 'abandono'
            elif 'inactivity' in low or 'time' in low:
                end_reason = 'tiempo'
            continue
        if t in DROP_TYPES:
            continue
        if t == 'player':
            p = ln.split('|')
            if len(p) > 3 and p[3].strip():
                side = p[2]
                r = p[5].strip() if len(p) > 5 else ''
                ratings[side] = int(r) if r.isdigit() else None
                out.append(f'|player|{side}|{ids.get(side, anon_id(p[3], salt))}||{r}')
            continue
        # Solo en las líneas que nombran al jugador (|win|nombre, |tie|) y solo campos completos: nunca en las líneas
        # de batalla, para no tocar especies ni movimientos que se llamen como un jugador.
        if t in ('win', 'tie'):
            p = ln.split('|')
            ln = '|'.join(p[:2] + [by_id.get(toid(x), x) if toid(x) in by_id else x for x in p[2:]])
        out.append(ln)
    winner = None
    for ln in out:
        if line_type(ln) == 'win':
            w = ln.split('|')[2] if len(ln.split('|')) > 2 else ''
            winner = next((s for s, i in ids.items() if i == w), None)
    turns = sum(1 for ln in out if line_type(ln) == 'turn')
    meta = {'serie': sid, 'partida': game, 'bestof': bestof, 'ratings': ratings, 'ganador': winner,
            'turnos': turns, 'fin': end_reason or 'normal'}
    return out, ids, meta


def residual_names(lines: Iterable[str], names: Iterable[str]) -> List[str]:
    """Nombres que aún aparecen como campo completo del log anonimizado (debe ser vacío).

    Se ignoran las líneas de batalla donde el campo es una especie / apodo (``switch``, ``poke``, ``showteam``...):
    un jugador llamado como un Pokémon no es una fuga."""
    want = {toid(n): n for n in names if toid(n)}
    battle = {'switch', 'drag', 'replace', 'poke', 'showteam', 'detailschange', 'move', 'faint', 'cant', 'turn',
              'swap', 'upkeep', 'teamsize', 'teampreview', 'clearpoke', 'start', 't:', 'rule'}
    hits = []
    for ln in lines:
        t = line_type(ln)
        if t.startswith('-') or t in battle:
            continue
        for x in ln.split('|')[2:]:
            if toid(x) in want:
                hits.append(want[toid(x)])
    return sorted(set(hits))


# --------------------------------------------------------------------------- red


def fetch_json(url: str, retries: int = 5, pause: float = 5.0):
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    for k in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(pause * (k + 1))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            time.sleep(pause * (k + 1))
    raise RuntimeError(f'sin respuesta: {url}')


def load_salt(folder: Path) -> bytes:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / '.salt'
    if not p.exists():
        p.write_text(secrets.token_hex(32), encoding='utf-8')
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return bytes.fromhex(p.read_text(encoding='utf-8').strip())


def is_bestof(fmt: str) -> bool:
    return bool(re.search(r'bo\d+$', fmt))


def pair_key(players: Iterable[str], salt: bytes) -> str:
    """Hash anónimo de la pareja de jugadores (sin orden), para enlazar las partidas de una serie."""
    ids = sorted(toid(p) for p in players)
    return hmac.new(salt, '|'.join(ids).encode(), hashlib.sha256).hexdigest()[:16]


def id_num(rid: str) -> int:
    m = re.search(r'-(\d+)(?:-[a-z0-9]+)?$', rid)
    return int(m.group(1)) if m else -1


def build_index(out: Path, fmt: str, min_rating: int, max_pages: int, pause: float,
                salt: bytes = b'') -> List[dict]:
    """Recorre el archivo hacia atrás; reanuda desde ``index_state.json``.

    En BO3 el índice de Showdown solo pone rating a la partida que **decide** la serie (medido el 02-12-2026: la
    partida 1 casi nunca lo trae). Por eso en formatos ``boN`` se guardan **todas** las filas, con el hash anónimo
    de la pareja (``par``), y el filtro de rating se aplica a la serie en ``download``."""
    keep_all = is_bestof(fmt)
    idx_path, st_path = out / 'index.jsonl', out / 'index_state.json'
    st = json.loads(st_path.read_text(encoding='utf-8')) if st_path.exists() else {'before': None, 'pages': 0,
                                                                                    'done': False, 'seen': 0}
    while not st['done'] and st['pages'] < max_pages:
        url = f'{BASE}/search.json?format={fmt}' + (f'&before={st["before"]}' if st['before'] else '')
        rows = fetch_json(url) or []
        keep = [{'id': r['id'], 'uploadtime': r['uploadtime'], 'rating': r.get('rating') or 0,
                 **({'par': pair_key(r.get('players') or [], salt)} if keep_all else {})}
                for r in rows[:PAGE - 1]
                if not r.get('private') and (keep_all or (r.get('rating') or 0) >= min_rating)]
        with idx_path.open('a', encoding='utf-8') as f:
            for k in keep:
                f.write(json.dumps(k) + '\n')
        st['pages'] += 1
        st['seen'] += len(rows[:PAGE - 1])
        if len(rows) < PAGE:
            st['done'] = True
        else:
            st['before'] = rows[PAGE - 2]['uploadtime']
        st_path.write_text(json.dumps(st), encoding='utf-8')
        if st['pages'] % 50 == 0:
            print(f'[índice] {fmt} páginas={st["pages"]} vistas={st["seen"]}', flush=True)
        time.sleep(pause)
    seen, rows = set(), []
    if idx_path.exists():
        for ln in idx_path.read_text(encoding='utf-8').splitlines():
            r = json.loads(ln)
            if r['id'] not in seen:
                seen.add(r['id'])
                rows.append(r)
    return rows


def done_ids(out: Path) -> set:
    s = set()
    for name in ('done_ids.txt',):
        p = out / name
        if p.exists():
            s.update(x.strip() for x in p.read_text(encoding='utf-8').splitlines() if x.strip())
    return s


def repair(out: Path) -> int:
    """Antes de reanudar: si ``replays.jsonl.gz`` quedó truncado (proceso cortado), lo reescribe con los registros
    legibles y rehace ``done_ids.txt`` = ids guardados + descartados. Sin esto, lo agregado detrás de un bloque gzip
    truncado sería ilegible. Devuelve los registros conservados (-1 si no hizo falta reparar)."""
    gz_path = out / 'replays.jsonl.gz'
    if not gz_path.exists():
        return -1
    recs: List[str] = []
    broken = False
    with gzip.open(gz_path, 'rt', encoding='utf-8') as fh:
        try:
            for ln in fh:
                try:
                    json.loads(ln)
                    recs.append(ln if ln.endswith('\n') else ln + '\n')
                except ValueError:
                    broken = True
        except (EOFError, OSError):
            broken = True
    if not broken:
        return -1
    tmp = out / 'replays.jsonl.gz.tmp'
    with gzip.open(tmp, 'wt', encoding='utf-8') as fh:
        fh.writelines(recs)
    os.replace(tmp, gz_path)
    ids = [json.loads(x)['id'] for x in recs]
    sk = out / 'skipped.jsonl'
    if sk.exists():
        for ln in sk.read_text(encoding='utf-8').splitlines():
            try:
                ids.append(json.loads(ln)['id'])
            except ValueError:
                pass
    (out / 'done_ids.txt').write_text(''.join(i + '\n' for i in dict.fromkeys(ids)), encoding='utf-8')
    print(f'[reparación] {gz_path}: {len(recs)} registros legibles conservados', flush=True)
    return len(recs)


def fetch_record(rid: str, salt: bytes, extra: Optional[dict] = None) -> Tuple[Optional[dict], Optional[str]]:
    """Baja y anonimiza una repetición: (registro, None) o (None, motivo de descarte)."""
    j = fetch_json(f'{BASE}/{rid}.json')
    if not j or not j.get('log'):
        return None, 'no_existe'
    lines = j['log'].split('\n')
    if not has_ots(lines):
        return None, 'sin_ots'
    alines, ids, meta = anonymize(j['log'], j.get('players') or [], salt)
    if residual_names(alines, list(player_names(lines, j.get('players') or []).values())):
        return None, 'residuo'
    return {'id': rid, 'formato': j.get('formatid'), 'uploadtime': j.get('uploadtime'), 'rating': j.get('rating'),
            'jugadores': ids, **meta, **(extra or {}), 'log': '\n'.join(alines)}, None


def sibling_rows(by_pair: Dict[str, List[dict]], primary: dict, series_id: Optional[str]) -> List[dict]:
    """Partidas anteriores de la misma serie: misma pareja e id entre el de la serie y el de la decisiva."""
    if not series_id or not primary.get('par'):
        return []
    lo, hi = int(series_id), id_num(primary['id'])
    return sorted((r for r in by_pair.get(primary['par'], []) if lo < id_num(r['id']) < hi),
                  key=lambda r: id_num(r['id']))


def download(out: Path, rows: List[dict], salt: bytes, pause: float, min_rating: int,
             limit: Optional[int] = None, top_frac: float = 1.0) -> dict:
    """BO1: baja las filas con rating >= mínimo. BO3: baja las partidas decisivas con rating >= mínimo y, por cada
    una, las partidas anteriores de su serie (comprobando el id de serie); todas llevan ``rating_serie``.

    ``top_frac`` < 1 baja solo esa fracción superior por rating de las elegibles (decisión del usuario, 02-12-2026:
    la mitad, para no invertir mucho tiempo en Reg M-C ahora que empezó Reg M-D), en orden de rating descendente."""
    repair(out)
    done = done_ids(out)
    stats = {'nuevas': 0, 'previas_serie': 0, 'sin_ots': 0, 'residuo': 0, 'no_existe': 0, 'otra_serie': 0,
             'ya_bajadas': len(done)}
    by_pair: Dict[str, List[dict]] = {}
    for r in rows:
        if r.get('par'):
            by_pair.setdefault(r['par'], []).append(r)
    eligible = sorted((r for r in rows if (r.get('rating') or 0) >= min_rating),
                      key=lambda r: (-(r.get('rating') or 0), -id_num(r['id'])))
    cutoff = min_rating
    if top_frac < 1.0 and eligible:
        # Mitad (o fracción) superior por rating, calculada sobre todo el índice para que sea estable al reanudar;
        # los empates en el corte entran.
        cutoff = eligible[max(0, int(len(eligible) * top_frac) - 1)].get('rating') or 0
    stats['corte_rating'] = cutoff
    stats['elegibles'] = len(eligible)
    primary = [r for r in eligible if (r.get('rating') or 0) >= cutoff and r['id'] not in done]
    stats['a_bajar'] = len(primary)
    if limit is not None:
        primary = primary[:limit]
    with gzip.open(out / 'replays.jsonl.gz', 'at', encoding='utf-8') as gz,             (out / 'done_ids.txt').open('a', encoding='utf-8') as dn,             (out / 'skipped.jsonl').open('a', encoding='utf-8') as sk:

        def put(rid, rec, why, key='nuevas'):
            if why:
                stats[why] += 1
                sk.write(json.dumps({'id': rid, 'motivo': why}) + '\n')
            else:
                gz.write(json.dumps(rec, ensure_ascii=False) + '\n')
                stats[key] += 1
            dn.write(rid + '\n')
            done.add(rid)

        for i, r in enumerate(primary, 1):
            rec, why = fetch_record(r['id'], salt, {'rating_serie': r.get('rating')})
            time.sleep(pause)
            sid = rec.get('serie') if rec else None
            put(r['id'], rec, why)
            for sr in sibling_rows(by_pair, r, sid):
                if sr['id'] in done:
                    continue
                srec, swhy = fetch_record(sr['id'], salt, {'rating_serie': r.get('rating')})
                time.sleep(pause)
                if srec and srec.get('serie') != sid:
                    srec, swhy = None, 'otra_serie'
                put(sr['id'], srec, swhy, 'previas_serie')
            if i % 25 == 0:
                gz.flush(); dn.flush(); sk.flush()
            if i % 250 == 0:
                print(f'[descarga] {i}/{len(primary)} {stats}', flush=True)
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--format', required=True)
    ap.add_argument('--min-rating', type=int, required=True)
    ap.add_argument('--max-pages', type=int, default=100000)
    ap.add_argument('--pause', type=float, default=0.5, help='segundos entre pedidos (no saturar la API)')
    ap.add_argument('--limit', type=int, default=None, help='máximo de descargas en esta corrida (prueba)')
    ap.add_argument('--index-only', action='store_true')
    ap.add_argument('--top-frac', type=float, default=1.0,
                    help='bajar solo esta fracción superior por rating de las elegibles (0.5 = la mitad mejor)')
    ap.add_argument('--salt-dir', default=None,
                    help='carpeta de la sal (por defecto la carpeta padre de --out, compartida entre BO1 y BO3 '
                         'para que un jugador tenga el mismo id en los dos formatos)')
    a = ap.parse_args(argv)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    salt = load_salt(Path(os.path.expanduser(a.salt_dir)) if a.salt_dir else out.parent)
    rows = build_index(out, a.format, a.min_rating, a.max_pages, a.pause, salt)
    n_ok = sum(1 for r in rows if (r.get('rating') or 0) >= a.min_rating)
    print(f'[índice] {a.format}: {len(rows)} filas, {n_ok} con rating>={a.min_rating}', flush=True)
    if not a.index_only:
        stats = download(out, rows, salt, a.pause, a.min_rating, a.limit, a.top_frac)
        print(f'[descarga] fin {stats}', flush=True)
        (out / 'collect_summary.json').write_text(json.dumps({'formato': a.format, 'min_rating': a.min_rating,
                                                              'indice': len(rows), 'indice_ok': n_ok, 'top_frac': a.top_frac, **stats},
                                                             indent=1),
                                                  encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
