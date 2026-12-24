"""Arma el conjunto de imitación del baseline 5 (BC) desde las repeticiones descargadas (docs/human_bc_spec.md §3).

- Agrupa las partidas BO3 por serie para la **memoria de serie** (las partidas previas de esa serie, vistas por el
  mismo jugador); las BO1 van como partida 1 sin historial.
- Excluye las partidas de menos de 3 turnos; en un abandono descarta el último turno.
- Excluye la perspectiva de los jugadores marcados como bot (``bots.json``); la del rival humano se conserva.
- División entrenamiento / validación / prueba **por jugador anónimo** (hash estable): 80 / 10 / 10. El mismo
  jugador nunca queda en dos conjuntos. La fecha se guarda para análisis.
- Guarda fragmentos ``turnos_NNN.npz`` (obs float16, máscaras y etiquetas multi-hot uint8, metadatos) y
  ``preview.jsonl.gz`` (hojas propias y rivales, abridores y llevados). El tope de peso por jugador y el peso por
  rating se aplican al entrenar, con ``jugador`` y ``rating``.
- Reporta la **legalidad** de las etiquetas frente a nuestras máscaras (criterio de viabilidad del conversor).

    RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 python -m showdown.human_bc.build_dataset \
        --out ~/iapsvgc_data/human_bc_dataset --bots ~/iapsvgc_data/human_replays/audit/bots.json \
        --procs 24 ~/iapsvgc_data/human_replays/bo3 ~/iapsvgc_data/human_replays/bo1
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
import zlib
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

KINDS = {'turno': 0, 'forzado': 1}
SPLITS = ('train', 'val', 'test')


def regulation_of(rec: dict) -> int:
    """0 = Reg M-C, 1 = Reg M-D (por el formato de la repetición)."""
    return int('regmd' in str(rec.get('formato') or ''))


def split_of(pid: str) -> int:
    """0 = train, 1 = val, 2 = test (80 / 10 / 10 por jugador)."""
    h = zlib.crc32(str(pid).encode()) % 10
    return 2 if h == 0 else 1 if h == 1 else 0


def group_units(recs: List[dict]) -> List[List[dict]]:
    """Unidades de trabajo: una serie BO3 (partidas ordenadas) o una partida BO1."""
    series: Dict[str, List[dict]] = defaultdict(list)
    units = []
    for r in recs:
        if r.get('serie'):
            series[r['serie']].append(r)
        else:
            units.append([r])
    for games in series.values():
        units.append(sorted(games, key=lambda g: g.get('partida') or 0))
    return units


def _won(rec: dict, role: str) -> Optional[bool]:
    w = rec.get('ganador')
    return None if w is None else (w == role)


def convert_unit(args) -> dict:
    games, bots = args
    from showdown.human_bc import convert as V
    from showdown.human_bc.audit import plan_class, teams_of
    out = {'obs': [], 'm0': [], 'm1': [], 'y0': [], 'y1': [], 'meta': [], 'preview': [], 'stats': Counter()}
    st = out['stats']
    from showdown.rl.observation import calc_stats
    calc0 = calc_stats()
    for gi, rec in enumerate(games):
        st['partidas'] += 1
        if (rec.get('turnos') or 0) < 3:
            st['excluida_menos_3_turnos'] += 1
            continue
        tms = teams_of(rec['log'])
        for role in V.perspectives(rec, bots):
            pid = rec['jugadores'][role]
            prev = []
            for g in games[:gi]:
                r2 = next((r for r, p in (g.get('jugadores') or {}).items() if p == pid), None)
                if r2 is not None:
                    prev.append((g['log'], r2, _won(g, r2)))
            mem = V.series_records(prev) if rec.get('serie') else []
            if rec.get('serie') and len(prev) < (rec.get('partida') or 1) - 1:
                st['memoria_incompleta'] += 1
            t0 = time.time()
            try:
                res = V.convert_perspective(rec, role, memory_records=mem,
                                            drop_last_turn=rec.get('fin') == 'abandono')
            except Exception as e:  # noqa: BLE001
                st['error_perspectiva:' + type(e).__name__] += 1
                continue
            st['seg_conversion'] += time.time() - t0
            st['perspectivas'] += 1
            st.update(res.get('stats') or {})
            rating = int((rec.get('ratings') or {}).get(role) or rec.get('rating_serie') or rec.get('rating') or 0)
            cls = plan_class(tms.get(role) or [])
            sp = split_of(pid)
            reg = regulation_of(rec)
            won = _won(rec, role)
            serie_u = series_u(rec.get('serie') or rec['id'])
            gano = -1 if won is None else int(won)   # §4.60: peso de las partidas perdidas
            for s in res['samples']:
                out['obs'].append(s.obs.astype(np.float16))
                out['m0'].append(s.mask0 > 0)
                out['m1'].append(s.mask1 > 0)
                out['y0'].append(s.y0)
                out['y1'].append(s.y1)
                out['meta'].append((pid, rating, sp, KINDS[s.kind], s.turn, rec['id'], cls,
                                    int(rec.get('partida') or 0), int(rec.get('uploadtime') or 0), reg, gano, serie_u))
                st['muestras'] += 1
                for slot, (lg, y, why) in enumerate(((s.legal0, s.y0, s.why[0]), (s.legal1, s.y1, s.why[1]))):
                    if y.any() or not lg:
                        st[f'etiquetadas_s{slot}'] += 1
                        st[f'legales_s{slot}'] += int(lg)
            pv = res.get('preview')
            if pv:
                out['preview'].append({**pv, 'jugador': pid, 'rating': rating, 'split': sp, 'clase': cls, 'reg': reg, 'gano': gano,
                                       'partida': rec.get('partida') or 0, 'id': rec['id'], 'serie_u': serie_u})
    for k, v in calc_stats().items():
        st['calc:' + k] += int(v) - int(calc0.get(k, 0))
    return out


def iter_all(dirs: List[Path]):
    from showdown.human_bc.audit import iter_records
    yield from iter_records(dirs)


def series_u(sid: str) -> float:
    """Número estable en [0, 1) por serie: ``serie_u < f`` da recortes anidados por serie completa (§4.60, curva de datos)."""
    return int(hashlib.sha256(str(sid).encode('utf-8')).hexdigest()[:12], 16) / 16 ** 12


def write_shard(out: Path, idx: int, buf: dict) -> None:
    meta = buf['meta']
    pids = sorted({m[0] for m in meta})
    pidx = {p: i for i, p in enumerate(pids)}
    np.savez_compressed(
        out / f'turnos_{idx:03d}.npz',
        obs=np.stack(buf['obs']), mask0=np.packbits(np.stack(buf['m0']), axis=1),
        mask1=np.packbits(np.stack(buf['m1']), axis=1), y0=np.stack(buf['y0']), y1=np.stack(buf['y1']),
        jugador=np.array([pidx[m[0]] for m in meta], dtype=np.int32), jugadores=np.array(pids),
        rating=np.array([m[1] for m in meta], dtype=np.int16), split=np.array([m[2] for m in meta], dtype=np.int8),
        tipo=np.array([m[3] for m in meta], dtype=np.int8), turno=np.array([m[4] for m in meta], dtype=np.int16),
        partida_id=np.array([m[5] for m in meta]), clase=np.array([m[6] for m in meta]),
        partida_serie=np.array([m[7] for m in meta], dtype=np.int8),
        fecha=np.array([m[8] for m in meta], dtype=np.int64), reg=np.array([m[9] if len(m) > 9 else 0 for m in meta], dtype=np.int8),
        gano=np.array([m[10] if len(m) > 10 else -1 for m in meta], dtype=np.int8),
        serie_u=np.array([m[11] if len(m) > 11 else -1.0 for m in meta], dtype=np.float64))


def report(stats: Counter, out: Path, n_shards: int, secs: float, obs_dim: int) -> str:
    def pct(a, b):
        return f'{100 * a / b:.1f} %' if b else '—'
    L = ['# Conversión de repeticiones humanas → ejemplos de imitación (BC)', '',
         f'- Partidas: {stats["partidas"]}; excluidas por < 3 turnos: {stats["excluida_menos_3_turnos"]}.',
         f'- Perspectivas convertidas: {stats["perspectivas"]}; muestras: {stats["muestras"]} '
         f'(cambios forzados: {stats["forzados"]}); fragmentos: {n_shards}; dimensión de la obs: {obs_dim}.',
         f'- Series con memoria incompleta (falta una partida previa): {stats["memoria_incompleta"]}.',
         f'- **Legalidad de las etiquetas** (alguna acción etiquetada dentro de nuestra máscara): slot 0 '
         f'{pct(stats["legales_s0"], stats["etiquetadas_s0"])} de {stats["etiquetadas_s0"]}; slot 1 '
         f'{pct(stats["legales_s1"], stats["etiquetadas_s1"])} de {stats["etiquetadas_s1"]}.',
         f'- Tiempo: {secs / 60:.1f} min ({stats["seg_conversion"] / max(1, stats["perspectivas"]):.2f} s por '
         'perspectiva en un proceso).', '', '## Motivos de etiqueta', '', '| Motivo | Slots |', '|---|---|']
    for k, v in sorted(stats.items()):
        if k.startswith('etiqueta:'):
            L.append(f'| {k[9:]} | {v} |')
    calc = {k[5:]: v for k, v in stats.items() if k.startswith('calc:')}
    L += ['', '## Calculadora de daño en la observación', '',
          '- ' + (', '.join(f'{k}: {v}' for k, v in sorted(calc.items())) or 'sin datos')
          + ' (con la corrección de habilidades, el daño debe salir de la calculadora real, como en PPO v4).']
    errs = {k: v for k, v in stats.items() if k.startswith(('error', 'evento_error'))}
    L += ['', '## Errores', ''] + ([f'- {k}: {v}' for k, v in sorted(errs.items(), key=lambda kv: -kv[1])[:30]]
                                   or ['- ninguno'])
    txt = '\n'.join(L) + '\n'
    (out / 'convert_report.md').write_text(txt, encoding='utf-8')
    (out / 'convert_stats.json').write_text(json.dumps(dict(stats), indent=1, default=float), encoding='utf-8')
    return txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--bots', default=None)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--shard', type=int, default=20000, help='muestras por fragmento')
    ap.add_argument('--limit-units', type=int, default=None, help='solo las primeras N series / partidas (prueba)')
    ap.add_argument('dirs', nargs='+')
    a = ap.parse_args(argv)
    os.environ.setdefault('RL_OBS_SERIES_MEMORY', '1')
    os.environ.setdefault('RL_OBS_ABILITIES', '1')
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    bots = json.loads(Path(os.path.expanduser(a.bots)).read_text(encoding='utf-8')) if a.bots else {}
    recs = list(iter_all([Path(os.path.expanduser(d)) for d in a.dirs]))
    units = group_units(recs)
    units.sort(key=lambda u: u[0]['id'])
    if a.limit_units:
        units = units[:a.limit_units]
    print(f'[conversión] {len(recs)} partidas, {len(units)} unidades, {a.procs} procesos', flush=True)
    t0 = time.time()
    stats: Counter = Counter()
    buf = {'obs': [], 'm0': [], 'm1': [], 'y0': [], 'y1': [], 'meta': []}
    n_shards, obs_dim = 0, 0
    with gzip.open(out / 'preview.jsonl.gz', 'wt', encoding='utf-8') as pv, \
            get_context('spawn').Pool(a.procs) as pool:
        for k, res in enumerate(pool.imap_unordered(convert_unit, [(u, bots) for u in units], chunksize=2), 1):
            stats.update(res['stats'])
            for key in buf:
                buf[key].extend(res[key])
            for p in res['preview']:
                pv.write(json.dumps(p, ensure_ascii=False) + '\n')
            if buf['obs']:
                obs_dim = int(buf['obs'][0].shape[0])
            while len(buf['obs']) >= a.shard:
                part = {key: v[:a.shard] for key, v in buf.items()}
                write_shard(out, n_shards, part)
                n_shards += 1
                buf = {key: v[a.shard:] for key, v in buf.items()}
            if k % 200 == 0:
                el = time.time() - t0
                print(f'[conversión] {k}/{len(units)} unidades, {stats["muestras"]} muestras, {el / 60:.1f} min, '
                      f'fin estimado en {el / k * (len(units) - k) / 60:.0f} min', flush=True)
    if buf['obs']:
        write_shard(out, n_shards, buf)
        n_shards += 1
    from showdown.human_bc import obs_flags
    obs_flags.write(out)
    txt = report(stats, out, n_shards, time.time() - t0, obs_dim)
    sys.stdout.reconfigure(encoding='utf-8')
    print(txt, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
