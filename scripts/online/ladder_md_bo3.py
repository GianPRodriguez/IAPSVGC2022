"""Ladder de Reg M-D BO3 en el servidor oficial de Showdown (protocolo §4.58, parte B): F', I', J' o K' contra personas.

Corre en el laptop (CPU). Cada serie BO3:
- un equipo del pool de 5 sorteado con un generador propio (semilla fija + número de serie), como en el entrenamiento;
- memoria de serie BO3 en vivo (``showdown.rl.live_series``) y política determinista (la acción más probable);
- I', J' y K' cambian de red según el arquetipo del equipo rival (repertorio), que se ve en la hoja abierta de la partida 1.

Lo que se guarda (fuera del repositorio, ``--out``): una línea por serie en ``series.jsonl`` con el rival **anonimizado**
(hash con sal, nunca el nombre), la clase del equipo propio y del rival, las partidas, el rating del ladder antes y
después si el servidor lo informa, y las estadísticas de decisión. Las repeticiones quedan en ``--out/replays``.
La corrida se reanuda: cuenta las series ya anotadas. Se detiene al llegar a ``--series`` o si existe ``--out/STOP``.

Credenciales: ``<PREFIJO>_USERNAME`` / ``<PREFIJO>_PASSWORD`` y la sal ``PS_ANON_SALT`` (no se imprimen). Se leen de
``--env-file`` (por defecto ``~/.iapsvgc/ladder.env``, FUERA del repositorio) y, si faltan, de ``.env``. Como ``.env``
está versionado, las cuentas del ladder van solo en el archivo externo. Sin ``_PASSWORD`` se entra como nombre sin
registrar.

Si el rival es otra de nuestras cuentas (cualquier ``PS_LADDER_*_USERNAME``), la serie queda marcada ``contra_propia``
y se excluye del análisis; por la regla 4 de Showdown («don't game the system») los agentes se corren de a uno.

    python scripts/online/ladder_md_bo3.py --agent F --account-env PS_LADDER_F --checkpoint <F'> --preview <pv2> \
        --pool <pool5> --series 50 --dry-run
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MD_ENV = {
    'CHAMPIONS_DEX': 'md',
    'PREVIEW_VOCAB': 'md2',
    'POKEMON_MODE': 'gen9championsvgc2026regmdbo3',
    'INFERENCE_SIM_FORMAT': 'gen9championsvgc2026regmd',
    'PPO_DEVICE': 'cpu',
}
SEED = 20261222
IDLE_S = 240.0          # sin partida nueva ni turnos durante este tiempo → la serie se da por cerrada
SERIES_MAX_S = 3 * 3600.0
LOGIN_TIMEOUT_S = 120.0  # sin sesión en este tiempo → sale con código 3 y la rotación sigue
LADDER_GRACE_S = 90.0   # tras decidirse la serie, espera máxima a que poke-env cierre su ladder(1)


def read_env(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def anon(name: str, salt: str) -> str:
    """Id anónimo y estable de un jugador (el nombre nunca se guarda)."""
    norm = ''.join(ch for ch in str(name or '').lower() if ch.isalnum())
    return hashlib.sha256((salt + '|' + norm).encode('utf-8')).hexdigest()[:12]


def own_accounts(env: Dict[str, str]) -> set:
    """Nombres normalizados de todas nuestras cuentas del ladder (para marcar series entre ellas)."""
    keys = {k for k in list(env) + list(os.environ) if k.startswith('PS_LADDER_') and k.endswith('_USERNAME')}
    return {''.join(ch for ch in (os.environ.get(k) or env.get(k) or '').lower() if ch.isalnum()) for k in keys} - {''}


def pick_team_index(k: int, n: int, seed: int = SEED) -> int:
    """Equipo propio de la serie ``k``: sorteo propio y reproducible (no depende de la reanudación)."""
    return random.Random(seed * 1009 + k).randrange(n)


def series_decided(results: List[Optional[bool]]) -> bool:
    return sum(1 for r in results if r is True) >= 2 or sum(1 for r in results if r is False) >= 2


def team_class_from_battle(battle) -> str:
    """Clase del equipo rival con la hoja abierta (detector de arquetipos del pool)."""
    from showdown.rl.foe_pool import _plan_class
    mons = []
    for p in (getattr(battle, 'opponent_team', None) or {}).values():
        mons.append(SimpleNamespace(species=getattr(p, 'species', '') or '', ability=getattr(p, 'ability', '') or '',
                                    item=getattr(p, 'item', '') or '', moves=list((getattr(p, 'moves', None) or {}).keys())))
    try:
        return _plan_class(SimpleNamespace(mons=mons)) if mons else ''
    except Exception:  # noqa: BLE001
        return ''


def repertoire_for(rep_path: str, default_ck: str, opp_class: str) -> str:
    """Checkpoint del repertorio para la clase rival (como ``v2_run.repertoire_file``)."""
    if not rep_path or not Path(rep_path).is_file() or not opp_class:
        return default_ck
    rep = json.loads(Path(rep_path).read_text(encoding='utf-8'))
    f = (rep.get(opp_class) or {}).get('archivo') or ''
    return str(Path(rep_path).parent / f) if f and f != 'best_elite.pt' else default_ck


def done_series(out: Path) -> int:
    f = out / 'series.jsonl'
    return sum(1 for x in f.read_text(encoding='utf-8').splitlines() if x.strip()) if f.is_file() else 0


def make_player(args, account, server, team_export: str):
    from showdown.rl.live_series import enable_live_series_memory
    from showdown.rl.ppo.player import PPOPlayer

    class LadderPlayer(PPOPlayer):
        """PPOPlayer con repertorio por arquetipo rival (se fija en la vista previa de la partida 1 de cada serie)."""

        def teampreview(self, battle, *a, **kw):
            if self._series_class is None:
                self._series_class = team_class_from_battle(battle)
                want = repertoire_for(args.repertorio, str(Path(args.checkpoint).resolve()), self._series_class)
                if want != self._loaded_ck:
                    self.agent.load(want, map_location='cpu')
                    self._loaded_ck = want
            return super().teampreview(battle, *a, **kw)

    p = LadderPlayer(account_configuration=account, server_configuration=server, battle_format=args.format,
                     team=team_export, checkpoint=str(Path(args.checkpoint).resolve()),
                     preview_checkpoint=str(Path(args.preview).resolve()), greedy=True,
                     save_replays=str(Path(args.out).resolve() / 'replays'), log_level=logging.WARNING)
    p._series_class = None
    p._loaded_ck = str(Path(args.checkpoint).resolve())
    enable_live_series_memory(p)
    return p


def unregistered_assertion(auth_url: str, username: str, challstr: str, post=None) -> str:
    """Assertion del servidor de cuentas para un nombre NO registrado (act=getassertion).

    El modo sin contraseña de poke-env manda una assertion vacía, que solo sirve en servidores locales; el
    servidor oficial responde «nametaken … authentication token was invalid» (§4.58 enm. E)."""
    if post is None:
        import requests
        post = requests.post
    userid = ''.join(ch for ch in username.lower() if ch.isalnum())
    r = post(auth_url, data={'act': 'getassertion', 'userid': userid, 'challstr': challstr}, timeout=10.0)
    text = (r.text or '').strip()
    if not text or text.startswith(';') or text.startswith(']'):
        raise RuntimeError('el nombre está registrado o el servidor rechazó la assertion')
    return text


def use_unregistered_assertion(client) -> None:
    """Cambia el log_in de poke-env para cuentas sin contraseña: pide la assertion con getassertion."""
    async def log_in(split_message):
        challstr = split_message[2] + '|' + split_message[3]
        assertion = unregistered_assertion(client.server_configuration.authentication_url, client.username, challstr)
        await client.send_message(f'/trn {client.username},0,{assertion}')
        await client.change_avatar(client._avatar)
    client.log_in = log_in


async def wait_logged_in(p, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if p.ps_client.logged_in.is_set():
            return True
        await asyncio.sleep(1)
    return False


async def close_ladder_task(p, task, grace_s: Optional[float] = None) -> bool:
    """Espera a que ``p.ladder(1)`` termine; si no termina en ``grace_s``, lo cancela y deja el contador
    de partidas de poke-env en cero para que la serie siguiente pueda empezar. Devuelve si hubo que forzarlo."""
    try:
        await asyncio.wait_for(asyncio.shield(task), LADDER_GRACE_S if grace_s is None else grace_s)
        return False
    except asyncio.TimeoutError:
        pass
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass

    async def _drain():
        q = p._battle_count_queue
        while not q.empty():
            q.get_nowait()
            q.task_done()

    loop = getattr(getattr(p, 'ps_client', None), 'loop', None)
    if loop is not None and loop is not asyncio.get_running_loop():
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_drain(), loop))
    else:
        await _drain()
    return True


async def play_one_series(p, k: int, team_name: str, own_class: str, salt: str,
                          own: Optional[set] = None) -> Dict[str, Any]:
    """Busca una serie en el ladder y espera a que se decida. Devuelve la fila de ``series.jsonl``."""
    p.series_reset()
    p._series_class = None
    if p._loaded_ck != p.checkpoint_path:
        p.agent.load(p.checkpoint_path, map_location='cpu')
        p._loaded_ck = p.checkpoint_path
    before = set(p.battles)
    t0 = time.time()
    # En BO3 poke-env cuenta la serie en la sala del BO3: si el «win» de esa sala no llega (rival que se va),
    # p.ladder(1) no vuelve nunca. Por eso corre en paralelo y el cierre lo decide este bucle (§4.58 enm. D).
    ladder_task = asyncio.ensure_future(p.ladder(1))
    loop_t, last_change, last_fp = time.time(), time.time(), None
    while True:
        new = [b for tag, b in p.battles.items() if tag not in before]
        results = [b.won if b.finished else None for b in new]
        fp = (len(new), tuple(results), tuple(getattr(b, 'turn', 0) for b in new))
        if fp != last_fp:
            last_fp, last_change = fp, time.time()
        if new and series_decided(results) and all(b.finished for b in new):
            break
        if ladder_task.done() and new and all(b.finished for b in new):
            break
        if new and time.time() - last_change > IDLE_S or time.time() - loop_t > SERIES_MAX_S:
            break
        await asyncio.sleep(5)
    forced = await close_ladder_task(p, ladder_task)
    new = sorted((b for tag, b in p.battles.items() if tag not in before), key=lambda b: b.battle_tag)
    opp_names = {getattr(b, 'opponent_username', '') or '' for b in new} - {''}
    wins = sum(1 for b in new if b.won is True)
    losses = sum(1 for b in new if b.won is False)
    first = new[0] if new else None
    last = new[-1] if new else None
    return {
        'serie': k, 'fecha': time.strftime('%F %T'), 'equipo_propio': team_name, 'clase_propia': own_class,
        'rival': anon(next(iter(opp_names)), salt) if len(opp_names) == 1 else ('varios' if opp_names else ''),
        'clase_rival': p._series_class or '',
        'contra_propia': any(''.join(ch for ch in n.lower() if ch.isalnum()) in (own or set()) for n in opp_names),
        'red': Path(p._loaded_ck).name if p._loaded_ck else '',
        'partidas': [{'turnos': b.turn, 'ganó': b.won} for b in new],
        'victorias': wins, 'derrotas': losses,
        'resultado': 'ganada' if wins >= 2 else 'perdida' if losses >= 2 else 'incompleta',
        'rating_antes': getattr(first, 'rating', None) if first else None,
        'rating_rival': getattr(first, 'opponent_rating', None) if first else None,
        'rating_despues': getattr(last, 'rating', None) if last else None,
        'decisiones': p.decision_stats.as_dict() if hasattr(p, 'decision_stats') else {},
        'errores_memoria': getattr(p, 'live_series_errors', 0),
        'duracion_min': round((time.time() - t0) / 60, 1),
        'cierre_forzado': forced,
    }


async def main_async(args) -> int:
    from poke_env.ps_client import AccountConfiguration, ShowdownServerConfiguration

    from showdown.inference_sim.team_factory import load_agent_team, to_showdown_export
    from showdown.rl.foe_pool import _plan_class
    from showdown.rl.frozen_preview import configure_preview

    env = read_env(REPO / '.env')
    env.update(read_env(Path(args.env_file).expanduser()))
    own = own_accounts(env)
    pre = args.account_env
    user = os.environ.get(f'{pre}_USERNAME') or env.get(f'{pre}_USERNAME')
    pwd = os.environ.get(f'{pre}_PASSWORD') or env.get(f'{pre}_PASSWORD')
    salt = os.environ.get('PS_ANON_SALT') or env.get('PS_ANON_SALT') or ''
    for f in (args.checkpoint, args.preview):
        if not Path(f).is_file():
            print(f'[ladder] falta {f}', flush=True)
            return 2
    teams = load_agent_team(Path(args.pool))
    if not isinstance(teams, list) or len(teams) != 5:
        print('[ladder] --pool debe ser la carpeta del pool de 5', flush=True)
        return 2
    files = sorted(f.stem for f in Path(args.pool).glob('*.txt'))
    classes = [_plan_class(t) for t in teams]
    out = Path(args.out).resolve()
    (out / 'replays').mkdir(parents=True, exist_ok=True)
    print('[ladder] ' + configure_preview('ppo', checkpoint=str(Path(args.preview).resolve()), required=True), flush=True)
    k0 = done_series(out)
    plan = [(k, files[pick_team_index(k, 5)]) for k in range(k0, args.series)]
    print(f'[ladder] agente {args.agent}, formato {args.format}, series {k0}/{args.series} hechas; '
          f'pool {dict(zip(files, classes))}; repertorio {"sí" if args.repertorio else "no"}', flush=True)
    if args.dry_run:
        from showdown.rl.ppo.agent import PPOAgent, PPOConfig
        a = PPOAgent(PPOConfig(device='cpu'))
        a.load(str(Path(args.checkpoint).resolve()))
        print(f"[ladder] checkpoint: obs_mega_live={getattr(a.cfg, 'obs_mega_live', None)} "
              f"series_memory={getattr(a.cfg, 'series_memory', None)} combat_vocab={getattr(a.cfg, 'combat_vocab', None)}",
              flush=True)
        if args.repertorio:  # cada red del repertorio se carga en CPU como en la partida (las élites vienen de la GPU)
            rep = json.loads(Path(args.repertorio).read_text(encoding='utf-8'))
            for cls in rep:
                want = repertoire_for(args.repertorio, str(Path(args.checkpoint).resolve()), cls)
                a.load(want, map_location='cpu')
                print(f'[ladder] repertorio {cls}: {Path(want).name} carga ok', flush=True)
        print(f'[ladder] próximas series: {plan[:5]}; cuenta {("configurada" if pwd else "sin registrar (sin contraseña)") if user else "FALTA"}; '
              f'sal {"configurada" if salt else "FALTA"}', flush=True)
        return 0
    if not user or not salt:
        print(f'[ladder] faltan {pre}_USERNAME / PS_ANON_SALT en {args.env_file}', flush=True)
        return 2
    p = make_player(args, AccountConfiguration(user, pwd or None), ShowdownServerConfiguration,
                    to_showdown_export(teams[files.index(plan[0][1])]) if plan else '')
    if not pwd:
        use_unregistered_assertion(p.ps_client)
    if plan and not await wait_logged_in(p, LOGIN_TIMEOUT_S):
        print(f'[ladder] no se pudo iniciar sesión con la cuenta de {args.agent} en {LOGIN_TIMEOUT_S:.0f} s', flush=True)
        return 3
    for k, name in plan:
        if (out / 'STOP').exists():
            print('[ladder] STOP encontrado: se detiene', flush=True)
            break
        idx = files.index(name)
        p.update_team(to_showdown_export(teams[idx]))
        row = await play_one_series(p, k, name, classes[idx], salt, own)
        row['agente'] = args.agent
        with (out / 'series.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(f"[ladder] serie {k + 1}/{args.series}: {row['resultado']} {row['victorias']}-{row['derrotas']} "
              f"({row['clase_propia']} vs {row['clase_rival'] or '?'}), rating {row['rating_despues']}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--agent', required=True, choices=('F', 'I', 'J', 'K'))
    ap.add_argument('--account-env', required=True, help='prefijo de las credenciales en .env (p. ej. PS_LADDER_F)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--preview', required=True)
    ap.add_argument('--repertorio', default='', help='repertorio.json de I/J/K (opcional)')
    ap.add_argument('--pool', required=True, help='carpeta con los 5 equipos del pool')
    ap.add_argument('--series', type=int, default=50)
    ap.add_argument('--format', default=MD_ENV['POKEMON_MODE'])
    ap.add_argument('--out', default='')
    ap.add_argument('--env-file', default=str(Path.home() / '.iapsvgc' / 'ladder.env'),
                    help='credenciales del ladder fuera del repositorio')
    ap.add_argument('--dry-run', action='store_true', help='carga todo y muestra el plan, sin conectarse')
    args = ap.parse_args(argv)
    if 'regmd' not in args.format or 'bo3' not in args.format:
        print(f'[ladder] el formato debe ser Reg M-D BO3, no {args.format}', flush=True)
        return 2
    args.out = args.out or str(Path.home() / 'iapsvgc_online' / 'ladder' / args.agent)
    for k, v in MD_ENV.items():
        os.environ[k] = v
    os.environ.pop('PS_RL_STRICT', None)
    if sys.platform == 'win32' and not args.dry_run:
        try:  # mientras corre, Windows no suspende el equipo (no cambia la configuración de energía)
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        except Exception:
            pass
    return asyncio.run(main_async(args))


if __name__ == '__main__':
    raise SystemExit(main())
