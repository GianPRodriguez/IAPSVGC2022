"""Serie BO3 online en Reg M-D: el agente F del corte (vista previa PPO + combate PPO) reta a un usuario de Showdown.

Corre en el laptop (CPU), con la misma configuración que la Conclusión 2.0 usa para F:
- ``PPOPlayer`` con política determinista (la acción más probable), sin espejo IAP (el rival es una persona);
- memoria de serie BO3 en vivo (``showdown.rl.live_series``), como en el entrenamiento;
- entorno de Reg M-D: ``CHAMPIONS_DEX=md``, ``PREVIEW_VOCAB=md2`` y formato ``gen9championsvgc2026regmdbo3``.

Los checkpoints y el equipo no están en el repositorio (los equipos del pool vienen de repeticiones): se pasan por
ruta. El resumen y las repeticiones se guardan en ``--out``, que por defecto queda fuera del repositorio.
Credenciales: ``PS_USERNAME`` / ``PS_PASSWORD`` del ``.env`` (no se imprimen).

    python scripts/online/corte_online_bo3.py --opponent <usuario> \
        --checkpoint <ppo_Fmd_s2/final.pt> --preview <preview_ppo_pv2/final.pt> --team <trick_room.txt>
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

MD_ENV = {
    'CHAMPIONS_DEX': 'md',
    'PREVIEW_VOCAB': 'md2',
    'POKEMON_MODE': 'gen9championsvgc2026regmdbo3',
    'INFERENCE_SIM_FORMAT': 'gen9championsvgc2026regmd',
    'PPO_DEVICE': 'cpu',
}


def _read_env(path: Path) -> dict:
    out = {}
    if path.is_file():
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                k, v = line.split('=', 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


async def main_async(args) -> int:
    from poke_env.ps_client import AccountConfiguration, ShowdownServerConfiguration

    from showdown.inference_sim.team_factory import load_team_file, to_showdown_export
    from showdown.rl.frozen_preview import configure_preview
    from showdown.rl.live_series import enable_live_series_memory, series_games_recorded
    from showdown.rl.ppo.player import PPOPlayer

    env = _read_env(REPO / '.env')
    user = os.environ.get('PS_USERNAME') or env.get('PS_USERNAME')
    pwd = os.environ.get('PS_PASSWORD') or env.get('PS_PASSWORD')
    if not user or not pwd:
        print('[online] faltan PS_USERNAME / PS_PASSWORD en .env', flush=True)
        return 2
    ck, pv, tm = (Path(p).resolve() for p in (args.checkpoint, args.preview, args.team))
    for p in (ck, pv, tm):
        if not p.is_file():
            print(f'[online] falta {p}', flush=True)
            return 2
    out = Path(args.out).resolve()
    (out / 'replays').mkdir(parents=True, exist_ok=True)

    print('[online] ' + configure_preview('ppo', checkpoint=str(pv), required=True), flush=True)
    team = to_showdown_export(load_team_file(tm))
    player = PPOPlayer(
        account_configuration=AccountConfiguration(user, pwd),
        server_configuration=ShowdownServerConfiguration,
        battle_format=args.format,
        team=team,
        checkpoint=str(ck),
        preview_checkpoint=str(pv),
        greedy=True,
        save_replays=str(out / 'replays'),
        start_timer_on_battle_start=False,
        log_level=logging.INFO,
    )
    if not player.agent or not player.checkpoint_path:
        print('[online] no se cargó el checkpoint', flush=True)
        return 2
    cfg = player.agent.cfg
    print(f"[online] checkpoint {ck.name}: series_memory={getattr(cfg, 'series_memory', None)} "
          f"combat_vocab={getattr(cfg, 'combat_vocab', None)} obs_field_turns={getattr(cfg, 'obs_field_turns', None)}",
          flush=True)
    enable_live_series_memory(player)
    player.series_reset()
    print(f'[online] {user} reta a {args.opponent} ({args.format}), equipo {tm.name}', flush=True)
    t0 = time.time()
    await player.send_challenges(args.opponent, n_challenges=1)

    games = []
    for tag, b in player.battles.items():
        games.append({'sala': tag, 'turnos': b.turn, 'ganó': b.won,
                      'equipo_rival': sorted(m.species for m in b.opponent_team.values())})
    wins = sum(1 for g in games if g['ganó'])
    losses = sum(1 for g in games if g['ganó'] is False)
    summary = {'formato': args.format, 'agente': 'F del corte (pv2 + s2)', 'equipo': tm.name,
               'checkpoint': ck.name, 'preview': pv.name, 'partidas': games, 'victorias': wins,
               'derrotas': losses, 'serie': 'ganada' if wins > losses else 'perdida',
               'decisiones': player.decision_stats.as_dict(),
               'partidas_en_memoria_de_serie': series_games_recorded(player),
               'errores_memoria': getattr(player, 'live_series_errors', 0),
               'duracion_min': round((time.time() - t0) / 60, 1)}
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (out / f'bo3_{stamp}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--opponent', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--preview', required=True)
    ap.add_argument('--team', required=True)
    ap.add_argument('--format', default=MD_ENV['POKEMON_MODE'])
    ap.add_argument('--out', default=str(Path.home() / 'iapsvgc_online' / 'corte'))
    args = ap.parse_args(argv)
    if 'regmd' not in args.format or 'bo3' not in args.format:
        print(f'[online] el formato debe ser Reg M-D BO3, no {args.format}', flush=True)
        return 2
    for k, v in MD_ENV.items():
        os.environ[k] = v
    os.environ.pop('PS_RL_STRICT', None)  # un error en un turno no debe tumbar la serie (se cuenta)
    return asyncio.run(main_async(args))


if __name__ == '__main__':
    raise SystemExit(main())
