"""Puente Streamlit ↔ PPO / DDQN (poke-env): el bot invita a un BO3 y emite la recompensa por turno.

PPO y DDQN juegan con la ruta validada de la web (``PPOPlayer`` / ``DDQNPlayer`` de poke-env: observación con la
calculadora real, máscara del Protect consecutivo desde el checkpoint, preview v2.1b), no con el motor clásico de
``run.py`` que usan los baselines. La versión y la semilla salen de ``scripts/online/web_agents.json``, la misma
fuente que la web de AWS: siempre la última versión estable.

La partida corre en un proceso aparte (``multiprocessing``) y habla con la página por una cola con el mismo formato
que ``battle_bridge.poll_session`` ya entiende:
- ``[0]`` empezó una partida;
- ``[2, etiqueta, '', '', '', '', '', '', '', delta, '', total, '']`` recompensa (Spec C2 × 100) en cada turno;
- ``[-1, ganó_el_bot, bot, rival]`` fin de la serie;
- ``[-5]`` sin sesión y ``[-6]`` error.
"""
from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_AGENTS = REPO_ROOT / 'scripts' / 'online' / 'web_agents.json'
TRAINING_TEAM = REPO_ROOT / 'showdown' / 'rl' / 'data' / 'ddqn_team.txt'
PREVIEW_CKPT = REPO_ROOT / 'logs' / 'online_ddqn' / 'preview_v21b_s0.pt'
FORMAT = 'gen9championsvgc2026regmdbo3'   # Reg M-D; PPO/DDQN M-D salen del corte (hoy no se invitan desde Jugar)
SCALE = 100.0        # la página muestra la recompensa C2 × 100

# Equipos disponibles para los agentes entrenados (por ahora, solo el de entrenamiento).
RL_TEAMS: Dict[str, Tuple[str, Path]] = {
    'ddqn_team': ('Equipo de entrenamiento (Raichu-Mega-Y, Rillaboom, Gholdengo, Arcanine-H, Staraptor-Mega, '
                  'Primarina)', TRAINING_TEAM),
}


def rl_agents() -> Dict[str, Dict[str, str]]:
    """{'ppo': {'nombre': 'PPO v3', 'checkpoint': ...}, 'ddqn': {...}} desde web_agents.json."""
    cfg = json.loads(WEB_AGENTS.read_text(encoding='utf-8'))
    out = {}
    for key in ('ppo', 'ddqn'):
        ck = Path(cfg[key]['checkpoint'])
        out[key] = {'nombre': cfg[key]['nombre'], 'checkpoint': str(ck if ck.is_absolute() else REPO_ROOT / ck)}
    return out


def team_export(team_key: str) -> str:
    return RL_TEAMS[team_key][1].read_text(encoding='utf-8')


def _iap(label: str, delta: float, total: float) -> list:
    return [2, label, '', '', '', '', '', '', '', round(delta, 1), '', round(total, 1), '']


def _worker(q, human: str, family: str, checkpoint: str, team_path: str, local: bool) -> None:
    """Proceso de la partida: login con la cuenta del .env, reto BO3 a ``human`` y telemetría."""
    import asyncio
    import logging
    import os
    import sys

    sys.path.insert(0, str(REPO_ROOT))
    os.environ.setdefault('PPO_DEVICE', 'cpu')
    os.environ.setdefault('DDQN_DEVICE', 'cpu')
    os.environ.setdefault('PREVIEW_DEVICE', 'cpu')
    os.environ['PREVIEW_SAMPLE'] = '1'          # preview con sorteo T = 1, como en la web contra personas
    os.environ['PREVIEW_TEMPERATURE'] = '1.0'
    os.environ.pop('PS_RL_STRICT', None)
    try:
        from poke_env.ps_client import (AccountConfiguration, LocalhostServerConfiguration,
                                        ShowdownServerConfiguration)

        from showdown.inference_sim.team_factory import load_team_file, to_showdown_export
        from showdown.rl.pe_adapter import snapshot_from_battle
        from showdown.rl.reward import RewardCandidate, compute_reward
        from showdown.rl.snapshot import material_from_side
        from showdown.ui.battle_bridge import load_bot_credentials

        user, pwd, _ = load_bot_credentials()
        if not user or not pwd:
            q.put([-5])
            return
        team = to_showdown_export(load_team_file(team_path))
        if family == 'ppo':
            from showdown.rl.ppo.player import PPOPlayer as Base
            extra = dict(greedy=False, temperature=0.5)    # el modo contra personas (memorizacion §19)
        else:
            from showdown.rl.ddqn.player import DDQNPlayer as Base
            extra = dict(epsilon=0.0, required=True)

        class TelemetryPlayer(Base):
            """El agente de siempre, más la recompensa C2 por turno para la página."""

            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self._prev: dict = {}
                self._total = 0.0
                self._started: set = set()

            def _push(self, battle, label: str) -> None:
                try:
                    snap = snapshot_from_battle(battle)
                    cur = (material_from_side(snap.our), material_from_side(snap.foe))
                    prev = self._prev.get(battle.battle_tag)
                    self._prev[battle.battle_tag] = cur
                    if prev is None:
                        return
                    r = compute_reward(candidate=RewardCandidate.DENSE, prev_our=prev[0], prev_foe=prev[1],
                                       cur_our=cur[0], cur_foe=cur[1], finished=bool(battle.finished),
                                       won=battle.won, tied=bool(battle.finished and battle.won is None))
                    delta = SCALE * float(r.reward)
                    self._total += delta
                    q.put(_iap(label, delta, self._total))
                except Exception:
                    pass

            def choose_move(self, battle):
                if battle.battle_tag not in self._started:
                    self._started.add(battle.battle_tag)
                    q.put([0])
                self._push(battle, 'Turno')
                return super().choose_move(battle)

            def _battle_finished_callback(self, battle):
                self._push(battle, 'Fin juego')
                return super()._battle_finished_callback(battle)

        server = LocalhostServerConfiguration if local else ShowdownServerConfiguration
        player = TelemetryPlayer(
            account_configuration=AccountConfiguration(user, pwd),
            server_configuration=server,
            battle_format=FORMAT,
            team=team,
            checkpoint=checkpoint,
            preview_checkpoint=str(PREVIEW_CKPT),
            start_timer_on_battle_start=True,
            accept_open_team_sheet=True,
            log_level=logging.WARNING,
            **extra,
        )

        async def _run():
            await player.send_challenges(human, n_challenges=1)

        asyncio.run(_run())
        done = [b for b in player.battles.values() if b.finished]
        wins = sum(1 for b in done if b.won)
        losses = sum(1 for b in done if b.won is False)
        q.put([-1, wins > losses, user, human])
    except Exception as exc:  # noqa: BLE001 - cualquier fallo se informa a la página
        try:
            q.put([-6])
            q.put(['error', repr(exc)[:300]])
        except Exception:
            pass


def start_rl_challenge(*, human_username: str, family: str, team_key: str = 'ddqn_team',
                       server_choice: str = 'oficial'):
    """Lanza la partida de PPO / DDQN contra ``human_username``; devuelve una ``BattleSession``."""
    from showdown.ui.battle_bridge import BattleSession, load_bot_credentials

    bot_user, bot_pass, _ = load_bot_credentials()
    if not bot_user or not bot_pass:
        raise RuntimeError('Faltan PS_USERNAME / PS_PASSWORD en el archivo .env del proyecto.')
    human = (human_username or '').strip()
    if not human:
        raise ValueError('Escribe tu usuario de Pokémon Showdown.')
    agents = rl_agents()
    if family not in agents:
        raise ValueError(f'Agente entrenado desconocido: {family!r}')
    ck = agents[family]['checkpoint']
    for p in (Path(ck), PREVIEW_CKPT, RL_TEAMS[team_key][1]):
        if not Path(p).is_file():
            raise FileNotFoundError(f'Falta {p}')
    ctx = multiprocessing.get_context('spawn')
    q = ctx.Queue()
    local = 'local' in (server_choice or '').lower()
    proc = ctx.Process(target=_worker, args=(q, human, family, ck, str(RL_TEAMS[team_key][1]), local), daemon=True)
    session = BattleSession(queue=q, thread=proc, opponent=human, status='challenging')
    session.log_lines.append(f'Bot «{bot_user}» invita a «{human}» ({FORMAT}) con {agents[family]["nombre"]} '
                             f'({Path(ck).parent.name}) · {"local" if local else "oficial"}')
    proc.start()
    return session
