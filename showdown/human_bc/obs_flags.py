"""Qué observación lleva un conjunto del BC y cuál pide un checkpoint (protocolo §4.63).

El BC de siempre usa su propia obs (memoria de serie + habilidades + plan). El ancla de F tiene que leer la obs de F
(turnos del campo, vocabulario M-D, forma Mega), así que su conjunto se arma con esas opciones. ``build_dataset`` guarda en
``obs_flags.json`` las opciones con que se armó y ``train_bc`` se niega a mezclar.

    eval "$(python -m showdown.human_bc.obs_flags --checkpoint F/final.pt)"     # exporta las variables de entorno
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict

# opción de PPOConfig -> variable de entorno
ENV = {'obs_abilities': 'RL_OBS_ABILITIES', 'series_memory': 'RL_OBS_SERIES_MEMORY', 'plan_obs': 'RL_OBS_PLAN',
       'obs_field_turns': 'RL_OBS_FIELD_TURNS', 'obs_foe_plan': 'RL_OBS_FOE_PLAN', 'combat_vocab': 'RL_COMBAT_VOCAB',
       'obs_mega_live': 'RL_OBS_MEGA_LIVE', 'obs_tactic': 'RL_OBS_TACTIC'}
FILE = 'obs_flags.json'
# Con lo que se armaron los conjuntos anteriores, que no tienen el archivo (plan_obs se ve en el ancho de la obs).
OLD = {'obs_abilities': True, 'series_memory': True, 'obs_field_turns': False, 'obs_foe_plan': False, 'combat_vocab': 'mc',
       'obs_mega_live': False, 'obs_tactic': False}


def of_env() -> Dict[str, object]:
    on = lambda v: os.environ.get(v, '').strip().lower() in ('1', 'true', 'yes', 'on')  # noqa: E731
    out: Dict[str, object] = {k: on(v) for k, v in ENV.items() if k != 'combat_vocab'}
    out['combat_vocab'] = os.environ.get(ENV['combat_vocab'], '').strip() or 'mc'
    return out


def of_cfg(cfg) -> Dict[str, object]:
    out: Dict[str, object] = {k: bool(getattr(cfg, k, False)) for k in ENV if k != 'combat_vocab'}
    out['combat_vocab'] = str(getattr(cfg, 'combat_vocab', 'mc') or 'mc')
    return out


def write(out: Path) -> None:
    (out / FILE).write_text(json.dumps(of_env(), indent=1), encoding='utf-8')


def check(data: Path, cfg) -> None:
    """Error si el conjunto no se armó con la obs que lee la red. ``plan_obs`` no cuenta: ``train_bc`` recorta el bloque."""
    f = data / FILE
    have = {**OLD, **(json.loads(f.read_text(encoding='utf-8')) if f.is_file() else {})}   # las opciones nuevas estaban apagadas
    want = of_cfg(cfg)
    diff = {k: (have.get(k), want[k]) for k in OLD if have.get(k) != want[k]}
    if diff:
        raise ValueError(f'{data}: la obs del conjunto no es la de la red (conjunto, red): {diff}')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--checkpoint', required=True)
    a = ap.parse_args(argv)
    from showdown.rl.ppo.agent import PPOAgent, PPOConfig
    ag = PPOAgent(PPOConfig(device='cpu'))
    ag.load(os.path.expanduser(a.checkpoint))
    for k, v in of_cfg(ag.cfg).items():
        print(f'export {ENV[k]}={v if k == "combat_vocab" else int(bool(v))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
