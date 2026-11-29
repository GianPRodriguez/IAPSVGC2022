# Checkpoints de PPO v3

Copia de los checkpoints del brazo L3 (protocolo §4.20 / §5.19), confirmado el 29-11-2026 como **PPO v3**.
Es la última versión, no la final. Los originales están en el servidor, en `~/iapsvgc_runs/l3/ppo_L3_s<k>/`;
los md5 coinciden.

## Receta

PPO v2 (`checkpoints/ppo_v2/ppo_s<k>/final.pt`) + 1M pasos en series BO3 con máscara del Protect consecutivo,
sin memoria de serie, con greedy_joint nivel 3 en la mezcla de rivales
(`random:150k, greedy_solo:200k, greedy_joint:200k, greedy_joint_arq3:200k, expectimax_bayesian:250k`,
`--expand-omega`). Preview v2.1b, equipo fijo `showdown/rl/data/ddqn_team.txt`, commit `c81ba9d` (ppo_spec 1.19).

## Contenido

| Carpeta | `val` (3 heur.) | `eval` (3 heur.) | `eval` nivel 3 | md5 de `final.pt` |
|---|---|---|---|---|
| `ppo_s0/` | pendiente | 86,5 % | 82,5 % | `e1e7fc707747584ffc507db6d41cb825` |
| `ppo_s1/` | pendiente | 86,3 % | 81,0 % | `163ac1a5b8fbd288e039afba46e0e4ad` |
| `ppo_s2/` | pendiente | 88,2 % | 71,5 % | `7d5a265649c344f9c3a771f3aaf2619f` |

La columna `eval` viene de `policy_diag` con 200 partidas por rival (§5.19). La semilla oficial se elegirá por
`val` (decisión del usuario, 29-11-2026): media de las 3 heurísticas, con desempate por el nivel 3
(`scripts/server/l3_val_queue.sh`, en cola después de la confirmación de G/H).

Archivos por carpeta:
- `final.pt`: el modelo evaluado.
- `train_meta.json`: configuración.
- `reporte.txt`: reporte del entrenamiento.
- `best.json`: el mejor checkpoint según la validación interna. El `best.pt` no se sube.

## Uso

```python
from showdown.rl.ppo.agent import PPOAgent, PPOConfig
agent = PPOAgent(PPOConfig(device='cpu'))
agent.load('checkpoints/ppo_v3/ppo_s0/final.pt')
```

Para jugar como en la tesis se necesitan: preview `team_preview_ppo` v2.1b, `RL_OBS_ABILITIES=1` y
`RL_MASK_PROTECT_STREAK=1`.
