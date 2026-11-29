# Checkpoints de DDQN v2

Copia de los checkpoints del brazo L3 (protocolo §4.20 / §5.19), confirmado el 29-11-2026 como **DDQN v2**.
Es la última versión, no la final. Los originales están en el servidor, en `~/iapsvgc_runs/l3/ddqn_L3_s<k>/`;
los md5 coinciden.

## Receta

DDQN v1 (`~/iapsvgc_runs/kickoff_ddqn_v2/ddqn_s<k>/final.pt`), con ε = 0,05 en el arranque en caliente, + 1M pasos en series BO3 con máscara del Protect consecutivo,
sin memoria de serie, con greedy_joint nivel 3 en la mezcla de rivales
(`random:150k, greedy_solo:200k, greedy_joint:200k, greedy_joint_arq3:200k, expectimax_bayesian:250k`,
`--expand-omega`). Preview v2.1b, equipo fijo `showdown/rl/data/ddqn_team.txt`, commit `c81ba9d` (ddqn_spec 1.19).

## Contenido

| Carpeta | `val` (3 heur.) | `eval` (3 heur.) | `eval` nivel 3 | md5 de `final.pt` |
|---|---|---|---|---|
| `ddqn_s0/` | pendiente | 64,8 % | 53,0 % | `c40b675eca3b93eca9d73a8af0759f6f` |
| `ddqn_s1/` | pendiente | 58,0 % | 46,0 % | `7b84eb9536681499d323475764610ebc` |
| `ddqn_s2/` | pendiente | 67,5 % | 59,0 % | `fd175652077f3810b069c87ba5bad0d2` |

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
from showdown.rl.ddqn.agent import DDQNAgent, DDQNConfig
agent = DDQNAgent(DDQNConfig(device='cpu'))
agent.load('checkpoints/ddqn_v2/ddqn_s0/final.pt')
```

Para jugar como en la tesis se necesitan: preview v2.1b (el mismo de DDQN v1), `RL_OBS_ABILITIES=1` y
`RL_MASK_PROTECT_STREAK=1`.
