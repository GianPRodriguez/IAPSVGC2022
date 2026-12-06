# Entrenamiento en el servidor (phantom)

Guía para correr entrenamiento y experimentación en el servidor de la tesis,
aprovechando sus 32 hilos y 3 GPU. La laptop ya no se usa para experimentar.

| Recurso | Servidor |
|---|---|
| CPU | AMD Threadripper PRO 5955WX, 16 núcleos / 32 hilos |
| RAM | 251 GiB |
| GPU | 3 × NVIDIA RTX A5500 (24 GiB c/u), driver CUDA 13.0 |
| SO | Ubuntu 24.04, sin sudo |
| Python | conda `kuroneko` (Python 3.14) |
| Node | v26 |

## Principio: un método a la vez, paralelismo por dentro

Nunca se entrenan dos métodos distintos al mismo tiempo. Cada entrenamiento
dispone de todo el servidor y lo aprovecha internamente:

| Qué | Cómo se paraleliza | Opción |
|---|---|---|
| DDQN / PPO (combate) | N batallas en N procesos; la red decide en lote en GPU | `--num-envs`, `--envs-per-server`, `--device` |
| Tuning de hiperparámetros (mismo método) | Trials simultáneos, uno por GPU, con puertos separados | `--parallel-trials` (+ `--num-envs` por trial en DDQN/PPO) |
| Heurísticos: random, greedy_solo, greedy_joint, expectimax (`run_robust_e2e`) | Los matchups se reparten en procesos; un reporte combinado | `--procs`, `--workers` |
| Tuning de expectimax / barrido MCTS | Cada corrida E2E usa `--procs` | `--procs` |
| Secuencia completa | Cola que ejecuta un paso tras otro, con reanudación | `run_train_queue` |

Por qué procesos y no hilos: las decisiones de los bots (greedy_joint,
expectimax, la inferencia de stats) son Python puro. En un solo proceso
compiten por un núcleo aunque se usen corrutinas. Con procesos, cada batalla
usa su propio núcleo.

Por qué la GPU ayuda poco por sí sola: las redes son chicas (observación de 1024
dimensiones, MLP). El cuello de botella es simular batallas en CPU. La GPU
sirve para decidir en lote y para correr trials de tuning en paralelo.

## Puesta en marcha (una vez)

Estructura esperada (ya existe en el servidor):

```
~/20152948-GIANPIERRERODRIGUEZ/
  IAPSVGC2022/        <- este repo
  pokemon-showdown/   <- con npm install hecho
  poke-env/
  damage-calc/
```

```bash
conda activate kuroneko
cd ~/20152948-GIANPIERRERODRIGUEZ/IAPSVGC2022
pip install -r requirements-dev.txt          # incluye -e ../poke-env
pip install "torch>=2.0,<3" --index-url https://download.pytorch.org/whl/cu130
pip install scipy matplotlib pytest

# Repos hermanos en los commits validados y compilados (ver "Versiones")
B=~/20152948-GIANPIERRERODRIGUEZ
git -C $B/pokemon-showdown checkout 5b01be810 && (cd $B/pokemon-showdown && node build)
git -C $B/poke-env checkout 7ff6212
git -C $B/damage-calc checkout bacbbfc && (cd $B/damage-calc/calc && rm -rf dist .tsbuildinfo && npm run compile)

bash scripts/server/check_env.sh             # debe terminar con 0 faltantes
```

`node` viene de nvm y solo entra al PATH en shells interactivos. El código lo
busca solo (`NODE_BINARY` > PATH > `~/.nvm/versions/node/*`) y lo pasa a los
procesos hijos, así que también funciona desde SSH, cron o la cola.

El límite de archivos abiertos (`ulimit -n` = 1024) se sube solo hasta 65536 al
arrancar cada entrenamiento. No hace falta sudo, porque el límite duro es 1048576.

## Flujo de trabajo con la laptop

- **Laptop**: única fuente de código. Allí se edita y se hace commit y push.
- **Servidor**: solo `git pull`, mediante el script:

```bash
bash scripts/server/sync.sh
```

Los entrenamientos escriben en archivos versionados de `logs/`. El script
respalda esos cambios en `~/iapsvgc_runs/_logs_backup/<fecha>/`, restaura
`logs/` y hace `git pull --ff-only`. Si encuentra cambios fuera de `logs/` se
detiene sin tocar nada.

## Corridas largas: usar tmux

Las corridas duran horas. Hay que lanzarlas dentro de `tmux` para que sigan
corriendo si se cae la conexión SSH:

```bash
tmux new -s tesis            # crear sesión
conda activate kuroneko
# ... lanzar el entrenamiento ...
# Ctrl+b, luego d            -> desacoplar (sigue corriendo)
tmux attach -t tesis         # volver a verla
```

## Comandos recomendados para este servidor

`{N}` = entornos o procesos paralelos. Por defecto son núcleos menos 4, con
tope de 28; en este servidor da 28. Pasar `0` en `--num-envs` o `--procs` lo
calcula solo.

### DDQN / PPO (combate)

```bash
python -m showdown.rl.ddqn.train --seed 0 --opponent curriculum --start-ps \
  --num-envs 32 --envs-per-server 4 --device cuda \
  --checkpoint-dir ~/iapsvgc_runs/ddqn_s0

python -m showdown.rl.ppo.train --seed 0 --opponent curriculum --start-ps \
  --num-envs 24 --envs-per-server 4 --device cuda \
  --checkpoint-dir ~/iapsvgc_runs/ppo_s0
```

- **Calibrado (15-11-2026):** las batallas escalan hasta ~32 entornos con 4 por servidor
  (~460 pasos/s); con más de 4 por servidor la CPU se satura. Con aprendizaje el ritmo
  quedaba en ~130–155 pasos/s, limitado por el aprendiz; desde ddqn_spec 1.13 (replay y
  aumentación en GPU) llega a ~410 pasos/s. `RL_REPLAY_DEVICE=cpu` vuelve a la versión
  anterior. Ver `docs/ddqn_kickoff_checklist.md`.
- `--steps` y las fases cuentan pasos de entorno **totales** (suma de los N
  entornos). El presupuesto no cambia al variar `--num-envs`; solo termina antes.
- `--envs-per-server 4`: 24 entornos sobre 6 servidores Showdown (puertos
  8000-8005). Cada servidor ya reparte sus batallas en subprocesos propios.
- Los pasos son asíncronos: la red decide en lote para los entornos que ya
  respondieron, sin esperar al más lento. En PPO se esperan todos antes de cada
  actualización, así que el lote es on-policy y el GAE es exacto por entorno.
- Si un entorno se cuelga o muere, se relanza solo. Ese paso se marca como
  `crash` y no entra al buffer. El contador `restarts=` aparece en el heartbeat.

#### Preview congelado de la familia (obligatorio en runs oficiales)

El combate juega con el preview ya entrenado de su familia: PPO-preview para
DDQN/PPO, Nash para MCTS y QD-PGA para la familia QD. Si el checkpoint no
aparece, el código usa la formación fija `/team 1234`. Para que eso no pase en
silencio en un run oficial:

```bash
python -m showdown.rl.ddqn.train ... \
  --preview-checkpoint ~/iapsvgc_runs/<run>/preview_ppo/final.pt --require-preview
```

Al arrancar, el entrenador imprime `preview=... cargado=sí|NO`. Con
`--require-preview`, un preview que no carga detiene el entrenamiento. La ruta
se propaga a los procesos de los entornos.

### Tuning de hiperparámetros (DDQN / PPO)

```bash
python -m showdown.inference_sim.run_ddqn_hp_tune --seed 0 --max-trials 6 \
  --opponent greedy_joint --start-ps --steps 50000 --suite-games 20 \
  --parallel-trials 3 --num-envs 8 --device cuda
```

Tres trials simultáneos, cada uno en su GPU y con 8 entornos (24 en total). La
regla "se acepta si mejora el mejor" se aplica después en el orden original, así
que el resultado es idéntico al de la corrida secuencial. Los demás tuners
(preview PPO/Nash/QD-PGA y QD-PPO/PGA/PPGA) aceptan `--parallel-trials`.

### Heurísticos y evaluación (robust E2E)

```bash
python -m showdown.inference_sim.run_robust_e2e --teams 100 --seed 10 \
  --player-a expectimax_bayesian --player-b greedy_joint \
  --procs 24 --workers 1 --start-ps
```

- `--procs 24 --workers 1`: 24 procesos, cada uno con su servidor Showdown
  (puertos 8000-8023). Los 50 matchups se reparten entre ellos.
- El reporte (`logs/robust_e2e_report.txt`), el fixplan y los diagnósticos de
  greedy_joint y expectimax se combinan en uno solo, igual que en una corrida de
  un proceso.
- Tuning de expectimax: `run_expectimax_tune ... --procs 24 --workers 1`.
- Barrido MCTS: `run_mcts_sims_sweep ... --procs 24`.
- **B validado por defecto (desde 2026-11-14)**: B usa el mismo wrapper que A (espejo
  IAP, OTS del rival, manejo de SP según su agente), así que ambos lados tienen la misma
  información. `random` siempre va crudo (no calcula daño). `--b-validated` se mantiene
  por compatibilidad y no cambia nada.
- **Prior meta leave-one-out (desde 2026-11-14, por defecto)**: el prior de SP (`meta_sp_prior`, usado por greedy en Spe y por las creencias) y los mundos de expectimax (`belief.py`) se construyen con `metavgc_regmc_teams.json`, el mismo pool de equipos de la evaluación. El wrapper validated descuenta los sets del equipo rival en cada juego (`apply_prior_leave_one_out`); el agente no recibe información nueva, solo se le quita la del rival. Efecto medido sobre los 1800 sets: Spe exacta 95,3 % → 91,7 % (error medio 1,25 SP), reparto completo 80,1 % → 74,2 %. `PS_PRIOR_LOO=0` restaura el prior completo (solo para reproducir corridas antiguas).
- **Rivales del entrenamiento RL validados (rl_env_spec v1.19)**: en `PokeEnvBattleBackend`, greedy_solo / greedy_joint / expectimax_bayesian usan el mismo wrapper validated que en `run_robust_e2e` (antes eran jugadores poke-env crudos, ~2 pts más débiles). `PS_RL_FOE_VALIDATED=0` restaura el rival crudo. Resultados RL vs heurísticos previos no son comparables.
- **Equipo fijo de DDQN (rl_env_spec v1.25):** `showdown/rl/data/ddqn_team.txt` por defecto;
  `--agent-team <archivo>` lo cambia y `--agent-team pool` sortea también el del agente.
  Se mantiene fijo hasta nueva indicación del usuario.
- **Separación de equipos (rl_env_spec v1.24):** `PS_TEAM_SPLIT=all|train|eval`. Los
  entrenamientos RL y de preview usan `train` (200 equipos) por defecto; la Conclusión,
  `eval` (100). `run_robust_e2e` sigue en `all` salvo `--team-split train|eval`. Con
  `train`/`eval`, el prior de SP y los mundos de expectimax salen solo de `train`.
- **Modo estricto de los jugadores RL (rl_env_spec v1.22):** `PS_RL_STRICT=1` hace que
  `DDQNPlayer` propague cualquier excepción de `choose_move` (para validación en vivo y
  tests). Sin él, la excepción se cuenta en `player.decision_stats` y se registran las
  primeras `PS_RL_GUARD_LOG_N` (5) con traceback.
- **Rivales del entrenamiento RL con sorteo entre casi-empates (rl_env_spec v1.21, por
  defecto):** joint con margen 8 y expectimax con `phase1_tie_margin=3`, aplicados por
  instancia del rival. `PS_RL_FOE_TIE=0` los vuelve deterministas. La evaluación
  (`run_robust_e2e`) sigue determinista; para sortear ahí hay que pedirlo
  (`PS_JOINT_TIE_MARGIN`, `EXPECTIMAX_OVERRIDES=phase1_tie_margin=3`). Ver
  `docs/diversidad_baselines.md`.
- **Preview independiente del combate**: `--preview-a` / `--preview-b` (env `PS_PREVIEW_A/B`) con `own` (el propio, defecto), `greedy` (tipado+BST de Solo/Joint) o `expectimax` (roles + leads), o las variantes de diagnóstico `expectimax_noroles` (sin bonos de rol), `expectimax_nolead` (sin calidad de lead: leads en el orden de la hoja) y `sheet` (los 4 primeros de la hoja). Solo cambia la selección de Team Preview; el combate sigue siendo el del agente. Sirve para el diseño factorial preview × combate (p. ej. `--player-a greedy_joint --preview-a expectimax` = efecto del preview de expectimax solo). `--preview-b` exige B validado. El reporte lo registra en `preview: A=.. B=..`.
- `--b-raw` (env `PS_B_VALIDATED=0`) reproduce el B antiguo: stats del rival = bases de
  especie crudas como stats finales y HP en %. Ese B pierde ~2 pts solo por información
  (joint validado vs joint crudo: 52,3 %, 5100 BO3, IC 50,9–53,7). **Resultados previos al
  cambio con B crudo no son comparables** con los nuevos: favorecían a A (p. ej. expectimax
  base 50,3 % vs joint crudo, 47,7 % vs joint validado). El reporte lo registra en
  `b_validated=YES/NO`.
- Valor de la información de SP (diagnóstico): `--sp-info-a` / `--sp-info-b`
  con `inference` (producción), `oracle` (SP verdaderos del rival), `oracle_spe`
  (solo la Spe verdadera), `none`, o `spe_min` / `spe_max` (como `none` pero Spe rival
  fija en SP 0 / SP 32: ¿importa la Spe rival?)
  (OTS + bases, creencias sin estrechar). `--sp-info-b` no admite `--b-raw` ni B `random`.
  El reporte lo registra en la línea `sp_info:`.
- Sin `--sp-info-*` cada agente usa su predeterminado: **greedy_solo / greedy_joint =
  `meta`** desde specs v1.8 (opción C: sin inferencia, los 6 stats rivales al reparto
  más frecuente del prior leave-one-out); expectimax_bayesian = `none` (sin inferencia,
  mundos bayesianos del meta) desde su spec v1.8; el resto = `inference`. Para validar soundness de la inferencia con greedy hay que
  forzar `--sp-info-a inference` (con `none` no hay podas que validar).

```bash
python -m showdown.inference_sim.run_robust_e2e --teams 300 --procs 28 --seed 8001 --start-ps \
  --player-a greedy_joint --player-b greedy_joint \
  --sp-info-a oracle --sp-info-b inference
```

### Team Preview live (PPO, Nash, QD-PGA)

Las specs de preview exigen que cada etiqueta salga de un **BO1 real** jugado
por `greedy_joint` congelado (π_c), con un máximo de 40 turnos. El backend `mock`
es solo un proxy de cobertura y no debe reportarse como live.

```bash
python -m showdown.rl.team_preview_ppo.train --seed 0 --updates 10   --backend live --num-workers 28 --start-ps --device cuda   --checkpoint-dir ~/iapsvgc_runs/preview_ppo_s0
```

- `--num-workers 28`: 28 BO1 a la vez, con dos pilotos por worker y 4 workers
  por servidor Showdown. Cada update de PPO juega 2048 BO1.
- Evaluación: al final y cada `--eval-every 5` updates, WR greedy sobre
  contextos fijos contra `--eval-baseline fixed|pilot|random` (2 BO1 por
  contexto; `--eval-episodes 512`, `--eval-periodic-episodes 256`). El tune
  elige por ese `MEAN_WR`. Mejor checkpoint periódico: `best.pt`.
- Logs de tesis: `train_metrics.jsonl` en el directorio del run (también en
  DDQN). Resumen: `python -m showdown.rl.train_metrics <run>/train_metrics.jsonl`.
- Antes de entrenar previews, medir cuánto importa el preview con este piloto:
  `python -m showdown.inference_sim.run_preview_value_probe --n 3000 --num-workers 28 --start-ps --out ~/iapsvgc_runs/preview_value_probe.json`
  (3 brazos × 3000 BO1 ≈ 20–30 min).
- El agente elige la formación (`/team 1234`) y Showdown la aplica. Está
  verificado que los leads jugados coinciden con el orden pedido, en ambos lados.
- Contextos: equipos reales del pool MetaVGC Reg M-C, ya validados.
- `train_meta.json` y `reporte.txt` registran `provenance: live` y las
  estadísticas de los BO1: W/L/T, topes de turnos, fallos y batallas por segundo.
- Ablación de la spec: `--pilot expectimax_bayesian`.
- Rendimiento: los lotes grandes (PPO y Nash, 2048 por update) rinden unos 10–13
  BO1/s con 16 workers. Los lotes chicos (evaluación G=20 de QD-PGA) quedan
  limitados por la batalla más lenta del lote.

### Familia QD (QD-PPO, QD-PGA, QD-PPGA)

```bash
python -m showdown.rl.qd_ppo.train --seed 0 --start-ps   --num-envs 24 --envs-per-server 4 --device cuda   --checkpoint-dir ~/iapsvgc_runs/qd_ppo_s0
```

- La mejora (Cand. 2) y la evaluación de G partidas por candidato (Cand. 1) se
  reparten entre los N entornos. El rival de cada episodio sale del mosaico
  25/25/50 y es independiente por entorno.
- Con `--num-envs 1` el comportamiento es el de siempre. En `mock` las
  estadísticas son idénticas entre 1 y N entornos (verificado).

### Validación de equipos Reg M-C

Activa por defecto. `active_teams()` valida el pool con el `TeamValidator` de
Showdown (`showdown/tools/validate_regmc_batch.js`), con caché por proceso y
equipo. Verificado: 200/200 equipos válidos; se rechazan movimientos ilegales,
Species Clause y legendarios restringidos.
`python -m showdown.inference_sim.validate_regmc_teams` genera
`logs/regmc_team_validation.txt`.

### Todo en secuencia: cola de entrenamiento

```bash
python -m showdown.inference_sim.run_train_queue scripts/server/queue.example.json --dry-run
python -m showdown.inference_sim.run_train_queue scripts/server/queue.example.json
```

- Ejecuta los pasos uno detrás de otro. Cada paso deja su log y un marcador
  `.done` en `~/iapsvgc_runs/<nombre>/`.
- Si se corta, se relanza el mismo comando y retoma en el primer paso pendiente.
  `--only paso --force` repite un paso concreto.
- Marcadores en los argumentos: `{num_envs}`, `{procs}`, `{gpus}`, `{device}` y
  `{run_dir}`.

## Estado de la paralelización por método

| Método | Paralelizado |
|---|---|
| DDQN, PPO (combate) | Sí: entornos vectorizados asíncronos (`--num-envs`) |
| QD-PPO, QD-PGA, QD-PPGA | Sí: entornos vectorizados (`--num-envs`) |
| Team Preview PPO / Nash / QD-PGA | Sí: pool de BO1 live (`--backend live --num-workers`) |
| Tuners DDQN/PPO/QD | Sí: trials paralelos + entornos por trial |
| Tuners preview | Sí: trials paralelos + BO1 live por trial |
| random, greedy_solo, greedy_joint, expectimax (E2E) | Sí: procesos (`--procs`) |
| MCTS / MCTS-Nash (E2E y barrido) | Sí: procesos |

## Rendimiento medido en el servidor

Mediciones con Showdown real (`greedy_joint` como rival), 2026-11-13. Son cortas
(~1500 pasos, incluyen ~10 s de arranque), así que sirven para comparar entre sí
y subestiman el ritmo sostenido.

| Prueba | Resultado |
|---|---|
| PPO, 8 / 16 / 24 / 28 / 32 entornos | 36 / **48** / 47 / 45 / 43 pasos/s |
| PPO, 24 entornos con 2 / 4 / 8 entornos por servidor | 47 / 47 / 45 pasos/s |
| Pool preview live, 8 / 16 / 28 workers | 6,7 / 7,7 / 4,6 BO1/s (el de 28 se midió aparte) |
| E2E robust `--procs` 10 / 20 / 28 (56 BO3, sin sync) | 457 / 309 / 205 s |
| 20 procesos, 160 BO3 con sync (4 cruces) | 145–197 s por cruce, 0 errores |
| 24 servidores Showdown a la vez | arrancan en 2,8 s |

**Cómo leerlo**

- PPO y DDQN **dejan de escalar a ~16 entornos**: coincide con los 16 núcleos
  físicos (los 32 hilos son SMT). Con 16–24 entornos se obtiene lo mismo; usar
  más no ayuda con rivales rápidos. Para rivales lentos (expectimax) los
  entornos pasan más tiempo esperando y compensa subir. Recomendación inicial:
  `--num-envs 16` a `24`; ajustar con una corrida corta del método real.
- El E2E de heurísticos sí sigue mejorando hasta 28 procesos: usa `--procs 28`.
- **El proceso que entrena no es el cuello de botella**: perfilado con cProfile,
  pasa el 85–90 % del tiempo esperando a los workers (`poll`). La GPU queda por
  debajo del 1 % (redes pequeñas); sirve para correr varios trials a la vez.
- **El cálculo de daño tampoco**: PPO contra `greedy_joint` no arranca el
  servidor de damage-calc, y forzar un worker por proceso
  (`DAMAGE_CALC_FORCE_LOCAL=1`) no cambió nada (50 contra 51 pasos/s). Los
  procesos comparten un servidor Node de damage-calc (puerto 8765); si algún día
  se mide contención con expectimax o con la inferencia por daño, ese es el
  primer sitio a revisar.
- Un BO1 de preview dura ~5 s, pero se vio una vez un lote que tardó 1170 s por
  batallas colgadas. El timeout por BO1 ahora es de 180 s (600 s con
  expectimax) y cada reintento se imprime (`[preview_live] ... reintento`).
  Un `retries` alto en `reporte.txt` indica el problema.
- **Reproducibilidad:** `--seed` fija los equipos y los emparejamientos, no el
  azar interno de Showdown (críticos, rolls, empates de velocidad). Dos corridas
  con la misma semilla no dan exactamente el mismo win rate.

## Reproducibilidad y diagnóstico de batallas

**Semilla fija.** Con `--seed N` (o `--battle-seed N`) `run_robust_e2e` arranca los
servidores con `showdown/tools/ps_seeded_start.js`, que fija la semilla de cada
batalla de Showdown a partir del contenido (los dos equipos y cuántas veces se ha
jugado ese emparejamiento), no del orden de llegada. Además se fija
`PYTHONHASHSEED` en los procesos hijos. Verificado: 40 BO3 idénticos en las 40
series con 4 procesos, con 2 procesos × 2 workers y con 1 proceso; sin semilla de
batalla (`--no-battle-seed`) difieren 38 de 40.

- Solo aplica a servidores que arranca la propia corrida. Si el puerto ya estaba
  ocupado se imprime un aviso (`--restart-ps` lo reinicia con semilla).
- Expectimax usa plazos de reloj, así que su decisión puede variar con la carga
  de la máquina; los demás bots y Showdown son deterministas con la semilla.
- Entrenamiento de RL: la política que aprende depende además del orden en que
  responden los workers; la semilla de batalla fija el azar de Showdown, no el
  planificador del sistema operativo.

**Por qué las partidas eran lentas y se colgaban.** Showdown rechazaba órdenes
inválidas y poke-env repetía la misma orden (el bot es determinista) hasta que
`random() < 1/1000` aceptaba la orden por defecto. Tres defectos lo provocaban,
ya corregidos:

1. Doble mega: los bots pedían mega para los dos huecos y Showdown solo admite una
   por combate (`enforce_single_mega`; la máscara de RL tampoco lo permite).
2. Cambio forzado de un solo hueco: el otro hueco mandaba `default` en vez de
   `pass` (también en la máscara de RL).
3. El guard de salas se tragaba el `/confirmready` de la sala padre del BO3, así
   que Showdown esperaba 40 s entre juegos. Una corrida de 2 series pasó de 81,9 s
   a 1,8 s.

Una corrida sana no debe tener `[Invalid choice]`. Para comprobarlo:

```bash
PS_PLAYER_LOG_LEVEL=25 python -m showdown.inference_sim.run_robust_e2e ... --verbose   | grep -c "Invalid choice"        # debe dar 0
```

Herramientas de diagnóstico (todas inertes si no se activan):

| Variable | Qué hace |
|---|---|
| `PS_PLAYER_LOG_LEVEL=25` | muestra los `\|error\|` que Showdown devuelve a una orden |
| `PS_DECISION_LOG=<ruta>` | una línea por decisión (turno, huella del estado, orden); para comparar corridas |
| `PS_SEED_LOG=<archivo>` | una línea por batalla con su semilla (para reproducirla) |
| `PS_HANG_LOG=<archivo>` | estado de ambos lados de un BO1 de preview colgado |
| `PS_CALIB_LOG=<archivo>` | residuos del cálculo de daño contra la verdad terreno |
| `PS_CALIB_PROFILE=1` | añade a cada línea de calibración qué valores excluye cada tolerancia (para `analyze_evidence`) |

## Calibración de la inferencia por daño

`showdown/inference_sim/calibration.py` registra, en cada observación de daño, la
distancia entre el rango del cálculo (con los SP verdaderos del rival) y el daño
que Showdown dibujó. `python -m showdown.inference_sim.analyze_calibration` resume
las distribuciones y comprueba tolerancias contra datos independientes.

Hallazgos (158 mil observaciones de calibración, 59 mil independientes, semillas
distintas):

- **Arreglado:** cuando faltaba una stat propia (Pokémon recién entrado) se
  sustituía por 1, y el cálculo salía 100 veces fuera de escala. Esas
  observaciones ya no se usan: los `belief_skips` bajan de ~800 a ~150 por cruce
  sin cambiar decisiones ni soundness.
- **El 90 % de los golpes coincide exactamente con el cálculo**, pero la cola es
  pesada y se reparte por casi todos los movimientos (críticos no detectados,
  objeto desconocido, golpes múltiples, potencia según HP...).
- **No existe una tolerancia estrecha segura basada en una sola observación.**
  Se probaron tolerancias por movimiento calculadas con datos: la cota superior
  descartó el SP verdadero en datos nuevos (6 de 3.624), y la inferior tampoco
  llega a 0 violaciones en ambos sentidos con ningún piso ni margen probado (hasta
  piso 10/12 y margen ×3). Por eso **la tolerancia amplia (28 puntos de HP / 32 %)
  se mantiene**: con tu criterio de podar solo cuando hay certeza, no se
  recorta.
- El código para activar una tolerancia por movimiento sigue disponible
  (`API/JSONs/damage_narrow_tolerance.json`, `DAMAGE_NARROW_TOL_FILE`,
  `analyze_calibration --emit-moves`) pero **no se distribuye ninguna tabla**.
  Con una tabla de cota inferior se vieron 31–50 estrechamientos por cada 200 BO3
  (frente a 1–2) con 0 fallos de soundness, pero a nivel de observación no pasó
  la validación, así que se dejó apagado.
- **Acumular evidencia dentro del BO3 tampoco basta** (`analyze_evidence.py`, 83 mil
  observaciones de entrenamiento y 42 mil independientes; mediana de 2 a 3
  observaciones por Pokémon y stat). Ninguna regla "excluir si lo contradicen k
  observaciones" llega a riesgo 0; la mejor con riesgo ≤ 1 % solo poda el 2,2 % de
  los valores falsos. Los fallos son **sistemáticos**: cuando el valor verdadero
  se marca como imposible, el 58–73 % de las observaciones de ese mismo Pokémon
  lo marcan, así que votar amplifica el sesgo en vez de cancelarlo.
- **El sesgo es unilateral y se concentra en ataques especiales:** en todas las
  observaciones marcadas el cálculo predice MENOS daño del observado (428 contra
  0), sobre todo en `Hyper Voice`, `Heat Wave`, `Dazzling Gleam` (de área),
  `Hurricane`, `Make It Rain`, `Psychic` y `Moonblast`; el Atq. Esp. falla en el
  2,3 % de los casos y la Def. Esp. en el 0,2 %. Apunta a un modificador sin
  modelar (objeto, habilidad, clima o terreno, reducción de golpes de área).
- Camino para estrechar de verdad: **corregir el modelado** de esos movimientos
  (medir con `PS_CALIB_LOG` hasta que su residuo colapse a ~0). Solo entonces una
  tolerancia estrecha por movimiento pasaría la validación con datos
  independientes; acumular observaciones no sustituye eso. Nota: hoy los bots no
  usan la inferencia por daño de forma que cambie sus decisiones (los win rates no
  cambian con o sin ella).

## Versiones de los repos hermanos

Para que los resultados sean comparables, el servidor usa los mismos commits que
la laptop:

| Repo | Commit |
|---|---|
| pokemon-showdown | `5b01be810` (compilado: `node build`) |
| poke-env | `7ff6212` |
| damage-calc | `bacbbfc` (compilado: `cd calc && rm -f .tsbuildinfo && npm run compile`) |

**Reg M-D (06-12-2026).** En la laptop, `pokemon-showdown` se actualizó a `7aa073fb2` (soporte de
Champions M-D, parche de balance de diciembre, cambios de habilidades) y `damage-calc` a `70dfff3`
(«Support Champions M-D»). Con eso se exportó `API/JSONs/champions_dex_snapshot_md.json`
(se elige con `CHAMPIONS_DEX=md`; rl_env_spec v1.44). **El servidor sigue en `5b01be810` / `bacbbfc`**
porque, aunque el Showdown nuevo **conserva los formatos de Reg M-C** (ocultos en la búsqueda,
con su lista de prohibidos), M-C y M-D comparten la mecánica `mod: 'champions'`. Así, M-C en el
motor nuevo juega con el parche de balance de diciembre (precisiones, Flash Fire, Toxic Boost,
Stalwart) y las corridas M-C ya no serían reproducibles. Si hace falta el motor M-D en el servidor, se instala en
rutas aparte (p. ej. `pokemon-showdown-md`, `damage-calc-md`) y solo con el visto bueno del usuario.
Para volver a M-C en la laptop: `git -C ../pokemon-showdown checkout 5b01be810 && node build`
y `git -C ../damage-calc checkout bacbbfc` (y recompilar).

`damage-calc` debe estar compilado (`calc/dist/index.js`). Si no lo está, el
cálculo de daño devuelve `None` y la inferencia de stats por daño no poda nada,
sin dar error.

## Horas de cómputo por agente (medidas el 27-11-2026)

Resumen por herramienta; el reparto por agente, el objetivo de equilibrio y lo que falta están en
[`presupuesto_computo.md`](presupuesto_computo.md).

Desde `~/iapsvgc_runs` en phantom (no incluye `~/iapsvgc_scratch` ni lo hecho en la laptop antes del 16-11).
**Entrenamiento** = suma de `elapsed` de los `reporte.txt`, clasificados por algoritmo. **Cola** = primera a última
marca de tiempo de cada `queue.log` (entrenamiento + evaluaciones + reanudaciones). Las colas a veces corrieron a la
vez, así que las horas de cola son de reloj por cola, no exclusivas.

| Agente | Entrenamiento puro | Horas de cola | Detalle |
|---|---|---|---|
| E (preview PPO + DDQN) | **43,0 h** (66 entrenamientos DDQN) | 9,2 h propias + parte de 141 h compartidas | kick-off DDQN v1 4,7 h de entrenamiento / 9,2 h de cola |
| F (preview PPO + PPO) | **36,2 h** (40 entrenamientos PPO) | 22,2 h propias + parte de 141 h compartidas | PPO v1 (5,3 h de cola), candidatos de PPO v2 (8,2 h), kick-off PPO v2 (7,0 h de entrenamiento / 8,7 h de cola) |
| E + F compartido | — | **141,1 h** pilotos (`kickoff`…`kickoff22`) + 13,7 h P5/P1b + 3,1 h preview v2.1b | colas de pilotos y ajustes con DDQN y PPO mezclados |
| G (MCTS + PUCT) | sin entrenamiento (búsqueda) | **61,0 h** | versiones v2–v7, confirmaciones v3–v5, preview por búsqueda (13,7 h), Nash (4,5 h) |
| H (preview Nash + MCTS-Nash) | sin entrenamiento (búsqueda) | **78,8 h** | H 2.0 (16,2 h), H 2.1 (23,8 h), paso A (13,0 h), H 2.2 (12,6 h) y su confirmación (12,9 h) |
| I, J, K (QD) | exploración: I 3 h 04, J 2 h 46, K 1 h 33 (control 1 h 53) | **56,5 h hasta ahora** | I 2.0 16,1 h, J/K 2.0 19,6 h, F1 0,8 h, F2 0,9 h, F3 8,8 h, F4 10,3 h (en curso), F2b en curso |
