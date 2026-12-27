# Masked PPO Agent Spec — auto-regresivo Slot1→Slot2 (VGC Gen 9)

| Campo | Valor |
|---|---|
| **Versión** | **1.25** (alineada con [`rl_env_spec.md`](rl_env_spec.md) v1.37; **PPO v4 = brazo M** (memoria de serie + tarea auxiliar), protocolo §5.23; v3 = brazo L3, §5.19) |
| **Estado** | FROZEN; `showdown/rl/ppo/` y `battle_bots/ppo/` |
| **Training** | **Sí, parcial**: PPO/curriculum operativos; autojuego con copias anteriores preparado en `qd_ppo.train2 --control --mosaic liga` (protocolo §4.68, sin correr) |
| **Inferencia** | `ValidatedPPOPlayer`, greedy masked desde checkpoint |
| **CLI** | `python -m showdown.rl.ppo.train` |

Obs, reward, acciones, truncations y Tera off se heredan de
[`rl_env_spec.md`](rl_env_spec.md).

## Por qué existe

PPO aprende directamente una política. Primero decide la orden del slot 1 y
después la del slot 2 condicionada a la primera. Esta factorización evita una
cabeza plana de 1600 probabilidades y representa el conflicto entre órdenes. El
clip de PPO limita cambios bruscos entre la política que recogió el rollout y la
que se está optimizando.

## Glosario

| Término | Significado |
|---|---|
| Política \(\pi\) | Distribución sobre acciones legales |
| Auto-regresiva | \(\pi(a_1,a_2|s)=\pi(a_1|s)\pi(a_2|s,a_1)\) |
| IAM | Invalid Action Masking antes de samplear y recalcular log-prob |
| Rollout | Bloque reciente de experiencia on-policy |
| GAE | Estimador de ventaja con menor varianza |
| Ratio PPO | \(\pi_\theta/\pi_{\theta_{\rm old}}\) |
| BC | Behavioral Cloning opcional para iniciar el actor |

## Algoritmo paso a paso

1. La red procesa la observación y produce logits del slot 1 y \(V(s)\).
2. IAM elimina acciones ilegales; se samplea \(a_1\).
3. La segunda cabeza recibe features más `onehot(a1)`, aplica la máscara
   condicionada y samplea \(a_2\).
4. Se guardan acción, log-prob conjunta, valor, reward y máscaras.
5. L2 y crash se descartan. Turn-cap se conserva y bootstrappea \(V(s')\).
6. Al llenar el rollout se calculan GAE y retornos, y se normalizan ventajas.
7. Durante cuatro épocas se recalculan log-probs con las mismas máscaras y se
   optimizan surrogate clipped, error de valor y entropía.
8. Se vacía el buffer: PPO no reutiliza replay antiguo.

Red: codificador estructurado `6332→1272` ([`rl_env_spec.md`](rl_env_spec.md) §3.c), torso `1272→512→512`, cabeza slot 1 `512→40`, cabeza slot 2
`[512+onehot(40)]→40` y value `512→1`.

### Intuición de PPO y GAE

La ventaja \(A_t\) pregunta cuánto mejor fue la acción que lo esperado por
\(V(s_t)\). GAE combina residuos
\(\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)\):

\[
\hat A_t=\sum_{l\ge0}(\gamma\lambda)^l\delta_{t+l}.
\]

PPO compara la política actual con la que recogió el dato mediante
\(\rho_t=\exp(\log\pi_\theta-\log\pi_{\rm old})\), y optimiza
\(\min(\rho_tA_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)\).
El clip no prohíbe todo cambio: evita que una muestra obtenga incentivo extra
por alejar demasiado su probabilidad. El término de valor enseña el baseline y
la entropía evita colapsar prematuramente entre las opciones legales.

### Arquitectura y condicionamiento

El codificador aplica el mismo sub-MLP a cada Pokémon (522→128→64) y a cada movimiento
(81→64→32; rival 43→64→32); el torso compartido comprime esos 1272 features a un embedding de 512.
Cada minibatch suma `sym_coef·(log π(g·a|g·s) − log π(a|s)ᵀ)²` y la pérdida de valor sobre `g·s`
(simetrías a/b propio, a/b rival y reservas, §3.d). `policy1`
produce 40 logits. Tras elegir \(a_1\), su one-hot de 40 posiciones se concatena
al embedding: `policy2` puede aprender que una orden para slot 2 deja de ser
válida o conveniente por la orden del slot 1. `value` produce un escalar.

Actor y crítico comparten torso; ninguna cabeza está congelada. Los logits
ilegales reciben `-1e9` antes de construir `Categorical`. La misma máscara
guardada durante collect se reutiliza en update: recalcularla desde un estado
que ya cambió rompería el ratio PPO.

## Observación, acción y máscaras

El contrato canónico es [`rl_env_spec.md`](rl_env_spec.md): Obs `float32[6332]` (ObsSpec v2),
Candidate 2 durante bootstrap y `MultiDiscrete([40,40])`. Los ids son 0–15
movimiento×objetivo, 16–31 mega + movimiento×objetivo, 32–35 switch, 36 pass, 37 Tera reservado y 38–39
reservado. Tera está off y su máscara siempre vale cero.

IAM debe ser idéntica en collect y update:

\[
\operatorname{softmax}(z+(1-M)(-10^9)).
\]

La log-prob conjunta es la suma de ambos slots. El belief de combate es plano;
OTS no activa inferencia oculta adicional.

## Entrenamiento

El flujo implementado es collect → GAE → minibatches PPO → checkpoint. Si se
carga BC, se transfieren sus pesos y se ajusta toda la red: no se congela el
torso ni las cabezas. El oponente y el entorno no reciben gradientes.

```bat
python -m showdown.rl.ppo.train --seed 0 --opponent mock --steps 20000 --rollout-steps 256 --smoke
python -m showdown.rl.ppo.train --seed 0 --opponent curriculum --start-ps --expand-omega
python -m showdown.rl.ppo.train --seed 0 --opponent self --reward anneal --bc-checkpoint logs/ppo_bc.pt --start-ps
```

El último comando existe, pero el path actual de self-play conserva el pool y
checkpoints sin reemplazar plenamente al oponente live por pesos del pool; por
eso el estado se declara parcial. No usarlo como evidencia de self-play completo
sin validar ese cableado. Showdown local se inicia con `--no-security`.

### Curriculum y ciclo de rollout

1. Candidate 2 produce rewards densos mientras la política samplea.
2. Cada transición guarda ambas máscaras, log-prob vieja y \(V(s)\).
3. Al reunir 2048 pasos se calcula GAE, se normalizan ventajas y se forman
   minibatches aleatorios.
4. Cuatro épocas reutilizan únicamente ese rollout; después se vacía.
5. El curriculum puede expandir \(\Omega\) de random a heurísticos más fuertes.
6. BC opcional carga todo el actor-crítico y cambia LR a `1e-4`.

`num_envs=8` pertenece al contrato de configuración aunque el backend concreto
puede recolectar de forma serial. El default CLI de `20_000` pasos y un smoke
con rollout 256 son controles operativos, no nuevos hiperparámetros del agente.

### PPO v3: memoria de serie BO3 y máscara del Protect consecutivo (1.18, protocolo §4.16)

Decisión del usuario del 27-11-2026, tras las series de la web contra personas (PPO v2 perdió 0–2 contra adojs y
contra Sam smithy). **PPO v3 = PPO v2 + estos cambios**, y DDQN v2 recibe exactamente los mismos por juego limpio
(ddqn_spec 1.26):

- **Máscara del Protect consecutivo** (`cfg.mask_protect_streak`, `RL_MASK_PROTECT_STREAK`; rl_env_spec v1.35
  §2): fuera los movimientos tipo Protect si el Pokémon viene de usar uno con éxito. Contra personas, la
  versión anterior repetía Protect con `protect_counter` ya en la observación (Primarina dos veces, Gholdengo
  tres; docs/online_web_partidas.md).
- **Memoria de serie BO3** (`cfg.series_memory`, rl_env_spec v1.35 §3.e): 69 entradas más al final de la
  observación (21 globales + 8 por cada bloque rival) con lo que el rival hizo en las partidas previas de la
  serie: qué trajo, quién abrió, Trick Room, Tailwind, clima, Protect, cambios, KOs. Idea del usuario: en un
  BO3 los dos repiten equipo y, con hojas abiertas, lo que la partida 1 revela es el plan del rival; un humano
  recuerda pocas líneas y el agente puede guardarlas exactas.
- **Entrenamiento en series BO3** (`--series-bo3`, rl_env_spec v1.35 §3.f): mismo rival y mismos equipos hasta
  que alguien gana 2; cada partida sigue siendo un episodio. Logs: `wr_partida_1/2/3`, `wr_series`.
- **Arranque en caliente** (`--init-from`): copia todos los pesos de la versión anterior y la primera capa del
  torso recibe columnas nuevas en cero para la memoria. Al empezar, la red juega exactamente como la anterior.
- **Preview**: el congelado de la versión anterior (v2.1b). `--preview-series 1` lo condiciona a lo que el rival
  trajo en la serie, sin reentrenarlo; es una opción aparte que se evalúa por separado (protocolo §4.16 S1),
  no parte de la versión salvo que pase su regla.

Compatibilidad: todo apagado por defecto. Los checkpoints anteriores cargan con `series_memory=False` y
`mask_protect_streak=False` y juegan igual que antes; un checkpoint con memoria reconstruye la red al cargarse.
`policy_diag --series` evalúa por series (protocolo §4.16).

```bash
python -m showdown.rl.ppo.train --seed 0 --opponent curriculum --start-ps --obs-abilities 1 \
    --series-memory 1 --series-bo3 1 --mask-protect-streak 1 \
    --init-from checkpoints/ppo_v2/ppo_s0/final.pt --steps 1000000 ...
```

El presupuesto, las semillas y el brazo de control están en el pre-registro (protocolo §4.16) y se fijan con
el usuario antes de encolar.

## Hiperparámetros

| Parámetro | Valor | Propósito | Cómo influye |
|---|---:|---|---|
| \(\gamma\) | `0.95` | Descuento | Mayor extiende crédito temporal |
| \(\lambda\) GAE | `0.95` | Sesgo/varianza | Mayor usa trazas más largas |
| Clip PPO | `0.2` | Limitar cambio | Menor hace updates conservadores |
| LR | `3e-4` | Optimización normal | Alto aprende rápido y puede divergir |
| LR post-BC | `1e-4` | Fine-tune suave | Reduce borrado del warm-start |
| Rollout | `2048` | Datos por update | Mayor estabiliza y retrasa updates |
| Minibatch / épocas | `256` / `4` | Reuso on-policy | Más épocas extraen más, con más drift |
| \(c_v\) | `0.5` | Peso value loss | Afecta calidad del crítico |
| \(c_e\) | `0.01` | Entropía | Mayor mantiene exploración |
| Grad clip | `0.5` | Estabilidad | Limita updates extremos |
| Value clip | off | Valor sin clipping | Simplifica, puede variar más |
| Max turns | `40` | Acotar episodio | Turn-cap sí bootstrappea |
| Entornos configurados | `8` | Paralelismo nominal | Afecta diversidad/throughput del collect |
| Device | `cpu` | Ejecución por defecto | GPU acelera updates, no cambia IAM |
| Seed | `0` | Repetibilidad | Controla inicialización y sampling |

CLI de train acepta `--lr` y `--clip-eps` para overrides (tune / ablaciones).

### Tune de hiperparámetros (independiente del Preview PPO)

```bat
python -m showdown.inference_sim.run_ppo_hp_tune --dry-run
python -m showdown.inference_sim.run_ppo_hp_tune --seed 0 --max-trials 6 --steps 8000 --suite-games 4
python -m showdown.inference_sim.run_ppo_hp_tune --seed 0 --max-trials 6 --opponent greedy_joint --start-ps
```

| Ítem | Contrato |
|------|----------|
| Knobs variables | `lr ∈ {1e-4,3e-4,1e-3}`, `clip_eps ∈ {0.10,0.20}` |
| Congelados | \(\gamma\), \(\lambda\) GAE, `ent_coef`, red AR, … |
| Score | `MEAN_WR` suite offline Cand. 1 |
| Criterio | Aceptar si mejora el mejor score |
| Independencia | No entrena Team Preview PPO; preview se afina en otro CLI |

**Tracking:** `logs/ppo_hp_tune_history.jsonl`, `_progress.json`, `_tracking.txt`,
`ppo_best_hp.json`.

**Figuras:** `logs/figures/ppo_hp_tune_latest.svg` + ledger
`hp_tune_ledger_ppo.svg` (append en `hp_tune_ledger.jsonl`). Regenerar:
`python -m showdown.inference_sim.run_plot_tune_history --agent ppo`.

En Conclusión se compone **el mismo** checkpoint de Preview PPO (entrenado/
afinado aparte) con este combate PPO — no hay co-entrenamiento.

### Mini-ejemplo auto-regresivo

Supóngase que slot 1 tiene legales `{movimiento 0, switch 16}`. IAM normaliza
solo esos dos logits y samplea `16`. La máscara condicionada de slot 2 se
construye entonces sabiendo que ese switch ya ocupa su destino; si `switch 16`
conflictúa, queda a cero. La log-prob conjunta es
\(\log\pi(a_1|s)+\log\pi(a_2|s,a_1)\). En el update se usan exactamente esas
dos máscaras, aunque la política nueva prefiera otra combinación.

## Ilegales, máscaras y fallos

- Si un slot no tiene legales, la defensa selecciona `pass`; con legales,
  cualquier sample ilegal se corrige al primer id legal y debe investigarse.
- Una máscara errónea afecta acciones, entropía y ratio; no es un fallo inocuo.
- L1 usa el fallback seguro del contrato y deja telemetría.
- L2/crash usa `skip_buffer`: no entra al rollout.
- Turn-cap es truncation bootstrapeable con \(V(s')\), no terminal artificial.
- L3 aborta y no se transforma en una muestra negativa.
- En inferencia, el adaptador validado vuelve a comprobar legalidad antes de
  enviar la orden a Showdown.

## Training frente a inferencia

Training samplea, almacena rollout, calcula ventajas y cambia actor-crítico.
Inferencia carga pesos, usa greedy masked y no conserva buffer ni optimiza. La
política de combate no decide qué cuatro Pokémon entran a la partida.

La evaluación intermedia mide pérdidas, KL aproximado, fracción de clip,
entropía, explained variance y suites frente a controles. Sirve para detectar
colapso o regresión y elegir checkpoint. La **Conclusion eval** usa el checkpoint
ya congelado, greedy masked, protocolo compartido y pairing de preview; no
samplea para explorar, no calcula GAE y no actualiza con resultados del
round-robin.

## Team Preview y Conclusión

**No hay Team Preview en el MDP de combate** (PPO no aprende `/team`).
Flujo: (1) entrenar Preview PPO; (2) entrenar/inferir combate **bajo** ese
checkpoint congelado (`frozen_preview`, `combat_family='ppo'`); fallback
`/team 1234` si falta el artefacto. Pairing: **`team_preview_ppo` → PPO**.
Véase [`conclusion_eval_protocol.md`](conclusion_eval_protocol.md).

## Mapa de código

| Archivo | Responsabilidad |
|---|---|
| `showdown/rl/ppo/network.py` | torso, cabezas AR, value e IAM |
| `showdown/rl/ppo/agent.py` | sampling, GAE/PPO y checkpoint |
| `showdown/rl/ppo/buffer.py` | rollout, truncations y minibatches |
| `showdown/rl/ppo/bc.py` | warm-start por imitación |
| `showdown/rl/ppo/selfplay.py` | pool experimental de self-play |
| `showdown/rl/ppo/train.py` | curriculum, CLI y reporting |
| `showdown/rl/ppo/player.py` | inferencia validada |
| `showdown/battle_bots/ppo/pokeenv_player.py` | integración live |

## Limitaciones

- On-policy: consume más partidas y no reaprovecha replay histórico.
- Una mala máscara invalida tanto muestreo como ratio PPO.
- Self-play está parcial en la implementación actual.
- Belief plano y preview externo limitan adaptación conjunta.
- Candidate 2 puede inducir preferencias distintas al win rate final.
- Tera está deshabilitada; no es una opción aprendible.

## Changelog

| Versión | Fecha | Notas |
|---|---|---|
| **1.28** (pre-registrada) | 2026-12-26 | Protocolo §4.71: `train2 --gamma 0.99` y `--dense-until 0.5` (los premios intermedios bajan a 0 a mitad del entrenamiento). Apagados por defecto; γ sigue en 0,95 y la recompensa, en el Candidato 2. |
| **1.27** (pre-registrada) | 2026-12-26 | Protocolo §4.69: `PPOConfig.obs_tactic` y `train2 --obs-tactic 1`, bloque táctico de 132 valores en la entrada (rl_env_spec v1.53). Apagado por defecto; sin él nada cambia. El ancla humana admite un imitador sin el bloque. |
| **1.26** (pre-registrada) | 2026-12-23 | Protocolo §4.63: ancla humana, `train2 --bc-anchor` suma `coef · KL(π ‖ π_humana)` a la pérdida, con peso decreciente. Protocolo §4.62: `PPOConfig.turn_memory`, solo para el BC. Sin ellas el entrenamiento no cambia. |
| **1.25** (autojuego, sin cambio de versión) | 2026-12-24 | Protocolo §4.68 (prerregistrado, sin correr): rivales `liga_pasado` (fotos de la política cada `LIGA_CADA` pasos) y `liga_fija` (checkpoints fijos), en `showdown/rl/league.py`. Red, observación y pérdida sin cambios. |
| **1.25** (fase 4: sin cambio de versión) | 2026-12-02 | Protocolo §5.24: brazo A (tarea auxiliar sin memoria) +3,75 pts sobre N en series contra el nivel 4 (TA, no se confirma) y M +2,5 sobre A (TMA, no se confirma); NA se confirma. Recompensa con vida propia (R frente a C desde v4): TR −4,17 y NR −2,92 pts (no se confirman; pierde en partidas sueltas) y no cambia los hábitos (cambios 2,9 %). **PPO v4 sigue siendo el brazo M.** |
| **1.24** (pre-registrada, fase 4) | 2026-12-01 | Protocolo §4.25: `--reward-hp-self k` (término simétrico de vida en la recompensa, `RL_REWARD_HP_SELF`, guardado en `train_meta`). Brazo A: tarea auxiliar sin memoria (`--series-memory 0 --aux-coef 0.1 --series-bo3 1`) frente a N y M. Brazos R / C desde PPO v4 con el nivel 4 elegido en la revalidación. Sin flags, el entrenamiento no cambia. |
| **1.23** (confirmado: **PPO v4**) | 2026-12-01 | Protocolo §5.23: brazo M (PPO v3 + 1M pasos en series BO3 con memoria de serie y tarea auxiliar 0,1, mezcla con el nivel 4) frente a N: TM **+6,25 pts** en series contra el nivel 4 (p Holm 0,041) y NM +0,92 (p Holm 0,012). **El brazo M es PPO v4** (últimas versiones, no finales). Sonda H-M1: la red usa la memoria (traído de bloques ocultos en la primera decisión: 62,1 → 77,8 % de la partida 1 a las 2–3), pero también gana en la partida 1 (+5,9 contra el nivel 4). Hábitos sin cambios (cambios 2,5 %). Checkpoints `~/iapsvgc_runs/mem/ppo_M_s{0,1,2}/final.pt`; elección de semilla por `val` pendiente. |
| **1.22** (fase 2: no confirmado) | 2026-11-30 | Protocolo §5.22: L4 frente a C4 contra el nivel 4 v2, T4 **+2,00 pts** (p Holm 0,19), **no se confirma**; N4 +2,42 se confirma. **PPO sigue en v3** (brazo L3). Medias: L4 81,2 % contra el nivel 4 frente a 78,2 % de v3. Hábitos sin cambios (Protect 16,6 %, cambios 3,6 %). Checkpoints L4 / C4 en `~/iapsvgc_runs/l4/` (no se publican). |
| **1.21** (pre-registrada, fase 3) | 2026-11-30 | Tarea auxiliar de modelado del rival (`PPOConfig.aux_coef`, `--aux-coef`; protocolo §4.24): cabeza `aux` (512 → 12) que predice traído / abrió por bloque rival; etiquetas completadas hacia atrás en el rollout al terminar la partida; pérdida + aux_coef × BCE con máscara. Brazo M (memoria + aux 0,1) frente a N desde el ganador de la fase 2. Por defecto 0: red y checkpoints sin cambios. |
| **1.20** (pre-registrada, fase 2) | 2026-11-30 | Brazo L4 (protocolo §4.23): PPO v3 + 1M pasos con greedy_joint nivel 4 en la mezcla (`random:100k, greedy_solo:150k, greedy_joint:150k, greedy_joint_arq3:200k, greedy_joint_arq4:250k, expectimax_bayesian:150k`), frente a C4 (misma partida + 1M con la mezcla de L3). Recompensa sin cambios. Si T4 y N4 se confirman: PPO v4. Se lanza tras la fase 0 de diagnósticos. |
| **1.19** (confirmado: **PPO v3**) | 2026-11-29 | Protocolo §5.19: L3 > C contra greedy_joint nivel 3, **+13,83 pts** (78,3 % frente a 64,5 %, p Holm 8,4·10⁻⁹), y no inferior contra las 3 heurísticas, **+3,44 pts** (p Holm 5,4·10⁻⁷). **El brazo L3 es PPO v3.** Checkpoints `~/iapsvgc_runs/l3/ppo_L3_s{0,1,2}/final.pt`; la elección de semilla para la web está pendiente. |
| **1.19** (entrenamiento pre-registrado) | 2026-11-28 | Brazo L3 (protocolo §4.20): PPO v2 + 1M pasos en series BO3 con máscara del Protect consecutivo, sin memoria, con greedy_joint nivel 3 en la mezcla de rivales (`random:150k, greedy_solo:200k, greedy_joint:200k, greedy_joint_arq3:200k, expectimax_bayesian:250k`). Si se confirma frente al brazo C de v3, será PPO v3 (decisión del usuario: la versión oficial sale de este entrenamiento). |
| **1.18** | 2026-11-27 | **PPO v3 implementado** (sin entrenar; protocolo §4.16, decisión del usuario): máscara del Protect consecutivo (`mask_protect_streak`), memoria de serie BO3 en la obs (`series_memory`, `OBS_DIM` + 69), entrenamiento en series BO3 (`--series-bo3`), arranque en caliente desde PPO v2 con columnas nuevas en cero (`--init-from`, `PPOAgent.init_from_previous`) y preview opcionalmente condicionado a la serie (`--preview-series`). La simetría se extiende a la memoria. Todo apagado por defecto; v1/v2 no cambian. rl_env_spec v1.35. |
| **1.17.1** | 2026-11-26 | Resultado del kick-off de PPO v2 (memorizacion_equipos §19.1): **84,5 % (± 3,8) contra `eval`**, +22,4 pts sobre DDQN v1 con el mismo preview y observación; semilla elegida por `val` = s1 (91,0 % `val`, 79,3 % `eval`), punto de partida de I/J/K. |
| **1.17** | 2026-11-25 | **Kick-off oficial de PPO v2** (sin cambios de código): receta de memorizacion_equipos §17–§19 (P5 completo + preview v2.1 sin `val`), cola `scripts/server/kickoff_ppo_v2.sh`, 1M × 5 semillas. La semilla con mejor `val` es el punto de partida de los agentes QD (I, J, K). |
| **1.16** | 2026-11-18 | **P5: corrección de habilidades en la observación activa por defecto** (decisión del usuario, PPO y DDQN; rl_env_spec v1.32). `PPOConfig.obs_abilities=True` en entrenamientos nuevos; los checkpoints de PPO v1 cargan con False (observación anterior). `--obs-abilities 0/1`. Se mide en la vigesimoquinta cola. |
| **1.15** | 2026-11-18 | **PPO v1 congelado; comienza PPO v2** (decisión del usuario tras la prueba online). v1 = kick-off oficial (código f671e65, tag git `ppo-v1`; checkpoints en `~/iapsvgc_runs/ppo_v1`, solo lectura con `MANIFEST.md5`; 81,2 % contra `eval`). Candidatos para v2 (vigesimocuarta cola, memorizacion_equipos §17): **P1** `act(..., temperature)` — sorteo con temperatura solo al jugar (logπ sigue con T = 1; el entrenamiento no cambia) y `policy_diag --sample --temperature`; **P2** rival `greedy_joint_arq` (arquetipo nivel 2) en la mitad de la fase greedy_joint; **P4** = P2 + entropía 0,03; **P3** rival `ppo_v1` (v1 congelado en espejo) en la mitad de la fase expectimax. Por defecto nada cambia. |
| **1.14** | 2026-11-17 | **Pérdida de consistencia por simetría encendida por defecto en PPO** (decisión del usuario tras la duodécima cola; `sym_aug_enabled(True, default=True)`): contra equipos `eval`, 83,4 % con simetría frente a 77,2 % sin ella (+6,2, z ≈ 3,9; 2 semillas a 1M, 4 diagnósticos por configuración); contra los equipos de entrenamiento no cambia (~96 %), por eso la decisión del 16-11 (medida con ellos) la había apagado. `RL_SYM_AUG=0` la apaga. **Checkpoint principal: final.pt** (protocolo §3c.2). |
| **1.13** | 2026-11-16 | **Inicialización desde cero por defecto** (decisión del usuario, punto 7 del checklist): el kick-off de PPO no usa `--bc-checkpoint`. Motivo: los pilotos desde cero generalizan a equipos no vistos (74–80 % contra los heurísticos con `eval`); la clonación de comportamiento podría introducir sesgos de los datos de imitación. Queda disponible para una comparación. |
| **1.12** | 2026-11-16 | **Validación reservada por defecto** (rl_env_spec v1.29), igual que DDQN. |
| **1.11** | 2026-11-16 | **Máscara de daño al aliado activa y pérdida de consistencia por simetría apagada por defecto** (rl_env_spec v1.28). Simetría: PPO 400k 92,0 % con frente a 90,7 % sin (sin diferencia demostrable); `RL_SYM_AUG=1` la enciende. El piloto de PPO ya no atacaba al aliado (0,0 %), así que la máscara no cambia su política aprendida. |
| **1.10** | 2026-11-16 | **Validación periódica, mejor checkpoint, reanudación y equipo fijo** (igual que DDQN 1.16). Validación sin exploración cada `--eval-every` pasos contra los 4 heurísticos (rivales deterministas) → `step_N.pt`, `best.pt`, `best.json`; métricas del aprendiz (pérdidas, KL, recorte, entropía, simetría) cada 10 000 pasos en `train_metrics.jsonl`; optimizador en los checkpoints y `--resume`. Equipo fijo del agente por defecto (`showdown/rl/data/ddqn_team.txt`, `--agent-team pool` para sortear), decisión del usuario hasta que indique sortear por reinicio. Corridas solo con `mock` no validan. Validación reservada con `RL_HOLDOUT_VAL=1` (rl_env_spec v1.26). |
| **1.9** | 2026-11-15 | Codificador estructurado (rl_env_spec §3.c) antes del torso (3,55M → 1,05M parámetros). Pérdida de consistencia por simetría estilo DrAC (§3.d): `sym_coef`=0,1 sobre log π(g·a|g·s) y valor sobre g·s; métricas `sym_*`. Objetivo aliado del slot 0 corregido. Checkpoints anteriores incompatibles. |
| **1.8** | 2026-11-14 | ObsSpec v2 (6332D, OTS completo + estado + historial) y ActionSpec v2 (40 ids por slot: mega como flag de cada movimiento×objetivo; máscara de entrenamiento = `valid_orders`). Checkpoints anteriores incompatibles. |
| **1.7** | 2026-10-12 | Figuras reales al cerrar tune + ledger histórico en `logs/figures/`. |
| **1.6** | 2026-10-11 | Train/infer bajo Preview PPO congelado (`frozen_preview`). |
| **1.5** | 2026-10-11 | CLI `--lr/--clip-eps`; tune `run_ppo_hp_tune` + tracking; independencia vs Preview PPO. |
| **1.4** | 2026-10-11 | Matemática, arquitectura, curriculum, fallos, evaluación, code map y ejemplo ampliados. |
| **1.3** | 2026-10-11 | Guía dual-audience, estado real de self-play y pairing de Conclusión. |
| **1.2** | 2026-10-11 | Tera reservado/off. |
| **1.1** | 2026-10-10 | Lectura pedagógica. |
| **1.0** | 2026-10-10 | Contrato inicial Masked PPO. |
