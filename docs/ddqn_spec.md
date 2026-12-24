# DDQN Agent Spec — Double Deep Q-Network joint (VGC Gen 9)

| Campo | Valor |
|---|---|
| **Versión** | **1.34** (alineada con [`rl_env_spec.md`](rl_env_spec.md) v1.37; **DDQN v3 = brazo L4**, protocolo §5.22; la memoria con tarea auxiliar no se confirmó, §5.23; v2 = brazo L3, §5.19) |
| **Estado** | FROZEN; implementado en `showdown/rl/ddqn/` y `battle_bots/ddqn/` |
| **Training** | **Sí**: off-policy con replay; entrenamiento live requiere Showdown local |
| **Inferencia** | `ValidatedDDQNPlayer`, acción greedy legal desde un checkpoint |
| **CLI** | `python -m showdown.rl.ddqn.train` |
| **Dependencias** | `requirements-rl.txt` (`torch>=2.0`) |

Esta especificación explica el agente de combate. Observación, recompensa, acciones,
fallos y Tera off pertenecen al contrato común de
[`rl_env_spec.md`](rl_env_spec.md); no deben duplicarse con otra semántica aquí.

## Por qué existe

DDQN aprende cuánto conviene cada orden conjunta de los dos Pokémon activos. Una
red *online* elige la mejor continuación y una red *target* la valora. Separar
esas tareas reduce la sobreestimación del DQN clásico. Es útil como contraste
basado en valor frente a PPO: usa experiencias antiguas y una salida joint de
1600 valores, en vez de aprender directamente una distribución de acciones.

## Glosario

| Término | Significado |
|---|---|
| \(Q(s,a)\) | Retorno futuro estimado al ejecutar \(a\) en \(s\) |
| Acción joint | Un id \(a=40a_1+a_2\), con \(a\in[0,1599]\) (ActionSpec v2: 40 ids por hueco) |
| Red online | Red que actúa y recibe gradientes |
| Red target | Copia lenta que estabiliza el objetivo TD |
| Replay | Memoria de transiciones reutilizables; DDQN es off-policy |
| \(\varepsilon\)-greedy | Mejor acción legal salvo exploración uniforme legal |
| \(\Omega\) | Conjunto acumulativo de oponentes del curriculum |

## Algoritmo paso a paso

1. `VGCEnv` entrega \(s_t\) y la máscara joint legal.
2. Durante warm-up se elige uniformemente entre acciones legales; después se usa
   \(\varepsilon\)-greedy.
3. Se ejecuta \((a_1,a_2)\) y se obtiene \(r_t,s_{t+1}\).
4. Si hubo L2 (`skip_buffer`), crash o cualquier truncation, la transición se
   descarta. En otro caso se guarda con la máscara siguiente.
5. Cada cuatro pasos de entorno se muestrea un minibatch del replay.
6. La online selecciona
   \(a^\*=\arg\max_{a\in L(s')}Q_\theta(s',a)\); la target calcula
   \(y=r+\gamma Q_{\theta^-}(s',a^\*)\), o \(y=r\) si terminó.
7. Se minimiza Huber y se actualiza suavemente la target.
8. En inferencia se fija \(\varepsilon=0\) y se toma el máximo legal. Un
   \(\varepsilon\) explícito se respeta tal cual: el warm-up aleatorio solo aplica al
   schedule de entrenamiento (`epsilon=None`), así que \(\varepsilon=0\) es greedy
   aunque el agente tenga `env_steps` menor que el warm-up.

La red es `codificador estructurado (6332→1272) → 512 → 512 → 1600` con ReLU
([`rl_env_spec.md`](rl_env_spec.md) §3.c; `RL_OBS_ENCODER=flat` restaura `6332→512→512→1600`).
Cada transición muestreada del replay se aumenta por simetría (§3.d). Dueling, PER, n-step y Rainbow están fuera.

### Intuición matemática

El retorno \(G_t=\sum_{k\ge0}\gamma^k r_{t+k}\) resume rewards futuros. La red
aproxima \(\mathbb E[G_t\mid s_t,a_t]\), no solo el reward inmediato. DDQN
separa «qué acción elegir» de «cuánto vale»:

\[
a^\*=\arg\max_{a\in L(s')}Q_\theta(s',a),\qquad
y=r+\gamma(1-d)Q_{\theta^-}(s',a^\*).
\]

Una única red tendería a seleccionar también el ruido positivo de sus propias
estimaciones. La copia lenta reduce esa realimentación. Huber es cuadrática
cerca de cero y lineal ante errores TD grandes.

### Arquitectura y flujo tensorial

La observación `float32[6332]` (ObsSpec v2) atraviesa dos capas densas de 512 unidades con
ReLU. La salida contiene 1600 escalares, uno por joint; no es una probabilidad
ni usa softmax. `apply_q_mask` vuelve ineligibles los Q de acciones ilegales.
Online y target son MLP idénticas, pero solo online pertenece a Adam. Después
de cada gradiente se aplica
\(\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-\). El checkpoint guarda ambas
redes y contadores; el replay no se serializa.

## Observación, acción y máscaras

Se heredan ObsSpec v2 (6332D, OTS completo + estado + historial), Candidate 2, ActionSpec v2 y
protocolos L1/L2/L3 de [`rl_env_spec.md`](rl_env_spec.md). No hay segmento anulado.
`legal_joint_mask` se deriva de `valid_orders`:

\[
M(a_1,a_2)=M_1(a_1)M_2(a_2\mid a_1).
\]

**ActionSpec v2** (vigente desde 1.9; `showdown/rl/constants.py`, `showdown/rl/action_space.py`).
Cada hueco tiene 40 ids:

| ids | Acción | Fórmula |
|---|---|---|
| 0–15 | movimiento \(i\) (0–3) × objetivo \(t\) (0–3) | \(4i+t\) |
| 16–31 | **Mega** + movimiento \(i\) × objetivo \(t\) (`MEGA_BASE = 16`) | \(16+4i+t\) |
| 32–35 | cambio a la reserva \(k\) (0–3) | \(32+k\) |
| 36 | pass | — |
| 37 | Tera (reservado; en Reg M-C siempre enmascarado) | — |
| 38–39 | reservados (se decodifican como pass; siempre enmascarados) | — |

Objetivos \(t\): 0 = rival A, 1 = rival B, 2 = aliado, 3 = uno mismo / campo. La acción
conjunta es \(a = 40a_1 + a_2\) (1600 ids, `JOINT_ACTION_N`); la red Q da un valor por id.

Reglas de la Mega:

- Megaevolucionar **siempre** va con un movimiento y un objetivo elegidos por el agente; nunca con
  un cambio. El bloque 16–31 copia la legalidad de 0–15 y solo se habilita si el Pokémon `can_mega`.
- Una sola Mega por turno: si \(a_1\) está en 16–31, el bloque 16–31 de \(a_2\) queda
  enmascarado (\(M_2(a_2\mid a_1)\)).
- `MEGA_ID = 16` se conserva solo por compatibilidad (= Mega + movimiento 0 → rival A).

Ejemplos: id 5 = movimiento 1 → rival B; id 21 = Mega + movimiento 1 → rival B; id 34 = cambio a
la reserva 2; \((a_1,a_2)=(21,0)\) → joint \(40\cdot21+0=840\).

**Diferencia con ActionSpec v1** (DDQN ≤ 1.8; 24 ids por hueco, joint \(24a_1+a_2\), 576 ids):
0–15 movimiento×objetivo, 16–19 cambio, 20 pass, **21 = Mega fija con movimiento 0 → rival A**
(el agente no elegía el movimiento ni el objetivo al megaevolucionar), 22 Tera, 23 reservado.
Los checkpoints v1 no son compatibles con v2. Ni exploración ni inferencia pueden elegir ilegales.

## Entrenamiento

El bucle real está en `ddqn/train.py`: collect → replay → minibatch TD → checkpoint.
La red target no recibe optimización directa; se mueve por soft update. El
entorno y los rivales están congelados respecto de los gradientes. El replay se
mantiene entre fases de \(\Omega\).

```bat
python -m showdown.rl.ddqn.train --seed 0 --opponent mock --steps 20000 --smoke
python -m showdown.rl.ddqn.train --seed 0 --opponent curriculum --start-ps
python -m showdown.rl.ddqn.train --seed 0 --start-ps --expand-omega --phases random:100k,greedy_solo:200k,greedy_joint:300k,expectimax_bayesian:50k
```

`--start-ps` usa el servidor local con `node pokemon-showdown start --no-security`.
Artefactos: `final.pt`, checkpoints por fase, `train_meta.json`, `reporte.txt` y
`train_metrics.jsonl`.
El curriculum por defecto desbloquea random → greedy_solo → greedy_joint →
expectimax_bayesian; este último puede omitirse con `--no-expectimax`.

### Logs de entrenamiento (tesis)

`train_metrics.jsonl` (`showdown/rl/train_metrics.py`) permite reconstruir la
curva de aprendizaje y diagnosticar qué ayuda o frena al agente:

| `kind` | Contenido |
|--------|-----------|
| `episode` | Rival, resultado (win/loss/tie/turn_cap/crash), retorno, turnos, KOs a favor/en contra, daño infligido, mezcla de acciones (move/switch/mega/pass), fallbacks y transiciones descartadas |
| `window` | Cada heartbeat y al cerrar cada fase: WR móvil (200 episodios) global y por rival, tasas de empate/tope/crash, retorno, turnos, KOs, mezcla de acciones, tasas de fallback/descarte; learner: loss, TD, Q medio, objetivo medio, \(\varepsilon\), pasos de gradiente, composición del replay |
| `suite` | Suite offline final |

La consola añade `wr`, `ret`, `ko+`, `ko-` y `wr_<rival>` al heartbeat. Resumen:
`python -m showdown.rl.train_metrics <dir>/train_metrics.jsonl`.

### Ciclo de datos y curriculum

1. El actor genera una transición Candidate 2 bajo una máscara legal.
2. Replay rechaza L2, crash y truncation antes de contaminar datos.
3. `opponent_code` audita la procedencia; no entra como feature.
4. Tras warm-up, cada cuarto paso activa como máximo un gradiente.
5. `--expand-omega` conserva acumulativamente rivales desbloqueados.
6. Los checkpoints por fase permiten observar progreso y olvido.

Los `20_000` pasos del CLI son un default práctico, no la fase contractual de
`500_000`. `--smoke` valida cableado, no calidad.

### DDQN v2: memoria de serie BO3 y máscara del Protect consecutivo (1.26, protocolo §4.16)

Decisión del usuario del 27-11-2026: **por juego limpio, DDQN recibe los mismos cambios que PPO v3**.
**DDQN v2 = DDQN v1 + estos cambios** (ppo_spec 1.18):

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

En DDQN la primera capa ampliada es `net.0` (cabeza conjunta o factorizada); la red objetivo se copia de la
online tras el arranque en caliente, y el ε del programa empieza ya en su valor final (0,05): con
`env_steps` en 0 empezaría en 1,0 y destruiría la política aprendida. Con LayerNorm el arranque en caliente no conserva la función y se rechaza
(DDQN v1 no la usa). La memoria entra también en el replay (`ReplayBuffer(obs_dim=OBS_DIM + 69)`).

```bash
python -m showdown.rl.ddqn.train --seed 0 --opponent curriculum --start-ps --obs-abilities 1 \
    --series-memory 1 --series-bo3 1 --mask-protect-streak 1 \
    --init-from <ddqn_v1_s0>/final.pt --steps 1000000 ...
```

## Hiperparámetros

| Parámetro | Valor | Propósito | Cómo influye |
|---|---:|---|---|
| \(\gamma\) | `0.95` | Descuento TD | Mayor valor mira más lejos |
| LR / optimizador | `3e-4` / Adam | Actualizar online | Alto acelera pero puede desestabilizar |
| \(\tau\) | `0.005` por grad step | Soft update target | Menor separa más ambas redes |
| Batch | `256` | Estimar gradiente | Mayor suaviza y consume memoria |
| Replay | `200_000` | Reutilizar datos | Amplía diversidad y antigüedad |
| Warm-up | `5_000` pasos | Llenar replay | Evita aprender de una muestra mínima |
| Frecuencia | 1 grad / 4 env steps | Relación aprendizaje/datos | Más updates elevan costo y correlación |
| \(\varepsilon\) | `1.0→0.05` en `500_000` | Exploración | Decae de aleatorio legal a casi greedy |
| Loss / clip | Huber \(\delta=1\), norm `10` | Robustez | Limita outliers y gradientes |
| Fase curriculum | `500_000` pasos | Desbloquear rivales | Controla exposición a dificultad |
| Max turns | `40` | Acotar episodio | Truncation se descarta en DDQN |
| Device | `cpu` | Dispositivo por defecto | GPU acelera batches, no cambia la regla |
| Seed | `0` | Reproducibilidad | Cambia pesos, replay y exploración |

CLI de train también acepta `--lr` y `--gamma` para overrides (tune / ablaciones).

### Tune de hiperparámetros (independiente del Preview PPO)

Los **pesos** se actualizan dentro de `ddqn.train`. Los **hiperparámetros** `lr`
y `gamma` se pueden barrer con un CLI aparte que **no** entrena el preview:

```bat
python -m showdown.inference_sim.run_ddqn_hp_tune --dry-run
python -m showdown.inference_sim.run_ddqn_hp_tune --seed 0 --max-trials 6 --steps 8000 --suite-games 4
python -m showdown.inference_sim.run_ddqn_hp_tune --seed 0 --max-trials 6 --opponent greedy_joint --start-ps
```

| Ítem | Contrato |
|------|----------|
| Knobs variables | `lr ∈ {1e-4,3e-4,1e-3}`, `gamma ∈ {0.90,0.95}` |
| Congelados | \(\tau\), batch, replay, ε-schedule, red, … |
| Score | `MEAN_WR` del suite offline en `reporte.txt` (Cand. 1) |
| Criterio | Aceptar trial si mejora el mejor score hasta ahora |
| Independencia | No lanza ni modifica Team Preview PPO |

**Tracking:** `logs/ddqn_hp_tune_history.jsonl`, `_progress.json`,
`_tracking.txt`, `ddqn_best_hp.json`. Cada evento registra overrides prev→nuevos
y si se aceptó.

**Figuras** (al `DONE` del tune; también regenerables):

| Artefacto | Contenido |
|-----------|-----------|
| `logs/figures/ddqn_hp_tune_latest.svg` (+ `.png` si matplotlib) | Score y best_so_far vs trial |
| `logs/figures/hp_tune_ledger.jsonl` | Append histórico de mejores scores entre runs |
| `logs/figures/hp_tune_ledger_ddqn.svg` | Curva de mejoras históricas |

```bat
python -m showdown.inference_sim.run_plot_tune_history --agent ddqn
```

Tras el tune, reentrena (o reutiliza el checkpoint del mejor trial) con esos
hiperparámetros para el artefacto de Conclusión. El preview familiar sigue
siendo un train/tune **separado**.

### Ejemplo mínimo de un objetivo

Con \(r=0.2\), episodio no terminal y
\(Q_{\theta^-}(s',a^\*)=0.6\), resulta
\(y=0.2+0.95(0.6)=0.77\). Si terminó, \(y=0.2\). Si una acción tiene mayor Q
pero es ilegal, la máscara impide que sea \(a^\*\).

## Ilegales, máscaras y niveles de fallo

- Una ilegal prevenible queda fuera de exploración, inferencia y bootstrap.
- Una máscara vacía inesperada produce `(pass, pass)` como defensa, no como
  redefinición del espacio legal.
- L1 admite la corrección segura definida por el contrato común y se registra.
- L2, crash o truncation marcan la transición para no entrenar con ella.
- L3 aborta; no se convierte artificialmente en derrota o reward.
- Una máscara siguiente desfasada sería crítica: haría bootstrap sobre una
  acción imposible. La validación de sync debe detectarlo.

## Training frente a inferencia

Training usa Candidate 2, \(\varepsilon>0\), replay, online+target y gradientes.
Inferencia carga un checkpoint, fija modo evaluación y \(\varepsilon=0\); no
escribe replay ni actualiza pesos. Si el checkpoint no existe, `DDQNPlayer`
avisa (`RuntimeWarning`) en vez de jugar en silencio con pesos aleatorios; con
`required=True` o `DDQN_REQUIRED=1` falla (recomendado en runs oficiales). OTS habilita sincronización del harness, no
añade inferencia bayesiana al belief.

La evaluación durante training diagnostica aprendizaje, composición del replay
y estabilidad en suites de control; puede orientar el checkpoint. La
**Conclusion eval** ocurre después, con pesos congelados, pairing familiar,
equipos comunes y métricas de round-robin. No actualiza replay ni redes. Una
suite interna favorable no equivale a un resultado de Conclusión.

## Team Preview y Conclusión

**No hay Team Preview en el MDP de combate** (DDQN no aprende `/team`).
Seleccionar cuarteto/orden es un componente **externo congelado**:

1. Entrenar/afinar primero [`team_preview_masked_ppo_spec.md`](team_preview_masked_ppo_spec.md)
   (\(\pi_c\)=`greedy_joint`) → `logs/team_preview_ppo_checkpoints/final.pt`.
2. Entrenar DDQN **bajo** ese preview congelado (live: `PokeEnvBattleBackend`
   con `combat_family='ddqn'`; inferencia: `DDQNPlayer.teampreview`).
3. Si falta el checkpoint de preview → fallback `/team 1234` (solo smoke/dev).

Pipeline familiar: **`team_preview_ppo` → DDQN**. Código compartido:
`showdown/rl/frozen_preview.py`. Conclusión:
[`conclusion_eval_protocol.md`](conclusion_eval_protocol.md).

## Mapa de código

| Archivo | Responsabilidad |
|---|---|
| `showdown/rl/ddqn/network.py` | MLP, copia y soft update |
| `showdown/rl/ddqn/agent.py` | epsilon-greedy, DDQN, Huber, checkpoint |
| `showdown/rl/ddqn/replay.py` | filtros y minibatches |
| `showdown/rl/ddqn/curriculum.py` | fases y mezcla de \(\Omega\) |
| `showdown/rl/ddqn/train.py` | loop, CLI, reporting y artefactos |
| `showdown/rl/ddqn/player.py` | inferencia validada |
| `showdown/battle_bots/ddqn/pokeenv_player.py` | integración poke-env |
| `showdown/rl/action_space.py` | joints y máscaras |

## Limitaciones

- La salida 1600 coordina slots, pero es grande y no factoriza estructura.
- Replay antiguo puede quedar desalineado con el curriculum.
- No hay self-play en este contrato ni belief oculto sofisticado.
- La calidad queda condicionada al simulador, al reward denso y al preview usado.
- No se entrena con fallbacks ni truncations; eso protege el dataset pero pierde datos.
- Tera no puede aprenderse ni ejecutarse porque está desactivada por formato.

## Changelog

| Versión | Fecha | Notas |
|---|---|---|
| **1.35** (pre-registrada) | 2026-12-23 | Protocolo §4.65: `--n-step n` (defecto 1, sin cambios): el objetivo suma n recompensas reales antes de apoyarse en Q; una transición descartada cierra las pendientes en el último estado bueno. `policy_diag --q-log` y `q_diag.py` comparan Q con el retorno real. |
| **1.34** (fase 4: sin cambio de versión) | 2026-12-02 | Protocolo §5.24: recompensa con vida propia (R frente a C desde v3): TR +2,92 y NR −0,92 pts, no se confirman; hábitos iguales (cambios 6,6 frente a 6,7 %). El nivel 4 v3 sí es más difícil para DDQN v3 (−4,5 pts frente al nivel 3), pero la regla se fijó con PPO. **DDQN v3 sigue siendo L4.** |
| **1.33** (pre-registrada, fase 4) | 2026-12-01 | Protocolo §4.25: brazos R / C desde DDQN v3 (L4) con `--reward-hp-self 1` frente al control, mezcla con el nivel 4 elegido en la revalidación del v3. |
| **1.32** (fase 3: no confirmado) | 2026-12-01 | Protocolo §5.23: brazo M (DDQN v3 + memoria de serie + tarea auxiliar) frente a N: TM **−5,00 pts** en series contra el nivel 4 (p 0,91) y NM −0,92 (cota −3,0): **no se confirman, DDQN sigue en v3** (L4). La red sí aprende a usar la memoria (sonda H-M1: 62,0 → 76,5 %), pero juega peor (−10 pts en series contra joint y el nivel 3), igual que el brazo V (§5.16). Checkpoints M / N en `~/iapsvgc_runs/mem/` (no se publican). |
| **1.31** | 2026-11-30 | Herramienta (sin cambio del agente): `policy_diag --aux` registra, por partida, el acierto de la cabeza auxiliar (fase 3, protocolo §4.24, H-M1), por partida de la serie (1 frente a 2–3), momento (primera decisión / todas) y tipo (traído, traído de bloques aún no vistos, abrió); módulo `showdown/rl/aux_probe.py`. Sirve para PPO y DDQN. |
| **1.30** (confirmado: **DDQN v3**) | 2026-11-30 | Protocolo §5.22: L4 > C4 contra el nivel 4 v2, T4 **+5,67 pts** (56,7 % frente a 51,0 %, p Holm 0,033), y no inferior contra las 3 heurísticas y el nivel 3, N4 **+2,62 pts** (p Holm 0,0014). **El brazo L4 es DDQN v3** (últimas versiones, no finales). Frente a v2 (descriptivo): +6,0 contra el nivel 3, +3,2 contra el nivel 4, −4,2 contra las heurísticas (C4 −6,0). Checkpoints `~/iapsvgc_runs/l4/ddqn_L4_s{0,1,2}/final.pt`; elección de semilla por `val` pendiente. |
| **1.29** (pre-registrada, fase 3) | 2026-11-30 | Tarea auxiliar de modelado del rival (`DDQNConfig.aux_coef`; protocolo §4.24): cabeza `aux` sobre el torso; objetivos escritos en el replay (`_aux_t` / `_aux_m`) al terminar la partida de cada entorno; pérdida Huber + aux_coef × BCE con máscara sobre el mismo lote. Brazo M frente a N. Por defecto 0. |
| **1.28** (pre-registrada, fase 2) | 2026-11-30 | Brazo L4 (protocolo §4.23): DDQN v2 + 1M pasos con greedy_joint nivel 4 en la mezcla (misma que PPO), frente a C4. Recompensa sin cambios. Si T4 y N4 se confirman: DDQN v3. Se lanza tras la fase 0. |
| **1.27** (confirmado: **DDQN v2**) | 2026-11-29 | Protocolo §5.19: L3 > C contra greedy_joint nivel 3, **+11,83 pts** (52,7 % frente a 40,8 %, p Holm 1,0·10⁻⁵), y no inferior contra las 3 heurísticas, **+3,44 pts** (p Holm 4,4·10⁻⁴). **El brazo L3 es DDQN v2.** Frente a v1 (descriptivo): +3,7 contra el nivel 3, −1,4 contra las heurísticas. Checkpoints `~/iapsvgc_runs/l3/ddqn_L3_s{0,1,2}/final.pt`. |
| **1.27** (entrenamiento pre-registrado) | 2026-11-28 | Brazo L3 (protocolo §4.20): DDQN v1 + 1M pasos en series BO3 con máscara, sin memoria, ε = 0,05 en el arranque en caliente, con greedy_joint nivel 3 en la mezcla de rivales (misma que PPO). Si se confirma frente al brazo C de v3, será DDQN v2. |
| **1.26** | 2026-11-27 | **DDQN v2 implementado** (sin entrenar; protocolo §4.16), con los mismos cambios que PPO v3 por juego limpio (decisión del usuario): máscara del Protect consecutivo, memoria de serie BO3 en la obs (`OBS_DIM` + 69, también en el replay), entrenamiento en series BO3, arranque en caliente desde DDQN v1 con columnas nuevas en cero (`DDQNAgent.init_from_previous`, red objetivo = online) y preview opcionalmente condicionado. Todo apagado por defecto; v1 no cambia. rl_env_spec v1.35. |
| **1.25** | 2026-11-21 | Documentación (sin cambio de código): ActionSpec v2 descrito completo en §Observación, acción y máscaras (tabla de 40 ids por hueco, objetivos, joint \(40a_1+a_2\) en [0, 1599], reglas de la Mega, ejemplos y diferencia con v1). Corrige restos de v1 en el glosario (\(24a_1+a_2\), [0, 575]) y en la sección de acciones (ids 22 Tera / 23 reservado). La fila 1.2 («Mega 21 intacto») describe ActionSpec v1. |
| **1.24** | 2026-11-20 | **DDQN v1** (nombre fijado por el usuario) = kick-off oficial de DDQN: configuración final (REG weight decay 0,03 + dropout 0,1, cabeza conjunta, sin simetría, máscara del aliado, validación reservada, equipo fijo, 1M × 5), observación v2.1 (P5, calculadora real) y preview v2.1 sin `val` (`preview_v21b/preview_s0/best.pt`). Código 12229a3; checkpoints en `~/iapsvgc_runs/kickoff_ddqn_v2/ddqn_s{0..4}/`. final.pt contra `eval`: 62,1 % (± 3,4 entre semillas). Resultados: memorizacion_equipos §18.7. |
| **1.23** | 2026-11-18 | **P5: corrección de habilidades en la observación activa por defecto** (decisión del usuario, también para DDQN; rl_env_spec v1.32). `DDQNConfig.obs_abilities=True`; checkpoints anteriores cargan con False. `--obs-abilities 0/1`. Entra en el kick-off de DDQN; su efecto se mide en la vigesimoquinta cola. |
| **1.22** | 2026-11-18 | **Weight decay por defecto 0,03** (antes 0,01; decisión del usuario). Elegido por la decimoquinta cola con la regla fijada de antemano: `val` 74,1 % frente a 67,6 % (final.pt, 200 partidas por rival, 2 semillas); en `eval` (registro) 64,7 frente a 63,8 %. Dropout sigue en 0,1. Configuración final del kick-off tras las colas 17 y 18: 1M pasos, cabeza conjunta, sin simetría (ninguna alternativa superó el umbral). |
| **1.21** | 2026-11-17 | **Cabeza Q factorizada por hueco (opcional)** (memorizacion_equipos.md §10): `--q-head factored --q-rank r` → Q(s,a1,a2) = V(s) + A1(s,a1) + A2(s,a2) + Σ_k U1(s,a1)_k·U2(s,a2)_k, con dos cabezas de 40 y una interacción de rango r (0 = aditiva). La salida sigue siendo el vector de 1 600 valores conjuntos (índice 40·a1 + a2): máscara conjunta, objetivo Double DQN, replay y simetría sin cambios. Por defecto `joint` (sin cambios; mismos nombres del state_dict). `DDQNAgent.load` reconstruye la red si el checkpoint usa otra cabeza; los checkpoints anteriores se cargan como `joint`. Se evalúa en la decimoctava cola. |
| **1.20** | 2026-11-17 | **Regularización (REG) por defecto** (decisión del usuario tras la decimocuarta cola): `DDQNConfig.weight_decay = 0.01` (AdamW) y `dropout = 0.1`. Evidencia: contra equipos `eval`, 62,3 / 65,3 % con final.pt frente a 50,0 / 49,0 % sin REG (2 semillas, 1M); con best.pt +4,0 / +12,0. `--weight-decay 0 --dropout 0` restauran la versión anterior. Los checkpoints anteriores a 1.19 se cargan con REG en 0 (como se entrenaron). `foe_bench_dropout` sigue en 0 (no mejoró). Simetría sigue apagada en DDQN. **Checkpoint principal: final.pt** (protocolo §3c.2). |
| **1.19** | 2026-11-16 | **Opciones contra la memorización de equipos rivales** (memorizacion_equipos.md §7–§8), todas en 0 por defecto (sin cambios): `--weight-decay` (AdamW con decaimiento desacoplado), `--dropout` (tras cada capa oculta de la red Q, funcional: no cambia el state_dict, checkpoints intercambiables) y `--foe-bench-dropout p` (`showdown/rl/ddqn/regularize.py`: al aprender, cada Pokémon rival no activo de s —bloque `foe_2`–`foe_5` y sus 12 entradas de `pairs`— se pone a cero, la codificación de ausente, con probabilidad p; s' y la inferencia ven la obs completa). La selección de a* del objetivo Double DQN se hace ahora con la red online en modo evaluación (idéntico sin dropout). Registradas en `run_meta.regularization`; `foe_bench_dropped` en las métricas de aprendizaje. Se evalúan en la decimocuarta cola. |
| **1.18** | 2026-11-16 | **Validación reservada por defecto** (rl_env_spec v1.29): rivales de `fit`, validación y `best.pt` con `val`; `RL_HOLDOUT_VAL=0` la apaga. Sin equipos sintéticos (octava cola: sin mejora en `eval`). |
| **1.17** | 2026-11-16 | **Máscara de daño al aliado activa y simetría apagada por defecto** (rl_env_spec v1.28; decisión del usuario). Máscara: piloto P6 con 44,0 % de validación frente a 30,0 % sin ella (misma configuración, una semilla); `RL_MASK_ALLY_DAMAGE=0` la apaga. Simetría (`sym_aug` del replay): sin ventaja consistente a 400k ni a 1M pasos; `RL_SYM_AUG=1` la enciende. |
| **1.16** | 2026-11-16 | **Validación periódica, mejor checkpoint y reanudación.** Cada `--eval-every` pasos (250 000 por defecto) se evalúa la política sin exploración contra los 4 heurísticos (`--eval-games` 50 por rival, rivales deterministas, semillas fijas desde 900 000, servidor Showdown propio en el puerto base + 100). Se guarda `step_N.pt` y, si mejora la media, `best.pt` + `best.json`; los registros `eval` van a `train_metrics.jsonl`. `--resume <ckpt>` restaura red, objetivo y optimizador (ahora guardado en el checkpoint), salta los pasos ya hechos del calendario y rellena el replay hasta `min_replay_to_learn` antes de aprender. Corridas solo con `mock` no validan. **Validación reservada** (`RL_HOLDOUT_VAL=1`, rl_env_spec v1.26): entrena con `fit` (170 equipos) y valida con `val` (30 no entrenados), porque elegir `best.pt` con equipos de entrenamiento premia la memorización (84 % con equipos `train` frente a 50 % con `eval`). Las opciones del pool de rivales quedan en `train_metrics.jsonl` (`foe_pool`). |
| **1.15** | 2026-11-16 | **Objetivo acotado a [−2, 2] por defecto** (`target_clip=2.0`; decisión del usuario tras pilotos A/B). Piloto original: Q medio hasta 5,6 con retornos reales en [−1,6, +1,8] (sobreestimación; el máximo sobre cientos de pares legales toma el ruido como valor y con τ = 0,005 Double DQN apenas corrige). Con el objetivo acotado: Q calibrado (≤ 1,3), error TD 0,54 → 0,15, y evaluación sin exploración tras 400k pasos de 25,3 % a **36,7 %** (random 72 %, joint 19 %, expectimax 19 %; una semilla, 100 partidas por rival). La copia dura del objetivo cada 2 000 pasos (`target_update_every`) también calibra Q pero rinde como el original (27,0 %); queda disponible, apagada. El límite sale del diseño de la recompensa DENSE: si la recompensa cambia, revisarlo. `--target-clip 0` vuelve al comportamiento anterior. |
| **1.14** | 2026-11-15 | **Equipo fijo del agente** (indicación del usuario): DDQN juega SIEMPRE con `showdown/rl/data/ddqn_team.txt` (Raichu, Rillaboom, Gholdengo, Arcanine-Hisui, Staraptor, Primarina; 66 SP cada uno, legal en Reg M-C según el validador de Showdown). Los rivales siguen sorteando su equipo en cada reinicio del grupo `train` (200; rl_env_spec v1.24). Se carga como `TeamMeta` (`team_factory.load_team_file`) para que los rivales validados reciban el OTS del agente (con un texto suelto caerían al rival crudo). `--agent-team <archivo>` cambia el equipo; **`--agent-team pool` sortea también el equipo del agente en cada reinicio (del grupo `train`)**. Vigente hasta que el usuario indique pasar a un equipo distinto por reinicio. Consecuencia pendiente de decidir: la Conclusión mide con los mismos pares de equipos y lados intercambiados; un equipo fijo para el pipeline E exige evaluarlo con ese equipo contra los equipos de `eval`. |
| **1.13** | 2026-11-15 | **Aprendiz ~2,7× más rápido, mismo algoritmo.** Replay en GPU (`replay_device='auto'`: obs float16 y máscaras uint8 en CUDA, ~5 GB con 200k), aumentación por simetría en GPU (`symmetry.*_t`) con el sorteo en NumPy en el mismo orden (lotes y elementos del grupo idénticos bit a bit; misma pérdida), y fracciones por rival con contadores incrementales (antes recorrían el replay completo en cada paso: ~10 ms con 200k). Paso de gradiente: 34,2 → 4,7 ms con el replay lleno (`profile_learner`). Entrenamiento real 32 × 4 contra los 4 rivales: 153 → **410 pasos/s** con aprendizaje (las batallas solas dan ~450). `RL_REPLAY_DEVICE=cpu` restaura la versión anterior. |
| **1.12** | 2026-11-15 | Máscaras de cambio forzado según la regla de Showdown (rl_env_spec v1.23): eliminan ~2,7 % de pasos que caían a una orden al azar (la transición guardaba una acción no ejecutada). Validación en vivo (`showdown.rl.live_validation`): paridad entrenamiento/inferencia, alineación, historial y simetrías sin diferencias en 902 pasos reales. |
| **1.11** | 2026-11-15 | Correcciones previas al entrenamiento oficial (rl_env_spec v1.21–v1.22): rivales de entrenamiento con sorteo entre casi-empates (joint margen 8, expectimax fase 1 margen 3; `PS_RL_FOE_TIE=0` los vuelve deterministas); orden estable del resto del rival por especie (cambia la semántica de la obs: checkpoints anteriores no comparables); mock con snapshot nuevo por paso; `DDQNPlayer` cuenta y registra excepciones (`decision_stats`, `PS_RL_STRICT=1` las propaga) en vez de jugar la orden por defecto en silencio. |
| **1.10** | 2026-11-15 | Codificador estructurado (rl_env_spec §3.c): mismo sub-MLP por Pokémon/movimiento → 1272 → 512 → 512 → 1600 (4,33M → 1,82M parámetros). Replay aumentado por simetría (§3.d: a/b propio, a/b rival, reservas; exacto). Objetivo aliado del slot 0 corregido (−2). `RL_OBS_ENCODER=flat`, `RL_SYM_AUG=0`. Checkpoints anteriores incompatibles. |
| **1.9** | 2026-11-14 | ObsSpec v2 (6332D) y ActionSpec v2 (40 ids/slot, mega por movimiento, 1600 joint). Máscara de entrenamiento = `valid_orders` (antes permisiva: pass/objetivos/cambios inválidos → fallback aleatorio y bootstrap sobre Q no entrenados). Replay float16, reserva perezosa y creciente. |
| **1.8** | 2026-11-14 | \(\varepsilon=0\) explícito siempre greedy (antes caía al warm-up aleatorio con `env_steps` < warm-up); aviso/`DDQN_REQUIRED` sin checkpoint; `train_metrics.jsonl` (episodios, ventanas por rival, learner). Preview familiar con obs OTS v2. |
| **1.7** | 2026-10-12 | Figuras reales al cerrar tune (`logs/figures/`) + ledger histórico tesis. |
| **1.6** | 2026-10-11 | Train/infer bajo Preview PPO congelado (`frozen_preview`); fallback `/team 1234`. |
| **1.5** | 2026-10-11 | CLI `--lr/--gamma`; tune `run_ddqn_hp_tune` + tracking; independencia vs Preview PPO. |
| **1.4** | 2026-10-11 | Arquitectura, loop, fallos, evaluación, code map y ejemplo ampliados. |
| **1.3** | 2026-10-11 | Reescritura dual-audience; training/inferencia y pairing `team_preview_ppo` para Conclusión. |
| **1.2** | 2026-10-11 | Tera id 22 reservado/off; Mega 21 intacto. |
| **1.1** | 2026-10-10 | Glosario y lectura pedagógica. |
| **1.0** | 2026-10-10 | Contrato inicial DDQN. |
