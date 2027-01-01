# Protocolo de evaluación: cómo se afirma que un método es mejor que otro

Este documento fija cómo la tesis afirma "A > B" entre agentes de combate. Se aplica a la
Fase 3 de expectimax y a la escalera de heurísticos.

La herramienta de los análisis es `python -m showdown.inference_sim.confirm_stats`.

## 1. Exploración frente a confirmación

| Etapa | Semillas | Uso | Cómo se reporta |
|---|---|---|---|
| Exploración | 8101–8117, 9101–9117 | Diagnóstico, ajuste de parámetros, elección de variantes | Como **exploratoria**. No respalda afirmaciones de superioridad |
| **Confirmación** | **Bloques nuevos** (C1 = 9201–9217, C2 = 9301–9317) que no se usaron para ajustar nada | **Una** medición por hipótesis, con la versión congelada (commit fijo, configuración por defecto) | **Este es el resultado de la tesis** |

Elegir la mejor variante y medirla con las mismas semillas infla el resultado por
selección. Medir con semillas nuevas da una estimación de la ventaja sin ese sesgo.

## 2. Condiciones fijas

- `run_robust_e2e --teams 300 --procs 28 --restart-ps`: 300 BO3 por semilla, cruzadas.
  Cada par de equipos se juega con los equipos intercambiados y con pools A/B disjuntos.
  17 semillas por bloque = 5100 BO3.
- **Información simétrica:** B validado (por defecto), prior leave-one-out (por defecto) y
  el modo de SP por defecto de cada agente (A en solo, joint y expectimax).
- **Preview:** el propio de cada agente. Desde expectimax v1.7, solo, joint y expectimax
  comparten el preview de tipado + BST, así que las diferencias entre ellos son de combate.
- **Trazabilidad:** commit, comando, semillas y logs por semilla archivados. El reporte de
  `run_robust_e2e` registra `sp_info`, `b_validated` y `preview`.
- **`inf_ok=NO` con la opción C es esperado.** El chequeo de inferencia del reporte comprueba
  que la creencia del lado A contenga los SP reales. Con `meta` la creencia es un valor
  puntual (el reparto más frecuente del prior), que no acierta en ~26 % de los Pokémon, así
  que el chequeo falla por diseño (p. ej. H2: `fail_bo3_inf=6304`, `NEED_FIX=YES`). No
  afecta al juego ni a la validez de la corrida.
- **Métrica secundaria fija: greedy_joint en modo arquetipo nivel 3** (desde el 27-11-2026, decisión del usuario;
  §4.17, greedy_joint_spec 1.8.3). Los baselines casi nunca ejecutan los planes que usan las personas (D1: Trick
  Room 0,1 %, Tailwind 1,6 %; el clima nunca como plan), así que la métrica principal no ve esa debilidad. El nivel 3
  juega lluvia, sol, arena, nieve, campos, Trick Room con redirección y Tailwind.
  - **El resultado principal no cambia** (contra greedy_solo, greedy_joint y expectimax). Todas las confirmaciones
    ya hechas siguen valiendo.
  - **Agentes RL** (`policy_diag`, `kickoff_report`): el rival `greedy_joint_arq3` se juega por defecto y se informa
    en una sección propia. Va al final de la lista de rivales, así que no cambia las semillas de los demás.
  - **G y H** (`run_robust_e2e`): las próximas exploraciones y confirmaciones agregan un brazo descriptivo contra
    `greedy_joint` con `PS_JOINT_ARCHETYPE=3`, en las mismas semillas que el brazo contra joint normal.
  - **Agentes congelados de la Conclusión** (G 5.2, H 2.2, PPO v2, DDQN v1): su cifra contra el nivel 3 sale de D3
    (§4.17) y de la cola de G/H contra arquetipos (§4.19).

## 2b. Separación de equipos: 200 para entrenar, 100 para evaluar

Decisión del 15-11-2026 (checklist DDQN, punto 11). Si un agente RL entrena con los mismos
equipos con que se evalúa, la evaluación mide en parte memorización: en 2M pasos ve cada
equipo rival ~800 veces, puede aprender respuestas específicas por equipo y aprende de
hecho sus SP reales, información que los heurísticos no tienen (prior leave-one-out).

| Grupo | Equipos | Uso |
|---|---|---|
| `train` | 200 (109 combinaciones de especies) | Entrenamiento de todos los agentes RL y previews; base del "meta conocido" (prior de SP y mundos de expectimax) |
| `eval` | 100 (58 combinaciones de especies; 79 únicos por especie + ítem) | Solo la evaluación final (Conclusión). Ningún agente los ve antes |

Cómo se hizo la separación (`showdown/inference_sim/team_split.py`, archivo congelado
`team_split.json`):

- **Por grupos de clones.** El pool repite arquetipos: 300 equipos, pero solo 167
  combinaciones distintas de 6 especies (la más común aparece 17 veces). Todos los equipos
  con las mismas 6 especies van al mismo grupo, así que **ningún equipo de evaluación
  comparte sus 6 especies con uno de entrenamiento**. (Un primer sorteo equipo por equipo
  dejaba ~18 equipos de evaluación con un clon en entrenamiento.)
- **Estratificada por especies.** Entre 500 semillas se eligió la de menor desbalance en la
  frecuencia de las 15 especies más usadas (semilla 237). El criterio solo mira la
  composición de los equipos, no resultados de juego. Diferencias: ≤ 5 puntos en casi
  todas; las mayores, Sneasler (55 % frente a 45 %) e Incineroar (40 % frente a 31 %).

Qué usa cada parte (`PS_TEAM_SPLIT=all|train|eval`):

| Componente | Grupo |
|---|---|
| Entrenamiento RL (`PokeEnvBattleBackend`) y previews | `train` por defecto |
| Prior de SP y mundos de expectimax | `train` siempre que haya separación (`train` o `eval`); con `all`, los 300 + leave-one-out |
| Conclusión (`run_conclusion_e2e`) | `eval`: snapshot de 78 equipos (los únicos, en número par) |
| `run_robust_e2e` | `all` por defecto (como se midieron los baselines); `--team-split train|eval` |

Consecuencias:

- **La escalera de heurísticos ya confirmada (§5.1) se midió con los 300 equipos.** Sigue
  siendo válida: los heurísticos no aprenden, así que no hay memorización. En la Conclusión
  todos los agentes, heurísticos incluidos, se miden sobre `eval` con el prior de `train`.
- **Medida de memorización.** La diferencia entre la tasa de un agente RL en `train` y en
  `eval` (mismas condiciones) estima cuánto de su rendimiento depende de equipos vistos.
- **Validación reservada (16-11-2026).** Con `RL_HOLDOUT_VAL=1`, `train` se divide en `fit`
  (170, entrenamiento) y `val` (30, elección del checkpoint), con el mismo método (grupos de
  clones, estratificación). Motivo: el primer mini kick-off de DDQN ganó 84 % con equipos
  `train` y 50 % con `eval`, y elegir el checkpoint con equipos de entrenamiento premia esa
  memorización. `eval` no cambia. Ver [`memorizacion_equipos.md`](memorizacion_equipos.md).
- El vocabulario de identidad del preview (especies, ítems, movimientos) se construyó con
  los 300 equipos. Solo define índices, no estadísticas; una especie que solo aparece en
  `eval` tiene un embedding sin entrenar.

## 3. Pruebas estadísticas

| Pregunta | Diseño | Prueba | Herramienta |
|---|---|---|---|
| ¿A > B en enfrentamiento directo? | A contra B | **Binomial exacta bilateral** contra 50 %, con **IC 95 % por *cluster bootstrap***. El clúster es (semilla, par de equipos), porque las dos BO3 cruzadas de un par no son independientes | `confirm_stats binom` |
| ¿La versión A' mejora a la A? (ambas contra el mismo rival) | Pareado: mismas semillas y series | **McNemar exacta** sobre las series en que una gana y la otra pierde | `confirm_stats mcnemar` |
| Varias afirmaciones a la vez | Familia de hipótesis | **Holm-Bonferroni**, α familiar = 0,05 | `confirm_stats holm` |

**Regla de decisión para afirmar "A > B"**:

1. el p ajustado por Holm es ≤ 0,05;
2. el IC 95 % por *cluster bootstrap* excluye el 50 % y queda del lado de A;
3. la dirección se repite en cada bloque de confirmación medido (consistencia).

Si falla cualquiera de las tres, se reporta "sin diferencia demostrada", aunque la tasa
observada esté por encima de 50 %.

**Potencia.** Con 5100 BO3, el margen de error a ciertas tasas (cerca de 50 %) es de
±1,37 puntos al 95 %. Para efectos de alrededor de 1,5 puntos conviene usar dos bloques
(10 200 BO3). En el diseño pareado (McNemar) se detectan efectos menores, de ~0,5 puntos,
porque la mayoría de las series salen iguales.

## 3b. Tamaño del efecto: dos niveles de afirmación (todos los agentes)

Que una diferencia sea significativa no implica que sea relevante. Toda afirmación lleva su
tamaño de efecto y se clasifica en uno de dos niveles, **declarados antes de medir**:

| Nivel | Criterio | Frase en la tesis |
|---|---|---|
| **Superioridad estadística** | Regla de la §3: Holm ≤ 0,05, IC 95 % que excluye el 50 % y consistencia entre bloques | "A supera a B de forma significativa, con ventaja pequeña (+x puntos)" |
| **Superioridad práctica** | Lo anterior **y** límite inferior del IC 95 % **≥ 55 %** de victorias en BO3 (≈ +35 Elo) | "A es claramente superior a B" |

El umbral de superioridad práctica es **provisional (55 %)**. Puede subirse (57–60 %) a
medida que avance la tesis, pero siempre **antes** de medir la comparación que se quiere
afirmar. Cualquier cambio se anota en el registro de cambios del final, con su fecha.

Equivalencia aproximada entre la tasa de victorias en BO3 y la diferencia de Elo
(400 · log₁₀(p/(1−p))): 52,5 % ≈ +17, 55 % ≈ +35, 60 % ≈ +70, 65 % ≈ +108. Una BO3 amplifica
la ventaja por partida: un 52 % por juego se convierte en ~53 % por serie.

Con este criterio, la escalera de heurísticos medida en la exploración (+2,2 y +2,8 puntos)
queda en **superioridad estadística con ventaja pequeña**.

**No inferioridad / equivalencia (TOST).** Para afirmar "X no es peor que B por más de δ"
(p. ej. δ = 2 puntos), se usan dos pruebas unilaterales: el IC 90 % debe quedar por encima
de 50 % − δ (no inferioridad), o entre 50 % ± δ (equivalencia). Es útil cuando un agente RL
empata con un heurístico.

## 3c. Agentes con aprendizaje (DDQN, PPO, MCTS, QD)

Los agentes entrenados tienen fuentes de variación que los heurísticos no tienen:

1. **Varias semillas de entrenamiento** (3–5 entrenamientos independientes). La unidad de
   la afirmación es el **método**, no un agente entrenado: se reporta la media entre
   semillas de entrenamiento con su IC entre semillas, además del IC por partidas.
2. **Checkpoint: el último como resultado principal** (decisión del usuario, 17-11-2026). Se
   reporta el checkpoint final de cada semilla (`final.pt`); el mejor según la validación
   reservada (`best.pt`, subgrupo `val` de `train`, no usado para entrenar, §2b) se reporta como
   resultado secundario. Ninguno se elige con los bloques de confirmación (C1/C2) ni con los
   equipos de `eval`. Motivo: con 30 equipos y 50 partidas por rival, `val` no distingue
   checkpoints cercanos (± 7 puntos por celda); en DDQN con regularización eligió el checkpoint
   de 750k, ~8 puntos peor contra `eval` que el final (decimocuarta cola). Usar el final además
   evita que la selección dependa de una medida ruidosa.
3. **Evaluación fuera de distribución.** Además del rival con el que entrenó, se evalúa
   contra rivales y equipos no vistos, para descartar que solo explote a su rival de
   entrenamiento. Los equipos no vistos son el grupo `eval` (§2b); la diferencia entre
   `train` y `eval` mide la memorización.
4. **Preview frente a combate.** Los pipelines RL usan su propio preview (p. ej. E = preview
   PPO + DDQN). La ventaja se descompone con el diseño factorial de `--preview-a/b`, como se
   hizo con expectimax.
5. **Información simétrica.** Los rivales heurísticos del entrenamiento y de la evaluación
   van validados (`rl_env_spec` v1.19 y `run_robust_e2e` por defecto).
6. **Rivales variados en el entrenamiento, deterministas en la evaluación.** En el
   entrenamiento, joint y expectimax sortean entre casi-empates (`rl_env_spec` v1.21, costo
   medido ~0); la evaluación usa las versiones deterministas congeladas
   (`docs/diversidad_baselines.md`).

## 4. Hipótesis pre-registradas (fijadas el 15-11-2026, antes de medir)

**Versiones congeladas (15-11-2026):** greedy_solo y greedy_joint v1.8 (opción C por defecto) y expectimax v1.9 (cambios voluntarios al 25 %, mundos bayesianos, modo `none`).

**Versión congelada de expectimax para la Fase 3:** v1.8 + los cambios que pasen la
exploración (cambios voluntarios al 25 % y lo que salga de los bloques 1–3). Se congela como
**v1.9 por defecto** en un commit antes de la confirmación.

**Familia principal** (escalera; Holm con m = 3):

| Id | Hipótesis | Comparación | Bloques |
|---|---|---|---|
| H1 | expectimax v1.9 > greedy_joint | A = expectimax, B = greedy_joint | C1 + C2 |
| H2 | greedy_joint > greedy_solo | A = greedy_joint, B = greedy_solo | C1 |
| H3 | expectimax v1.9 > greedy_solo | A = expectimax, B = greedy_solo | C1 |

**Hipótesis secundarias** (no entran en la familia; se reportan con su p sin ajustar y se
etiquetan como secundarias):

| Id | Hipótesis | Prueba |
|---|---|---|
| S1 | v1.9 mejora a v1.8 contra joint (efecto de la Fase 2) | McNemar en C1 |
| S2 | el oráculo de SP no mejora a v1.9 (valor de la información) | McNemar en C1 |
| S3 | v1.9 > random (control de cordura) | binomial en C1 |

### 4.1 Hipótesis de MCTS+PUCT v3 (agente G), fijadas el 20-11-2026 antes de medir

**Motivo.** En exploración (semillas 9101–9114, 4200 BO3), G v3.0 (modelo S3, fase 3a)
ganó 57,2 % contra greedy_joint, frente a 37,1 % de v2 en las mismas semillas
(`mcts_puct_diagnostico.md` §6). Decisión del usuario: confirmar antes de seguir con 3b.

**Versión congelada:** G v3.1 por defecto (código del commit `bb9ef00`: combate idéntico a
v3.0 / `6f85aa9`, más el preview greedy por defecto; 200 sims, `MCTS_PUCT_VERSION=3`,
`MCTS_SEED=0`). Rivales: solo los **baselines** (decisión del usuario: ningún agente RL),
random, greedy_solo y greedy_joint v1.8 y expectimax v1.9, los congelados de §4. La cola
aborta si el código de `mcts_puct`, `greedy_joint`, `greedy_solo` o `expectimax_bayesian`
cambió desde `bb9ef00`.

**Bloques nuevos:** C3 = 9401–9417 y C4 = 9501–9517 (no usados antes por ningún agente).

**Preview:** G juega con el preview greedy (tipado + BST), el mismo que solo, joint y
expectimax, para que la comparación sea de combate como en H1–H3. Desde v3.1 es el preview
por defecto de G (decisión del usuario, 20-11-2026: `team_preview_nash` nunca se entrenó;
no se usa el preview PPO para no mezclar componentes RL).

**Familia de G** (Holm con m = 3; binomial exacta + IC por *cluster bootstrap*; regla de
la §3, consistencia en C3 y C4):

| Id | Hipótesis | Comparación | Bloques |
|---|---|---|---|
| G1 | G v3.1 > greedy_joint | A = mcts_puct, B = greedy_joint | C3 + C4 |
| G2 | G v3.1 > expectimax v1.9 | A = mcts_puct, B = expectimax_bayesian | C3 + C4 |
| G3 | G v3.1 > greedy_solo | A = mcts_puct, B = greedy_solo | C3 + C4 |

Nivel práctico (§3b): además, límite inferior del IC 95 % ≥ 55 %.

**Control de cordura (fuera de Holm):** G4 = G v3.1 > random, binomial en C3 (como S3).

~~**Secundaria GS1**~~ (pipeline G con preview Nash contra joint en C3): **eliminada el
20-11-2026, antes de medir nada en C3/C4.** No existe un checkpoint entrenado de
`team_preview_nash` (solo el de un smoke de tests: 1 actualización, etiquetas *mock*), y el
clon de medición ni siquiera lo tiene, así que G caía al orden fijo `/team 1234`; GS1 habría
medido ese orden, no un preview Nash.

### 4.2 Hipótesis de MCTS+PUCT v4 (agente G, fase 3b), fijadas el 20-11-2026 antes de medir

**Motivo.** En exploración (9101–9117, 5100 BO3) v4 ganó 60,3 % contra joint frente a 57,5 % de
v3.1 en las mismas series (McNemar 745 frente a 606, p = 0,0002; `mcts_puct_diagnostico.md`
§6.3). Decisión del usuario: confirmar antes de pasar v4 a ser el valor por defecto.

**Versión congelada:** código del commit `0df75cb` (v4 = `MCTS_PUCT_VERSION=4`; v3.1 =
`MCTS_PUCT_VERSION=3`; 200 sims, `MCTS_SEED=0`). Solo **baselines** como rivales: random,
greedy_solo, greedy_joint v1.8, expectimax v1.9. La cola aborta si cambió el código de
`mcts_puct`, `team_preview_nash`, `frozen_preview` o de los baselines desde `0df75cb`.

**Preview (igual para v4 y v3.1):** lo decide de forma automática la regla del diagnóstico §7
sobre el resultado de la cola del preview Nash (`nash_decision`): si se adopta una semilla del
preview Nash, su `final.pt`; si no, el preview greedy. Se registra cuál se usó.

**Bloques nuevos:** C5 = 9601–9617 y C6 = 9701–9717 (no usados antes).

**Familia de v4** (Holm con m = 4; regla de la §3, consistencia en C5 y C6):

| Id | Hipótesis | Prueba | Bloques |
|---|---|---|---|
| V1 | v4 > greedy_joint | binomial + IC cluster | C5 + C6 |
| V2 | v4 > expectimax v1.9 | binomial + IC cluster | C5 + C6 |
| V3 | v4 > greedy_solo | binomial + IC cluster | C5 + C6 |
| V4 | v4 > v3.1 (ambos contra greedy_joint, mismas series) | McNemar exacta | C5 + C6 |

Nivel práctico (§3b) para V1–V3. **Control (fuera de Holm):** V5 = v4 > random en C5.
**Cambio de valor por defecto:** v4 pasa a ser el default de G solo si V4 se confirma (y
V1–V3 se mantienen).

### 4.3 Hipótesis de MCTS+PUCT v5 (agente G, fase 3c), fijadas el 21-11-2026 antes de medir

**Motivo.** En exploración (9101–9117, 5100 BO3) v5 ganó 64,2 % contra joint frente a 60,3 % de
v4 en las mismas series (McNemar 737 frente a 533, p = 10⁻⁸; `mcts_puct_diagnostico.md` §6.5).
v6 (terreno) no mejoró a v5 (§6.6), así que se confirma v5. Orden acordado con el usuario.

**Versión congelada:** código del commit `cce1356` (v5 = `MCTS_PUCT_VERSION=5`; v4 =
`MCTS_PUCT_VERSION=4`; 200 sims, `MCTS_SEED=0`; preview greedy). Solo **baselines** como rivales:
random, greedy_solo, greedy_joint v1.8, expectimax v1.9. La cola aborta si cambió el código de
`mcts_puct` o de los baselines desde `cce1356`.

**Bloques nuevos:** C7 = 9801–9817 y C8 = 9901–9917 (no usados antes).

**Familia de v5** (Holm con m = 4; regla de la §3, consistencia en C7 y C8):

| Id | Hipótesis | Prueba | Bloques |
|---|---|---|---|
| W1 | v5 > greedy_joint | binomial + IC cluster | C7 + C8 |
| W2 | v5 > expectimax v1.9 | binomial + IC cluster | C7 + C8 |
| W3 | v5 > greedy_solo | binomial + IC cluster | C7 + C8 |
| W4 | v5 > v4 (ambos contra greedy_joint, mismas series) | McNemar exacta | C7 + C8 |

Nivel práctico (§3b) para W1–W3. **Control (fuera de Holm):** W5 = v5 > random en C7.
**Cambio de valor por defecto:** v5 pasa a ser el default de G solo si W4 se confirma (y
W1–W3 se mantienen).

### 4.4 Preview por búsqueda para G v5, fijado el 21-11-2026 antes de medir

**Motivo.** v5 quedó confirmada (§5.4). El preview greedy no elige leads; el preview por
búsqueda (`MCTS_PREVIEW=search`, `mcts_puct_spec.md` §4.6) simula los primeros 3 turnos de
cada formación. Detalle también en `mcts_puct_diagnostico.md` §8.

**Versión congelada:** commit `3269711` (G v5, 200 sims, `MCTS_SEED=0`; preview por búsqueda
con memo por proceso, `MCTS_PREVIEW_DEADLINE=90` bajo carga de 28 procesos). Solo **baselines**
como rivales. La cola aborta si cambia el código de `mcts_puct` o de los baselines.

**Exploración** (9101–9117 × 300 BO3, contra greedy_joint, mismas series):

| Config | Preview |
|---|---|
| S0 | greedy (`--preview-a greedy`, el actual) |
| S1 | búsqueda, decisión `mean` |
| S2 | búsqueda, decisión `maximin` |

Una variante es **elegible** si tiene 0 errores de serie y fallbacks del preview (deadline o
fallo → greedy) en ≤ 5 % de las series. Se elige la elegible con mayor diferencia McNemar
frente a S0 y pasa a confirmación **solo si** la diferencia es > 0 y p < 0,05. Si no, G se
queda con el preview greedy, se documenta y la cola termina.

**Confirmación** (bloques nuevos C9 = 10001–10017 y C10 = 10101–10117; variante elegida):

| Id | Hipótesis | Prueba |
|---|---|---|
| X1 | preview por búsqueda > greedy, ambos con G v5 contra greedy_joint, mismas series | McNemar exacta, C9 + C10 |
| X2 | preview por búsqueda > greedy, ambos con G v5 contra expectimax v1.9, mismas series | McNemar exacta, C9 + C10 |

Holm con m = 2 y consistencia de signo en C9 y C10. **Cambio de valor por defecto:** el
preview por búsqueda pasa a ser el de G solo si X1 se confirma y X2 no es significativamente
negativa (p Holm < 0,05 con diferencia < 0). Se reportan además las tasas binomiales de cada
brazo y los fallbacks del preview. Cola: `scripts/server/mcts_g_search_preview.sh`.

### 4.5 Fase 3e (objetos) para G, fijado el 22-11-2026 antes de medir

Candidato: **G v7** = S3 fase 3e (3c + objetos con efecto dinámico; diagnóstico §10,
`MCTS_PUCT_VERSION=7`), frente al default **v5.2** (combate 3c, preview por búsqueda `mean`, SP
del rival por prior meta). Ambos con el preview y el `sp_info` por defecto del código congelado;
la fase de S3 del preview sigue a la versión (3c en v5.2, 3e en v7). Cola
`scripts/server/mcts_g_v7.sh`; código congelado en el commit del pre-registro.

- **Exploración** (9101–9117 × 300, contra greedy_joint, mismas series): E0 = v5.2, E1 = v7. Pasa a
  confirmación si E1 tiene 0 errores de serie, fallbacks del preview ≤ 5 % de las series y McNemar
  E1 frente a E0 con diferencia > 0 y p < 0,05. Si no, G se queda en v5.2.
- **Confirmación** (bloques nuevos C11 = 10201–10217 y C12 = 10301–10317, × 300 BO3):
  Z1 v7 > greedy_joint, Z2 v7 > expectimax v1.9, Z3 v7 > greedy_solo (binomial, IC bootstrap por
  semilla), Z4 v7 > v5.2 (McNemar, ambos contra joint, mismas series). Holm m = 4.
- **Consecuencia:** si Z4 se confirma (p Holm < 0,05) y Z1–Z3 mantienen superioridad, v7 pasa a
  ser el default de G. Se reportan por bloque (C11 / C12), el tiempo por semilla y las anomalías.

### 4.6 Agente H 2.0, fijado el 22-11-2026 antes de medir

Candidato: **H 2.0** (spec de H v2.0 §4b): SM-MCTS/Nash open-loop con el modelo S3 fase 3c de G,
preview por búsqueda de G y SP por prior meta, 200 sims. Base: **H 1.7** (SM-MCTS B1 con S2, 50 sims)
con el mismo preview y SP. Solo baselines; G 5.2 entra como referencia contra el mismo rival (H no
juega contra G). Cola `scripts/server/mcts_h_v2.sh`; código congelado en el commit del pre-registro.

- **Exploración** (9101–9117 × 300, contra greedy_joint, mismas series): N1 = H 1.7, N2 = H 2.0. Pasa a
  confirmación si N2 tiene 0 errores de serie, fallbacks del preview ≤ 5 % y McNemar N2 frente a N1
  con diferencia > 0 y p < 0,05. Descriptivo: N2 frente a G 5.2 (E0 de la cola 3e, mismas series).
- **Confirmación** (bloques nuevos C13 = 10401–10417 y C14 = 10501–10517, × 300 BO3): W1 H 2.0 >
  greedy_joint, W2 H 2.0 > expectimax v1.9, W3 H 2.0 > greedy_solo (binomial, IC bootstrap por
  semilla); W4 H 2.0 frente a G 5.2 (McNemar **bilateral**, ambos contra joint, mismas series; G 5.2 se
  vuelve a medir en C13/C14). Holm m = 4.
- **Consecuencia:** si W1–W3 se confirman, H 2.0 es el H de la Conclusión. W4 responde la pregunta de
  la tesis "¿el backup de Nash mejora al open-loop con media?" en cualquier dirección; si no se
  rechaza, se reporta como "sin diferencia detectable" con su IC. Se reportan por bloque, el tiempo
  por semilla y las anomalías.
- **Desviación (22-11-2026, 20:45, decidida por el autor):** N1 (H 1.7) se cortó tras 4 de 17 semillas
  (130 / 1200 = 10,8 %, ~860 s/semilla y subiendo, 5431 fallbacks del adaptador por órdenes ilegales de
  la búsqueda v1) frente a N2 (H 2.0) 62,1 % en las 17. La regla de paso se aplica sobre las series
  emparejadas de esas 4 semillas (9101–9104). No afecta a la confirmación (W1–W4), que se mide completa.

### 4.7 Agente H 2.1, fijado el 23-11-2026 antes de medir

Candidatos (spec de H §4c, tras el diagnóstico del paso 0 en §4b): H1 matriz chica (8/6/4), H2 decisión
por la fila más visitada, H3 = H1 + H2, H4 RM+ con arranque en caliente y 350 sims (≈ tiempo de H 2.0).
Base: **H 2.0** (confirmado en §5.7). Solo baselines; G 5.2 como referencia descriptiva contra el mismo
rival. Cola `scripts/server/mcts_h_v21.sh`; código congelado en el commit del pre-registro.

- **Exploración** (9101–9117 × 300, contra greedy_joint, mismas series): H0 = H 2.0 se toma de N2 de
  §4.6 (mismo código por defecto, verificado con test de regresión); H1–H4 se miden. **Regla:** entre los
  brazos con 0 errores de serie, fallbacks del preview ≤ 5 % y McNemar frente a H0 con diferencia > 0 y
  p < 0,05, gana el de mayor diferencia (empate: menor tiempo por semilla). Si ninguno pasa, H se queda en
  2.0 y no hay confirmación. Exploratorio: sin corrección por los cuatro brazos; la confirmación lo cubre.
- **Confirmación** (bloques nuevos C15 = 10601–10617 y C16 = 10701–10717, × 300 BO3) del brazo ganador
  (H 2.1): V1 H 2.1 > greedy_joint, V2 H 2.1 > expectimax v1.9, V3 H 2.1 > greedy_solo (binomial, IC
  bootstrap por semilla); V4 H 2.1 > H 2.0 (McNemar, contra joint, mismas series; H 2.0 se vuelve a medir
  en C15/C16; exige diferencia > 0). Holm m = 4. Descriptivo: H 2.1 frente a G 5.2 (McNemar, contra joint).
- **Consecuencia:** si V1–V4 se confirman, H 2.1 pasa a ser el default del player y el H de la
  Conclusión. Si V4 no se confirma, H se queda en 2.0 (como G en §5.6). Se reportan por bloque, el tiempo
  por semilla y las anomalías.

### 4.8 Agente H 2.2, exploración fijada el 24-11-2026 antes de medir

Candidatos (spec de H §4d): B1 matriz 6/4/3, B2 H3 + RM+ con 200 sims, B3 backup mixto
(½·valor de Nash + ½·media del nodo), todos sobre **H3** (matriz 8/6/4 + decisión por visitas). Se fija
mientras la confirmación de H 2.1 (§4.7) aún mide, con la autorización del usuario; si H3 no se
confirmara, la exploración queda solo como descriptiva. Solo baselines. Cola
`scripts/server/mcts_h_v22.sh` (espera al paso A; reglas en `scripts/server/h22_rules.py`); código
congelado en el commit del pre-registro.

- **Exploración** (9101–9117 × 300, contra greedy_joint, mismas series): R = H3 se toma de la exploración
  de §4.7 (mismo código, verificado con test de regresión); B1–B3 se miden.
  - **Superioridad (B1, B3):** 0 errores de serie, fallbacks del preview ≤ 5 % y McNemar frente a R con
    diferencia > 0 y p < 0,05; gana la mayor diferencia (empate: menor tiempo por semilla).
  - **No inferioridad (B2):** 0 errores, fallbacks ≤ 5 %, cota inferior unilateral 95 % de la diferencia
    pareada frente a R > −1,5 pts (aproximación normal sobre las series emparejadas) y tiempo por semilla
    ≤ 85 % del de R.
  - Si nada pasa, H 2.2 = H 2.1 y no hay confirmación. Exploratorio: sin corrección por los tres brazos.
- **Confirmación:** no se encola con esta exploración. Si algo pasa, se pre-registra aparte (bloques nuevos
  desde 10801, contra joint, expectimax y solo, más la comparación pareada frente a H 2.1) y se encola con
  la aprobación del usuario.

### 4.9 Confirmación de H 2.2 = B2, fijada el 25-11-2026 antes de medir

Candidato (spec de H §4e): **B2 = H 2.1 + RM+ con arranque en caliente y 200 sims**. En la exploración
(§4.8) pasó la no inferioridad frente a H3: −0,04 pts, cota inferior 95 % −1,09, con el 57 % del tiempo.
Base: **H 2.1** (confirmada en §5.8). Solo baselines; G 5.2 como referencia descriptiva. Cola
`scripts/server/mcts_h_v22c.sh`, estadística en `scripts/server/h22c_stats.py`; código congelado en el
commit del pre-registro.

- **Bloques nuevos:** C17 = 10801–10817 y C18 = 10901–10917, × 300 BO3. Brazos: B2 contra joint,
  expectimax y solo; H 2.1 contra joint (pareja de U4; se mide en la misma cola, no se reutiliza); G 5.2
  contra joint (descriptivo, mismo coste que B2).
- **U1–U3:** B2 > greedy_joint, > expectimax v1.9, > greedy_solo (binomial, IC bootstrap por clúster).
- **U4 (no inferioridad):** B2 frente a H 2.1 contra joint, McNemar sobre las mismas series. H0: la
  diferencia es ≤ −1,5 pts; p unilateral por aproximación normal de la diferencia pareada. Se reporta la
  cota inferior unilateral 95 %, que debe quedar por encima de −1,5 pts.
- **Holm m = 4** sobre U1–U4. **Condición de tiempo:** s/semilla de B2 contra joint ≤ 85 % del de
  H 2.1 en la misma cola.
- **Descriptivo:** B2 frente a G 5.2 contra joint (McNemar), la comparación a igual coste.
- **Consecuencia:** si U1–U4 se rechazan y se cumple el tiempo, B2 pasa a ser el default del player como
  **H 2.2** y el H de la Conclusión. Si no, H se queda en 2.1. El margen −1,5 pts es el de la
  exploración, fijado antes de ver sus datos; equivale a un tercio de la ganancia de H 2.1 sobre H 2.0.

### 4.10 Hipótesis a priori de la familia QD 2.0 (I, J, K), fijada el 26-11-2026 antes de medir

Se fija antes de que existan resultados: la semilla de PPO v2 todavía se está entrenando y las colas
`qd_i2` y `qd_jk2` aún no arrancan. Es una **expectativa del investigador**, no una hipótesis
confirmatoria. No cambia ninguna prueba. Sirve para que la Conclusión diga honestamente si los resultados
coincidieron con lo esperado o sorprendieron. Las confirmaciones de I, J y K se pre-registran aparte,
después de sus exploraciones.

**Referencias.** PPO v2 de arranque es la semilla elegida por `val`. El **control** es PPO v2 + 1M pasos
con el mismo preview, mosaico y equipo; es la comparación justa a igual presupuesto. Se mide la tasa de
victorias contra las 3 heurísticas (greedy_solo, greedy_joint, expectimax) en el split eval.

| Agente | vs PPO v2 de arranque | vs control | P(supera al control), subjetiva |
|---|---|---|---|
| I 2.0 (QD-PPO) | mejor, por el entrenamiento extra | empate (±2 pts) | ~30 % |
| J 2.0 (PGA-ME) | parecido o algo peor | peor | ~10 % |
| K 2.0 (PPGA) | parecido o algo mejor | algo peor | ~15 % |

**Ranking esperado en rendimiento contra baselines: I > K > J.** En calidad-diversidad (QD-score,
cobertura) se espera **K ≥ I > J**.

**Razones:**
1. **Objetivo distinto.** QD reparte el presupuesto entre celdas. El control lo dedica entero a ganar
   contra el mismo mosaico. A igual presupuesto, la literatura QD rara vez supera a un optimizador puro en
   rendimiento; gana en QD-score y cobertura.
2. **I.** Cada hijo recibe 2 actualizaciones de PPO desde una élite, lo que lo acerca a un
   *population-based training*. La selección pareada y la reevaluación del top-10 en `val` evitan quedarse
   con un agente que solo tuvo suerte en pocas partidas, lo que podría dar una ventaja pequeña. Pero el
   presupuesto se reparte entre hijos y evaluaciones.
3. **J.** Depende de un crítico Q sobre 1600 acciones conjuntas, en un juego estocástico con información
   parcial, entrenado con ~1M de transiciones. Un crítico mal calibrado desvía el gradiente de política, y
   las mutaciones Iso+LineDD sobre redes grandes suelen dañarlas. Se espera que su mejor élite quede cerca
   del arranque.
4. **K.** Es el método QD más fuerte de los tres en la literatura (rendimiento cercano a PPO en Brax). Pero
   aquí corre con N1 = N2 = 3 en lugar de 10, y su avance optimiza una recompensa combinada con los BD
   según xNES, no solo ganar. Se espera una mejora pequeña sobre el arranque y quedar por debajo del
   control. Es el mejor candidato a QD-score porque su archivo suave y xNES están diseñados para cubrir el
   mapa de comportamientos.
5. **Ruido.** Con 200 partidas por rival en la exploración solo se distinguen diferencias de ~3–4 pts.
   Una diferencia de 1–2 pts frente al control necesita la confirmación pre-registrada.

**Escenario a favor de QD.** Si PPO v2 se estanca en un estilo único y algún rival, en particular
expectimax, lo castiga, una élite con otro estilo podría rendir más contra ese rival. Por eso los
resultados se leen **por rival**, no solo como el promedio de las 3 heurísticas.

**Resultado de la exploración (26-11-2026, qd_ppo_spec §I 2.0):** contra eval, control 81,0 %, I 80,8 %, K 78,3 % y J 81,8 %. I ≈ control y K algo peor coinciden con lo esperado; J por encima del control no, aunque todo cae dentro del ruido (± 4,5 pts por diferencia). En QD-score salió K > J > I (se esperaba K ≥ I > J).

### 4.11 F1 de la familia QD 2.0: despliegue y confirmación, fijada el 26-11-2026 antes de medir

Decisión del usuario: primera fase de la propuesta FODA, medir bien antes de cualquier mejora. Parte de la
exploración (§4.10, qd_ppo_spec §I 2.0): ningún QD se distinguió del control, y el despliegue por `val`
con 300 partidas inflaba al elegido. Cola `scripts/server/qd_f1.sh`, código en
`showdown/rl/qd_ppo/confirm_f1.py`, congelado en el commit de este pre-registro.

- **1a. Despliegue (selección, no prueba).** Las 10 élites con mejor estimación de cada archivo (I, J, K)
  juegan los mismos **1000 enfrentamientos `val`** (334 por heurístico, bloque de semillas 30001). Se
  despliega la de más victorias (desempate: retorno medio). Esto reemplaza la reevaluación de 300
  partidas. `eval` no interviene.
- **1b. Partidas de la confirmación.** I, J y K desplegados, el **control** (PPO v2 s1 + 1M,
  `qd_i2/control/final.pt`) y **PPO v2 s1** (arranque, solo descriptivo) juegan los mismos **4000
  enfrentamientos `eval` por heurístico** (greedy_solo, greedy_joint, expectimax; 12 000 por agente;
  bloque de semillas 40001, nuevo). Un enfrentamiento fija el rival y los equipos de los dos lados; el azar
  del simulador es propio de cada partida. Las partidas caídas se excluyen del par. El instrumento es el
  entorno vectorizado de los entrenadores QD (`play_matchups`), con el preview v2.1b de PPO v2 y el equipo
  fijo, en modo determinista. No es `policy_diag`, así que las cifras absolutas pueden diferir algo de la
  exploración; las pruebas son internas a esta cola.
- **N_I, N_J, N_K (no inferioridad):** agente frente al control sobre los 12 000 pares, diferencia
  pareada de victorias. H0: d ≤ −1,5 pts; p unilateral por aproximación normal (equivale a McNemar con n
  grande). Se reporta la cota inferior unilateral 95 %. El margen es el de H 2.2 (decisión del usuario).
- **S_J (superioridad):** J > control solo contra expectimax (4000 pares), H0: d ≤ 0. Prueba el indicio
  de la exploración (+5,5 pts, 77,5 frente a 72,0).
- **Holm m = 4** sobre N_I, N_J, N_K y S_J, α = 0,05.
- **Potencia (planificación):** con ~30 % de pares discordantes, el error estándar de d es ≈ 0,5 pts con
  12 000 pares. Si la diferencia real es 0, la probabilidad de rechazar N con el umbral más estricto de
  Holm (0,0125) es ≈ 0,8.
- **Descriptivo:** tasas por rival con IC de Wilson, diferencias pareadas por rival frente al control y
  frente al arranque, caídas. La diversidad (cobertura y QD-score de §4.10) se reporta como resultado
  descriptivo de los archivos, sin prueba (opción (c) de la propuesta).
- **Consecuencia:** cada N rechazada permite afirmar que ese QD "rinde al menos como PPO con el mismo
  presupuesto, con un margen de 1,5 pts, y aporta diversidad". Si S_J se rechaza, J castiga mejor a
  expectimax que PPO puro, que es lo que la Fase 2 (selector de élite por rival) quiere explotar. Una N no
  rechazada se reporta tal cual, sin reformular la prueba.

### 4.12 F2 de la familia QD 2.0: selector de élite por rival (exploración), fijada el 26-11-2026 antes de medir

Decisión del usuario: implementar F2–F4 y encolarlas detrás de F1, en una cadena: `qd_f2.sh` → `qd_f3.sh`
→ `qd_f4.sh`, un método a la vez. Código en `showdown/rl/qd_ppo/selector_f2.py` y `team_roles.py`,
congelado en el commit de este pre-registro. Las tres fases son **exploraciones**: no tienen pruebas
confirmatorias. Si alguna da un efecto prometedor, su confirmación se pre-registra aparte.

- **Idea.** El repertorio de Cully et al. (2015) aplicado a combate: el preview muestra el equipo rival,
  y entre élites de estilos distintos se elige la que mejor le va. El selector solo ve el equipo rival
  (especies y conteos de roles a partir de los sets); no ve el algoritmo del rival.
- **Repertorio.** Las 10 élites con más victorias en el despliegue de F1 (`deploy.json`, 1000 partidas
  `val`), de cualquiera de los tres archivos.
- **Datos.** Cada élite juega los mismos 1000 enfrentamientos `fit` por heurístico (bloque 50001), así
  que cualquier elección tiene su resultado observado: es un bandit con información completa.
- **Modelo.** Por élite, una regresión logística con L2. λ se elige por validación cruzada agrupada por
  equipo rival (5 pliegues en `fit`), según las victorias de la élite elegida.
- **Prueba.** En `eval` (bloque 60001, 1000 enfrentamientos por heurístico) juegan las 10 élites, el
  control y PPO v2 s1. El resultado del selector en cada enfrentamiento es el de la élite que eligió. No
  hay sesgo de selección, porque la elección usa solo el equipo rival.
- **Comparación primaria (descriptiva):** selector − control, pareada, con IC 95 % y p unilateral.
  **Secundarias:** selector − mejor élite única (elegida en `fit`), por rival, y el oráculo por equipo,
  que es optimista porque elige con los resultados de `eval`. También se reporta qué élites se eligieron.
- **Expectativa a priori:** ganancia pequeña o nula (0 a +2 pts). Los equipos de `eval` son distintos de
  los de `fit` (separación por clones), y con ~200 equipos de entrenamiento generalizar por especie es
  difícil. Un oráculo muy por encima del selector indicaría que la diversidad sí sirve, pero que el
  contexto no alcanza para elegir.

### 4.13 F3 de la familia QD 2.0: réplica y K con N = 10, fijada el 26-11-2026 antes de medir

- **3a. Réplica desde otra semilla.** PPO v2 **s4** es la segunda mejor en `val` (88,3 %); la regla se
  fija ahora, sin mirar `eval`. Se entrenan desde s4 el control, J 2.0 y K 2.0, con la misma receta y 1M
  pasos. I no se replica: es el más caro y en la exploración quedó igual al control.
- **3b. K 2.0 con N1 = N2 = 10** (las iteraciones del paper) desde s1, con el mismo presupuesto de 1M
  pasos.
- **Despliegue** como en F1: top-10 por archivo, 1000 partidas `val`, bloque 30002.
- **Partidas.** J4, K4, control4, PPO v2 s4, K10, K1 (el desplegado de F1) y el control de s1 juegan los
  mismos 2000 enfrentamientos `eval` por heurístico (bloque 70001).
- **Lectura.** F3a usa las mismas pruebas de F1 sobre s4 (N_J4 y N_K4 frente a control4, S_J4 contra
  expectimax, Holm m = 3), pero como réplica: confirma la dirección y no suma afirmaciones nuevas a la
  Conclusión. F3b compara K10 y K1 frente al control de s1 (no inferioridad, descriptiva), y también
  cobertura y QD-score.
- **Expectativa:** el patrón de F1 se repite (QD ≈ control). K10 queda igual o algo mejor que K1.

### 4.14 F4 de la familia QD 2.0: preview por roles y archivo como pool de rivales, fijada el 26-11-2026 antes de medir

- **4a. Preview QD-PGA v1.7.** Usa descriptores por roles para el equipo fijo (team_preview_qd_pga_spec
  1.7): b1 = leads de soporte / 2 y b2 = físicos entre los 4 que se llevan / 4, calculados con los sets
  reales. Piloto = el control; 64 iteraciones externas; despliegue por reevaluación del top-10. El
  control juega con este preview los mismos enfrentamientos `eval` de F1 (bloque 40001, 4000 por
  heurístico) y se parea con el control de F1, que usa el preview v2.1b.
  Comparación descriptiva: preview por roles − v2.1b, con el mismo combate.
- **4b. El archivo como pool de rivales.** PPO v2 s1 + 1M pasos con el mosaico `pool`: random 10 %,
  greedy_solo 20 %, greedy_joint 25 %, expectimax 25 % y 20 % contra las 5 mejores élites de K en espejo
  (`ppo_v1` con `PPO_FOE_CHECKPOINTS`). Juega los mismos enfrentamientos `eval` de F1 y se parea con el
  control. Comparación descriptiva: pool − control.
- **Expectativa:** 4a ≈ v2.1b, porque el preview pesa poco con el equipo fijo y el v2.1b ya está
  entrenado. 4b ≈ control contra las heurísticas, aunque podría ganar robustez frente a estilos variados.

### 4.15 F2b: selector entrenado con equipos no vistos, fijada el 26-11-2026 antes de medir

Decisión del usuario tras F2 (§5.11). Es una exploración y es la corrección de la falla de diseño de F2:
los datos del selector venían de `fit`, equipos memorizados en los que todas las élites ganaban 95–97 %.

- **Datos del selector:** el mismo repertorio de F2 (10 élites) juega 2000 enfrentamientos `val` por
  heurístico (bloque 50002, 30 equipos rivales). Ningún agente se entrenó con esos equipos. El
  repertorio se eligió en `val` (despliegue de F1), pero `eval` sigue intacto.
- **Prueba:** la parte `eval` de F2 (mismas 3000 partidas, mismo control, mismo arranque). Así la
  diferencia entre F2 y F2b se debe solo a los datos del selector.
- **Modelo y comparaciones:** como en §4.12. Primaria: selector − control. Secundarias: selector − mejor
  élite única y selector F2b − selector F2.
- **Expectativa:** mejor que F2, pero difícilmente por encima del control. Con 30 equipos rivales la
  generalización es limitada.
- **Cola:** `scripts/server/qd_f2b.sh`, después de F4 (un método a la vez).

### 4.16 PPO v3 / DDQN v2: memoria de serie BO3 y máscara del Protect consecutivo, fijada el 27-11-2026 antes de medir

**Origen.** Las series de la web contra personas (`docs/online_web_partidas.md`): PPO v2 perdió 0–2 contra adojs
(lluvia + Trick Room) y contra Sam smithy (sol + Tailwind). Patrones: preview casi fijo, Protect consecutivo con
`protect_counter` ya en la observación y ninguna adaptación entre partidas. Idea del usuario: en un BO3 los dos
repiten equipo, así que lo que el rival hizo en la partida 1 sirve para la 2 y la 3, y el agente puede recordarlo
exacto. Por juego limpio, **PPO y DDQN reciben los mismos cambios**: PPO v3 (ppo_spec 1.18) y DDQN v2 (ddqn_spec
1.26), rl_env_spec v1.35. El código está implementado y probado; **nada está encolado**.

**M1 (descriptiva, ya medida, `scripts/analysis/preview_distribution.py`).** Preview v2.1b (`preview_v21b_s0`),
sorteo T = 1, hoja abierta del rival:

| Grupo | H / ln 90 | Formaciones efectivas | I(rival; formación) / ln 90 | Formaciones argmax distintas | Traer Raichu / Arcanine-H |
|---|---|---|---|---|---|
| `train` (200) | 0,07 | 1,5 | 0,46 | 16 | 0,43 / 0,92 |
| `val` (30) | 0,17 | 2,4 | 0,32 | 9 | 0,39 / 0,93 |
| `eval` (100) | 0,16 | 2,6 | 0,40 | 16 | 0,50 / 0,95 |

Por rival el preview está casi colapsado (el sorteo T = 1 apenas añade variedad), pero sí reacciona al equipo rival
(información mutua 32–46 % del máximo). Hay un sesgo fuerte hacia Arcanine-Hisui (92–95 %). Con el rival
condicionado a 4 Pokémon (los otros 2 como desconocidos), los dos equipos humanos convergen a la misma formación
(Gholdengo, Staraptor, Rillaboom, Arcanine): una entrada nunca vista empuja al preview a una formación por defecto.

**P1. Máscara del Protect consecutivo (sin reentrenar; exploración con regla).** PPO v2 (s0–s4) y DDQN v1
(s0–s4) con y sin la máscara (`RL_MASK_PROTECT_STREAK`), `policy_diag` sobre `eval`, 200 partidas por heurístico
(joint, solo, expectimax; random de control), rivales deterministas, mismas semillas en los dos brazos (pareado).
Prueba: no inferioridad con margen −1,5 pts (McNemar), por familia. Se reporta además cuántas decisiones cambió la
máscara. **Expectativa:** diferencia ≈ 0 (contra los heurísticos la situación es rara; la ganancia esperada es
contra personas). **Regla:** si es no inferior, la máscara se activa en la web para las versiones actuales y entra
en PPO v3 / DDQN v2; si no, se revisa antes de entrenar.

**D1/D2. Diagnósticos por arquetipo (descriptivos, añadidos el 27-11-2026 antes de medir, decisión del usuario).**
Corrección previa: la observación sí tiene el orden de velocidad efectivo y los arquetipos de las personas (lluvia,
sol, Trick Room, Tailwind, Defiant/Competitive) están entre los equipos de entrenamiento (`train`: TR 24 %, Tailwind
68 %, lluvia 17 %, sol 12 %, Defiant/Competitive 38 %). Hipótesis: los heurísticos casi nunca ejecutan esos planes y
por eso el agente no aprende a responder. Desde las evaluaciones sin máscara de P1 (con `--context`),
`scripts/analysis/archetype_diag.py` informa: D1a victorias por arquetipo; D1b fracción de partidas en que el rival
activó Trick Room / Tailwind cuando su equipo lo tiene, y victorias según lo activara o no; D1c uso propio de Tailwind
cuando trae a Staraptor; D2 preview real por arquetipo (traer cada Pokémon, abrir con Intimidate contra
Defiant/Competitive, Arcanine-Hisui contra ≥ 2 atacantes de Tierra/Agua). **Guía de decisión (para proponer al
usuario, no automática):** si los heurísticos activan su Trick Room o Tailwind en menos del 25 % de las partidas en que
lo tienen, se propone un rival de entrenamiento que sí lo ejecute (distinto del `greedy_joint_arq` descartado en la
cola 24); si el preview trae a Arcanine-Hisui en más del 80 % de las partidas contra ≥ 2 atacantes de Tierra/Agua y
con menos victorias que sin él, se propone reentrenar el preview. Muestra de prueba local (12 partidas, no cuenta):
Trick Room activado 0/3, Tailwind 0/9, Tailwind propio 0/7.

**S1. Preview condicionado a la serie (sin reentrenar; exploración con regla).** PPO v2 y DDQN v1 (s0–s2, decisión del usuario del 27-11-2026; antes s0–s4) en series BO3
(`policy_diag --series`, `eval`, 100 series por heurístico, rivales deterministas), con y sin `--preview-series`.
La partida 1 es idéntica en los dos brazos; la comparación es la tasa de victorias en las partidas 2–3. **Regla:**
se adopta solo con +1,5 pts o más y p < 0,05 unilateral. **Expectativa a priori (por M1):** ≤ 0.

**V. Memoria de serie (confirmación).** Dos brazos por familia, mismos rivales, programa y presupuesto:

- **C (control):** versión anterior + entrenamiento adicional en series BO3, con máscara, **sin memoria**.
- **V (v3 / v2):** igual, **con memoria** (arranque en caliente con columnas nuevas en cero).

Así la diferencia V − C se debe solo a la memoria (el entrenamiento adicional y la máscara son comunes). Semillas
de arranque: PPO v2 s0–s2 (`checkpoints/ppo_v2/`), DDQN v1 s0–s2 (`~/iapsvgc_runs/kickoff_ddqn_v2/ddqn_s*`).
Rivales de entrenamiento con sorteo de casi-empates (§3c.6), para que las series no sean copias exactas.

- **Evaluación:** `final.pt` (§3c.2), `policy_diag --series` sobre `eval`, 100 series por heurístico (joint, solo,
  expectimax; random de control), rivales deterministas, bloque de semillas `--seed 40000` (no usado antes).
- **Primaria (V1 PPO, V2 DDQN):** tasa de victorias en las partidas 2–3, V − C, a nivel de método (media de las 3
  semillas, IC entre semillas y por partidas, §3c.1). Superioridad unilateral p < 0,05, Holm m = 2.
- **Secundarias:** series ganadas; no inferioridad en la partida 1 (margen −1,5 pts: la memoria no debe dañar la
  partida 1, donde su bloque es casi cero); variante con `--foe-tie` (descriptiva); V frente a la versión anterior
  sin entrenamiento adicional (descriptiva).
- **Expectativa a priori:** PPO +1 a +3 pts en las partidas 2–3 (probabilidad de confirmar ~35 %); DDQN ≈ 0.
  Límite reconocido: los heurísticos no se adaptan entre partidas, así que la memoria puede aprender "el rival
  repite"; contra personas habría que verlo en la web.

**Decisiones del usuario (27-11-2026, antes de medir):** +1M pasos por semilla; 3 semillas por brazo; diseño
con control (brazos C y V, así V − C se atribuye solo a la memoria); orden P1 → S1 → PPO → DDQN. Mezcla de rivales
del entrenamiento: la del kick-off (`random:150k, greedy_solo:250k, greedy_joint:300k, expectimax_bayesian:300k`)
con el sorteo de casi-empates por defecto. En DDQN el arranque en caliente empieza con ε = 0,05 (el final del
programa) en los dos brazos, para no destruir la política aprendida. P1 usa PPO v2 s0–s4 y DDQN v1 s0–s4; S1,
s0–s2 y sin máscara, para aislar el preview. Las evaluaciones corren en paralelo (`JOBS`, 6 por defecto, un puerto
cada una); los entrenamientos, de uno en uno. Tiempo estimado: ~1,5–2 días (en serie habrían sido 4–5,5). Cola: `scripts/server/v3_queue.sh` (reanudable; informe con
`scripts/analysis/v3_report.py`), **sin encolar hasta el visto bueno del usuario**.

### 4.17 D3: greedy_joint en modo arquetipo nivel 3 (clima, campo y núcleos clásicos), fijado el 27-11-2026 antes de medir

**Origen.** El hallazgo de que los heurísticos no juegan los arquetipos que usan las personas ya estaba documentado
para el control de velocidad: la cola 19 (memorizacion_equipos §14.2) midió Trick Room en el 0–1 % y Tailwind en el
0–4 % de las partidas, y el modo arquetipo nivel 1 bajó a PPO y DDQN 7–9 pts (§14.4). D1 de la cola v3 lo confirma con
PPO v2 (§5.15: Trick Room 0,1 %, Tailwind 1,6 %). **Hallazgo nuevo (27-11-2026):** el modo arquetipo solo forzaba
Tailwind / Trick Room. El clima (lluvia, sol, arena, nieve) y los campos entraban solo pasivamente: habilidades que
se activan al entrar y clima en el cálculo de daño, pero sin plan (sin bono a Rain Dance / Sunny Day, sin preview que
abra con quien pone el clima y quien lo aprovecha). Las personas ganaron con lluvia + Trick Room y sol + Tailwind.

**Nivel 3** (greedy_joint_spec 1.8.3, decisión del usuario, con los arquetipos clásicos que propuso: lluvia con
Pelipper / Politoed + Basculegion / Archaludon; doble clima Charizard-Y / Torkoal + Venusaur + Pelipper + Archaludon;
campo de hierba / psíquico con semillas y Unburden; arena con Tyranitar + Excadrill; Trick Room con Indeedee-F +
Hatterene / Armarouge + Ursaluna / Torkoal): rival RL `greedy_joint_arq3`.

**D3 (descriptivo; cola `scripts/server/arq3_queue.sh`, después de la cola v3).**
- **Partidas:** PPO v2 s0–s4 y DDQN v1 s0–s4 contra greedy_joint en los niveles 0, 2 y 3, `eval`, 200 partidas por
  rival y semilla, rivales deterministas, `--context`.
- **Prueba previa:** una prueba en vivo corta contra el nivel 3; si falla, la cola se detiene.
- **Se reporta:**
  1. Ejecución de los planes por nivel: fracción de partidas en que el rival activó Trick Room, Tailwind, lluvia,
     sol, arena o nieve cuando su equipo los tiene.
  2. Tasa de victorias por nivel y familia.
  3. Victorias por arquetipo.
- **Expectativa a priori:**
  - El nivel 3 activa su clima en la mayoría de las partidas en que el equipo lo tiene, porque el preview abre con
    quien lo pone.
  - Trick Room y Tailwind suben respecto del nivel 2, porque el plan elige quién abre.
  - PPO y DDQN pierden más contra el nivel 3 que contra el nivel 2.
- **Uso:** junto con el informe de v3, decide si el nivel 3 entra en el entrenamiento. Es la reconsideración de P4,
  memorizacion_equipos §17.1, y la decide el usuario.
- **Límite conocido:** greedy_joint no hace cambios voluntarios. Un clima de habilidad que se pierde solo vuelve
  con un cambio forzado o con el movimiento.

### 4.18 Expectativas actualizadas para lo pendiente en el servidor (v3 y D3), fijadas el 27-11-2026 antes de los resultados

Pedido del usuario: registrar qué se espera antes de que terminen la cola v3 (PPO v3 / DDQN v2, §4.16) y D3 (§4.17).
Son **expectativas del investigador** y no cambian ninguna prueba ni regla pre-registrada. Actualizan las de §4.16 y
§4.17 con lo aprendido desde entonces:
- Familia QD: 1M pasos extra de PPO dan +1,8 pts desde s1 y +0,0 desde s4 (§5.10, §5.12). Las versiones
  actuales están cerca de su techo con esta receta.
- D1: los heurísticos casi nunca ejecutan Trick Room ni Tailwind (§5.15).
- S1: condicionar el preview a la serie costó entre 5 y 7 pts (§5.15).

| # | Pregunta | Expectativa | Probabilidad subjetiva |
|---|---|---|---|
| E1 | P1 formal: ¿la máscara del Protect consecutivo es no inferior (−1,5 pts)? | Sí en las dos familias (PPO +1,0, DDQN +0,2) | PPO ~85 %, DDQN ~80 % |
| E2 | **V1 (PPO): V − C en las partidas 2–3** | +0,5 a +2 pts (antes: +1 a +3) | Confirmar ~25 % (antes ~35 %) |
| E3 | **V2 (DDQN): V − C en las partidas 2–3** | ≈ 0 (−1 a +1) | Confirmar ~10 % |
| E4 | ¿La memoria daña la partida 1? (no inferioridad, −1,5 pts) | No daña: sus columnas nuevas empiezan en cero y en la partida 1 el bloque es casi cero | No inferior ~80 % |
| E5 | V − C con rivales que sortean entre casi-empates (`--foe-tie`, descriptivo) | Menor que con rivales deterministas | ~65 % |
| E6 | C frente a la versión anterior (descriptivo: +1M en series BO3 con máscara) | PPO +0,5 (−1 a +2), por el techo; DDQN +2 (0 a +4), porque está lejos del techo (~63 %) | — |
| E7 | Series ganadas (secundaria) | Siguen a las partidas: V ≈ C | — |
| E8 | D3: ¿el nivel 3 activa su clima cuando el equipo lo tiene? | Sí, en ≥ 70 % de esas partidas (el nivel 0 casi nunca lo planifica: solo los climas de habilidad que entran) | ~75 % |
| E9 | D3: ¿Trick Room y Tailwind se activan más en el nivel 3 que en el 2? | Sí: Trick Room de ~10 % a ~20–30 %, gracias al preview y a la redirección | ~70 % |
| E10 | D3: PPO v2 contra greedy_joint, nivel 0 → 2 → 3 | ~88 % → ~79 % → **~72–76 %** | Caída 2→3 ≥ 3 pts: ~60 % |
| E11 | D3: DDQN v1, nivel 0 → 2 → 3 | ~62 % → ~54 % → **~45–50 %** (cae más que PPO) | ~60 % |
| E12 | Operación: ¿el vigía de la caché actúa en la cola v3? | Sí, una vez (~18:30 del 27-11, en la fase de DDQN); se pierde un entrenamiento y la cola termina ~1 h más tarde | ~80 % |

**Lectura de E5.** Si V − C es claramente mayor con rivales deterministas que con rivales que sortean, la memoria
estaría aprendiendo que el rival repite exactamente lo mismo, no a adaptarse en general. Eso es útil contra los
heurísticos, pero sería una advertencia para las partidas contra personas.

**Conclusión esperada.** La memoria de serie dará, como mucho, una mejora pequeña en PPO y ninguna en DDQN. No
alcanzará para las derrotas contra personas, que vienen de planes (clima con Trick Room o Tailwind) que los agentes
nunca practicaron. D3 debería mostrar que el nivel 3 es un rival claramente más duro y más parecido a una persona.
Eso convertiría a **entrenar contra el nivel 3** (la reconsideración de P4, memorizacion_equipos §17.1) en la
siguiente mejora más prometedora para PPO y DDQN. La decisión la toma el usuario con los resultados.

### 4.19 G y H contra arquetipos: diagnóstico y extensiones A / S / F (exploración), fijada el 27-11-2026 antes de medir

Decisión del usuario: "prepara y encola todos" (las propuestas 1–4 para G y H; la 5, probarlos en la web contra
personas, queda fuera del servidor). Cola `scripts/server/gh_arq_queue.sh`, después de D3. Bloque **X1 =
11001–11017**, 300 BO3 por semilla, rival greedy_joint validado. Código congelado en el commit de este
pre-registro. Estadística: `scripts/server/gh_arq_stats.py`.

**Origen.** G y H se evaluaron contra baselines que casi nunca ejecutan planes (D1). Su modelo del rival tiene el
mismo sesgo: el rival del árbol se muestrea con el softmax del puntaje S3, que valora Trick Room / Tailwind por la
velocidad ganada pero da **0** a los movimientos de clima, sin mirar el plan del equipo. El preview por búsqueda
modela al rival con las combinaciones del preview greedy.

**Punto 1 (descriptivo).** G 5.2 y H 2.2 contra greedy_joint nivel 0 (G0, H0) y nivel 3 (G3, H3; §4.17).
- Se reporta la caída de cada agente del nivel 0 al 3 (McNemar pareado) y la brecha H − G en cada nivel.
- **Hipótesis sobre H:** al mismo costo G le gana a H por ~2,4 pts contra los baselines de siempre (§5.9), porque
  el criterio de Nash es conservador frente a un rival explotable. Contra un rival que ejecuta planes, la brecha
  H − G sería **menor** (menos negativa) que contra el nivel 0.
- **Expectativa:** G y H caen ~3–6 pts contra el nivel 3, menos que PPO / DDQN (E10–E11, §4.18), porque su simulador
  sí modela Trick Room, Tailwind y clima. La hipótesis sobre H, ~45 %.

**Puntos 2–4 (exploración contra el nivel 3).** Extensiones apagadas por defecto (spec de G 8.0, de H 2.3), cada
una frente a su agente base en las mismas semillas:

| Brazo | Extensión | Qué cambia | Expectativa |
|---|---|---|---|
| GA / HA | **A** arquetipos (`MCTS_ARCH=1`) | Bono S3 (+30) por poner el clima / campo de los planes de cada lado (también el del rival) y +15 a Trick Room / Tailwind de su plan; el preview suma la formación del plan de cada lado | +1 a +3 pts (la más prometedora) |
| GS / HS | **S** serie BO3 (`MCTS_SERIES=1`) | Partidas 2–3: el preview simula solo los 4 que el rival trajo antes; +5 a los movimientos que ya usó | +0,5 a +2 pts (el rival determinista repite, así que es un techo optimista) |
| GF / HF | **F** hoja con campo (`MCTS_LEAF_FIELD=1`) | La hoja suma 0,15 × el valor del control de velocidad vigente | ≈ 0 a +1 pt |

- **Regla:** una extensión es candidata a confirmación si su diferencia frente a la base es > 0 con McNemar p < 0,05.
  La confirmación se pre-registra aparte, en bloques nuevos (11101+), y también contra los baselines de siempre
  (nivel 0): una extensión no debe empeorar donde G y H ya están confirmados.
- **Límites:**
  - El nivel 3 sigue siendo determinista (salvo el azar del simulador), así que S puede sobreestimar lo que valdría
    contra personas.
  - Los campos solo se bonifican en las fases S3 3d/3e, que no son las de G 5.2 / H 2.2.
  - G sigue sin componentes de RL (decisión del 20-11).

### 4.20 PPO y DDQN entrenados contra greedy_joint nivel 3 (confirmación), fijada el 28-11-2026 antes de medir

Aprobado por el usuario. Es la reconsideración de P4 con la evidencia de D3 (§5.17): contra el nivel 3, PPO v2 cae
de 87,7 a 63,4 % y DDQN v1 de 69,0 a 46,8 %, mientras G casi no cae (§5.18). Decisión previa del usuario: PPO v3 /
DDQN v2 se nombran a partir de este entrenamiento. Cola `scripts/server/l3_queue.sh`, después de la de G y H;
informe con `scripts/analysis/l3_report.py`. Código congelado en el commit de este pre-registro.

- **Brazo L3:** igual que el brazo C de la cola v3 (versión anterior + 1M pasos en series BO3, máscara del Protect
  consecutivo, sin memoria, arranque en caliente; DDQN con ε = 0,05), **salvo la mezcla de rivales**:
  `random:150k, greedy_solo:200k, greedy_joint:200k, greedy_joint_arq3:200k, expectimax_bayesian:250k` con
  `--expand-omega`. C usó `random:150k, greedy_solo:250k, greedy_joint:300k, expectimax_bayesian:300k`.
  Semillas 0–2 por familia.
- **Brazo C:** se reutiliza de la cola v3 (`~/iapsvgc_runs/v3/<fam>_C_s<k>/final.pt`). Así L3 − C se debe solo a
  los rivales de entrenamiento. Se reevalúa en esta cola, con las mismas partidas que L3.
- **Evaluación:** L3, C y la versión anterior (descriptivo), con `policy_diag` sobre `eval`, 200 partidas por
  rival (random, greedy_solo, greedy_joint, expectimax y nivel 3), rivales deterministas, `--context`, máscara
  activada. Las semillas son las mismas en todos los brazos, así que las partidas quedan pareadas por rival.
- **T_PPO, T_DDQN (superioridad):** L3 > C contra `greedy_joint_arq3`, McNemar pareado (600 pares por familia),
  p unilateral.
- **N_PPO, N_DDQN (no inferioridad):** L3 frente a C contra las 3 heurísticas (1800 pares por familia), margen
  −1,5 pts, p unilateral.
- **Holm m = 4**, α = 0,05.
- **Consecuencia:** en cada familia donde T y N se confirman, el brazo L3 es **PPO v3 / DDQN v2**. Si T se
  confirma y N no, decide el usuario. Si T no se confirma, el siguiente paso sería más peso para el nivel 3 o
  sumar la entropía 0,03 de P4.
- **Expectativa a priori:**

  | Prueba | Expectativa | Probabilidad subjetiva |
  |---|---|---|
  | T_PPO contra el nivel 3 | +6 a +12 pts | ~80 % |
  | T_DDQN | +4 a +10 pts | ~65 % |
  | N_PPO / N_DDQN contra las 3 heurísticas | −1 a +1 pts | ~75 % cada una |

  Contra el nivel 3 los dos seguirán por debajo de su nivel contra joint normal: 1M pasos no cierran una brecha de
  ~23 pts.
- **No se suma la entropía 0,03 de P4,** para que L3 − C mida solo el efecto del rival de nivel 3.

### 4.21 Confirmación de G 8 / H 2.3 (serie BO3 y arquetipos), fijada el 28-11-2026 antes de medir

Aprobada por el usuario, con el brazo H A + S. Candidatas de la exploración (§5.18): GS +2,99, HA +2,11, HS +3,49 pts
contra el nivel 3. Cola `scripts/server/gh_conf_queue.sh`, después del entrenamiento contra el nivel 3 (§4.20).
Estadística: `scripts/server/gh_conf_stats.py`. Código congelado en el commit de este pre-registro. Bloque nuevo
**C19 = 11101–11117**, 300 BO3 por semilla (~5100 series por brazo). Solo baselines; H nunca juega contra G.

- **Brazos contra greedy_joint nivel 3:** G3 (G 5.2), GS3 (G + serie), H3 (H 2.2), HA3 (H + arquetipos), HS3 (H +
  serie), HAS3 (H + arquetipos + serie).
- **Brazos contra joint normal (nivel 0):** los mismos, con sufijo 0.
- **Igual costo (descriptivo, nivel 3):** Gec3 = G 5.2 con 270 simulaciones (≈ el tiempo de GS) y Hec3 = H 2.2 con
  380 simulaciones (≈ el tiempo de HS). Responde si la ganancia viene de la idea o del tiempo extra.
- **Sup_X (X ∈ GS, HA, HS, HAS):** X > su base contra el nivel 3, McNemar pareado, p unilateral.
- **NI_X:** X no inferior a su base contra el nivel 0 (H0: d ≤ −1,5 pts, p unilateral). Las extensiones no deben
  empeorar donde G y H ya están confirmados.
- **Holm m = 8**, α = 0,05.
- **Decisión:**
  - **G 8 = G 5.2 + serie BO3** si se rechazan Sup_GS y NI_GS.
  - **H 2.3:** entre las variantes con Sup y NI rechazadas, A + S si está entre ellas y su diferencia contra el
    nivel 3 no es menor que la de S sola; si no, la confirmada con mayor diferencia contra el nivel 3.
  - Sin variante confirmada, se quedan G 5.2 / H 2.2.
  - La extensión confirmada pasa a ser el default del player.
- **Límite reconocido:** el rival es determinista, así que la serie puede valer menos contra personas. La web
  contra personas queda como validación externa.
- **Expectativa a priori:**

  | Prueba | Expectativa | Probabilidad subjetiva |
  |---|---|---|
  | Sup_GS | Se confirma (≈ +2 a +3) | ~80 % |
  | Sup_HS | Se confirma (≈ +2,5 a +3,5) | ~85 % |
  | Sup_HA | Se confirma (≈ +1 a +2) | ~60 % |
  | HAS ≥ HS | — | ~55 % |
  | NI contra el nivel 0 | La serie también ayuda contra joint normal, que repite igual que el nivel 3; los arquetipos ≈ 0 | ~85 % |
  | Igual costo | Más simulaciones dan +0,5 a +1 pt: la ganancia de S es sobre todo de la idea | — |

- **Duración estimada:** ~23 h (14 brazos × 17 semillas).

### 4.22 Confirmación de H-P1 (plan propio) y H-P2 (serie con Trick Room), fijada el 29-11-2026 antes de medir

> **Reemplazada por §4.49 (decisión del usuario, 09-12-2026).** No se midió nada de este bloque (C20 sigue sin usar).
> H-P1 y H-P2 se prueban en una sola corrida en Reg M-D, con lo que se aprenda de md2 y md3.

Aprobada por el usuario. Viene de la exploración §5.20b:
- Conocer el plan vale +11–17 pts al pilotar equipos de clima, y la extensión A no lo captura.
- La memoria de serie ayudó más a G con equipos de Trick Room (GS − G +7,3).

**Logística:**
- **Cola:** `scripts/server/gh_plan_queue.sh`, después de la elección de semilla por `val` de PPO v3 / DDQN v2.
- **Estadística:** `scripts/server/gh_plan_stats.py`.
- **Código congelado** en el commit de este pre-registro.
- **Bloque nuevo C20:** 11201–11217 para todos los brazos, y además 11218–11234 para G3 y GS3 (potencia de H-P2).
  300 BO3 por semilla. Solo baselines.
- **Registro por serie nuevo** (`ROBUST_SERIES_JSONL`): equipo completo de cada lado y dirección del par. Así se
  usan las dos series de cada par, no solo el lado A como en §5.20b.

**Extensión P (`MCTS_OWN_PLAN=1`, `arch_ext.py`).** Solo actúa con planes de clima o campo que se ponen al entrar
(habilidad del setter).
- **Preview:** suma la formación del plan propio a las candidatas y +0,05 al valor (escala [−1, 1]) de las
  formaciones que abren con la pareja de leads del plan.
- **Cambios forzados:** solo deja entrar al setter si el campo del plan no está activo, o al mejor abusador si lo
  está. El candidato debe tener al menos 25 % de vida; si no, decide la búsqueda como siempre.
- Vale igual para G y para H.

**Brazos.** El sufijo 3 indica que el rival es greedy_joint nivel 3; el sufijo 0, joint normal.
- G3 = G 5.2.
- GS3 / GS0 = G 8 (G + serie).
- GSP3 / GSP0 = G 8 + P.
- HAS3 / HAS0 = H 2.3 (H + arquetipos + serie).
- HASP3 / HASP0 = H 2.3 + P.

**Pruebas** (Holm m = 5, α = 0,05, p unilaterales). La clase del equipo propio la da `detect_plans`.
- **P1_G:** GSP3 > GS3 en las series donde G pilota un equipo de clima. McNemar pareado por (semilla, dirección,
  equipos).
- **P1_H:** HASP3 > HAS3, ídem.
- **NI_G / NI_H:** GSP0 no inferior a GS0, y HASP0 no inferior a HAS0, en todas las series (margen −1,5 pts).
- **P2_G:** (GS3 − G3 con equipo propio de Trick Room) > (GS3 − G3 con el resto). Diferencia de medias de las
  diferencias pareadas, con error estándar robusto por clúster (equipo que pilota G).

**Decisión:**
- **G 8.1 = G 8 + P** si P1_G y NI_G se rechazan.
- **H 2.4 = H 2.3 + P** si P1_H y NI_H se rechazan.
- **P2** es un hallazgo sobre cuándo sirve la serie y no cambia ningún default.

**Potencia estimada:**
- **P1:** ~42 equipos de clima × 17 semillas × 2 direcciones ≈ 1400 series pareadas. Con ~25 % de discordantes,
  la potencia para +4 pts es ~85 % antes de Holm.
- **P2:** ~21 equipos de Trick Room × 34 semillas × 2 ≈ 1400 series. Para una interacción de +5 pts, la potencia
  es ~70 %.

**Expectativa a priori:**

| Prueba | Expectativa | Probabilidad subjetiva |
|---|---|---|
| P1_G | +2 a +5 pts con equipos de clima | ~55 % |
| P1_H | +2 a +5 pts | ~55 % |
| NI_G / NI_H | Con equipos sin plan de clima P no actúa; con clima no debería empeorar | ~85 % cada una |
| P2_G | Interacción de +3 a +6 pts | ~45 %, porque la exploración tiene sesgo de selección (era 1 de ~40 comparaciones) |

**Limitaciones reconocidas:**
- La regla del cambio forzado es rígida, como en joint nivel 3. Puede meter al setter en un mal momento; el umbral
  de vida lo limita solo en parte.
- El bono del preview (+0,05) se fijó a priori, sin ajuste.

**Duración estimada:** ~18 h.

### 4.23 Fase PPO v4 / DDQN v3: nivel 4 de los baselines, diagnósticos y entrenamiento, fijada el 30-11-2026 antes de medir

**Origen.**
- Análisis de las 25 partidas contra personas (`analisis_web_y_plan_rl_v4.md`).
- Comentarios de jugadores experimentados: buenos leads; falta predecir, cambiar y jugar contra arquetipos.
- Decisiones del usuario:
  - no cambiar la recompensa en el primer entrenamiento contra el nivel 4;
  - decidir el término simétrico de vida según D-acts;
  - esta fase va antes de H-P1 / H-P2 (§4.22, en pausa).

**Nivel 4 de greedy_joint** (`greedy_joint/level4.py`; `PS_JOINT_ARCHETYPE=4` o rival RL `greedy_joint_arq4`). Es el
nivel 3 más:

| Capacidad | Implementación | Parámetros fijados |
|---|---|---|
| C, no determinismo | Sorteo softmax sobre todos los pares de jugadas, con temperatura por partida, más ε uniforme | τ ∈ [0,3; 1] × 25 puntos; ε = 0,05 |
| B, lecturas | Frecuencia de Protect de cada Pokémon del rival, en la serie (memoria por usuario y especie). Descuenta el daño esperado contra un Protect probable (÷ 3 si viene de hacer Protect) y suma daño a quien se potenció | prior 0,5 / 2; tope 0,6; castigo del setup +30 % del daño |
| F, cambios defensivos | Si un activo recibe amenaza por tipos ≥ 90 y hay en la banca uno con ≤ la mitad, cambia (como mucho uno por turno) | probabilidad 0,5 |
| D, turnos del campo | Protect +60 para gastar el Trick Room ajeno (≤ 2 turnos, Pokémon rápidos) o el Tailwind rival (≤ 1 turno). El clima propio con ≤ 1 turno cuenta como ausente para reponerlo | duraciones 5 / 4 / 5 |
| E, plan B | Sin setter vivo del plan, el siguiente plan con un setter vivo, o ninguno | — |
| A, adaptación en la serie | En la partida siguiente contra el mismo rival y equipo, el preview se calcula contra los 4 que trajo | — |
| G, equipos del meta | El rival de nivel 4 sobremuestrea equipos con plan (`RL_ARQ4_WEIGHTS`) | clima ×3, Trick Room ×3, terreno ×1,5. Con plan pasan de 36 % a 58 % |

Prueba local (8 series, 213 decisiones): el sorteo elige una jugada distinta de la mejor en el 22 % de las
decisiones, cambia en el 6 % (las personas, 6,5 %), gana tiempo en el 10 % y castiga el setup en el 3 %.

#### Nivel 4 v2 (30-11-2026, tras la validación de la fase 0, antes de entrenar)

**Validación del v1:** cambios 4,9 % (personas 6,2 %), pero Protect 2,8 % (personas 9,9 %). Además, **no resultó más
difícil que el nivel 3**: PPO 78,8 frente a 79,0 %, DDQN 57,8 frente a 52,7 %, así que H-L4-2 no se cumplió.

**Ajustes aprobados por el usuario.** Los puntajes de greedy_joint llegan a cientos de puntos (bonos por KO), así que
los bonos fijos no controlan frecuencias. Por eso Protect y las lecturas pasan a decidirse con probabilidad:

| Ajuste | v1 | v2 |
|---|---|---|
| Azar (C) | τ ∈ [0,3; 1] | **τ ∈ [0,1; 0,4]** |
| Protect como una persona | — | Con amenaza por tipos ≥ 105: Protect con p = 0,35. Turno 1 (sondear): 0,15. Para gastar el Trick Room / Tailwind ajeno: 0,5. Nunca si viene de usar Protect |
| Lecturas (B) | Descuento de daño × 1,0 | Descuento × 1,5 y +30 % al compañero del que probablemente hace Protect (p ≥ 0,35). **Lectura fuerte:** con ≥ 3 turnos observados y p ≥ 0,3, con probabilidad p le pega al compañero |

**Prueba local (8 series):** Protect en el 8,1 % de las jugadas elegidas.

**Revalidación:** `scripts/server/rl4_reval_queue.sh`, después de la fase 0. PPO v3 / DDQN v2 contra joint, el nivel
3 y el nivel 4 v2, 200 partidas por rival.

**Criterio para lanzar la fase 2 con el v2** (fijado aquí):
- Protect del nivel 4 v2 entre 6 y 14 % de las acciones.
- Cambios entre 3 y 9 %.
- PPO v3 contra el nivel 4 v2 al menos 3 pts por debajo que contra el nivel 3.

Si no se cumple, se revisa con el usuario antes de entrenar.

**Decisión del usuario (29-11-2026, después de la revalidación, §5.21):** el v2 cumple los criterios de Protect
(9,2 %) y de cambios (4,6 %), pero no el de dificultad (PPO v3 +0,8 pts, en vez de ≥ 3 pts peor). Aun así, **la fase
2 se lanza con el nivel 4 v2**:
- el objetivo era exponer al agente a Protect y cambios como los de las personas, y eso ya ocurre ~20 veces más que
  contra el nivel 3 (sus ataques al Protect pasan de 0,3 % a 6,0 %);
- la prueba T4 mide si eso le enseña algo.

Las pruebas, la mezcla y la decisión de la fase 2 no cambian. H-L4-2 queda registrada como no cumplida.

**Fase 0: diagnósticos, no confirmatorios** (`scripts/server/rl4_phase0_queue.sh`, informe `rl4_phase0_report.py`,
después de la elección por `val`):

| Diagnóstico | Qué mide | Expectativa a priori |
|---|---|---|
| **D-acts** | Hábitos de PPO v3 / DDQN v2 contra los 6 rivales (`policy_diag --context`, 200 partidas por rival, 3 semillas) | Contra baselines cambian < 1 % (igual que contra personas); Protect 20–30 %. Si se cumple, el problema es de entrenamiento |
| **Validación del nivel 4** | Hábitos del rival nivel 4 frente a los de las personas | Protect 8–15 % y cambios 4–8 %, cerca de las personas. El nivel 3 tiene ~0 % de cambios |
| **PPO v3 contra el nivel 4** | Caída respecto del nivel 3 | −10 a −20 pts |
| **D-search-preview** | PPO v3 con el preview por búsqueda de G frente al v2.1b, en series BO3 (80 por rival y semilla), pareado por serie | +1 a +3 pts contra el nivel 3; más contra el nivel 4 (A) |
| **D-team** | G 8 con el equipo fijo del agente frente a G 8 con equipos del pool, contra el nivel 3, por clase del equipo rival (bloque 11301–11304) | El equipo fijo rinde algo menos contra clima; si la diferencia es > 10 pts, hay que revisar el equipo |

**Regla de decisión sobre la recompensa** (fijada aquí):
- **Si D-acts muestra cambios voluntarios < 1 % contra baselines,** se propone un brazo adicional pre-registrado
  con el término simétrico de vida (−0,05 × % de vida propia perdida). Va aparte del brazo L4.
- **Si no,** la recompensa no se toca.

**Fase 2: entrenamiento confirmatorio** (`scripts/server/l4_queue.sh`, informe `l4_report.py`).
- **Estado:** PREPARADA. Se lanza después de revisar la fase 0 con el usuario. Si la validación del nivel 4 obliga
  a cambiar sus parámetros, este pre-registro se actualiza antes de entrenar.
- **Brazo L4:** PPO v3 / DDQN v2 + 1M pasos en series BO3 con máscara, sin memoria, con arranque en caliente.
  Mezcla `random:100k, greedy_solo:150k, greedy_joint:150k, greedy_joint_arq3:200k, greedy_joint_arq4:250k,
  expectimax_bayesian:150k`.
- **Brazo C4 (control de pasos):** el mismo punto de partida + 1M con la mezcla de L3.
- **Semillas:** 0–2 por familia. Recompensa sin cambios.
- **Evaluación:** `policy_diag` sobre `eval`, 200 partidas por rival, los 6 rivales.
- **Pruebas:**
  - **T4 (PPO, DDQN):** L4 > C4 contra el nivel 4, McNemar pareado, p unilateral.
  - **N4 (PPO, DDQN):** L4 no inferior a C4 contra las 3 heurísticas y el nivel 3, margen −1,5 pts.
  - **Holm m = 4**, α = 0,05.
- **Decisión:** en cada familia donde T4 y N4 se confirman, L4 = **PPO v4 / DDQN v3** (últimas versiones, no
  finales).
- **Descriptivo:** hábitos contra el nivel 4 frente a los de las personas.

**Hipótesis de la fase:**

| Id | Hipótesis | Cómo se prueba | Expectativa |
|---|---|---|---|
| H-L4-1 | El nivel 4 se parece más a las personas que el nivel 3 (cambios, Protect) | Validación (fase 0) | Sí en cambios; parecido en Protect |
| H-L4-2 | Contra el nivel 4, PPO v3 / DDQN v2 rinden menos que contra el nivel 3 | Fase 0 | −10 a −20 pts |
| H-L4-3 | Entrenar contra el nivel 4 mejora contra el nivel 4 (T4) | Fase 2 | +8 a +15 pts (~70 % PPO, ~60 % DDQN) |
| H-L4-4 | Sin perder contra las heurísticas y el nivel 3 (N4) | Fase 2 | −1 a +2 pts (~75 %) |
| H-L4-5 | El agente aprende a cambiar y a usar Protect de forma menos previsible | Hábitos contra el nivel 4 (descriptivo) | Cambios > 2 %, ataques al Protect < 10 % |
| H-L4-6 | Contra personas, mejor en la partida 2 de la serie y contra clima | Web (diagnóstico externo) | Mejor, no concluyente con pocas series |
| H-SP | El preview por búsqueda mejora a PPO sin entrenar | D-search-preview | +1 a +3 pts contra el nivel 3 |
| H-TEAM | El equipo fijo explica parte de las derrotas contra clima | D-team | Diferencia < 10 pts con el pool |

**Pendientes, a decidir después de la fase 0:**
- **Liga:** checkpoints propios congelados como rivales.
- **G 8 en la web** como referencia.
- **Fase 3:** memoria de serie con cabeza auxiliar de modelado del rival, contra el nivel 4-A. Se implementa sobre
  el ganador de la fase 2.

### 4.24 Fase 3 de PPO v4 / DDQN v3: memoria de serie con tarea auxiliar, fijada el 30-11-2026 antes de medir

Aprobada por el usuario. Se implementó mientras corría la fase 2.

**Evidencia de partida:**
- La memoria de serie sí sirve a los agentes de búsqueda: G +1,78 y H +2,89 / +3,28 (§5.20).
- En RL no se confirmó (brazo V, §5.16: PPO −1,8, DDQN −2,8). Con 1M pasos la red no aprendió a usar el bloque.
- Contra personas, el agente no cambia de leads en 0 de 12 series, mientras las personas se adaptan en 6 de 12
  (§5.21 y `analisis_web_y_plan_rl_v4.md`).

**Tarea auxiliar** (`showdown/rl/aux_targets.py`, `--aux-coef`):
- **Qué predice:** una cabeza lineal sobre el torso (512) predice, para cada uno de los 6 bloques rivales de la
  observación, si el rival **trajo** ese Pokémon en esta partida y si **abrió** con él (12 salidas, BCE con máscara).
- **Etiquetas:** el orden de los bloques cambia durante la partida, así que cada paso guarda sus especies (los workers
  las devuelven con `RL_AUX_TARGETS=1`). Al terminar la partida se completan las etiquetas desde el protocolo
  (`GameRecord`).
  - PPO: el rollout las completa hacia atrás.
  - DDQN: se escriben en el replay.
- **Pérdida:** total = PPO o Huber de DDQN + 0,1 × BCE auxiliar.
- **Arranque en caliente:** la cabeza nueva no cambia la política ni el valor de la red de origen (test).
- **Por qué debería ayudar:** en la partida 1 la respuesta sale solo de la hoja abierta; en las partidas 2–3 el bloque
  de memoria la vuelve predecible. La tarea obliga al torso a representar lo que el rival hizo antes.
- **Prueba en vivo** (PPO, 400 pasos): pérdida auxiliar 0,63 y acierto 64 %.

**Diseño** (cola `scripts/server/mem_queue.sh`, informe `mem_report.py`). **PREPARADA:** se lanza con el ganador de
la fase 2 como punto de partida.
- **Lanzada el 30-11-2026 a las 15:59** (código `7839f0c`), por decisión del usuario tras §5.22: **DDQN parte de L4
  (DDQN v3)** y **PPO parte de v3 (brazo L3)**, porque en PPO el brazo L4 no se confirmó. Pruebas y decisión sin
  cambios.
- **Brazo M:** ganador de la fase 2 + 1M pasos en series BO3 con máscara, **con** memoria (`--series-memory 1`) y
  tarea auxiliar (`--aux-coef 0.1`). Mezcla de la fase 2, con el nivel 4, que se adapta en la serie (A) y lee
  Protect entre partidas (B).
- **Brazo N (control):** el mismo punto de partida + 1M con la misma mezcla, sin memoria ni tarea auxiliar.
- **Semillas:** 0–2 por familia. Recompensa sin cambios.
- **Evaluación:**
  - en series BO3: `policy_diag --series`, 80 series por rival contra joint, el nivel 3 y el nivel 4, pareadas por
    (semilla, rival, serie);
  - en partidas sueltas: 200 por rival contra las 3 heurísticas y el nivel 3.

**Pruebas** (Holm m = 4, α = 0,05, p unilaterales):
- **TM (PPO, DDQN):** M > N en series ganadas contra el nivel 4, McNemar sobre series pareadas.
- **NM (PPO, DDQN):** M no inferior a N en partidas contra las 3 heurísticas y el nivel 3, margen −1,5 pts.

**Decisión:** en cada familia donde TM y NM se confirman, el brazo M pasa a la siguiente versión.

**Descriptivo:** victorias en la partida 1 frente a las partidas 2–3 (la memoria solo puede ayudar desde la partida
2) y precisión auxiliar al final del entrenamiento. También, agregado el 30-11 con la cola en marcha y sin tocar las pruebas: hábitos de M y N
(Protect, cambios voluntarios, setup, ataques al Protect) contra el nivel 4, en series, partida 1 y partidas 2–3, y
contra el nivel 3 en partidas sueltas. No se espera que la fase 3 cambie los hábitos: la recompensa no cambia y en la
fase 2 entrenar más no los movió (§5.22).

**Sonda auxiliar (H-M1)**, agregada el 30-11 con la cola en marcha. Es descriptiva y no toca TM / NM. El acierto
auxiliar del entrenamiento mezcla partidas y turnos, y dentro de una partida el campo revela qué trajo el rival. Por eso
no basta para decir que la red usa la memoria. La cola `scripts/server/aux_probe_queue.sh` corre después de `MEM_DONE`:
- **Juegos:** `policy_diag --series --aux` con los checkpoints M, 80 series contra joint, el nivel 3 y el nivel 4, con
  las mismas semillas de serie.
- **Qué mide:** el acierto de la cabeza auxiliar en la partida 1 frente a las partidas 2–3.
- **Fila clave:** «traído, oculto, primera decisión». Son los Pokémon rivales que todavía no aparecieron, en la primera
  decisión de la partida. Ahí la respuesta solo puede salir de la hoja abierta o de la memoria.
- **Informe:** `aux_probe_report.py`. H-M1 se cumple si en las partidas 2–3 el acierto de «traído» supera el 80 % y
  supera al de la partida 1. La misma cola regenera `mem_report.md` con la tabla de hábitos.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-M1 | Con la tarea auxiliar, la red sí usa la memoria: el acierto auxiliar sube en las partidas 2–3 | Sí (> 80 % en traídos) |
| H-M2 | TM: M gana más series contra el nivel 4 | +3 a +6 pts (~50 % PPO, ~40 % DDQN) |
| H-M3 | NM: sin perder en partidas sueltas | ~80 % |
| H-M4 | La ganancia se concentra en las partidas 2–3; la partida 1 queda igual | Sí |

**Limitación:** el nivel 4 se adapta con reglas fijas (A, B), no como una persona. La validación externa sigue siendo
la web.

**Potencia:** 240 series pareadas por familia contra el nivel 4. Con ~25 % de discordantes, detecta ~+6 pts con
~70 % de potencia. Es un diseño pensado para efectos medianos; un efecto chico puede no confirmarse.

### 4.25 Fase 4 de PPO v4 / DDQN v3: nivel 4 v3, tarea auxiliar sin memoria y recompensa con vida propia, fijada el 01-12-2026 antes de medir

Pedida por el usuario antes de publicar PPO v4 y DDQN v3 (mejoras 2, 3 y 5 de las propuestas tras §5.23).

**Punto de partida:** PPO v4 = brazo M de la fase 3 (§5.23) y DDQN v3 = brazo L4 de la fase 2 (§5.22).

**Qué queda abierto:**
- El agente no cambia: 0 % contra personas; 2,5–7 % contra los baselines.
- Usa Protect al doble que las personas (17–18 % frente a ~9 %).
- El nivel 4 v2 no es más difícil que el nivel 3 para PPO.
- La ganancia de PPO v4 aparece también en la partida 1 (H-M4 falló), así que no se sabe cuánto viene de la tarea
  auxiliar y cuánto de la memoria.

**Cola:** `scripts/server/phase4_queue.sh`; informe `scripts/analysis/phase4_report.py`. Se lanza con el OK del
usuario. Costo estimado: ~21 h. **Lanzada el 01-12-2026 a las 09:10** (código `cab4509`, worktree congelado), con el OK del usuario.

**1. Nivel 4 v3** (mejora 5). Código: `level4.py`, `L4_VERSION=3`; spec greedy_joint 1.10. Dos palancas, separables:
- **C3, menos azar:** τ ∈ [0,03; 0,15] y ε = 0,02 (v2: [0,1; 0,4] y 0,05).
- **B3, lecturas** (`L4_V3_READS=1`):
  - la lectura fuerte se activa con 2 turnos de evidencia y p ≥ 0,25 (v2: 3 y 0,3);
  - el Protect de turno 1 se cuenta aparte, por usuario y especie: en las partidas 2–3, si ese Pokémon abre y su
    Protect de turno 1 es probable (≥ 0,5), se lee desde el turno 1.

**Revalidación** (diagnóstico, no confirmatorio): PPO v4 y DDQN v3, s0–s2, 200 partidas por rival sobre `eval`, con
`--context`, contra cuatro rivales:
- el nivel 3;
- el nivel 4 v2;
- el v3a (solo C3);
- el v3b (C3 + B3).

**Regla de elección** (fijada aquí): una variante cumple si se dan las tres condiciones.
- Protect del rival entre 6 y 14 % de sus acciones.
- Cambios del rival entre 3 y 9 %.
- PPO v4 gana al menos 3 pts menos contra ella que contra el nivel 3.

Entre las que cumplen se elige la más difícil para PPO v4. Si ninguna cumple, los brazos R / C usan el nivel 4 v2 y
queda registrado.

**2. Brazo A (PPO): tarea auxiliar sin memoria** (mejora 3).
- **Entrenamiento:** PPO v3 + 1M pasos en series BO3, con la tarea auxiliar (0,1) y sin memoria de serie. Usa la misma
  mezcla y el mismo nivel 4 v2 que la fase 3. Es el brazo que falta entre N (ni memoria ni tarea auxiliar) y M
  (memoria + tarea auxiliar).
- **Evaluación:** como la de la fase 3, con las mismas semillas de serie. Se compara con los N y M ya evaluados.
- **Pruebas** (Holm m = 3, α = 0,05, p unilaterales):
  - **TA:** A > N en series contra el nivel 4;
  - **TMA:** M > A en series contra el nivel 4 (¿la memoria suma sobre la tarea auxiliar?);
  - **NA:** A no inferior a N en partidas sueltas (3 heurísticas + nivel 3), margen −1,5 pts.
- **Decisión:** es de atribución, no de versión.
  - Si TA y NA se confirman y TMA no, la ganancia de PPO v4 se atribuye a la tarea auxiliar.
  - Si TMA se confirma, la memoria suma.
  - PPO v4 sigue siendo M, salvo lo que decida el bloque 3.

**3. Brazos R / C: recompensa con vida propia** (mejora 2). Es el término simétrico pre-registrado en §4.23:
- **Recompensa:** C2 − 0,05 × fracción de los PS propios perdida, con `--reward-hp-self 1` (`RL_REWARD_HP_SELF`).
- **Brazo R:** el punto de partida + 1M pasos con el término. PPO conserva la memoria y la tarea auxiliar de M; DDQN
  queda sin memoria.
- **Brazo C (control):** igual, sin el término.
- **Mezcla:** la de la fase 3, con el nivel 4 elegido en el bloque 1, igual en los dos brazos.
- **Evaluación:** como la de la fase 3, contra el nivel 4 elegido.
- **Pruebas** (Holm m = 4, α = 0,05, p unilaterales):
  - **TR (PPO, DDQN):** R > C en series contra el nivel 4;
  - **NR (PPO, DDQN):** R no inferior a C en partidas sueltas, margen −1,5 pts.
- **Decisión:** en cada familia donde TR y NR se confirman, R pasa a ser PPO v4 / DDQN v3. En las demás, la versión
  no cambia. C no reemplaza a la versión: es solo control.
- **Descriptivo:**
  - hábitos de R y C (cambios voluntarios, Protect, ataques al Protect);
  - C frente al punto de partida: efecto de entrenar contra el nivel 4 elegido.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-L4v3 | Alguna variante v3 cumple la regla; la más probable es v3b | v3b: PPO v4 −3 a −6 pts frente al nivel 3 |
| H-A1 (TA) | La tarea auxiliar sola mejora las series contra el nivel 4 | +2 a +5 pts (~50 %) |
| H-A2 (TMA) | La memoria suma sobre la tarea auxiliar | Pequeño, +0 a +3 pts; probablemente no se confirma |
| H-R1 (TR) | Con la vida propia en la recompensa, más series ganadas contra el nivel 4 | +0 a +3 pts (~30 %) |
| H-R2 (NR) | Sin pérdida en partidas sueltas | ~75 % |
| H-R3 | Más cambios voluntarios y menos Protect (descriptivo) | Cambios +1 a +3 pts; Protect −2 a −5 pts |

**Potencia:** 240 series pareadas por familia. Con ~25 % de discordantes detecta ~+6 pts con ~70 % de potencia. Un
efecto de +2 a +3 pts (lo esperado en H-R1 y H-A1) probablemente no se confirme: es un diseño para efectos medianos.

**Limitaciones:**
- R / C entrenan contra el nivel 4 elegido. Si la versión elegida es v3, el «contra el nivel 4» de R / C no es el
  mismo que el de las fases 2 y 3.
- A y M / N se evalúan contra el nivel 4 v2.

### 4.26 Baseline 5 (BC, imitador humano): entrenamiento y validación, fijada el 02-12-2026 antes de medir

Pedido por el usuario: un quinto baseline que imite a jugadores humanos, entrenado con repeticiones públicas de
Showdown. Spec: `human_bc_spec.md`. Plan: `plan_arquetipos_rl_v5.md` §5.

**Datos** (spec §2–3):
- BO3 Reg M-C, mitad superior por rating (series con rating ≥ 1357, 4 091 series, ~9 900 partidas), todas con hoja
  abierta;
- 55 partidas BO1 (la descarga BO1 se cortó porque el 87 % no trae hoja abierta).

Política de datos:
- perspectiva de los bots excluida;
- partidas de menos de 3 turnos excluidas;
- peso por rating, tope del 3 % por jugador y balance de arquetipos;
- división 80 / 10 / 10 **por jugador**.

Observación: la de PPO v4. Legalidad de las etiquetas en la prueba del conversor: 99,9 / 100 %.

**Modelo:** red del actor de PPO (`ActorCritic`, sin entrenar la cabeza de valor). Pérdida: −log Σ p(a) sobre el
conjunto de acciones compatibles con lo observado. Parada temprana por NLL de validación (paciencia 5, hasta 40
épocas).

**Variantes** (cola `human_bc_train_queue.sh`):

| Variante | Arranque | Entrenamiento |
|---|---|---|
| cero_todo | Desde cero | Todas las decisiones |
| v4_todo | PPO v4 (`ppo_M_s0/final.pt`) | Todas las decisiones |
| cero_alto | Desde cero | Mitad superior por rating |
| v4_alto | PPO v4 | Mitad superior por rating |

**Regla de selección** (fijada aquí): la variante con **menor NLL en validación**. Validación y prueba son las mismas
para las cuatro: jugadores que no aparecen en el entrenamiento.

**Fase A, validación fuera de línea** (prueba = jugadores no vistos). Criterios de aceptación del BC elegido:
1. **Imita mejor que el azar:** top-1 en prueba al menos el doble de la probabilidad de acertar eligiendo al azar entre
   las acciones legales.
2. **Imita mejor que PPO v4:** NLL en prueba menor que la de PPO v4 sobre el mismo conjunto (descriptivo: top-1 y top-3
   de los dos).
3. **Sin arquetipo roto:** en cada clase con al menos 300 slots en prueba (sin plan, clima, trick room, tailwind,
   terreno), top-1 ≥ 0,8 × el top-1 global. Si una clase falla, se afina una copia del BC con las partidas de esa
   clase (spec §4) y se repite la fase A para esa copia.
   Implementación (fijada el 02-12-2026, antes de medir; `class_finetune.py`, cola `human_bc_class_queue.sh`):
   - la copia arranca del BC elegido, con lr 1e-4, hasta 20 épocas y parada temprana por la NLL de validación de la
     clase;
   - la fase A repetida para la copia exige top-1 en esa clase (prueba) ≥ 0,8 × el top-1 global del BC elegido;
   - la copia que cumple la usa el rival `human_bc` cuando su equipo es de esa clase, también en la fase B;
   - la copia que no cumple no se usa, y la clase queda como fallo del criterio 3.

**Fase B, validación en vivo** (después de integrar el BC como rival `human_bc`, que muestrea con τ = 1 y enmascara
las acciones ilegales). Se pre-registra aquí y se lanza con el OK del usuario:
4. **Hábitos humanos:** Protect entre 6 y 14 % de sus acciones y cambios voluntarios entre 3 y 9 %, la misma banda
   que la regla del nivel 4 (§4.25), contra PPO v4 y el nivel 3.
5. **Ejecuta los planes:** en partidas con equipos de clima / trick room / tailwind, activa su plan al menos tanto como
   el nivel 4 (`archetype_gap.py`).
6. **Prueba clave (hipótesis H-BC1):** PPO v4 gana **menos** contra el BC que contra el nivel 4 en equipos de clima y
   trick room. McNemar pareado por semilla de partida y equipo, unilateral, α = 0,05, 400 partidas por arquetipo (clima,
   trick room).

**Diseño concreto de la fase B** (fijado el 02-12-2026, antes de medir; cola `human_bc_phase_b_queue.sh`, informe
`showdown/human_bc/phase_b_report.py`). El usuario autorizó encolarla ese día.
- **Grupo y versiones:** `eval`, PPO v4 = M s0–s2, DDQN v3 = L4 s0–s2, nivel 4 v2 (la versión oficial tras §5.24),
  partidas sueltas con `--context`. El BC usa su vista previa con sorteo y solo equipos del pool (los humanos van
  solo en entrenamiento).
- **Criterio 6 (H-BC1):** por arquetipo (clima, trick room) y semilla de PPO v4, 134 partidas contra el BC y 134
  contra el nivel 4, con la **misma semilla y el mismo equipo rival** en la partida g (`policy_diag --foe-class
  --paired`). Son 402 pares por arquetipo, porque eval tiene 13 equipos de clima y 10 de trick room. McNemar exacto
  unilateral, α = 0,05 en cada arquetipo. Tailwind se mide igual, como dato descriptivo.
- **Criterio 5:** activación del plan del rival en esas mismas partidas pareadas (clima, trick room, tailwind).
- **Criterio 4:** hábitos del BC sobre todas sus partidas frente a PPO v4, y además 100 partidas con el sorteo
  normal por semilla. **Desvío:** el arnés solo enfrenta rivales a un agente RL, así que «frente al nivel 3» se
  reemplaza por «frente a DDQN v3». La banda se exige en los dos.
- **Integridad:** excepciones en las decisiones del BC < 1 %. También se juegan 20 series BO3 contra el BC, para
  comprobar que su memoria de serie funciona en vivo (descriptivo).

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-BC0 | El BC elegido cumple 1–3 | ~80 % |
| H-BC-arranque | v4_* gana a cero_* en NLL de validación (con pocas decenas de miles de decisiones, arrancar de PPO ayuda) | ~60 % |
| H-BC-rating | *_alto no gana a *_todo (la mitad de los datos pesa más que la calidad extra) | ~65 % |
| H-BC1 | PPO v4 gana ≥ 8 pts menos contra el BC que contra el nivel 4 en clima / trick room | ~50 % |

**Si el BC pasa A y B:** entra como baseline 5 en la mezcla de entrenamiento de PPO / DDQN (fase pre-registrada
aparte) y como rival de la métrica secundaria fija por arquetipo.

**Limitaciones:**
- Los stat points son un reparto estándar, porque la hoja abierta no los trae.
- Las acciones humanas reconstruidas tienen ruido residual: redirecciones y objetivos re-elegidos por Showdown.
- La población es la de la escalera BO3 con rating ≥ 1357: pocos jugadores aportan mucho, de ahí el tope por jugador.
- **Desvío del diseño de §2 de la spec:** no se agrega una «etiqueta de arquetipo» a la entrada. El arquetipo ya está
  en la observación (equipo propio, movimientos clave, campo). Agregarla cambiaría la dimensión de la observación y el
  BC no podría usarse como rival por el mecanismo de PPO. Se mantienen el balance de arquetipos y la validación por
  clase (criterio 3).
- Vista previa: la cabeza de vista previa del BC se entrena después del combate, con `preview.jsonl.gz`. Hay dos
  variantes, desde cero o desde la vista previa de PPO v4 (`v21b`), y se elige con la misma regla: menor NLL de
  validación. Precisión fijada el 02-12-2026, antes de medir. Es descriptiva y no entra en los criterios 1–3.

### 4.27 Variantes del BC: temperatura y vista previa, fijada el 02-12-2026 antes de medir

Pedido por el usuario tras §5.25: el BC pasó la fase A pero no la B. Es la vía que más podría ayudar a que el agente no
pierda contra personas que juegan arquetipos.

**Diagnóstico de §5.25:**
- **Muestreo a τ = 1:** elige jugadas poco probables, cambia de más (10,7 %) y pierde fuerza.
- **Vista previa débil** (top-1 de formación 5,6 %): no abre con quien pone el plan; activa trick room en el 29 % de
  las partidas, frente al 56 % del nivel 4.

**Variantes** (mismo BC elegido `cero_todo`, sin reentrenar): 12 combinaciones de la temperatura del combate y la
vista previa.
- **Temperatura del combate:** τ ∈ {1,0; 0,5; 0,3; 0}. τ = 0 es determinista: juega la acción más probable.
- **Vista previa:**
  - `bc`: la cabeza del BC con sorteo, como en §5.25;
  - `bc_greedy`: la formación más probable de esa cabeza;
  - `arq`: la regla de arquetipos del nivel 3, que abre con quien pone el plan y con quien lo aprovecha.

**1. Selección en `val`** (no confirmatoria; cola `human_bc_variant_queue.sh`, script `variant_select.py`):
- **Partidas:** PPO v4 s0–s2 contra cada variante y contra el nivel 4 como referencia. Equipos rivales de clima,
  trick room y tailwind de `val` (4, 4 y 15 equipos), con semillas pareadas. Son 60 partidas por clase y semilla:
  540 por variante.
- **Regla de elección:**
  1. Son elegibles las variantes con los hábitos del BC dentro de la banda: Protect 6–14 % y cambios voluntarios
     3–9 % de sus acciones.
  2. Entre las elegibles se elige la que deja a PPO v4 con **menor tasa de victorias en clima + trick room**. Si dos
     quedan a menos de 1 pt, gana la de mayor activación media del plan.
  3. Si ninguna es elegible, se elige la más cercana a la banda; el desempate es por menor tasa de victorias.

**2. Confirmación en `eval`:** la variante elegida repite la fase B de §4.26, con los criterios 4–6, H-BC1 y la
integridad, y el mismo diseño: 402 pares por arquetipo, PPO v4 s0–s2 y nivel 4 v2. El resultado se guarda en
`fase_b_v2`. La fase A no se repite, porque la red es la misma.

**Si pasa:** la variante entra como baseline 5. Su uso en la mezcla de entrenamiento de PPO / DDQN se pre-registra
aparte. **Si no pasa:** queda registrado. Las vías siguientes son más datos (la otra mitad de Reg M-C, o Reg M-D) o
usar el BC como prior de política de un rival con búsqueda.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-V1 | Alguna variante con τ < 1 entra en la banda de hábitos | ~65 % |
| H-V2 | Con la vista previa `arq`, el BC activa trick room en `val` al menos tanto como el nivel 4 | ~60 % |
| H-V3 | Bajar τ hace al BC más difícil: la mejor variante con τ < 1 deja a PPO v4 ≥ 5 pts por debajo de `t10_bc` en clima + trick room | ~60 % |
| H-V4 | La variante elegida pasa la fase B en `eval`, incluida H-BC1 | ~25 % (en §5.25 PPO v4 le ganaba 87–90 %) |

**Limitaciones:**
- `val` tiene pocos equipos de clima y de trick room (4 y 4); por eso la confirmación se hace en `eval`.
- Con τ = 0 el BC es determinista y pierde la variedad humana. La regla no lo excluye, pero los hábitos lo acotan.

### 4.28 Diagnóstico de trick room del BC, fijado el 02-12-2026 antes de medir

Pedido por el usuario tras §5.27: trick room es el hueco que queda. Es un diagnóstico **descriptivo**, no
confirmatorio; sirve para diseñar la variante híbrida (BC + regla de plan del nivel 4).

**Pregunta:** cuando el BC tiene en el campo a quien pone trick room y trick room no está activo, ¿lo usa tanto como
los humanos en la misma situación?

**Medida** (`context_diag.tr_opportunities`, misma función sobre el protocolo crudo para los dos lados):
- **Oportunidad:** turno que empieza sin trick room activo (de nadie) y con al menos un Pokémon del lado que lo tiene
  en su hoja (`|showteam|`) en el campo.
- **Intento:** en ese turno uno de ellos usa Trick Room. Los turnos en que todos recibieron `|cant|` (retroceso,
  sueño, Taunt...) se descuentan de la tasa por turno.
- **Métricas** en equipos de la clase trick room: llega al campo (partidas con alguna oportunidad), lo intenta en la
  partida, tasa por turno y tasa en el turno 1.

**Fuentes:**
- **Humanos:** todas las perspectivas humanas de las repeticiones de la escalera (las mismas del BC).
- **En vivo:** `eval`, equipos rivales de clase trick room, PPO v4 s0–s2, 134 partidas pareadas por semilla, contra el
  nivel 4 (referencia), `t0_bc`, `t10_bc` y `t0_arq` (cola `human_bc_tr_diag_queue.sh`).

**Lectura prevista:**
- Si el BC llega al campo como los humanos pero lo intenta mucho menos, el hueco está en la política de combate: la
  variante híbrida fuerza el plan en los primeros turnos.
- Si no llega al campo, el hueco está en la vista previa o en los cambios.

**Expectativa:** el BC intenta trick room por turno menos de la mitad que los humanos (~65 %).

### 4.29 Híbrido BC + regla de plan, fijado el 02-12-2026 antes de medir

Pedido por el usuario tras el diagnóstico de §5.28. Allí se vio que el BC tiene a quien pone trick room en el campo
tan a menudo como los humanos o más, pero lo usa mucho menos: 8 % de los turnos posibles frente al 22 % de los
humanos, y 22 % frente a 49 % en el turno 1.

**Variantes** (mismo BC `cero_todo`, τ = 0; `HUMAN_BC_PLAN` en `foe.py`):
- **Regla `tr`:** si el plan del equipo (regla de arquetipos del nivel 3, `archetypes.choose_plan` contra el rival)
  es trick room, trick room no está activo y un activo puede usarlo, ese hueco usa Trick Room. El otro hueco lo elige
  la red, condicionada a esa acción.
- **Regla `plan`:** lo mismo con el movimiento que pone cualquier plan: Trick Room, Tailwind (si no está en su
  lado), o el clima / campo por movimiento si no está activo.
- Cada regla con la vista previa del BC (`bc`) o la regla de arquetipos (`arq`): 4 variantes.
- **Referencias:** `h0_bc` (= `t0_bc`, sin regla) y el nivel 4.

**1. Selección en `val`** (cola `human_bc_hybrid_queue.sh`, script `hybrid_select.py`): el mismo diseño que §4.27,
con 60 partidas por clase y semilla. Se elige la variante híbrida que deja a PPO v4 con **menor tasa de victorias en
clima + trick room**; si dos quedan a menos de 1 pt, gana la de mayor activación media del plan. **Los hábitos no
filtran.** La regla de plan no toca Protect ni los cambios, y en §5.27 ninguna variante entró en la banda. Esto se
declara como desvío de la regla de §4.27. El criterio 4 de la fase B sigue igual.

**2. Confirmación en `eval`:** la elegida repite la fase B de §4.26: criterios 4–6, H-BC1, integridad, mismo diseño.
El resultado se guarda en `fase_b_v3`. Se repite además el diagnóstico de trick room de §4.28 sobre la rejilla.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-H1 | La elegida activa trick room en `val` al menos tanto como el nivel 4 | ~70 % |
| H-H2 | La regla deja a PPO v4 ≥ 3 pts por debajo de `h0_bc` en clima + trick room en `val` | ~55 % |
| H-H3 | En `eval`, la elegida cumple H-BC1 en trick room | ~40 % |
| H-H4 | La elegida pasa la fase B completa | ~10 % (el criterio 4 falla por la banda, §5.27) |

**Si pasa:** entra como baseline 5, con su uso en la mezcla pre-registrado aparte. **Si falla solo el criterio 4:**
se reporta así y el usuario decide si la banda se recalibra (post hoc, declarado).

**Limitación:** la regla usa trick room siempre que puede, más que los humanos (que lo intentan en la mitad de los
turnos 1 posibles). El rival queda más previsible en eso.

### 4.30 Banda de hábitos de la escalera, fijada el 02-12-2026 antes de calcularla

**Decisión del usuario tras §5.29, declarada como desvío post hoc.** La banda del criterio 4 (§4.26: Protect 6–14 %,
cambios 3–9 %) salió de 25 partidas de personas jugando en la web contra nuestro bot. Para el BC, que imita a los
jugadores de la escalera, la referencia correcta es la escalera. En §5.27 los humanos de la escalera tenían Protect
15,2 % y cambios 11,9 % con el mismo contador, ambos fuera de la banda original. El cambio se decide **después** de ver
los resultados de §5.27 y §5.29. Por eso todo lo que dependa de esta banda se reporta como post hoc.

**Regla de la banda nueva** (`habit_band.py`, fijada antes de calcularla):
- **Fuente:** las repeticiones de la escalera, todas las perspectivas humanas (sin bots), con el mismo contador
  (`context_diag.count_events`).
- **Banda:** rango intercuartílico (P25–P75) de las tasas de Protect y de cambios voluntarios **por jugador**, contando
  solo jugadores con al menos 100 acciones. Es decir, el BC debe jugar como un humano típico de la escalera.
- Se guarda en `banda_escalera.json` y se activa con `HUMAN_BC_HABIT_BAND`. Sin esa variable rige la banda de §4.26.

**Qué se mide** (cola `human_bc_band2_queue.sh`):
1. La fase B de `htr_arq` (§5.29), puntuada otra vez con la banda nueva y sin partidas nuevas.
2. La fase B completa en `eval` de `hplan_arq` (regla `plan` + vista previa `arq`, τ = 0), con la banda nueva. Es una
   elección post hoc: en `val` fue 3 pts más fácil que `htr_arq` (§5.29), pero es la única variante que activaba
   tailwind (96 % en `val`).
- Criterios 5 y 6, H-BC1 e integridad sin cambios.

**Regla de entrada:** si una de las dos pasa la fase B con la banda nueva, entra como baseline 5, marcada como post
hoc. Si pasan las dos, entra la que deja a PPO v4 con menor tasa de victorias en clima + trick room en `eval`. Su uso
en la mezcla de entrenamiento de PPO / DDQN se pre-registra aparte.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-B1 | Con la banda nueva, `htr_arq` cumple el criterio 4 (seguirá fallando el 5 por tailwind) | ~70 % |
| H-B2 | `hplan_arq` activa tailwind en `eval` al menos tanto como el nivel 4 | ~80 % |
| H-B3 | `hplan_arq` cumple H-BC1 en clima y en trick room | ~55 % |
| H-B4 | `hplan_arq` pasa la fase B completa con la banda nueva | ~45 % |

### 4.31 Mejorar el BC sin dejar de imitar, y tablero de cierre (fijado el 04-12-2026 antes de medir)

Pedido por el usuario tras §5.30. Ninguna variante fue a la vez humana en hábitos y difícil, porque las que lo hacían
difícil usaban reglas escritas a mano. En esta línea **todo cambio de juego sale de datos humanos**: nada de reglas
de plan ni de vista previa por reglas. La banda de hábitos es la de la escalera (§4.30).

**Paso 1, diagnóstico de calibración** (offline y descriptivo; `tr_calib.py`, cola `human_bc_calib_queue.sh`):
- **Situaciones:** se reconstruyen con el conversor y la observación del entrenamiento:
  - equipos de la clase trick room, todas las divisiones; se reporta aparte `val` + `test`, jugadores no vistos;
  - todos los jugadores de `val` + `test`, para los hábitos.
- **Situación de trick room:** hueco con Trick Room legal y trick room sin activar.
- **Por forma de elegir** (τ = 1 / 0,5 / 0,3 / 0, y top-p 0,95 / 0,9 / 0,8 / 0,7 / 0,5 a τ = 1) se calcula:
  - la probabilidad esperada de Trick Room;
  - Protect y cambios esperados;
  - la **cobertura**: fracción de jugadas humanas de prueba que la forma todavía puede elegir.
- **Regla de lectura** (en `val` + `test`):
  - si la probabilidad media que el BC da a Trick Room (τ = 1) es al menos 0,75 × la frecuencia humana, el hueco está
    en cómo elige → paso 2;
  - si no, está en el modelo → paso 3.

**Paso 2, forma de elegir** (sin reentrenar ni reglas; vista previa del BC con sorteo):
- **Candidatas:** top-p 0,95 / 0,9 / 0,8 / 0,7 y τ = 0,5 / 0,3.
- **Preselección offline:** cobertura ≥ 90 % y Protect / cambios esperados dentro de la banda de la escalera.
- **Selección en `val`** (como §4.27, 60 partidas por clase y semilla): entre las preseleccionadas con hábitos en
  vivo dentro de la banda, la de menor tasa de victorias de PPO v4 en clima + trick room. Si ninguna queda en la
  banda en vivo, la más cercana.
- **Confirmación:** fase B en `eval` y tablero de cierre.

**Paso 3, modelo** (solo si el paso 1 lo indica o el paso 2 no cierra; pre-registro aparte antes de entrenar):
- BC condicionado al rating, jugado con rating alto;
- entrada con el estado del plan (quién lo pone, si está activo, turnos que le quedan);
- ajuste fino con equipos de trick room y clima.
Se rehace la fase A.

**Paso 4:** búsqueda regularizada hacia el BC (piKL). Solo si los pasos 2 y 3 no cierran.

**Tablero de cierre** (`closure_report.py`, pedido por el usuario): una tabla con **todos** los indicadores.
- Si todos tienen ✅, el tablero dice que se puede cerrar el baseline 5. Si no, lista los que faltan.
- Un indicador sin datos no cuenta como cumplido.

| Grupo | Indicadores |
|---|---|
| Fase A | A1 top-1 ≥ 2 × azar; A2 NLL < PPO v4; A3 cada clase con ≥ 300 slots ≥ 0,8 × top-1 global (o su copia cumple) |
| Imitación conservada | Cobertura ≥ 90 %, si la variante cambia cómo elige. Si cambia la red: fase A rehecha y NLL de prueba ≤ 1,322 + 0,05 |
| Fase B | Integridad (≤ 1 % de excepciones); 4 hábitos frente a PPO v4 y DDQN v3 en la banda vigente; 5 plan clima / trick room / tailwind ≥ nivel 4; 6 H-BC1 en clima y trick room |

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-C1 | En `val` + `test`, el BC da a Trick Room al menos 0,75 × la frecuencia humana (el hueco está en cómo elige) | ~50 % |
| H-C2 | Alguna forma top-p tiene cobertura ≥ 90 % y hábitos esperados en la banda de la escalera | ~60 % |
| H-C3 | La variante del paso 2 cierra el tablero (todo ✅) | ~20 % |

### 4.32 Tablero de cierre en dos niveles y paso 3 del BC (modelo), fijado el 04-12-2026 antes de medir

Decisión del usuario tras §5.31. El BC tiene que cubrir lo que les falta a PPO y DDQN: un compañero de entrenamiento
que haga que dejen de perder rápido contra humanos que juegan arquetipos. Los 15 indicadores de §4.31 validan el
rival, pero no ese objetivo. El tablero queda en dos niveles. **El baseline 5 se cierra solo cuando los dos niveles
tienen todo en ✅** (`closure_report.py`). Un indicador sin datos no cuenta como cumplido.

**Nivel 1, rival válido (18 indicadores; 19 si la variante cambia cómo elige):**

| Grupo | Indicadores | N.º |
|---|---|---|
| Fase A | A1 top-1 ≥ 2 × azar; A2 NLL < PPO v4; A3 cada clase con ≥ 300 slots ≥ 0,8 × top-1 global (5 clases) | 7 |
| Imitación conservada | Cobertura ≥ 90 % si cambia cómo elige. Si cambia la red: fase A rehecha y NLL de prueba ≤ 1,372 | 0–1 |
| Fase B | Integridad; hábitos frente a PPO v4 y DDQN v3 (banda de la escalera, §4.30); plan clima / TR / tailwind ≥ nivel 4; H-BC1 de PPO v4 en clima y trick room | 8 |
| **Fase B ampliada (nueva)** | **H-BC1 de DDQN v3 en clima y en trick room; H-BC1 de PPO v4 en tailwind** (mismo diseño pareado, McNemar unilateral, α = 0,05) | 3 |

La cola de la fase B suma las partidas pareadas de DDQN v3 (`cls_ddqn_*`, `EXTENDED=1` por defecto). Los hábitos frente
a DDQN v3 se cuentan sobre todas sus partidas contra el BC.

**Nivel 2, el objetivo (7 indicadores).** Se entrenan PPO y DDQN con el BC en la mezcla y se comparan con un control
sin él:
- **Brazos:**
  - control C5: la receta de PPO v4 / DDQN v3, reentrenada con los mismos pasos y semillas s0–s2;
  - brazo BC5: la misma receta con el rival del baseline 5 en la mezcla (peso 25 %; equipos humanos con p = 0,5,
    como ya está implementado).
- **Rivales de arquetipos para evaluar, no vistos al entrenar:** H 2.3 con sus arquetipos, y la variante del BC que
  no esté en la mezcla (`htr_arq` si el rival de entrenamiento es otra). Equipos rivales de clima, trick room y
  tailwind de `eval`, semillas pareadas.

| Id | Indicador (por familia: PPO y DDQN) | Umbral | N.º |
|---|---|---|---|
| N2a | Mejora contra arquetipos con rivales no vistos al entrenar | BC5 > C5, McNemar unilateral, α = 0,05, todas las clases y rivales juntos | 2 |
| N2b | Sin retroceso general (3 heurísticas + nivel 3) | No inferior, margen −1,5 pts | 2 |
| N2c | Series BO3 contra arquetipos | Cota inferior unilateral 95 % de BC5 − C5 > −1,5 pts | 2 |
| N2d | Contra personas con arquetipos en la web (BO3) | ≥ 20 series y más series ganadas que el agente anterior (referencia de `analisis_web_y_plan_rl_v4.md`) | 1 |

- N2d requiere publicar en la web, y eso necesita el OK del usuario.
- El nivel 2 se corre cuando el nivel 1 está en ✅. Si el usuario decide correrlo antes, queda como desvío.
- Pasos de entrenamiento y pesos exactos se fijan de nuevo antes de lanzarlo; los indicadores y umbrales quedan
  fijados aquí.
- **Total del tablero: 25 indicadores** (26 con la imitación conservada).

**Paso 3: modelo** (§5.31 lo indicó: Trick Room a 0,73 × la frecuencia humana; turno 1: 29,5 frente a 54,5 %). Todo
sale de datos humanos, sin reglas.

- **Bloque de plan en la entrada** (`RL_OBS_PLAN=1`): 11 rasgos añadidos al final de la observación del BC:
  - clase de plan del equipo propio (5: sin plan, clima, trick room, tailwind, terreno), desde su hoja con
    `plan_class`;
  - si el campo de su plan está activo (1);
  - por hueco, si el activo puede usar ahora el movimiento que pone su plan (2);
  - turno = 1 y turno = 2 (2);
  - rating del jugador normalizado con el mínimo y máximo de entrenamiento (1); vale 0 si no se condiciona.
  - El conversor lo añade y se rehace el conjunto de datos. Sin la variable, la observación no cambia.
- **Modelos** (desde cero, misma configuración que `cero_todo`: épocas, paciencia, pesos por muestra, semilla 0):
  - **M1:** con el bloque de plan, rating en 0;
  - **M2:** con el bloque de plan y el rating;
  - **M3:** M2 afinado con las muestras de clima y trick room (lr 1e-4, hasta 20 épocas, paciencia 3 por la NLL de
    validación de esas clases);
  - **M0:** el BC actual (`cero_todo`), como referencia.
- **Rating al jugar** (M2 y M3): fijo en el percentil 90 de los ratings de entrenamiento.
- **Fase A:** cada modelo repite A1–A3 en prueba y debe tener NLL de prueba ≤ 1,372.
- **Selección, solo con `val`:** entre los que pasan la fase A, el de mayor razón de calibración de Trick Room en
  `val` (`tr_calib`, todos los turnos). Si dos quedan a menos de 0,02, gana el de menor NLL de validación. Si ninguno
  supera a M0, se queda M0.
- **Después:** forma de elegir en vivo en `val`, τ = 1 o top-p 0,95 (regla del paso 2 de §4.31). Luego la fase B
  ampliada en `eval` y el tablero.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-M1 | M1 o M2 llevan la razón de calibración de Trick Room en `val` a ≥ 0,9 | ~50 % |
| H-M2 | La del turno 1 llega a ≥ 0,75 | ~40 % |
| H-M3 | Con el rating, PPO v4 gana ≥ 3 pts menos en `val` contra M2 que contra M1 | ~45 % |
| H-M4 | El elegido cumple el nivel 1 completo | ~20 % |

### 4.33 Paso 4 del BC: piKL (BC regularizado hacia la búsqueda del nivel 4), fijado el 04-12-2026 antes de medir

Decisión del usuario tras §5.32. Los pasos 2 y 3 mejoran la imitación, pero no la fuerza en juego: el BC sin reglas
sigue siendo más fácil que el nivel 4. En piKL la búsqueda decide cuánto se aparta el BC de lo humano, y el BC sigue
siendo el ancla. Es la forma estándar de combinar imitación humana con búsqueda (Diplomacy, Hanabi). No hay reglas
de plan escritas para el BC.

**Política.** En cada turno sin cambio forzado:

π(a₁, a₂) ∝ p_BC(a₁, a₂) · exp((Q(a₁, a₂) − max Q) / λ)

- **p_BC** = M3 (§5.32) a τ = 1 y sin recorte, de forma autorregresiva: p₁(a₁) · p₂(a₂ | a₁) sobre los pares
  legales.
- **Q** = puntaje del par según el evaluador conjunto del nivel 4 sobre la misma batalla: `_score_pair` más los
  ajustes del nivel 4 y la bonificación de plan del nivel 3. Lo calcula un evaluador interno (`GreedyJointPlayer` a
  nivel 4, sin espejo IAP) y no se aplican sus sorteos posteriores (ε, Protect forzado, lecturas).
- **Pares sin puntaje** (cambios voluntarios, pasar, pares sin correspondencia): reciben la media de Q ponderada por
  p_BC de los pares con puntaje. Ni se premian ni se castigan.
- **Si solo un hueco tiene puntajes** (el otro cambia o no tiene movimientos), Q depende solo de ese hueco.
- **Sin puntajes** (error del evaluador o ningún par con correspondencia): juega M3 a τ = 1 y se cuenta.

**Rejilla de λ** (en puntos de utilidad; la temperatura del nivel 4 está entre 2,5 y 10): λ ∈ {5, 10, 25, 50}.
λ → ∞ es el BC (M3 a τ = 1, ya medido en §5.32) y λ → 0 es el argmax del nivel 4 dentro del soporte del BC.

**Imitación en vivo.** La cobertura offline de §4.31 no se puede medir aquí, porque Q necesita la calculadora sobre la
batalla viva. Se reemplaza por la **cobertura del núcleo en vivo**: el % de decisiones de piKL con puntajes cuyo par
elegido está dentro del núcleo 0,95 del BC (pares de mayor p_BC que suman 0,95). Umbral ≥ 90 %, el mismo de §4.31. La
NLL de prueba es la de M3 (1,313), porque la red no cambia.

**Selección en `val`.** Mismo diseño que el paso 3: PPO v4 s0–s2 × clima / trick room / tailwind × 60 partidas,
pareadas, con la banda de la escalera.
- Candidatos: los λ con cobertura del núcleo ≥ 90 % y hábitos en la banda.
- Entre ellos, el de menor tasa de victorias de PPO v4 en clima + trick room. Si hay empate a ≤ 1 pt, gana el de mayor
  activación media de planes (como `variant_select`).
- Si ningún λ es candidato: entre los de cobertura ≥ 90 %, el más cercano a la banda. Si ninguno llega al 90 %, el
  de mayor cobertura. Igual se corre la fase B, y el tablero muestra la fila que falla.

**Después.** Fase B ampliada en `eval` (`fase_b_v6`, criterios 4–6 y 6b, integridad ≤ 1 %) y el tablero de dos
niveles. La fila de imitación es la cobertura del núcleo en las partidas de la fase B más la NLL de M3.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-K1 | Algún λ cumple cobertura ≥ 90 % y la banda a la vez | ~55 % |
| H-K2 | Con el λ elegido, PPO v4 gana en `val` (clima + TR) menos que contra el nivel 4 | ~45 % |
| H-K3 | El elegido confirma H-BC1 en clima y trick room en `eval` (PPO v4) | ~35 % |
| H-K4 | El elegido cumple el nivel 1 completo | ~20 % |

### 4.34 Baseline 5 híbrido: BC + regla de plan, validado con el tablero de cierre, fijado el 04-12-2026 antes de medir

Decisión del usuario tras §5.33. Se acepta como baseline 5 un **híbrido**: la red del BC decide, salvo cuando hace
falta poner el plan del equipo y un activo puede hacerlo. Entonces ese hueco usa el movimiento que pone el plan y la
red elige el otro hueco condicionada a esa acción (regla de §4.29). Deja de ser un BC puro, y así se declara en la
tesis. Se cierra solo si el **tablero de dos niveles** de §4.32 queda todo en ✅.

**Candidatos** (en todos, la red del combate es la del BC):

| Nombre | Red | Forma de elegir | Regla de plan | Vista previa |
|---|---|---|---|---|
| `k_tr_bc` | M3 (§5.32) | τ = 1, top-p 0,95 | `tr` | `bc` |
| `k_tr_arq` | M3 | τ = 1, top-p 0,95 | `tr` | `arq` |
| `k_plan_bc` | M3 | τ = 1, top-p 0,95 | `plan` | `bc` |
| `k_plan_arq` | M3 | τ = 1, top-p 0,95 | `plan` | `arq` |
| `htr_arq` | M0 | τ = 0 | `tr` | `arq` (el mejor híbrido de §5.29) |

Corrección previa a medir: con la regla activa, el hueco libre usa la misma forma de elegir del BC (top-p incluido).
Antes usaba siempre el sorteo sin recorte.

**Selección en `val`** (PPO v4 s0–s2 × clima / trick room / tailwind × 60 partidas, pareadas, banda de la escalera,
nivel 4 de referencia). Cada candidato suma los chequeos que cumple, de 6, alineados con el tablero:
1. hábitos en la banda;
2. a 4. activación del plan ≥ nivel 4 en clima, en trick room y en tailwind;
5. PPO v4 gana menos que contra el nivel 4 en clima + trick room;
6. PPO v4 gana menos que contra el nivel 4 en tailwind.

Gana el de más chequeos. Si empatan, el de menor victoria de PPO v4 en clima + trick room; si siguen a ≤ 1 pt, el de
mayor activación media de planes.

**Después.** Fase B ampliada en `eval` (`fase_b_v7`; criterios 4–6 y 6b, integridad ≤ 1 %) y el tablero.
- **Filas de imitación:** la cobertura offline de su forma de elegir en `val` (`tr_calib`, §5.32: top-p 0,95 para M3,
  τ = 0 para M0) y la NLL de prueba de su red.
- **Dato descriptivo:** el % de decisiones forzadas por la regla.

**Nivel 2.** Si el nivel 1 queda todo en ✅, se encola el nivel 2 tal como lo fija §4.32: brazos de entrenamiento de
PPO y DDQN con el híbrido en la mezcla frente al control, rivales de arquetipo no vistos, no inferioridad y series BO3.
La fila web (N2d) necesita el OK del usuario para publicar. Si el nivel 1 no queda todo en ✅, el tablero dice qué
falta y no se entrena.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-Y1 | El elegido cumple los 6 chequeos en `val` | ~30 % |
| H-Y2 | Con M3 y top-p, los hábitos quedan en la banda aunque la regla fuerce el plan | ~60 % |
| H-Y3 | El elegido confirma H-BC1 en las 5 pruebas en `eval` | ~20 % |
| H-Y4 | El elegido cumple el nivel 1 completo | ~15 % |

### 4.35 Nivel 2 del baseline 5 con el híbrido `k_tr_arq`, fijado el 04-12-2026 antes de entrenar

Decisión del usuario tras §5.34. Se corre el nivel 2 con `k_tr_arq` aunque el nivel 1 no esté todo en ✅ (14 de 20).
**Es un desvío declarado de §4.32 / §4.34.** Indicadores y umbrales son los de §4.32. Aquí se fijan los pasos, los
pesos, los rivales y la estadística.

**Brazos** (por familia, semillas s0–s2, de uno en uno; cada uno +1M pasos desde el agente oficial):

| Familia | Punto de partida | Receta (sin cambios) |
|---|---|---|
| PPO | PPO v4 = `mem/ppo_M_s{k}` | memoria de serie, tarea auxiliar 0,1, series BO3, máscara de racha de Protect |
| DDQN | DDQN v3 = `l4/ddqn_L4_s{k}` | sin memoria, lr 1e-4, lote 256, series BO3, máscara de racha |

- **C5 (control):** la mezcla de siempre, `random:100k, greedy_solo:150k, greedy_joint:150k, greedy_joint_arq3:200k,
  greedy_joint_arq4:250k, expectimax_bayesian:150k` (Ω acumulativo).
- **BC5:** la misma mezcla con el híbrido desbloqueado desde el inicio:
  `human_bc:50k, random:50k, greedy_solo:150k, …` (igual al control desde ahí). Peso del híbrido 0,892, con el que es
  el **25 % de los pasos**.
- **El híbrido en el entrenamiento:** `k_tr_arq` = M3, τ = 1, top-p 0,95, regla `tr`, vista previa `arq`. Usa equipos
  humanos con p = 0,5 y, si no, del grupo de entrenamiento (como está implementado).

**Evaluación** (en `eval`, mismas semillas en los dos brazos; pares por semilla, rival, clase e índice de partida):
- **Rivales de arquetipo no vistos al entrenar:**
  - **H 2.3** (`mcts_h`: SM-MCTS/Nash con arquetipos y memoria de serie, validado como los heurísticos);
  - **`htr_arq`**, la otra variante del BC (M0, τ = 0, regla `tr`, vista previa `arq`).
- **N2a:** cada checkpoint contra los dos rivales × clima / trick room / tailwind × 60 partidas (`--paired`). McNemar
  unilateral BC5 > C5 con todas las clases, rivales y semillas juntos, α = 0,05 por familia.
- **N2b:** contra greedy_solo, greedy_joint, expectimax y nivel 3, 200 partidas por rival. Diferencia pareada BC5 − C5:
  cota inferior unilateral del 95 % > −1,5 pts.
- **N2c:** series BO3 contra los dos rivales no vistos × 3 clases × 20 series. Diferencia pareada en series ganadas:
  cota inferior unilateral del 95 % > −1,5 pts.
- **N2d (web):** queda sin datos hasta que el usuario dé el OK para publicar.
- **Cota pareada:** d = (n₁₀ − n₀₁) / n, con error estándar √(n₁₀ + n₀₁ − (n₁₀ − n₀₁)² / n) / n, y cota = d − 1,645 · ee.

**Descriptivo (no cuenta para el tablero):** BC5 frente a C5 contra el nivel 4 y contra el propio `k_tr_arq` en las
tres clases, para ver si aprendió a jugar contra el rival de entrenamiento.

**Costo estimado:** ~16–18 h de entrenamiento (12 corridas, como la fase 3) y ~3–4 h de evaluación (H es el más caro).

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-N1 | N2a PPO se confirma | ~40 % |
| H-N2 | N2a DDQN se confirma | ~35 % |
| H-N3 | N2b no inferior en las dos familias | ~70 % |
| H-N4 | N2c en las dos familias | ~50 % |



**Limitaciones (declaradas antes de medir).**
- Q es la utilidad del nivel 4, que incluye sus bonificaciones de plan escritas a mano. Si piKL pasa, parte de su
  fuerza en arquetipos viene de esa función de utilidad, aunque la decisión siga anclada en el BC.
- El evaluador interno no tiene el espejo IAP del nivel 4 validado (stats del rival por inferencia), así que puede
  ser algo más débil que el nivel 4 que se usa de referencia.
- Cada decisión cuesta una consulta a la calculadora, como el nivel 4.

### 4.36 Diagnóstico del nivel 2: por qué el BC en la mezcla no mejora contra arquetipos, fijado el 05-12-2026 antes de medir

Decisión del usuario tras §5.35. **No hay entrenamientos nuevos.** Se usan los 12 checkpoints del nivel 2 (con sus
intermedios), sus logs y las 120 evaluaciones guardadas en `bc_nivel2/diag`. Las únicas partidas nuevas son las de
D5 y D6, siempre con checkpoints que ya existen. El diagnóstico no cambia el tablero; dice qué causa pesa más para
elegir la siguiente intervención.

**Pistas previas (no son resultados del diagnóstico):**
- en los logs, DDQN le gana al híbrido ~0,51 al empezar y ~0,55 al terminar;
- PPO le gana ~0,76 en la fase 0 de BC5 (`series.wr_partida_1` a 40k pasos);
- la vista previa está congelada en el entrenamiento;
- PPO y DDQN no reciben el bloque de plan;
- el rival de nivel 4 ya sobremuestrea equipos de clima y trick room (pesos 3 / 3), también en C5.

#### D1. Dosis efectiva de arquetipos en el entrenamiento (sin partidas nuevas)

- **Episodios por rival:** se toman de `train_meta.json` (`phase_log[].ep_counts`) de los 12 entrenamientos.
- **Clase del equipo rival en el entrenamiento** (`_plan_class`), según cómo se elige:
  - `human_bc`: 50 % equipos humanos (`human_teams()`) y 50 % el pool de entrenamiento, uniforme;
  - `greedy_joint_arq4`: el pool con `arq4_weights`;
  - los demás: el pool, uniforme.
- **Activación del plan por clase:**
  - `k_tr_arq`: sus partidas de §5.34 (`fase_b_v7`) y las descriptivas de §5.35;
  - nivel 4: su referencia de la fase B;
  - nivel 3 y los demás rivales: lo que esté medido; si no hay medición, se reporta como desconocido.
- **Salida:** partidas de entrenamiento con el plan activo por clase (clima, trick room, tailwind) en C5 y en BC5, y
  el incremento de BC5.
- **Regla:** «dosis insuficiente» si el incremento de partidas con el plan activo de BC5 sobre C5 es < 25 % en las
  tres clases, o < 5 % de los episodios totales.

#### D2. Contrajuego: ¿cambió cómo juega contra el plan? (partidas guardadas)

Se usan las partidas N2a (H 2.3 y `htr_arq`) y, como descriptivo, las de `k_tr_arq`. Se compara BC5 con C5 por
familia, con pares por semilla, clase, rival e índice.
- **D2a, el rival activa su plan:** % de partidas con `trick_room_activado` (clase trick room), `tailwind_activado`
  (tailwind) o `clima_activado` (clima). Menos es mejor.
- **D2b, foco en quien pone trick room:** razón `al_que_activa_trick_room` / `esperado_trick_room` en los contextos
  `rival_puede_trick_room` y `turno_1`. Más es mejor.
- **D2c, Protect con el trick room rival activo:** `protect` / `decisiones` en el contexto `rival_trick_room`.
- **D2d:** victoria con y sin el plan rival activado, por brazo.
- **Estadística:** diferencia pareada con IC 95 % en D2a (n₁₀, n₀₁). En D2b–D2c, IC 95 % por bootstrap sobre
  partidas (2 000 remuestreos, semilla 0).
- **Regla:** «hubo contrajuego» si D2a, D2b o D2c se mueven en la dirección buena con el IC 95 % fuera de 0, en
  alguna familia.

#### D3. Vista previa frente a combate (partidas guardadas)

- **D3a:** % de pares C5 / BC5 con la misma formación (`formacion`). Con la vista previa congelada se espera ~100 %.
  Si es así, el brazo BC no pudo cambiar nada en la vista previa.
- **D3b, ¿la vista previa se adapta al arquetipo?** Distribución del par de abridores (las 2 primeras cifras de
  `formacion`) por clase del rival, con información mutua y χ² de independencia clase × abridores.
- **D3c, ¿importa la elección?** Por clase y familia, victoria según el par de abridores (solo pares con ≥ 30
  partidas), con χ² abridores × resultado.
- **Regla:** «la vista previa es candidata» si en alguna clase D3c da p < 0,05 y el mejor par de abridores supera al
  más usado por ≥ 10 pts.
- **Limitación:** es observacional; el par de abridores depende del equipo rival.

#### D5. Curva de aprendizaje contra el compañero (checkpoints existentes, partidas nuevas solo de evaluación)

- **Checkpoints:**
  - el de partida, PPO v4 o DDQN v3 de la misma semilla, compartido por C5 y BC5;
  - de BC5: `phase_0_human_bc.pt` (50k pasos);
  - de los dos brazos: `step_250000`, `step_500000`, `step_750001` y `final`.
- **Rival:** `k_tr_arq` en clima, trick room y tailwind, 30 partidas por clase, en `eval`, `--paired` con la semilla
  de la corrida. Son 198 trabajos cortos (~1 h con 6 en paralelo).
- **Salidas:**
  - victoria contra el compañero por paso y brazo, con la ganancia final − inicio de cada brazo y la diferencia de
    ganancias BC5 − C5 (pareada, IC 95 %);
  - los logs: `wr_human_` de DDQN durante el entrenamiento y la victoria de PPO en la fase 0.
- **Reglas:**
  - «no aprende del compañero» si la ganancia de BC5 no supera a la de C5 (IC 95 % que incluye 0);
  - «aprende pero no transfiere» si la supera y aun así N2a sigue en ❌;
  - «compañero fácil» si la victoria de partida contra él es ≥ 70 %.

#### D6. Qué ve el agente (código y una comprobación en vivo corta)

- **Lista del código (`observation.py`):**
  - clima, terreno y trick room con sus turnos;
  - tailwind de los dos lados con sus turnos;
  - la hoja abierta del rival con banderas de utilidad (`trickroom`, `tailwind`, redirección, Fake Out…);
  - la velocidad efectiva.
  Se marca lo que falta respecto del bloque de plan del BC (11 features: clase, encaje, quién activa…).
- **En vivo:** 10 partidas por clase con `ppo_BC5_s0/final.pt` contra `k_tr_arq`. Se comprueba que el bit de trick
  room, el de tailwind y el clima se encienden en los turnos en que el evento ocurrió (coincidencia ≥ 99 %), y que la
  bandera de utilidad del rival está encendida para quien activa el plan.
- **Regla:** «falta observación» si alguna comprobación falla, o si falta en la obs una señal del plan que el BC sí
  tiene y que no se puede reconstruir desde la hoja y el campo. Lo segundo es un juicio declarado.

#### D7. Poder estadístico (cálculo sobre §5.35)

- **Efecto mínimo detectable** (α = 0,05 unilateral, potencia 0,8) de N2a, N2b y N2c con las tasas de pares
  discordantes observadas.
- **n necesario** para detectar 2 y 3 pts en N2a.
- **IC 95 % de los efectos observados.**
- **Regla:** «falta poder» si el IC 95 % de N2a incluye +3 pts. En ese caso una mejora de tamaño práctico no está
  descartada y conviene más partidas antes de cambiar la receta.

**Síntesis (pre-registrada):**

| Causa | Se declara si | Intervención que se propondría |
|---|---|---|
| Dosis insuficiente | D1 | equipos de arquetipo forzados para el híbrido en el entrenamiento y más peso |
| Compañero fácil o sin aprendizaje | D5 «compañero fácil» o «no aprende» | un compañero más difícil o pasos solo contra él |
| Aprende y no transfiere | D5 | variedad de compañeros de arquetipo (H, nivel 4 y BC) |
| Vista previa | D3 | entrenar o descongelar la vista previa contra arquetipos |
| Observación | D6 | agregar el bloque de plan a PPO / DDQN |
| Falta de poder | D7 | más partidas de evaluación antes de cambiar nada |

Si se declaran varias causas, se ordenan por la evidencia (IC más alejado de 0) y el usuario elige.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-D1 | Dosis insuficiente | ~55 % |
| H-D2 | Hubo contrajuego en alguna familia | ~30 % |
| H-D3 | La vista previa es candidata | ~45 % |
| H-D5a | Compañero fácil para PPO | ~85 % |
| H-D5b | DDQN no aprende del compañero | ~70 % |
| H-D6 | Falta observación | ~35 % |
| H-D7 | Falta poder | ~40 % |

**Limitaciones:**
- D1 usa la activación medida en `eval` para estimar la de entrenamiento, que usa equipos distintos.
- D3 es observacional.
- D5 mide contra el compañero, no contra personas.
- El punto 4 (partidas en la web) queda fuera hasta el OK del usuario.

### 4.37 Observación del plan rival + vista previa contra arquetipos (BC6), fijado el 05-12-2026 antes de implementar

Decisión del usuario tras §5.36: atacar juntas las dos causas con más evidencia, la observación y la vista previa. El
objetivo no cambia: que PPO / DDQN dejen de perder contra arquetipos, con el BC como compañero.

**Intervención 1: observación** (solo en los agentes nuevos; H 2.3, el nivel 4 y el BC rival no cambian):
- **Turnos del campo.**
  - `field_from_pe` calcula siempre los turnos restantes en campos nuevos del snapshot (`*_left`):
    - trick room: 5 − (turno − inicio);
    - tailwind: 4 − (turno − inicio);
    - clima y terreno: 5 − (turno − inicio).
  - `_field_block` los usa solo si la configuración del agente lo pide (`obs_field_turns`). Los campos viejos
    (`*_turns`), que lee MCTS, no se tocan.
  - No se modelan los objetos que alargan efectos (Damp Rock, Terrain Extender…). Es una limitación declarada.
- **Bloque de plan del rival** (`obs_foe_plan`, 11 rasgos al final de la obs, mismo tamaño que el del BC). Sale de la
  hoja abierta del rival con `_plan_class` / `choose_plan`:
  - clase del plan del rival (5);
  - su campo está activo (1);
  - por hueco rival: puede usar ahora el movimiento que pone su plan (2);
  - ya lo intentó en esta partida (1);
  - turno = 1 y turno = 2 (2).
- **Arranque que no cambia la función:**
  - las 11 entradas nuevas entran a la primera capa con pesos en 0;
  - las 5 de turnos, que siempre valieron 0 y nunca recibieron gradiente, también se ponen en 0 al cargar.
  - Al empezar, la red decide igual que el checkpoint de partida.
- Las dos opciones quedan en la configuración del checkpoint. Las lee quien juegue con él; no son variables globales.

**Intervención 2: vista previa contra arquetipos, por familia.**
- Trainer de siempre (`team_preview_ppo`, formaciones canónicas, entropía 0,005, `best.pt`), con tres cambios:
  - **piloto propio:** el combate congelado de esa familia ya entrenado con la intervención 1 (BC6 s0), y no
    greedy_joint;
  - **rival:** el nivel 4 (`greedy_joint_arq4`), con equipos sobremuestreados por `arq4_weights`;
  - **arranque** desde la vista previa v2.1b, 100 actualizaciones, en `fit`.
- Una vista previa por familia (`pv6_ppo`, `pv6_ddqn`), que usan las 3 semillas de esa familia.

**Brazos** (por familia, s0–s2, +1M pasos desde PPO v4 / DDQN v3):
- **Control: C5 de §5.35.** Se reutiliza: misma receta y presupuesto, observación vieja, vista previa v2.1b.
- **BC6:** la receta de BC5 (el híbrido `k_tr_arq` en el 25 % de los pasos, la fase 0 incluida) con la intervención
  1 al entrenar. Se evalúa con la intervención 2 (`pv6_<familia>`).

**Orden:** pruebas → humos → 6 entrenamientos BC6 → 2 vistas previas (piloto BC6 s0) → evaluación → informe.

**Evaluación principal** (igual que §4.35, en `eval`, pares por semilla, clase, rival e índice):
- **N2a:** BC6 frente a C5 contra H 2.3 y `htr_arq` × 3 clases × 60 partidas. McNemar unilateral, α = 0,05 por
  familia.
- **N2b:** sin retroceso contra las 3 heurísticas y el nivel 3, 200 partidas. Cota inferior del 95 % > −1,5 pts.
- **N2c:** series BO3 contra los dos rivales no vistos × 3 clases × 20 series. Cota inferior > −1,5 pts.
- **Tablero de cierre:** el nivel 2 se recalcula con BC6 como brazo con el BC. El nivel 1 no cambia.
  - **Advertencia declarada:** BC6 cambia a la vez la observación, la vista previa y la mezcla. Si el nivel 2 pasa,
    el tablero dice que PPO / DDQN dejaron de perder, no por qué.
  - La atribución sale de los cortes descriptivos.

**Cortes descriptivos** (no cuentan para el tablero; solo partidas de evaluación, sin entrenar más):
- **Vista previa:** BC6 con `pv6` frente a BC6 con v2.1b, en las partidas N2a. Aísla la intervención 2.
- **Observación + mezcla:** BC6 con v2.1b frente a BC5 (§5.35). Aísla la intervención 1 sobre la misma mezcla.
- **Contrajuego:** D2a–D2c de §4.36 para BC6 frente a C5.
- **D6 de nuevo:** turnos llenos con el efecto activo en ≥ 99 % y el bloque del rival coherente con su equipo.
- **Curva** contra `k_tr_arq` (D5) de BC6.

**Por etapas (desvío declarado, 05-12-2026, ver changelog):** primero solo PPO; DDQN solo si PPO cumple N2a y N2b.

**Costo estimado:** ~7 h de entrenamientos, ~3–5 h de vistas previas y ~3 h de evaluación (con los cortes), unas
13–15 h.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-O1 | N2a PPO se confirma (BC6 > C5) | ~40 % |
| H-O2 | N2a DDQN se confirma | ~30 % |
| H-O3 | N2b no inferior en las dos familias | ~65 % |
| H-O4 | La vista previa nueva mejora a BC6 contra arquetipos (descriptivo, ≥ +3 pts en N2a) | ~50 % |
| H-O5 | Hay contrajuego (D2) en PPO | ~45 % |

**Limitaciones:**
- No es factorial: no hay un brazo con solo la observación nueva sin el híbrido.
- La vista previa usa como piloto solo la semilla 0.
- Las vistas previas se entrenan contra el nivel 4, que no es un rival de la evaluación principal. Así H 2.3 y
  `htr_arq` siguen sin verse.


### 4.38 Por qué falló BC6: hipótesis A (vista previa sobreajustada) y B (contrajuego inútil en clima), fijado el 05-12-2026 antes de medir

Decisión del usuario tras §5.37: confirmar o descartar A y B. Sin entrenamientos nuevos; solo partidas de evaluación
con los checkpoints de §5.35 / §5.37, en `eval`, con las mismas semillas pareadas.

**Partidas nuevas:**
- **B:** se repite N2a (H 2.3 y `htr_arq`, 60 partidas × 3 semillas) para BC5 y para BC6 con la v2.1b (`BC6v21`), en
  las 3 clases. Esta vez se guarda el log de Showdown de cada partida (`policy_diag --save-replays`). Son 18 archivos,
  2 160 partidas. La clase clima es la prueba; trick room y tailwind son control de especificidad.
- **A:** BC6 con la v2.1b contra el nivel 4 (`greedy_joint_arq4`), 30 partidas × 3 clases × 3 semillas. Es el mismo
  diseño que las partidas descriptivas de BC6 con `pv6` que ya existen.

**B. Medidas por partida** (desde el log; "el que pone el plan" = rival con habilidad o movimiento de clima en su hoja,
o el movimiento del plan en trick room / tailwind; si la hoja no se encuentra, el que lo puso en el log):
- **B1:** fracción de nuestros ataques a un solo rival, en los turnos 1–3, dirigidos al que pone el plan.
- **B2:** daño (% de PS) a los rivales que no ponen el plan, por partida.
- **B3:** fracción de nuestras acciones que son Protect mientras el plan del rival está activo.
- Descriptivas: daño al que pone el plan, KO rivales hasta el turno 3, turnos con el plan rival activo.
- Comparación BC6v21 − BC5 pareada por (semilla, rival, partida). IC 95 % por bootstrap sobre los pares, 2 000
  remuestreos, semilla 0.

**Regla B: se confirma si en clima se cumplen las dos:**
- B1 sube al menos 5 pts y su IC 95 % queda por encima de 0;
- B2 baja con IC 95 % por debajo de 0, **o** B3 sube con IC 95 % por encima de 0.

Si se confirma en clima y no en trick room / tailwind, B es específica de clima. Si no se cumple, B se descarta.

**A. Sobreajuste de la vista previa:**
- Efecto de la vista previa = victoria de BC6 con `pv6` − victoria de BC6 con la v2.1b, pareado por (semilla, clase,
  partida).
- Se mide contra el nivel 4 (rival de su entrenamiento) y contra los rivales no vistos (las partidas N2a que ya
  existen: −3,8 pts).
- **Regla A: se confirma si se cumplen las dos:**
  - el efecto contra los no vistos es negativo con IC 95 % por debajo de 0;
  - la interacción (efecto contra el nivel 4 − efecto contra los no vistos) es positiva con IC 95 % por encima de 0.
- Descriptivos (no cuentan):
  - el efecto en la semilla 0 (el piloto de `pv6`) frente a las semillas 1–2, para ver si además hay desajuste de
    piloto;
  - en clima, las formaciones que cambió `pv6` y cómo le va a cada una contra el nivel 4 y contra los no vistos.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-A | Se confirma A | ~60 % |
| H-B | Se confirma B en clima | ~45 % |
| H-B' | B es específica de clima (no se cumple en trick room ni en tailwind) | ~35 % |

**Limitaciones:**
- Las partidas repetidas no son idénticas a las de §5.37, aunque usen las mismas semillas: la victoria puede moverse
  algo, y se reporta.
- B mide conducta, no causalidad: una conducta distinta que coincide con perder no prueba que sea la causa.
- La hoja del rival se busca por el nombre del equipo; si falta, el que pone el plan sale del log, y eso solo
  identifica al que llegó a ponerlo.

### 4.39 BC7: vista previa contra rivales variados y separación de la observación, fijado el 05-12-2026 antes de implementar

Decisión del usuario tras §5.38: seguir con los dos pasos que salieron del análisis. Solo PPO, como la etapa 1 de BC6.
Las dos partes se juzgan por separado.

**Parte P: vista previa contra rivales variados (`pv7`).**
- Trainer de siempre (`team_preview_ppo`, formaciones canónicas, entropía 0,005, `best.pt`), desde la v2.1b, 100
  actualizaciones, en `fit`.
- **Piloto:** el combate BC5 s0 (observación vieja). La observación nueva restó en §5.37 / §5.38, así que la vista
  previa se entrena para el combate que mejor anda.
- **Rivales:** greedy_joint, nivel 3, nivel 4 y expectimax bayesiano, en partes iguales (uno por trabajador, en
  rotación). Los equipos del rival se sobremuestrean por `arq4_weights`. H 2.3 y `htr_arq` siguen sin verse.
- **Comparación:** BC5 (s0–s2) con `pv7` frente a BC5 con la v2.1b (partidas de §5.35 reutilizadas), en `eval`,
  pareado por semilla, clase, rival y partida.
- **Regla P: `pv7` mejora si se cumplen las dos:**
  - N2a (H 2.3 y `htr_arq`, 3 clases × 60 partidas × 3 semillas): McNemar unilateral p < 0,05;
  - N2b (3 heurísticas + nivel 3, 200 partidas × 3 semillas): cota inferior del 95 % > −1,5 pts.
- **Descriptivo:** efecto contra el nivel 4 frente al efecto contra los no vistos (la interacción de §4.38), para ver si
  hay sobreajuste.

**Parte O: qué componente de la observación resta.**
- Dos brazos nuevos, con la receta de BC5 (`k_tr_arq` al 25 %, fase 0 incluida, +1M pasos desde PPO v4, s0–s2) y la
  vista previa v2.1b:
  - **BC6T:** solo los turnos restantes del campo (`--obs-field-turns 1 --obs-foe-plan 0`);
  - **BC6P:** solo el bloque del plan del rival (`--obs-field-turns 0 --obs-foe-plan 1`).
- **Comparación:** cada brazo frente a BC5 en N2a y N2b, con las mismas partidas pareadas. N2a guarda el log
  (`--save-replays`); el BC5 con log sale de §5.38.
- **Reglas O** (por brazo):
  - **resta:** la diferencia en N2a frente a BC5 tiene IC 95 % (bootstrap de pares) por debajo de 0;
  - **mejora:** McNemar unilateral p < 0,05 en N2a **y** N2b con cota > −1,5 pts;
  - **produce la espera con Protect:** B3 (Protect con el plan rival activo, trick room + tailwind juntos) sube frente
    a BC5 con IC 95 % por encima de 0.

**Orden:** pruebas → humos → vista previa `pv7` → evaluación P → 6 entrenamientos (BC6T, BC6P) → evaluación O →
informe. Costo estimado: ~2 h de vista previa, ~5,5 h de entrenamientos y ~2–3 h de evaluación, unas 10 h.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-P7 | `pv7` mejora a BC5 (regla P) | ~25 % |
| H-P7b | `pv7` no se sobreajusta (interacción con IC que incluye 0) | ~55 % |
| H-OT | BC6T produce la espera con Protect | ~55 % |
| H-OP | BC6P produce la espera con Protect | ~30 % |
| H-O+ | Algún brazo de O mejora a BC5 | ~15 % |

**Siguiente paso fijado de antemano:** si P mejora y algún brazo de O no resta, se propone combinarlos (otro
pre-registro). Si nada mejora, el usuario decide.

**Limitaciones:**
- El BC (`k_tr_arq`) no está entre los rivales de la vista previa: hace falta adaptar cómo se arma su rival en ese
  trainer. Queda pendiente.
- La vista previa usa como piloto solo BC5 s0.
- Las dos partes reutilizan partidas de BC5 jugadas en otra corrida (§5.35 / §5.38). Las semillas son las mismas,
  pero §5.38 mostró que una repetición mueve la victoria por clase.

### 4.40 BC8: BC6T + `pv7`, réplica concurrente y series de BC6T, fijado el 05-12-2026 antes de medir

Decisión del usuario tras §5.39: seguir mejorando PPO, hacer el análisis A1–A3 y encolar Q1–Q3. Solo PPO, sin
entrenar.

**Antecedentes: análisis A1–A3** (descriptivo y post hoc, sobre datos de §5.35 / §5.38 / §5.39;
`bc7_followup.py` → `bc7/a123.md`).

- **A1. BC6T s2 no mejora porque pierde en trick room contra `htr_arq`.**

  | Semilla | N2a BC5 → BC6T | N2b | B3 TR+TW | Validación final BC6T |
  |---|---|---|---|---|
  | s0 | 69,7 → 75,8 % (p = 0,02) | 84,9 → 86,1 % | 29,1 → 31,4 % | 0,940 |
  | s1 | 69,4 → 76,1 % (p = 0,02) | 85,1 → 85,5 % | 26,4 → 32,4 % | 0,945 |
  | s2 | 70,6 → 70,8 % | 86,1 → 84,5 % | 31,1 → **42,1 %** | 0,915 |

  - En s2, la celda trick room contra `htr_arq` cae de 67 a 42 %, mientras contra H 2.3 sube (TR 73 → 88, TW
    65 → 78).
  - s2 también es la semilla que más sube el Protect con el plan activo (+11 pts) y la de validación más baja desde
    los 250k pasos.
  - Lectura: la mejora depende de la semilla, y la semilla mala es la que más espera con Protect. Con 60 partidas por
    celda, una celda se mueve unos ±12 pts por ruido.
- **A2. `pv7` cambia de formación en la mitad de las partidas de trick room, pero no evita que el rival active TR.**
  - TR activado: H 2.3 36 → 34 %; `htr_arq` 92 → 89 %.
  - La mejor formación depende del piloto del rival, no solo de su equipo:
    - 1624: 89 % contra H 2.3 y 17 % contra `htr_arq`;
    - 3524: 50 % contra H 2.3 y 61 % contra `htr_arq`.
  - La vista previa no ve el piloto, así que mejorar contra uno puede costar contra el otro. Eso explica el −11,7
    frente a H 2.3 y el +12,2 frente a `htr_arq` en trick room.
- **A3. Contra `htr_arq` en trick room, el rival activa TR en el 92 % de las partidas con BC5 y con BC6T.**
  - Ninguno de los dos lo impide. BC6T gana más con TR activo (49 → 56 %).
  - Las derrotas tienen:
    - más ataques tempranos al que pone TR (BC6T 1,60 frente a 0,84 en victorias);
    - mucho menos daño a los demás (186 frente a 300);
    - más Protect con TR activo (3,0 frente a 2,2).
  - Contra H 2.3, TR se activa solo en el 34–38 % de las partidas, pero cuando se activa la victoria baja de ~93 a
    ~75 %.
  - Lectura: la mejora posible está en **jugar bajo TR** (dañar a los demás), no en impedirlo, y concentrarse en el
    que lo pone se asocia a perder. Es asociación, no causa.

**Diseño.**
- Una sola corrida, con partidas nuevas para todos los brazos:
  - semillas de partida s + 1000, que no se solapan con §5.35 ni §5.39 (`policy_diag` usa semilla + 300 000 +
    índice);
  - mismos checkpoints (s0–s2);
  - mismo comando que N2a / N2b / N2c de §4.35;
  - ningún brazo reutiliza partidas.
- Brazos:
  - **C5:** `bc_nivel2/ppo_C5_s{k}`, v2.1b;
  - **BC5:** `bc_nivel2/ppo_BC5_s{k}`, v2.1b;
  - **BC6T:** `bc7/ppo_BC6T_s{k}`, v2.1b;
  - **BC6Tpv7:** BC6T con la vista previa `pv7` (`bc7/preview_ppo/best.pt`).
- Indicadores:
  - N2a: H 2.3 y `htr_arq`, 3 clases × 60 partidas × 3 semillas, con log, para los 4 brazos;
  - N2b: 3 heurísticas + nivel 3, 200 partidas × 3 semillas, para los 4 brazos;
  - N2c: series BO3, 20 por clase × 3 semillas, solo C5 y BC6T.

**Reglas** (cada pregunta se juzga por separado, como en §4.39):

| Id | Pregunta | Regla |
|---|---|---|
| **Q1** | ¿`pv7` suma sobre BC6T? (BC6T → BC6Tpv7) | N2a McNemar unilateral p < 0,05 **y** N2b cota inferior 95 % > −1,5 pts |
| **Q2** | ¿BC6T supera a C5 con partidas nuevas? (réplica confirmatoria de lo descriptivo de §5.39) | N2a McNemar unilateral p < 0,05 **y** N2b cota > −1,5 pts |
| **Q3** | ¿Las series no retroceden? (C5 → BC6T) | N2c cota inferior 95 % > −1,5 pts |
| Q2b *(secundaria, no decide)* | BC6T frente a BC5 | Misma regla que Q2 |

**Descriptivo:** por semilla, por rival × clase y conducta B2 / B3 (trick room + tailwind) de C5 / BC5 frente a BC6T.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-Q1 | BC6Tpv7 mejora a BC6T (Q1) | ~25 % (A2 anticipa el intercambio: gana contra `htr_arq` y pierde contra H 2.3 en trick room; además `pv7` se entrenó con BC5 de piloto) |
| H-Q2 | BC6T supera a C5 en la réplica (Q2) | ~55 % (s2 sin efecto; la repetición mueve unos 4 pts por clase) |
| H-Q2b | BC6T supera a BC5 en la réplica | ~45 % |
| H-Q3 | Las series de BC6T no retroceden (Q3) | ~70 % |

**Siguiente paso fijado de antemano:**
- Si Q2 y Q3 se cumplen, BC6T pasa a ser la receta candidata del baseline 5 para PPO:
  - el lado PPO del tablero (N2a / N2b / N2c) se calcula con BC6T;
  - el tablero oficial no cambia hasta medir DDQN con la misma receta, que lo decide el usuario.
- Si Q1 también se cumple, la candidata es BC6Tpv7.
- Si Q2 no se cumple, la mejora de §5.39 se toma como ruido de corrida y decide el usuario.

**Orden y costo:**
- Pruebas → partidas intercaladas por semilla y brazo → informe `bc8_report.py`.
- Cola `human_bc_bc8_queue.sh` (salida `~/iapsvgc_runs/bc8`, puertos 8720–8725, marca `BC8_DONE`).
- Costo: 84 trabajos de ~5–10 min con 6 en paralelo, ~1,5–2 h.

**Limitaciones:**
- `pv7` usó BC5 s0 como piloto, no BC6T.
- Q1, Q2 y Q3 no se corrigen por multiplicidad entre sí (preguntas distintas, como en §4.39).
- Las partidas siguen siendo `eval` con el equipo fijo del agente (`ddqn_team.txt`).

### 4.41 BC9: BC6T frente a C5 con corridas de entrenamiento nuevas, fijado el 05-12-2026 antes de medir

Decisión del usuario tras §5.40: opción A (más semillas). Solo PPO.

**Por qué.**
- En §5.40 la ventaja de BC6T sobre C5 no se confirmó (+2,2, p = 0,10).
- La semilla s2 no mejora en ninguna de las dos corridas, así que la variación entre corridas de entrenamiento pesa
  más que el ruido de partidas.

**Ajuste de diseño declarado:**
- **Semillas:** PPO v4 solo existe en s0–s2, y no hay bases s3 / s4 sin reentrenar toda la cadena. Las corridas
  nuevas usan semillas de entrenamiento 10, 11 y 12, con arranque desde `ppo_M_s0`, `ppo_M_s1` y `ppo_M_s2`:
  - el diseño queda balanceado (cada base tiene dos corridas de cada brazo);
  - mide la variación del tramo de +1M pasos, no la de la base;
  - la corrida 12 dice si lo de s2 viene de la base o del azar del entrenamiento.
- **Prueba:** la primera mirada (§5.40) ya gastó α = 0,05. Por eso la prueba que decide es una **réplica
  independiente**: solo corridas y partidas nuevas, con α = 0,05. Las 6 corridas juntas quedan como descriptivo y
  no deciden.
- **Partidas:** N2a con **120 partidas por celda** (antes 60), para tener potencia. Con N2a = 2 160 pares, la potencia
  aproximada es ~80 % si el efecto real es +3 pts y ~60 % si es +2,2.

**Brazos y recetas** (sin cambios, +1M pasos cada uno):
- **C5:** receta de §4.35, fases sin `human_bc`.
- **BC6T:** receta de §4.39: `k_tr_arq` al 25 % (fase 0 incluida), `--obs-field-turns 1 --obs-foe-plan 0`.
- Vista previa v2.1b en entrenamiento y evaluación.
- Entrenamientos de uno en uno, intercalados (C5 10, BC6T 10, C5 11…). Con un solo entrenamiento queda ~36 % de CPU
  libre, así que no da para dos a la vez.

**Evaluación** (en `eval`, partidas nuevas: semilla de partida 2000 + 1000·(k − 10), sin solaparse con §5.35, §5.39 ni
§5.40):
- N2a: H 2.3 y `htr_arq`, 3 clases × 120 partidas × 3 corridas, con log;
- N2b: 3 heurísticas + nivel 3, 200 × 3;
- N2c: 20 series por clase × 3.

**Reglas:**

| Id | Regla | Decide |
|---|---|---|
| **R1** | Corridas nuevas: N2a McNemar unilateral p < 0,05 **y** N2b cota inferior 95 % > −1,5 pts | Sí: BC6T > C5 |
| R2 | Corridas nuevas: N2c cota > −1,5 pts | Sí: series sin retroceso |
| D1 | Las 6 corridas agrupadas (N2a, N2b, N2c), efecto por corrida, cuántas de 6 a favor, rival × clase, B2 / B3 | No (descriptivo) |

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-R1 | BC6T > C5 en la réplica (R1) | ~45 % |
| H-R2 | Las series no retroceden (R2) | ~70 % |
| H-12 | La corrida 12 (base s2) tampoco mejora | ~50 % |

**Última mirada.** Esta es la última prueba de BC6T frente a C5. Pase o no, no se repite. Siguiente paso fijado:
- si R1 y R2 se cumplen, BC6T es la receta del baseline 5 para PPO, y se propone medirla con DDQN para el tablero
  (decide el usuario);
- si no, BC6T queda como mejora sobre BC5 sin ventaja confirmada sobre C5, y el usuario decide entre adoptar BC6T
  igual, la opción D (jugar bajo trick room) u otra.

**Orden y costo:**
- Pruebas → humo → 6 entrenamientos (~5,6 h) → evaluación (~1–1,2 h) → informe `bc9_report.py`.
- Cola `human_bc_bc9_queue.sh` (salida `~/iapsvgc_runs/bc9`, puertos 8730–8735, marca `BC9_DONE`).
- Unas 7 h en total.

**Limitaciones:**
- Las corridas nuevas comparten base con las viejas.
- Un N2a de 120 partidas no es el mismo tamaño que en el tablero (60). Es un desvío declarado, solo para esta réplica.
- Equipo del agente fijo (`ddqn_team.txt`).

**Incidente de ejecución, declarado el 06-12-2026 (no cambia criterios):**
- Los 6 entrenamientos terminaron bien (05-12, 19:39 → 06-12, 01:51).
- **Las 42 evaluaciones fallaron al arrancar.** En `diag_port`, el checkpoint se armaba con `$3`/`$4` después de
  `shift 7` (ruta `ppo_--series_s--games/final.pt`).
- El informe salió sin datos ("Regla principal: no se cumple"). **Ese resultado no vale y no se mira.**
- **Corrección** `02a8b6b`: `$arm`/`$k`. Se repite **solo la evaluación**, con las mismas semillas y los mismos
  criterios, en el worktree congelado `bc29` (marca `BC9B_DONE`).
- **Orden** (de a un método en el servidor): BC10 (ya entrenando) → evaluación de BC9 → BC11. BC11 se detuvo mientras
  solo esperaba y se relanzó en `bc29` para esperar a `BC9B_DONE`.

### 4.42 BC10, opción D: currículo de trick room, fijado el 05-12-2026 antes de medir

Decisión del usuario tras el anexo de §5.40: preparar la opción D con un currículo de trick room. Solo PPO.

**Objetivo (en palabras del usuario):** mejorar el BC como compañero de entrenamiento y validar que PPO juega mejor
ante arquetipos gracias a entrenar con el BC.

**Correcciones declaradas antes de medir** (mismo día, decisiones del usuario; no se había corrido nada):
1. **Opción 1.** La primera versión subía el TR también contra `greedy_joint` de nivel 3 / 4, y entonces una mejora no
   podría atribuirse al BC. Ahora el currículo actúa **solo en las partidas contra el BC**
   (`RL_TR_CURRICULUM_FOES=human_bc`), con p = 0,6 en lugar de 0,4, para compensar que actúa en menos pasos.
2. **Comparación con C5.** Para validar el efecto del BC, se agrega la regla R-D3 (C5 → BC6TR). C5 de las mismas 6
   semillas ya existe (s0–s2 de §5.35 y s10–s12 de BC9) y solo se evalúa de nuevo.

**Por qué** (anexo de §5.40 y criterio del usuario):
- Contra `htr_arq`, ningún brazo hace Fake Out al que pone el TR en el turno 1 (0 %, con Raichu o Rillaboom de
  entrada en el 50 % de las partidas).
- Bajo TR casi no se usa prioridad (0–2 %), y ~40 % de los ataques van al que lo pone, que suele tener poco poder
  ofensivo.
- **Causa probable: poca exposición.**
  - Solo 13 de los 200 equipos de entrenamiento son de clase trick room (6,5 %; en `eval` son 10 de 100).
  - `k_tr_arq` sortea el equipo de forma uniforme, y el nivel 4 sube el TR solo al 13 %.
  - En total, el agente juega contra TR bien ejecutado en ~3–5 % de los pasos.

**Intervención (una sola).**
- **BC6TR = receta BC6T + `RL_TR_CURRICULUM=0.6` con `RL_TR_CURRICULUM_FOES=human_bc`.**
  - Solo en las partidas contra el BC (`k_tr_arq`), el equipo rival se sortea entre los equipos trick room del grupo
    de entrenamiento con probabilidad 0,6. Si no, y contra todos los demás rivales, se usa el sorteo de siempre.
  - Solo en `train` / `fit`: la evaluación no cambia.
  - Con la variable apagada no se consume ningún número aleatorio del sorteo de siempre (generador propio).
- **Exposición a TR:** el BC pasa a jugar TR en ~15 % de los pasos (25 % × 0,6), además del ~3–5 % de siempre contra
  los otros rivales.
- **No se cambia:** recompensa, observación, fases, pasos (+1M) ni vista previa (v2.1b).
- **p = 0,6 se fija de antemano, sin ajuste.** Concentra la exposición en el BC y deja un 40 % de sus partidas con las
  clases de siempre. Una rampa (más TR al principio) se descartó, para no sumar otra variable.
- **Atribución:** como los demás rivales no cambian, una mejora frente a BC6T se debe a cómo se usa el BC.

**Corridas.**
- BC6TR con semillas de entrenamiento 0, 1, 2, 10, 11 y 12 (arranque `ppo_M_s{k mod 10}`), de uno en uno.
- Se compara con **BC6T de las mismas semillas** (s0–s2 de §5.39, s10–s12 de BC9).
- **C5 de las mismas semillas** (s0–s2 de §5.35, s10–s12 de BC9) se evalúa como control sin BC.
- Los 18 checkpoints (C5, BC6T, BC6TR) se evalúan de nuevo en esta corrida, con partidas nuevas (semilla de partida
  5000 + 1000·índice, sin solaparse con corridas anteriores):
  - N2a: H 2.3 y `htr_arq`, 3 clases × 120 partidas, con log;
  - N2b: 200 partidas;
  - N2c: 20 series por clase.
- La cola espera a que termine BC9 (de a un método en el servidor; necesita BC6T s10–s12).

**Reglas (BC6T → BC6TR):**

| Id | Regla | Decide |
|---|---|---|
| **R-D1** | N2a **solo trick room** (H 2.3 + `htr_arq`, 6 corridas, 1 440 pares): McNemar unilateral p < 0,05 | Sí |
| **R-D2** | Sin retroceso: N2a de las 3 clases con cota inferior 95 % > −1,5 pts **y** N2b con cota > −1,5 pts | Sí |
| | **BC6TR mejora si se cumplen R-D1 y R-D2** | |
| **R-D3** | **Pregunta del baseline 5** (C5 → BC6TR): N2a de las 3 clases con McNemar unilateral p < 0,05 **y** N2b con cota > −1,5 pts | Sí: entrenar con el BC (mejorado) hace mejor a PPO ante arquetipos |
| S1 | N2a de las 3 clases mejora frente a BC6T (p < 0,05) | No (secundaria) |
| S2 | N2c con cota > −1,5 | No (secundaria) |

**Mecanismo** (descriptivo, contra `htr_arq` en trick room, `tr_phase`), con direcciones fijadas de antemano:
- Fake Out en el turno 1 al que pone el TR (si puede) ↑;
- prioridad durante el TR ↑;
- % de ataques al que pone el TR durante el TR ↓;
- daño a los demás durante el TR ↑;
- Protect durante el TR ↓;
- % de ataques al que lo pone en el último turno del TR ↑;
- TR activado en el turno 1 ↓.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-D1 | R-D1: mejora en trick room | ~45 % |
| H-D2 | R-D2: sin retroceso en las otras clases ni en N2b | ~65 % |
| H-D3 | Fake Out en el turno 1 al que pone sube de 0 a > 10 % de las partidas en que puede | ~35 % (la vista previa no cambia, y Raichu de entrada prefiere Zap Cannon) |
| H-D4 | S1: mejora en las 3 clases frente a BC6T | ~25 % |
| H-D5 | R-D3: BC6TR > C5 | ~40 % (BC6T frente a C5 dio +2,2 en §5.40; BC6TR necesita sumar en trick room sin perder en el resto) |

**Siguiente paso fijado:**
- Si BC6TR mejora (R-D1 y R-D2) y R-D3 se cumple, la validación del baseline 5 queda lograda para PPO: BC6TR pasa a ser
  la receta y se propone medir DDQN con ella (decide el usuario).
- Si BC6TR mejora pero R-D3 no, el BC mejorado ayuda frente a BC6T pero no alcanza para superar a C5. Decide el usuario.
- Si R-D1 se cumple pero R-D2 no, se informa el intercambio y decide el usuario.
- Si R-D1 no se cumple, el currículo de exposición no basta, y el usuario decide (por ejemplo, vista previa con líderes
  de Fake Out contra TR, o una recompensa).

**Orden y costo:**
- Espera a BC9 → pruebas → humo (currículo al 100 %, solo `human_bc`) → 6 entrenamientos (~5,6 h) → evaluación de 18
  checkpoints (~3 h) → informe `bc10_report.py`.
- Unas 9 h en total.
- Cola `human_bc_bc10_queue.sh` (salida `~/iapsvgc_runs/bc10`, puertos 8740–8745, marca `BC10_DONE`).

**Limitaciones:**
- Solo 13 equipos TR de entrenamiento: puede memorizarlos. La evaluación usa los 10 de `eval`, que no se vieron.
- La vista previa sigue siendo la v2.1b, así que los líderes no cambian.
- El valor de p no se ajusta.
- BC6T s0–s2 se entrenó en otro commit (misma receta; los cambios posteriores no tocan el entrenamiento con la variable
  apagada).

### 4.43 BC11: regla de plan de tailwind en el compañero BC, fijado el 05-12-2026 antes de medir

Pedido del usuario tras el anexo 2 de §5.40: preparar el pre-registro de la regla de plan de tailwind. Solo PPO. Mismo
objetivo que §4.42: mejorar el BC como compañero de entrenamiento y validar que PPO juega mejor ante arquetipos gracias
a entrenar con él. **Encolada el 05-12-2026 a las 20:59 por decisión del usuario** (worktree congelado `bc28` en
`d80b1ff`, con vigía de caché); espera a que termine BC10.

**Por qué** (anexo 2 de §5.40 y §5.29):
- **El BC casi no ejecuta su tailwind.**
  - En evaluación, el tailwind rival se activa en ~1/3 de las partidas contra `htr_arq` y en < 10 % contra H 2.3.
  - En §5.29, con la regla `tr`, el BC ejecuta el plan tailwind en el 46,7 % de las partidas (`val`); con la regla
    `plan` (todos los planes), en el 95,6 %.
  - El compañero `k_tr_arq` usa la regla `tr`, que solo fuerza Trick Room. Así, el agente casi no entrena contra un
    tailwind bien ejecutado, aunque **tailwind es la clase más común**: 107 de los 200 equipos de entrenamiento y 57 de
    los 100 de `eval`.
- **Respuestas específicas poco usadas** contra `htr_arq`:
  - Tailwind propio como respuesta: 4–7 % de las partidas;
  - velocidades igualadas: ≤ 12 % de los turnos;
  - Fake Out al que pone: 14–27 %.
- C5 pierde ~12 pts de victoria cuando el rival logra el tailwind (58 frente a 70 %). BC6T no (68 frente a 67 %), pero
  son solo 65 partidas.
- **Por qué no la regla `plan` completa:** clima ya se juega bien (77–83 %, §5.40 anexo 2), y en §5.29 la regla `plan`
  dejó al BC ~3 pts más fácil para PPO v4. Solo se suma tailwind, la clase con el hueco.

**Intervención (una sola).**
- **Nuevo modo `HUMAN_BC_PLAN=trtw`** (`showdown/human_bc/foe.py`):
  - fuerza Trick Room si el plan del equipo es trick room (igual que `tr`);
  - fuerza Tailwind si el plan es tailwind y no está activo de su lado;
  - clima y campo quedan al BC, como en `tr`.
  - Fuerza un hueco y el BC elige el otro, como en §4.29 / §4.34. Con `tr` o sin variable, nada cambia.
- **BC6TW = receta BC6T con el compañero `k_tw_arq`** (= `k_tr_arq` con `HUMAN_BC_PLAN=trtw`).
  - Sin currículo de TR: así se aísla la regla, y el resultado no depende de BC10. Combinar ambas es otro paso.
  - Exposición: el BC juega el 25 % de los pasos, y ~53 % de sus equipos son de clase tailwind. Así, el agente ve un
    tailwind forzado en ~13 % de los pasos.
- **No se cambia:** recompensa, observación, fases, pasos (+1M), vista previa (v2.1b) ni los otros rivales.
- **Atribución:** solo cambia el BC, así que una mejora frente a BC6T se debe al BC.

**Corridas.**
- BC6TW con semillas de entrenamiento 0, 1, 2, 10, 11 y 12 (arranque `ppo_M_s{k mod 10}`), de uno en uno.
- Se compara con **BC6T** y **C5** de las mismas semillas (s0–s2 de §5.39 / §5.35, s10–s12 de BC9).
- Los 18 checkpoints se evalúan de nuevo con partidas nuevas: semilla de partida 11000 + 1000·índice (N2tw: +500), sin
  solaparse con corridas anteriores.
  - N2a: H 2.3 y `htr_arq`, 3 clases × 120 partidas, con log;
  - **N2tw:** clase tailwind contra **`htw_arq`** (= `htr_arq` con `HUMAN_BC_PLAN=trtw`: M0, τ = 0, el rival sí pone
    su tailwind), 120 partidas pareadas, con log;
  - N2b: 200 partidas;
  - N2c: 20 series por clase.
- La cola espera a que termine BC10 (de a un método en el servidor).

**Por qué dos pruebas de tailwind:**
- N2a es el indicador del tablero, pero su rival casi no pone el tailwind: una mejor respuesta al tailwind se diluye.
- N2tw mide justo esa respuesta.
- Se usan las dos con corrección de Holm, que vale con cualquier dependencia entre ellas.

**Reglas (BC6T → BC6TW):**

| Id | Regla | Decide |
|---|---|---|
| **R-W1a** | N2a **solo tailwind** (H 2.3 + `htr_arq`, 6 corridas, 1 440 pares): McNemar unilateral | Con Holm |
| **R-W1b** | N2tw (tailwind contra `htw_arq`, 720 pares): McNemar unilateral | Con Holm |
| **R-W1** | Se cumple si R-W1a o R-W1b se rechaza con Holm (α = 0,05: la menor p < 0,025, la otra p < 0,05) | Sí |
| **R-W2** | Sin retroceso: N2a de las 3 clases con cota inferior 95 % > −1,5 pts **y** N2b con cota > −1,5 pts | Sí |
| | **BC6TW mejora si se cumplen R-W1 y R-W2** | |
| **R-W3** | **Pregunta del baseline 5** (C5 → BC6TW): N2a de las 3 clases con McNemar unilateral p < 0,05 **y** N2b con cota > −1,5 pts | Sí: entrenar con el BC (mejorado) hace mejor a PPO ante arquetipos |
| S1 | N2a de las 3 clases mejora frente a BC6T (p < 0,05) | No (secundaria) |
| S2 | N2c con cota > −1,5 | No (secundaria) |

**Comprobación de la regla** (antes de leer R-W1b):
- Tailwind rival activado contra `htw_arq` en ≥ 60 % de las partidas, en los 3 brazos.
- Decisiones forzadas > 0 (contador `plan` de `policy_diag`).
- Si no se cumple, R-W1b se informa pero se declara poco informativa.

**Mecanismo** (descriptivo, `plan_phase`, clase tailwind contra `htr_arq` y `htw_arq`), con direcciones fijadas de
antemano para BC6TW frente a BC6T:
- Fake Out en el turno 1 al que pone (si puede) ↑;
- KO al que pone en t ≤ 2 ↑;
- Tailwind propio con el tailwind rival activo ↑;
- % de turnos de tailwind rival con velocidades igualadas ↑;
- % de ataques a los que aprovechan durante el tailwind ↑;
- la brecha de victoria con / sin tailwind rival ↓.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-W1 | R-W1: mejora en tailwind (alguna de las dos pruebas) | ~40 % (más probable en N2tw que en N2a) |
| H-W2 | R-W2: sin retroceso | ~65 % |
| H-W3 | Tailwind propio con el rival activo sube de ~5 % a > 10 % de las partidas contra `htw_arq` | ~35 % (Staraptor no siempre está en el campo) |
| H-W4 | S1: mejora en las 3 clases frente a BC6T | ~20 % |
| H-W5 | R-W3: BC6TW > C5 | ~35 % (BC6T frente a C5 dio +2,2 en §5.40) |

**Siguiente paso fijado:**
- Si BC6TW mejora (R-W1 y R-W2) y R-W3 se cumple, la validación del baseline 5 queda lograda para PPO con BC6TW.
  - Si BC10 también mejoró, se propone combinar `trtw` y el currículo de TR (decide el usuario).
  - Si no, BC6TW pasa a ser la receta y se propone medir DDQN (decide el usuario).
- Si BC6TW mejora pero R-W3 no, el BC mejorado ayuda frente a BC6T pero no alcanza para superar a C5. Decide el usuario.
- Si R-W1 se cumple pero R-W2 no, se informa el intercambio y decide el usuario.
- Si R-W1 no se cumple, exponer a un tailwind bien ejecutado no basta. El hueco de la clase es de juego general
  (§5.40, anexo 2).

**Orden y costo:**
- Espera a BC10 → pruebas → humo (3k pasos con `k_tw_arq`, y 4 partidas contra `htw_arq` que deben tener decisiones
  forzadas) → 6 entrenamientos (~5,6 h) → evaluación de 18 checkpoints con N2tw (~3,5 h) → informe `bc11_report.py`.
- Unas 9,5 h en total.
- Cola `human_bc_bc11_queue.sh` (salida `~/iapsvgc_runs/bc11`, puertos 8740–8745, marca `BC11_DONE`).

**Limitaciones:**
- `htw_arq` es un rival nuevo, construido con la misma regla que el compañero de entrenamiento (aunque con M0 y τ = 0,
  y equipos de `eval`). R-W1b puede favorecer a BC6TW por parecido de estilo. Por eso R-W1a, el indicador de siempre,
  también cuenta, y N2b controla que no se pierda juego general.
- La vista previa sigue siendo la v2.1b: si Staraptor no sale, el agente no puede responder con su propio Tailwind.
- BC6T s0–s2 y C5 s0–s2 se entrenaron en otros commits (misma receta; con `HUMAN_BC_PLAN=tr` nada cambia).

### 4.44 BC12: vista previa ante trick room y apoyo al TR en el BC, fijado el 06-12-2026 antes de medir

Decisión del usuario tras el anexo de §5.42: preparar el pre-registro de las dos propuestas implementadas y encolarlo
detrás de BC11. Solo PPO. Mismo objetivo: mejorar el BC como compañero y que PPO juegue mejor ante arquetipos
(aquí, trick room).

**Por qué** (anexo de §5.42):
- Contra `htr_arq` en TR, la victoria es de 53–57 % cuando el rival tiene un bloqueador de prioridad (70 % de las
  partidas): el TR es casi inevitable, y la vista previa (v2.1b, igual en todos los brazos) trae a los rápidos
  (Arcanine-H 86–89 %, Staraptor ~80 %).
- Los equipos TR humanos protegen al que pone el TR (11 de 13 llevan Fake Out), y la regla del BC deja ese hueco al azar
  del BC.
- No se aumentan los equipos TR: según el usuario, el meta actual tiene poca variedad.

**Base: BC6TR** (§5.42, R-D3 ✅), las 6 corridas de BC10 (semillas 0, 1, 2, 10, 11, 12). Las dos partes cambian una
sola cosa cada una respecto de BC6TR.

**Parte T: vista previa ante TR** (`PREVIEW_TR_CURRICULUM`).
- Dos vistas previas reentrenadas desde v2.1b, **iguales salvo el currículo**:
  - `pvC` (p = 0) y `pvTR` (p = 0,5: la mitad de los rivales de la vista previa son equipos TR del grupo `fit`);
  - piloto de combate BC6TR s0, rivales `greedy_joint`, nivel 3, nivel 4 y expectimax en rotación (como `pv7`; los
    niveles 3 / 4 ejecutan el plan TR), 100 actualizaciones, semilla 0;
  - se usa **`final.pt`** de cada una: el `best.pt` se elige en contextos sorteados con el mismo currículo, lo que sería
    desigual entre `pvC` y `pvTR`.
- Se evalúan los 6 checkpoints BC6TR con v2.1b (`BC6TR`), con `pvC` (`BC6TRpvC`) y con `pvTR` (`BC6TRpvTR`).

**Parte S: apoyo al TR en el BC** (`HUMAN_BC_TR_SUPPORT`).
- **BC6TRS = receta BC6TR** (currículo de TR 0,6 contra el BC) **con el compañero `k_tr_arq` con
  `HUMAN_BC_TR_SUPPORT=1`**. Mientras el BC pone el TR, su compañero hace Fake Out (primer turno) al rival más ofensivo
  que no sea Fantasma, o Follow Me / Rage Powder.
- Se mantiene el currículo de TR porque el apoyo solo actúa en partidas TR: sin él, el agente lo vería en ~1,6 % de
  los pasos.
- 6 entrenamientos (semillas 0, 1, 2, 10, 11, 12, arranque `ppo_M_s{k mod 10}`), vista previa v2.1b.
- **El rival de evaluación no cambia** (`htr_arq` sin apoyo, H 2.3): el apoyo es solo del compañero de entrenamiento.

**Evaluación.**
- 30 combinaciones: BC6TR con v2.1b / `pvC` / `pvTR`, BC6TRS y C5, por 6 corridas.
- Todas con las mismas partidas (semilla 17000 + 1000·índice, sin solaparse con corridas anteriores), así que los pares
  se arman entre brazos de esta corrida.
- N2a: H 2.3 y `htr_arq`, 3 clases × 120 partidas, con log; N2b: 200 partidas; N2c: 20 series por clase.

**Reglas:**

| Id | Parte | Regla | Decide |
|---|---|---|---|
| **R-T1** | T | BC6TR → BC6TRpvTR, N2a **trick room** (1 440 pares): McNemar unilateral p < 0,05 | Sí |
| **R-T2** | T | Sin retroceso: N2a de las 3 clases y N2b con cota inferior 95 % > −1,5 pts | Sí |
| | | **La vista previa ante TR mejora si R-T1 y R-T2** | |
| R-T3 | T | Atribución: BC6TRpvC → BC6TRpvTR en trick room, p < 0,05 (¿la mejora es por el currículo o por reentrenar?) | Interpretación |
| **R-S1** | S | BC6TR → BC6TRS, N2a **trick room**: McNemar unilateral p < 0,05 | Sí |
| **R-S2** | S | Sin retroceso: N2a de las 3 clases y N2b con cota > −1,5 pts | Sí |
| | | **El apoyo al TR mejora si R-S1 y R-S2** | |
| **R-S3** | S | Pregunta del baseline 5 (C5 → BC6TRS): N2a de las 3 clases p < 0,05 **y** N2b cota > −1,5 | Sí |
| S1 / S2 | T y S | N2a de las 3 clases mejora (p < 0,05); N2c con cota > −1,5 | No (secundarias) |

Las dos partes responden preguntas distintas y se deciden por separado, cada una con α = 0,05.

**Mecanismo** (descriptivo, `tr_phase` v2 contra `htr_arq` en trick room), con direcciones fijadas de antemano:
- parte T: más lentos traídos (Primarina, Gholdengo, Rillaboom) ↑, menos rápidos (Arcanine-H, Staraptor, Raichu) ↓,
  victoria con bloqueo ↑;
- parte S: victoria sin bloqueo ↑ (el TR protegido es más difícil de cortar), victoria con bloqueo ↑, % de turnos
  gastados durante el TR (Protect o cambio) ↑.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-T1 | R-T1: la vista previa ante TR mejora trick room | ~40 % (`pv6` / `pv7` no mejoraron; aquí el objetivo es más acotado) |
| H-T2 | R-T2: sin retroceso con `pvTR` | ~55 % (`pv6` se sobreajustó al nivel 4) |
| H-T3 | `pvTR` trae más lentos que v2.1b (+10 pts o más) | ~60 % |
| H-S1 | R-S1: el apoyo al TR mejora trick room | ~30 % (el currículo solo ya subió +1,7, n. s.) |
| H-S2 | R-S2: sin retroceso con BC6TRS | ~65 % |
| H-S3 | R-S3: BC6TRS > C5 | ~45 % (BC6TR > C5 ya se cumplió en §5.42) |

**Siguiente paso fijado:**
- Si una parte mejora, pasa a la receta. Si mejoran las dos, se propone combinarlas (BC6TRS con `pvTR`) y medirlo.
  Decide el usuario.
- Si R-T1 se cumple pero R-T3 no, la mejora viene de reentrenar la vista previa con el piloto BC6TR, no del
  currículo. Se informa así.
- Si ninguna mejora, el hueco con bloqueo queda en el juego durante el TR. Decide el usuario.

**Orden y costo:**
- Espera a BC11 → rehace el informe de BC11 con el código corregido (`90ca7b6`) → pruebas → humo (vista previa,
  entrenamiento corto, 24 partidas con decisiones de apoyo > 0) → 2 vistas previas (~1,8 h) → 6 entrenamientos
  (~6,4 h) → 30 evaluaciones (~4,7 h) → informe `bc12_report.py`.
- Unas 13 h en total.
- Cola `human_bc_bc12_queue.sh` (salida `~/iapsvgc_runs/bc12`, puertos 8750–8755, marca `BC12_DONE`).

**Limitaciones:**
- La vista previa se entrena contra heurísticos (el BC no se puede usar como rival de la vista previa). Los niveles
  3 / 4 ejecutan el plan TR, pero no como un humano.
- Las vistas previas usan una sola semilla de entrenamiento: la varianza entre corridas de la vista previa no se mide.
- Solo 13 equipos TR de entrenamiento (no hay más en el meta, según el usuario).

### 4.45 BC13: ¿dejar fuera a Primarina contra equipos de sol mejora?, fijado el 06-12-2026 antes de medir

Decisión del usuario tras el anexo 2 de §5.42: preparar la prueba 1 (directa y barata) y encolarla detrás de BC12.
Solo PPO, diagnóstico de la vista previa.

**Por qué:**
- Contra sol (todos los equipos de sol de `eval` usan Charizard-Mega-Y), la vista previa v2.1b trae a Primarina y abre
  con ella en el 100 % de las partidas. La victoria cae a 67 % contra `htr_arq` (85 % con lluvia).
- La vista previa ve la Mega y la marca de sol, pero no aplica el clima rival a los movimientos propios (anexo de
  §5.42, auditoría de Mega).
- En entrenamiento hay solo 2 equipos de sol puro y 3 de sol + lluvia (de 200); en `eval`, 2 y 4.

**Intervención (una sola):** `PREVIEW_EXCLUDE=primarina` (`frozen_preview.py`). La vista previa v2.1b no puede traer a
Primarina y elige su mejor formación entre las otras cinco. Solo diagnóstico; no se propone como regla del agente.

**Corridas:**
- BC6TR s0, s1, s2, s10, s11, s12 (de BC10), sin entrenar nada.
- Rivales H 2.3 y `htr_arq`, solo con los equipos de clima de `eval` que ponen sol (`--foe-weather sun`, por habilidad
  efectiva, Mega incluida: 6 equipos).
- 120 partidas pareadas por rival y corrida, con log, mismas partidas en los dos brazos (semilla 23000 + 1000·índice):
  - `BC6TRsol`: v2.1b tal cual;
  - `BC6TRsinP`: v2.1b sin Primarina.

**Regla:**

| Id | Regla | Decide |
|---|---|---|
| **R-P1** | `BC6TRsol` → `BC6TRsinP` (1 440 pares): McNemar unilateral p < 0,05 | Sí: dejar fuera a Primarina contra sol es mejor, y la vista previa necesita la corrección de fondo (opción 2) |
| — | Si la diferencia va en contra con p bilateral < 0,05 | Primarina es la buena elección contra sol; el 67 % se explica por otra cosa |

**Secundarias:** por rival, por corrida, y victoria según si el sol llegó a ponerse. **Mecanismo:** especies traídas y
de entrada en cada brazo.

**Hipótesis:** H-P1 (R-P1 se cumple) ~45 %. Primarina sigue siendo fuerte en los equipos de sol + lluvia, y Moonblast no
depende del clima.

**Siguiente paso fijado:**
- Si R-P1 se cumple, se propone la opción 2: aplicar en la vista previa los efectos de campo de las Mega y de los que
  ponen clima / campo / aura (ver la auditoría), y reentrenarla. Decide el usuario.
- Si no, no se toca la vista previa por el sol.

**Orden y costo:** espera a BC12 → pruebas → humo (4 partidas, la exclusión queda en el json) → 12 evaluaciones (~30
min) → informe `bc13_report.py`. Cola `human_bc_bc13_queue.sh` (salida `~/iapsvgc_runs/bc13`, puertos 8760–8765, marca
`BC13_DONE`).

**Limitaciones:**
- Solo 6 equipos de sol en `eval`, 4 de ellos también con lluvia.
- Mide la vista previa v2.1b con BC6TR: la mejor formación sin Primarina la elige la misma red, que no entiende el sol.

### 4.46 Línea Reg M-D: C5 frente a la receta BC en M-D con el pool v2, fijado el 06-12-2026 antes de medir

Decisión del usuario del 06-12-2026: empezar a entrenar en Reg M-D apenas termine la cola actual (BC11 → BC12 → BC13),
sin quitar los equipos ni las partidas de M-C, con más peso para M-D. Solo PPO. Mismo objetivo de siempre: mejorar el BC
como compañero de entrenamiento y validar que PPO juega mejor ante arquetipos gracias a entrenar con él, ahora en M-D.
Detalles de datos, pool y pesos en `human_bc_spec.md` §22 (0.43).

**Entorno (todo el experimento).**
- Motor M-D (Showdown `7aa073fb2`, damage-calc `70dfff3`) en la carpeta M-D del servidor; `CHAMPIONS_DEX=md`,
  `PREVIEW_VOCAB=md`.
- Pool v2 (`PS_TEAM_POOL=v2`: 200 `train` con 31 M-D, 100 `eval` con 16 M-D, `fit` 170).
- Rival de entrenamiento con equipo M-D al 30 % (`PS_TEAM_MD_PROB=0.3`). Equipo propio: el de siempre
  (`ddqn_team.txt`, legal en M-D).

**Pasos que no dependen de la cola actual** (se fijan ya):
1. Conjunto M-D con el conversor M-D (mismas banderas que `human_bc_dataset_plan`), unido al M-C.
2. BC M-D con la receta del paso 3 (§4.32): m1 (`--plan-obs`), m2 (+ `--rating-cond`), m3 (m2 afinado en clima y
   trick room).
   - Cuota M-D del 25 % del peso; rating M-D en escala M-C por percentil (decisión del usuario).
   - Sin paso de elección: el compañero de entrenamiento es m3 (τ = 1, top-p 0,95, regla `tr`, vista previa `arq`),
     como `k_tr_arq`.
   - El rival de evaluación `htr_md` es m1 (τ = 0, regla `tr`, vista previa `arq`): hace el papel de M0 en `htr_arq`
     (modelo sin rating ni afinado).
3. Vista previa del BC desde v2.1b con pesos ensanchados al vocabulario M-D.
4. Vista previa del agente `pvMD`: desde v2.1b ensanchada, piloto BC6TR s0, rivales `greedy_joint`, nivel 3, nivel 4 y
   expectimax, 100 actualizaciones, grupo `fit`, se usa `final.pt` (receta de `pvC` / `pvTR`, §4.44). La misma para
   los dos brazos entrenados.

**Reglas condicionales** (fijadas antes de ver BC11, BC12 y M-D; `md_report --decide` → `decision.json`):

| Qué | Regla |
|---|---|
| Compañero BC | Con apoyo al TR (`HUMAN_BC_TR_SUPPORT=1`, receta BC6TRS) solo si BC12 parte S mejora (R-S1 y R-S2); si no, BC6TR |
| Currículo de TR de `pvMD` | 0,5 solo si BC12 parte T mejora (R-T1 y R-T2); si no, 0 |
| Regla `trtw` (BC11) | No entra sola: BC6TW se mide frente a BC6T, no frente a BC6TR. Si mejora, se propone al usuario para la versión siguiente |
| BC13 | Solo diagnóstico, no cambia nada |
| Sin `bc12.json` | BC6TR y currículo 0; se declara el desvío en el registro |

**Brazos** (6 corridas cada uno, semillas 0, 1, 2, 10, 11, 12, arranque `ppo_M_s{k mod 10}`, +1M pasos, vista previa
`pvMD`):
- **C5MD**: receta C5 (sin BC; fases y banderas de §4.35) entrenada en M-D;
- **BCMD**: receta BC6TR (o BC6TRS por la regla) con el BC M-D como compañero (25 % de los pasos, currículo de TR 0,6
  contra el BC, `--obs-field-turns 1`), entrenada en M-D;
- **BC6TRmc** (solo evaluación): los checkpoints BC6TR de M-C (BC10) con la vista previa v2.1b, sin reentrenar.

**Evaluación.** Mismas partidas para los tres brazos (semilla 29000 + 1000·índice; N2md: +500), equipos rivales de
`eval` del pool v2:
- N2a: H 2.3 y `htr_md`, 3 clases × 120 partidas pareadas, con log;
- N2b: 200 partidas contra `greedy_solo`, `greedy_joint`, expectimax y nivel 3;
- **N2md:** H 2.3 y `htr_md` solo con los 16 equipos M-D de `eval` (`--foe-regulation md`), 120 partidas pareadas;
- N2c: 20 series por clase.

**Reglas:**

| Id | Regla | Decide |
|---|---|---|
| **R-MD1** | C5MD → BCMD: N2a de las 3 clases (4 320 pares: 1 440 por clase) McNemar unilateral p < 0,05 **y** N2b con cota inferior 95 % > −1,5 pts | Sí: en M-D, entrenar con el BC hace mejor a PPO ante arquetipos |
| S-MD1 | C5MD → BCMD en N2md, p < 0,05 | No (secundaria) |
| S-MD2 | C5MD → BCMD en N2c, cota > −1,5 | No (secundaria) |
| S-MD3 | BC6TRmc → BCMD en N2a de las 3 clases (y N2b, N2md, descriptivos) | No: ¿reentrenar en M-D suma frente a transferir los checkpoints M-C? |

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-MD1 | R-MD1 se cumple | ~40 % (en M-C, R-D3 dio +2,2 con p = 0,005; el BC M-D es casi todo M-C) |
| H-MD2 | S-MD1: también contra los equipos M-D | ~25 % (16 equipos, pocos pares discordantes) |
| H-MD3 | S-MD3: BCMD > BC6TRmc en N2a | ~45 % (misma receta; el entorno M-D cambia poco para el equipo propio) |

**Siguiente paso fijado:**
- Si R-MD1 se cumple, la receta BC (con la configuración de `decision.json`) pasa a ser la base de la línea M-D. Se
  proponen DDQN y un pool v3 cuando haya más equipos M-D. Decide el usuario.
- Si no, se informa por clase y por regulación del rival, y decide el usuario.
- Si BC11 mejoró, se propone sumar `trtw` en la versión siguiente.

**Orden y costo:**
- Espera `BC13_DONE` → reglas condicionales → pruebas → conjunto M-D (~1 min) y unión → BC m1 / m2 / m3 y vista previa
  del BC (~3–4 h) → `pvMD` (~1 h) → humo (3k pasos y 4 partidas estrictas contra rivales M-D) → 12 entrenamientos
  (~15 h) → evaluación de 18 checkpoints (~4 h) → informe `md_report.py`.
- Unas 24 h en total.
- Cola `md_line_queue.sh` (carpeta M-D, salida `~/iapsvgc_runs/md1`, puertos 8770–8775, calculadora 8799 con caché
  propia, marca `MD_DONE`).

**Limitaciones:**
- **Muy pocos datos M-D:** 1 965 muestras de 50 jugadores (1,1 % del conjunto). Con la cuota del 25 %, cada muestra M-D
  pesa ~30 veces más; el tope de 3 % por jugador limita, pero hay riesgo de sobreajuste a esos jugadores.
- La observación de combate usa el vocabulario M-C: PPO y el BC ven las especies, objetos y habilidades nuevas como
  desconocidas (aunque sí ven sus efectos). Solo las vistas previas tienen el vocabulario M-D.
- El pool v2 no tiene equipos con Heatran, Latias, Latios ni Tatsugiri.
- El rival `htr_md` es otro modelo que `htr_arq`: los niveles de victoria no se comparan con los de M-C.
- C5MD y BCMD difieren en el compañero BC, el currículo de TR y `--obs-field-turns` (la receta completa, como en R-D3).
  La pregunta es por la receta, no por cada parte.
- `pvMD` usa una sola semilla de entrenamiento.

### 4.47 Línea Reg M-D, versión 2: BCMDW (receta M-D + regla de tailwind), fijado el 06-12-2026 antes de medir

Pedido del usuario tras §5.43: preparar BC6TRW como versión 2 de la línea M-D. Solo PPO. **Preparado, no encolado**:
se lanza con el OK del usuario.

**Por qué** (§5.43 y §5.42):
- BC6TR (currículo de TR) y BC6TW (regla de tailwind) superan a C5 en M-C (+2,2 y +2,6) y atacan huecos distintos.
- En M-C, BC6TW no alcanzó a BC6T en tailwind (R-W1a p = 0,030, con Holm pedía < 0,025), pero el mecanismo fue claro:
  el Fake Out al que pone el tailwind pasó de 19 a 35–37 %.
- La combinación se mide en M-D, no en M-C: la línea M-C está por cerrarse y la regla condicional de §4.46 deja
  `trtw` fuera de md1.

**Intervención (una sola):**
- **BCMDW** = receta BCMD de md1 (§4.46: BC M-D m3 como compañero, currículo de TR 0,6, `--obs-field-turns 1`, y apoyo
  al TR solo si `md1/decision.json` lo activó) **con `HUMAN_BC_PLAN=trtw`** en el compañero en lugar de `tr`.
- Fuerza Trick Room o Tailwind si es el plan del equipo; clima y campo quedan al BC.
- **No cambia:** BC M-D (el mismo de md1, sin las partidas M-D nuevas de esta semana), vista previa `pvMD`, pool v2,
  rival M-D al 30 %, cuota M-D 25 %, recompensa, observación, fases, pasos (+1M) ni arranques (`ppo_M_s{k mod 10}`).

**Corridas:**
- 6 entrenamientos BCMDW (semillas 0, 1, 2, 10, 11, 12), de uno en uno.
- Evaluación de C5MD, BCMD (checkpoints de md1) y BCMDW con partidas nuevas, las mismas para los tres brazos:
  semilla 35000 + 1000·índice; N2tw +500, N2md +700.
- Sin solapamiento con md1 (29000–34500) ni con BC13 (23000–28000).
- Pruebas de evaluación:
  - N2a: H 2.3 y `htr_md`, 3 clases × 120 partidas pareadas, con log;
  - **N2tw:** clase tailwind contra **`htw_md`** (= `htr_md` con `trtw`: el rival sí pone su tailwind), 120 pares,
    con log;
  - N2md: solo los equipos M-D de `eval`, 120 pares;
  - N2b: 200 partidas;
  - N2c: 20 series por clase.

**Reglas (BCMD → BCMDW)**, las mismas de §4.43 con los brazos M-D:

| Id | Regla | Decide |
|---|---|---|
| **R-MW1a** | N2a **solo tailwind** (H 2.3 + `htr_md`, 1 440 pares): McNemar unilateral | Con Holm |
| **R-MW1b** | N2tw (tailwind contra `htw_md`, 720 pares): McNemar unilateral | Con Holm |
| **R-MW1** | Se cumple si R-MW1a o R-MW1b se rechaza con Holm (α = 0,05: la menor p < 0,025, la otra p < 0,05) | Sí |
| **R-MW2** | Sin retroceso: N2a de las 3 clases con cota inferior 95 % > −1,5 pts **y** N2b con cota > −1,5 pts | Sí |
| | **BCMDW mejora si se cumplen R-MW1 y R-MW2** | |
| **R-MW3** | C5MD → BCMDW: N2a de las 3 clases McNemar unilateral p < 0,05 **y** N2b con cota > −1,5 | Sí: pregunta del baseline 5 con la receta combinada |
| S-MW1 | N2a de las 3 clases mejora frente a BCMD (p < 0,05) | No |
| S-MW2 | N2c con cota > −1,5 | No |
| S-MW3 | **Trick room sin retroceso** (N2a trick room BCMD → BCMDW, cota > −1,5): la regla nueva no debe deshacer lo del currículo | No |
| S-MW4 | N2md (solo rivales M-D) mejora (p < 0,05) | No |

**Comprobación de la regla** (antes de leer R-MW1b): tailwind rival activado contra `htw_md` en ≥ 60 % de las partidas
de los 3 brazos y decisiones forzadas > 0. Si no se cumple, R-MW1b se informa pero se declara poco informativa.

**Mecanismo** (descriptivo, `plan_phase`, clase tailwind contra `htr_md` y `htw_md`): mismas direcciones que §4.43. Se
espera sobre todo que suban el Fake Out en el turno 1 al que pone el tailwind y el KO a ese Pokémon en t ≤ 2.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-MW1 | R-MW1: mejora en tailwind | ~35 % (en M-C se quedó en p = 0,030) |
| H-MW2 | R-MW2: sin retroceso | ~65 % |
| H-MW3 | R-MW3: BCMDW > C5MD | ~50 % (dos recetas que por separado superaron a C5) |
| H-MW4 | S-MW3: trick room sin retroceso | ~70 % |
| H-MW5 | El Fake Out en el turno 1 al que pone el tailwind sube ≥ 10 pts contra `htw_md` | ~60 % (en M-C subió +17) |

**Siguiente paso fijado:**
- Si BCMDW mejora (R-MW1 y R-MW2), BCMDW pasa a ser la base de la línea M-D. Se propone medir DDQN (decide el usuario).
- Si R-MW1 se cumple pero S-MW3 falla, se informa el intercambio tailwind / trick room y decide el usuario.
- Si R-MW1 no se cumple, BCMD sigue como base y `trtw` queda solo como herramienta de evaluación (`htw_md`).

**Orden y costo:**
- Espera a que md1 termine bien (`MD_DONE ok`) → pruebas → humo (3k pasos con el compañero `trtw` y 4 partidas
  contra `htw_md` con decisiones forzadas) → 6 entrenamientos (~7,5 h) → evaluación de 18 checkpoints (~3,5 h) →
  informe `md2_report.py`.
- Unas 11–12 h en total.
- Cola `md2_line_queue.sh`: carpeta dentro de `~/iapsvgc_scratch/md/` (motor M-D), salida `~/iapsvgc_runs/md2`,
  puertos 8780–8785, calculadora 8799 con caché propia, marca `MD2_DONE`. Se lanza con su vigía de caché.

**Limitaciones:**
- Depende de md1: si md1 falla, la versión 2 no corre. La configuración heredada (`decision.json`) es la misma para
  BCMD y BCMDW.
- `htw_md` está construido con la misma regla que el compañero de entrenamiento: R-MW1b puede favorecer a BCMDW por
  parecido de estilo (igual que en §4.43). Por eso R-MW1a también cuenta.
- El BC M-D sigue siendo el de md1 (1 965 muestras M-D). Las partidas M-D nuevas de esta semana se dejan para otra
  versión, para que haya un solo cambio.

### 4.48 Línea Reg M-D, versión 3: vista previa con efectos de campo (opción 2), fijado el 07-12-2026 antes de medir

Pedido del usuario tras el anexo a §5.44: preparar la opción 2 como versión 3 de la línea M-D. Solo PPO.
**Preparado, no encolado**: se lanza con el OK del usuario.

**Por qué:**
- El anexo a §5.44 muestra que la pérdida de las vistas previas reentrenadas en BC12 está en las partidas con otra
  formación. Se concentra en clima: contra sol, BC6TR gana el 66,7 %, `pvTR` el 43,2 % y `pvC` el 34,4 %. Además, las
  vistas previas reentrenadas dejan fuera a Arcanine-H.
- La auditoría de Mega (anexo 3 a §5.42) explica por qué: las matrices de daño y velocidad de la vista previa usan
  siempre el campo vacío. Ni el sol de Charizard-Mega-Y baja los ataques de Agua de Primarina ni sube los de Fuego de
  Arcanine-H. Solo hay una marca de habilidad en el bloque de cada Pokémon.

**Intervención (una sola): `obs_field`** (`PREVIEW_OBS_FIELD`, `--obs-field 1`; rl_env_spec v1.46). Las matrices
`D_us→foe`, `D_foe→us` y `S` pasan a ser el promedio ponderado sobre los escenarios de campo de cada par (nuestro i,
rival j):
- **Quién pone el campo:** cuenta la habilidad efectiva (la de la Mega si lleva su piedra) de los 12 Pokémon.
  - Si el clima o el campo lo pone uno de los dos del par, entra con peso 1. Si lo ponen los dos, mitad y mitad.
  - Si solo lo ponen otros (compañeros o rivales que pueden no salir), entra con peso 0,5 repartido entre ellos; el
    resto del peso es campo vacío.
  - Las auras (Fairy / Dark Aura) de otro Pokémon cuentan con probabilidad 1 (del par) o 0,5 (otros). La del propio
    atacante ya estaba en P5.
- **Efectos de clima:** sol y lluvia ×1,5 / ×0,5 a Fuego y Agua; Utility Umbrella los anula; Cloud Nine y Air Lock
  anulan todo el clima. Arena: SpD ×1,5 a los tipo Roca. Nieve: Def ×1,5 a los tipo Hielo. Weather Ball cambia de tipo
  y de potencia. Habilidades: Solar Power, Protosynthesis, Sand Force.
- **Efectos de campo:** campo eléctrico, de hierba y psíquico ×1,3 al tipo del campo para un atacante en el suelo;
  campo de niebla ×0,5 a Dragón contra un defensor en el suelo; campo de hierba ×0,5 a Earthquake y Bulldoze; campo
  psíquico anula el daño de prioridad contra un defensor en el suelo. Habilidades: Quark Drive, Hadron Engine.
- **Velocidad:** Swift Swim, Chlorophyll, Sand Rush y Slush Rush ×2 con su clima; Surge Surfer ×2 con campo eléctrico.
- **No cambia:** la dimensión de la observación (la v2.1b carga igual), los bloques de cada Pokémon, el combate, los
  rivales ni su vista previa (sin efectos de campo). Apagado, la observación es idéntica bit a bit (prueba
  `test_off_is_unchanged`).
- Cada checkpoint de vista previa guarda `obs_field`. La política congelada aplica la versión del checkpoint, no la
  del entorno.
- **Fuera:** Mega Sol (Meganium-Mega), Flower Gift, Aura Break, Water Compaction y el clima de los movimientos (Sunny
  Day, Rain Dance), que quedan como estaban.

**Prueba en seco** (laptop, nuestro equipo contra los 300 equipos M-C, 19 ms por observación con y sin efectos):

| Clima del rival | Equipos | Celdas cambiadas `D_us→foe` | `D_foe→us` | `S` |
|---|---|---|---|---|
| Sol | 31 | 27,7 % | 41,2 % | 0,8 % |
| Lluvia | 42 | 28,5 % | 32,7 % | 6,9 % |
| Arena | 17 | 18,0 % | 19,1 % | 7,0 % |
| Nieve | 18 | 16,5 % | 8,5 % | 0 % |
| Sin clima | 183 | 17,1 % | 13,4 % | 0 % |

- En los equipos sin clima también cambian celdas, por los campos de nuestro propio equipo: Grassy Surge de Rillaboom
  y Electric Surge de Raichu-Mega-X.
- Contra sol, cambio medio en la fila de cada Pokémon propio:
  - Arcanine-H: +0,094 de daño hecho.
  - Primarina: −0,059 de daño hecho.
  - Gholdengo: +0,118 de daño recibido.
  - Rillaboom: +0,12 de daño hecho, por su propio campo de hierba.
- Va en la dirección que pide el diagnóstico.

**Diseño: intercambio de vista previa** (como la parte T de BC12). Los combates son los mismos 6 checkpoints BCMD de
md1 (semillas 0, 1, 2, 10, 11, 12), así que lo único que cambia es la vista previa:
- **BCMDc** (control): receta `pvMD` sin efectos de campo. La semilla 0 es la `pvMD` de md1 y las semillas 1 y 2 se
  entrenan nuevas.
- **BCMDF**: la misma receta con `obs_field = 1`, semillas 0, 1 y 2.
- La receta es la de md1: arranque desde v2.1b con pesos ensanchados, 100 actualizaciones, piloto BC6TR s0, currículo
  de TR según `md1/decision.json` (0) y `fit`.
- La corrida de combate k usa la vista previa de semilla k mód 10, de modo que cada vista previa sirve a 2 corridas.
  Tres semillas por brazo reducen el ruido de reentrenar la vista previa, que en BC12 fue grande (`pvC`).

**Evaluación:** partidas nuevas, las mismas para los dos brazos (semilla 41000 + 1000·índice; N2sol +300, N2md +500).
No se solapan con md1 (29000–34500) ni con md2 (35000–40700).
- N2a: H 2.3 y `htr_md`, 3 clases × 120 partidas pareadas, con log.
- **N2sol:** clase clima, solo equipos de `eval` que ponen sol (`--foe-weather sun`), 120 pares, con log.
- N2md: solo los equipos M-D de `eval`, 120 pares.
- N2b: 200 partidas.
- N2c: 20 series por clase.

**Reglas (BCMDc → BCMDF):**

| Id | Regla | Decide |
|---|---|---|
| **R-F1** | N2a **clase clima** (H 2.3 + `htr_md`, 720 pares): McNemar unilateral p < 0,05 | Sí: es donde el diagnóstico ubica la pérdida |
| **R-F2** | Sin retroceso: N2a de las 3 clases con cota inferior 95 % > −1,5 pts **y** N2b con cota > −1,5 pts | Sí |
| | **BCMDF mejora si se cumplen R-F1 y R-F2** | |
| S-F1 | N2a de las 3 clases mejora (p < 0,05) | No |
| S-F2 | N2sol mejora (p < 0,05) | No |
| S-F3 | N2md mejora (p < 0,05) | No |
| S-F4 | N2c con cota > −1,5 | No |

**Mecanismo** (descriptivo): porcentaje de partidas con otra formación y victoria en las partidas con la misma
formación y con otra. También el porcentaje de partidas en que se trae a Arcanine-H, Primarina, Gholdengo, Rillaboom,
Raichu y Staraptor, por clase y contra sol.

**Hipótesis:**

| Id | Hipótesis | Expectativa |
|---|---|---|
| H-F1 | R-F1: mejora en clima | ~40 % (el diagnóstico apunta aquí, pero reentrenar la vista previa tiene mucho ruido) |
| H-F2 | R-F2: sin retroceso | ~60 % (`pvC` empeoró trick room en BC12 sin cambiar la observación) |
| H-F3 | S-F2: mejora contra sol | ~50 % |
| H-F4 | BCMDF trae a Arcanine-H contra sol ≥ 15 pts más que BCMDc | ~55 % |

**Siguiente paso fijado:**
- Si BCMDF mejora, `obs_field` pasa a la vista previa de la línea M-D. Se propone afinar juntos vista previa y combate
  (PPO con la vista previa nueva), con un pre-registro aparte. Decide el usuario.
- Si R-F1 se cumple y R-F2 no, se informa el intercambio entre clases y decide el usuario.
- Si R-F1 no se cumple, se mira el mecanismo. Si la vista previa trae otra vez a Arcanine-H contra sol pero no gana,
  el problema está en el combate. Si no la trae, la señal de las matrices no basta y habría que probar el aprendizaje
  supervisado de la vista previa con las partidas humanas.

**Orden y costo:**
- Espera a que md2 termine (`MD2_DONE`) y comprueba que md1 terminó bien → pruebas → humo (1 actualización corta con
  `obs_field`, que el checkpoint guarde `obs_field`, y 4 partidas contra sol) → 5 vistas previas (~1 h cada una) →
  evaluación de 12 combinaciones (~3 h) → informe `md3_report.py`.
- Unas 8–9 h en total.
- Cola `md3_line_queue.sh`: carpeta nueva dentro de `~/iapsvgc_scratch/md/` (motor M-D), salida `~/iapsvgc_runs/md3`,
  calculadora 8799 con caché propia, marca `MD3_DONE`. Se lanza con su vigía de caché.
- Puertos: los primeros 5 libres en 8790–8798, comprobados con `ss` al arrancar. Es la lección de BC13: un servicio
  ajeno tomó el 8765.

**Limitaciones:**
- Los checkpoints de combate se entrenaron con `pvMD` (sin efectos de campo). Una vista previa que elige otras
  formaciones los pone en situaciones menos vistas. Esto juega en contra de BCMDF, igual que en BC12.
- Los pesos de mezcla (1 / 0,5) son una aproximación fija, no aprendida. Una vista previa que conoce sus 4 elegidos
  podría usar escenarios por formación, pero eso cambia la forma de la observación.
- La vista previa del rival (`htr_md`, BC) sigue sin efectos de campo.
- Pocos equipos de sol en `eval` del pool v2. N2sol es secundaria por eso.

**Enmienda A a §4.48 (07-12-2026, tras §5.45 y antes de medir md3; decisión del usuario):**
- BC13 (§5.45) dejó tres puntos que el diseño original no cubría:
  - La v2.1b sin reentrenar ya gana el 72,6 % contra sol. El problema de BC12 aparece al reentrenar.
  - Dejar fuera a Primarina contra sol cuesta: 60,4 % frente a 73,1 % cuando el sol se pone.
  - Comparar solo vistas previas reentrenadas no dice si los efectos de campo recuperan el nivel de la v2.1b.
- **Brazo de referencia nuevo, BCMDv21:** los mismos checkpoints BCMD con la v2.1b sin reentrenar (cargada con el
  adaptador de vocabulario, sin efectos de campo). Se evalúa con las mismas partidas que los otros dos brazos.
- **N2sol pasa a 240 partidas** por corrida (1 440 pares) y entra en la regla sin retroceso.
- **Reglas enmendadas (BCMDc → BCMDF):**

| Id | Regla | Decide |
|---|---|---|
| **R-F1** | N2a clase clima: McNemar unilateral p < 0,05 (sin cambio) | Sí |
| **R-F2** | Sin retroceso: N2a de las 3 clases, N2b **y N2sol**, cota inferior 95 % > −1,5 pts | Sí |
| **R-F3** | **Primarina se conserva contra sol:** % de partidas N2sol que la traen con BCMDF ≥ el de BCMDc − 10 pts | Sí |
| | **BCMDF mejora si se cumplen R-F1, R-F2 y R-F3** | |
| S-F5 | Referencia v2.1b: BCMDv21 → BCMDF y BCMDv21 → BCMDc en N2a clima, N2a de las 3 clases y N2sol (McNemar y cota) | No: ¿recuperan los efectos de campo el nivel de la v2.1b? |

- Las secundarias S-F1–S-F4 y el mecanismo no cambian. El mecanismo agrega la columna de la v2.1b.
- **Hipótesis nuevas:**
  - H-F5: R-F3 se cumple, ~55 %.
  - H-F6: BCMDF queda sin retroceso frente a BCMDv21 en N2sol, ~40 %.
- **Costo:** unas 1,5–2 h más de evaluación, ~10–11 h en total. La cola, la salida y los puertos son los mismos; md3
  se relanza desde una carpeta nueva (`md/IAPSVGC2022_v3`), detrás de md2.
- **Potencia de N2sol:** con 1 440 pares, la cota > −1,5 pide una diferencia observada de aproximadamente +1 pt o más.
  Con 720 pares habría pedido aproximadamente +2,4.

### 4.49 G y H en Reg M-D: H-P1 y H-P2 en una sola corrida (FIJADO el 12-12-2026, antes de medir)

Decisión del usuario (09-12-2026): una sola corrida, con H-P1 y H-P2 mejoradas, ya en Reg M-D. Reemplaza a §4.22, que no
se midió. Pedido del 10-12: G y H juegan con equipos M-D. Fijado el 12-12, después de md3 (§5.48) y de la base M-D v3
(§5.49). Es la fase 2 de la cadena del corte (§4.54).

**Preguntas**
1. ¿El plan propio (extensión P) mejora a G y a H cuando pilotan equipos de clima o terreno? (H-P1)
2. ¿La memoria de serie ayuda más a G con equipos de Trick Room? (H-P2)
3. Descriptivo: ¿cuánto ganan G y H a los heurísticos en M-D, por arquetipo del equipo propio?

**Entorno**

| Tema | Valor |
|---|---|
| Motor y datos | Carpeta M-D del servidor; `base_v3.env` de mdbase: pool v3, `CHAMPIONS_DEX=md`, formato `gen9championsvgc2026regmdbo3` (BO3) |
| Equipos | **Los dos jugadores con equipos de `eval_md`** (~92, M-D, que ningún agente vio). Por semilla se usan todos (el número par más grande), en pares con ida y vuelta: el agente pilota cada equipo una vez por semilla |
| SP del rival | **Enmienda A:** una sola fuente para los dos jugadores (`--sp-info-a/-b standard`), la misma con la que se armaron los equipos de repeticiones. `META_SP_PRIOR_POOL` queda apagado. Ver abajo |
| Rivales | `greedy_joint` nivel 3 (juega su plan; sufijo 3) y joint normal (sufijo 0), como §4.22 |
| Búsqueda | 200 simulaciones (por defecto), sin cambios en G ni en H |

**Brazos.** Entorno explícito en cada brazo, sin depender de los valores por defecto del jugador.
- G3 = G 5.2 (`MCTS_SERIES=0`). **Corrección:** la cola de §4.22 no apagaba la serie en G3, y con el valor por defecto
  de G 8 ese brazo habría sido igual a GS3. Nunca corrió.
- GS3 / GS0 = G 8. GSP3 / GSP0 = G 8 + P.
- HAS3 / HAS0 = H 2.3. HASP3 / HASP0 = H 2.3 + P.

**Extensión P** (`MCTS_OWN_PLAN=1`): la misma de §4.22, sin cambios. Actúa con planes de clima o terreno que pone una
habilidad al entrar. En la vista previa suma la formación del plan y +0,05 a las formaciones que abren con su pareja;
en los cambios forzados mete al que pone el plan (o al mejor que lo aprovecha) si tiene al menos 25 % de vida.

**Pruebas** (Holm m = 5, α = 0,05, p unilaterales; `scripts/server/gh_md_stats.py`). Clase del equipo propio:
`foe_pool._plan_class`, la misma de la cola del corte.

| Id | Prueba | Cambio frente a §4.22 |
|---|---|---|
| **P1_G** | GSP3 > GS3 en las series donde G pilota un equipo de **clima o terreno** (McNemar pareado por semilla, dirección y equipos) | Suma terreno: P también actúa ahí y en `eval_md` terreno tiene 21 equipos y clima 8 |
| **P1_H** | HASP3 > HAS3, ídem | Ídem |
| **NI_G** | GSP0 no inferior a GS0 en todas las series (margen −1,5 pts) | — |
| **NI_H** | HASP0 no inferior a HAS0, ídem | — |
| **P2_G** | (GS3 − G3 con equipo propio de Trick Room) > (GS3 − G3 con el resto), error estándar robusto por equipo | — |

**Decisión**
- **G 8.1 = G 8 + P** si se rechazan P1_G y NI_G; si no, G sigue en 8.
- **H 2.4 = H 2.3 + P** si se rechazan P1_H y NI_H; si no, H sigue en 2.3.
- La versión que salga es la que entra al torneo del corte (Conclusión 2.0).
- P2 es un hallazgo sobre cuándo sirve la serie y no cambia ningún valor por defecto.

**Muestra y semillas.** Bloque nuevo **C21 = 11401–11451** (51 semillas) para los 9 brazos. Humo con la semilla 9004.
- Por semilla: ~92 series (el agente pilota cada equipo una vez).
- P1: ~29 equipos de clima o terreno × 51 ≈ 1 480 series pareadas por agente. Potencia ~85 % para +4 pts antes de Holm,
  como §4.22.
- P2: ~13 equipos de Trick Room × 51 ≈ 660 series. **Menos que en §4.22** (que pedía ~1 400, con el doble de semillas
  para G3 y GS3). Con el plazo del corte no se duplican; la potencia para una interacción de +5 pts baja a ~45 %. Si P2
  no se rechaza, el informe dice que no se puede descartar el efecto.

**Orden y costo**
- Espera `EF_DONE ok` del corte E/F (un método a la vez; si E/F falla y se relanza, sigue esperando).
- **Cambio de orden frente a §4.54** (que ponía I/J/K antes): G/H va primero porque ya está fijado y no depende de F.
  Mientras corre se analiza F y se fija I/J/K etapa 1, que esperará `GH_MD_DONE`.
- Pruebas → humo bajo carga (56 equipos de `eval_md`, debe dar 0 errores, 56 registros, formato M-D y grupo `eval_md`).
- Orden de los brazos: primero los que deciden (GS3, GSP3, HAS3, HASP3), después la no inferioridad (GS0, GSP0, HAS0,
  HASP0) y al final G3.
- Son 459 corridas de ~92 series (~42 000 series), parecido a las ~56 000 de §4.22, que se estimaron en 18 h.
  Estimación: **~18–24 h**; la velocidad de G y H en M-D se mide en el humo.

**Código congelado** en el commit de este pre-registro. La cola (`scripts/server/gh_md_queue.sh`, salida
`~/iapsvgc_runs/gh_md`, marca `GH_MD_DONE`) no mide si cambió desde ese commit cualquiera de estos: `mcts_puct`,
`mcts_puct_nash`, `greedy_joint`, `greedy_solo`, `meta_sp_prior.py`, `regulation.py`, `validated_greedy_player.py`,
`run_robust_e2e.py`, `confirm_stats.py` o las dos estadísticas.

**Comprobado antes de fijar (12-12-2026)**
- Humo en la portátil con el pool v3 del ensayo en seco: G 8 + P contra el nivel 3 en M-D, 4 series de `eval_md`, sin
  errores, registro por serie completo.
- `run_robust_e2e` no aceptaba `--team-split eval_md`; ahora acepta todos los grupos de `team_split`.
- Prior y Mega: en el pool v2 hay 19 conjuntos con nombre de Mega (`Charizard-Mega-Y`, `Camerupt-Mega`, …) que la
  búsqueda por especie base no encontraba. Ahora se encuentran (prueba nueva).

**Expectativa a priori**

| Prueba | Expectativa | Probabilidad subjetiva |
|---|---|---|
| P1_G | +2 a +5 pts con clima o terreno | ~50 % (terreno lo pone casi siempre el líder igual, y P ayuda menos ahí) |
| P1_H | +2 a +5 pts | ~50 % |
| NI_G / NI_H | Sin pérdida | ~85 % cada una |
| P2_G | Interacción de +3 a +6 pts | ~30 % (menos potencia y la exploración tenía sesgo de selección) |

**Límites declarados**
- **SP conocidos de más** (por la enmienda A): contra equipos de repeticiones, G, H y el rival asumen exactamente los SP
  del equipo, porque esos SP también son supuestos. Es una ventaja de información que un jugador real no da; vale
  igual para los brazos que se comparan. Contra humanos y SP reales se mejora después del corte (plan de G/H).
- Con Charizard-Mega-Y el sol llega al megaevolucionar, no al entrar. P lo trata como si lo pusiera al entrar.
- La regla del cambio forzado es rígida y el bono de la vista previa (+0,05) se fijó a priori, sin ajuste (como §4.22).
- Los equipos de `eval_md` salen de repeticiones con stat points estándar; el prior no los ve (solo `train`).
- Solo rivales heurísticos: no se suma el BC M-D. Contra humanos y BC se mide en el torneo del corte.
- La extensión de P a Trick Room (candidata del borrador) **no** entra: Trick Room se pone con un movimiento, no al
  entrar, y la regla de P no aplica sin otro diseño. Tailwind queda fuera por md2 (§5.47).

**Enmienda A (12-12-2026, decisión del usuario, antes de medir): una sola fuente de SP.**
- **Problema.** G, H y `greedy_joint` usan el modo `meta`, que fija los SP de cada rival al reparto más frecuente del
  prior. Los equipos de repeticiones no traen SP: la conversión los puso con el compendio M-C completo y, para las
  especies que no están, con una regla por naturaleza. Las dos fuentes no coinciden. En `eval_md`, 157 de 552 Pokémon
  (en 80 de 92 equipos) tenían SP asumidos distintos de los del equipo:
  - 110 son especies nuevas que no están en ningún prior (Heatran 34, Regieleki 20, Regidrago 14, Dondozo 5…).
  - El resto son diferencias entre el prior del pool y el compendio (Farigiraf, Charizard, Garchomp…).
  - En el humo, esto aparecía como 196 «fallos de inferencia» de Regidrago. No era un error de la inferencia: era el
    supuesto del modo `meta`.
- **Cambio.** Hay un modo nuevo de información de SP, `standard` (`meta_sp_prior.standard_sp`). Reproduce la elección
  de la conversión: el reparto más común del compendio completo para (especie, naturaleza), y si no hay, la regla por
  naturaleza. Las Mega se buscan por su especie base.
  - En el servidor coincide con los SP de **2 046 / 2 046** Pokémon de repeticiones (pool v3, 432 de ellos por la regla).
  - Los dos jugadores lo usan. `META_SP_PRIOR_POOL` se apaga: no cubría las especies nuevas. El arreglo de las Mega en
    el prior del pool queda en el código, apagado.
  - `convert.default_sp` usa la misma regla (una sola copia) y su resultado no cambia (prueba nueva).
- **Comprobado.** El humo de la portátil con los mismos 4 equipos (dos con Regidrago) da rc = 0, 0 fallos de
  inferencia, `sp_info: A=standard B=standard`. La cola exige ese modo en el humo del servidor.
- **Qué no cambia.** Las preguntas, los brazos, las pruebas, las semillas (C21), la decisión y el costo.
- **Código congelado:** el commit de esta enmienda reemplaza al anterior (72a2984). La lista suma `stat_inference.py`.

### 4.50 I, J y K en Reg M-D con los últimos descubrimientos (BORRADOR del 10-12-2026, no fijado)

Pedido del usuario del 10-12-2026: analizar cómo llevar a I, J y K lo aprendido, para encolarlo después de G y H (§4.49).
**Esto es un borrador:** no hay nada encolado. Las reglas se fijan con los resultados de md3 y antes de medir.

**Decisiones del usuario (10-12-2026):** entran los tres (I, J y K) con su control, todo en Reg M-D, y se inicia la etapa 0.
**Etapa 0 implementada el 10-12-2026** (código, pruebas y ensayos cortos; detalle al final de la sección).

**Punto de partida (§5.10–§5.14, M-C):**
- Ningún QD superó al control (PPO que sigue entrenando con el mismo presupuesto). J quedó más cerca (−0,6 en s1 y −2,0 en
  s4), I en −2,6 y K entre −3,1 y −3,6.
- La ventaja de J contra expectimax no se replicó, el selector de élites no sirvió y usar el archivo como rivales tampoco.
- Todo se midió contra las 3 heurísticas. **Nunca se midió por arquetipo ni contra el BC o H.**

**Por qué rindieron menos** (lectura de los resultados y del código):

| Causa probable | Evidencia | Qué cambiar |
|---|---|---|
| Parten de una base vieja | PPO v2, sin memoria de serie ni tarea auxiliar, y con rivales sin arquetipos | Partir de la base M-D |
| La selección es muy ruidosa | 32 partidas por hijo: el error de una tasa es de ~9 pts y las élites difieren en ~1,5 | Más partidas para decidir el desplegado. La élite J 4,6, elegida con 6 000 partidas, igualó al control (§5.14) |
| Los descriptores no dicen nada del plan rival | Agresividad y foco de ataque | Descriptores ligados a cómo se juega contra cada arquetipo |
| El repertorio no tenía especialistas | El selector eligió entre élites casi iguales | Repertorio por arquetipo del rival |

**Qué descubrimientos se trasladan:**

| Descubrimiento | Fuente | Aplicación |
|---|---|---|
| Entrenar con el BC ayuda ante arquetipos, sobre todo en trick room | §5.46, §5.47 | BC M-D en el mosaico de rivales, con el currículo de TR |
| Rivales de arquetipos (niveles 3 y 4) | §5.19, §5.22 | Entran al mosaico; hoy solo están las 3 heurísticas y random |
| Memoria de serie y tarea auxiliar | §5.23 | Se heredan de la base; hay que conectarlas (ver abajo) |
| Con el BC se gana en trick room y probablemente se pierde en clima | §5.46, §5.47 | Es el tipo de intercambio para el que sirve un repertorio |
| Vista previa con efectos de campo | md3, pendiente | Se usa la que gane en md3, la misma para todos los brazos |
| La regla de tailwind no ayuda | §5.47 | No se incluye |
| Una semilla no basta: por corrida el efecto va de −4,2 a +7,2 | §5.46, §5.47 | Réplica con varias semillas antes de concluir |

**Lo que faltaba en el código** (revisado el 10-12-2026; `train2.py`, `train_j2.py`, `train_k2.py`; resuelto en la etapa 0):

| Pieza | Estado | Cambio |
|---|---|---|
| Observación actual | Solo fijan `RL_OBS_ABILITIES` | Aplicar `apply_series_options`, como PPO |
| Crítico y replay de J | Usan el tamaño antiguo (6 332); la base actual tiene 6 401 | Usar el tamaño del checkpoint; sin esto J no arranca |
| Tarea auxiliar en I | La mejora PPO de los QD no le pasa las etiquetas, así que esa cabeza no se entrenaría | Pasarlas como en `ppo.train` |
| Cabeza auxiliar en J y K | Se muta junto con la política, aunque no decide jugadas | Excluirla de la variación, como la de valor |
| Mosaico | Sin arquetipos ni BC | Mosaico nuevo con las proporciones de BCMD |
| Elección del desplegado | 300 partidas contra las 3 heurísticas | Más partidas y con arquetipos (equipos: ver etapa 0) |
| Evaluación | Bloque propio contra heurísticas | Las mismas pruebas de la línea M-D (N2a, N2b, N2md) |

**Idea central: repertorio por arquetipo.** El equipo rival se ve completo en la hoja abierta, así que su arquetipo se
conoce antes de jugar. En vez de buscar una élite que gane en todo, se guarda la mejor para cada arquetipo. Se distingue
del selector que falló en que la regla es fija (arquetipo → élite) y no hay modelo que aprender.

Estimación con datos que ya existen (descriptiva): eligiendo con md1 el mejor entre C5MD y BCMD para cada arquetipo
(BCMD en trick room, C5MD en clima y tailwind) y midiendo en md2, el par gana +2,2 pts sobre C5MD y solo +0,4 sobre BCMD.
**Combinar dos agentes que ya existen aporta poco.** El repertorio solo vale la pena si QD produce especialistas mejores
que esos.

**Plan por etapas:**

| Etapa | Qué se hace | Se sigue si |
|---|---|---|
| 0. Preparación | Cambios de código, pruebas y ensayos cortos | Los tres entrenan sin errores con la base M-D |
| 1. Exploración | I, J, K y control, una semilla, +1M pasos cada uno desde la misma base | Algún QD queda a ≤ 1,5 pts del control o lo supera en algún arquetipo |
| 2. Réplica | Solo los que pasan, con su control, 2 semillas más | — |
| 3. Confirmación | Partidas nuevas con reglas fijadas: QD frente al control en arquetipos, sin retroceso general | — |

**Reglas candidatas:** la principal, QD > control en N2a de las 3 clases, con N2b sin retroceso (cota > −1,5), Holm sobre
los agentes que lleguen. El repertorio por arquetipo frente al mejor agente único va como segunda pregunta.

**Expectativa:** que un QD supere al control en el total, ~15 % (J el más probable). Que el repertorio por arquetipo supere
al agente único, ~25 %. Aun sin ganar, el resultado responde si la diversidad aporta con la receta actual, que en M-C no
se llegó a probar.

**Costo estimado** (con la carga actual del servidor):
- Etapa 1: 4 entrenamientos, ~16–20 h, más ~3 h de evaluación.
- Etapa 2: 2 semillas por QD que pase y por control, ~16–30 h más evaluación.
- Suma horas a I, J y K, los agentes con menos cómputo en el registro (18,8 h cada uno al 27-11).

#### Etapa 0: qué quedó implementado (10-12-2026)

| Pieza | Cómo quedó |
|---|---|
| Base M-D | Los tres entrenadores y el control heredan del checkpoint la memoria de serie, las series BO3, los turnos del campo, la máscara de Protect y la tarea auxiliar |
| Crítico y replay de J | Toman el tamaño de la observación del checkpoint (6 401) |
| Tarea auxiliar | I, el control y K reciben las etiquetas. En K, solo las copias que siguen la recompensa de juego; las de los descriptores no, para que su dirección venga solo del descriptor |
| Cabezas de valor y auxiliar | Fuera de la mutación de J, del gradiente del actor y de las ramas de K |
| Mosaico `bcmd` | BC 25 %; random, solo, joint, nivel 3 y nivel 4 al 14 % cada uno; expectimax 5 % (la cuota de BC de BCMD y, para el resto, su última fase) |
| Elección del desplegado | 10 mejores élites, 400 partidas generales (los 4 rivales de N2b, equipos `val`) y 200 por arquetipo. Puntaje = media de la parte general y de la media de los 3 arquetipos |
| Repertorio por arquetipo | Las 3 mejores de cada arquetipo juegan 200 partidas nuevas contra el mejor agente único. Solo si lo superan ahí quedan como especialistas (`elite_<arquetipo>.pt`, `repertorio.json`) |
| Guardia M-D | En vivo no arranca si el dex, el pool, el formato, la cuota de rivales M-D, el BC o la vista previa no son los de la línea M-D. `--regulation mc` queda para las recetas cerradas |

**Problema encontrado: los enfrentamientos fijos no eran fijos con series BO3.** Los QD comparan a cada hijo con el
ocupante de su celda en las mismas partidas. Con las series activas (la base M-D las usa), el entorno difería el cambio de
rival y repetía los equipos de la partida anterior, así que la comparación pareada habría sido falsa. Ahora cada
enfrentamiento empieza una serie nueva con su rival y sus equipos. No afecta a resultados anteriores: los QD de M-C se
entrenaron sin series, y `policy_diag` no usa este camino.

**Efecto menor en PPO y DDQN con series:** al cambiar de rival entre series, los equipos se sorteaban sin semilla. Ahora usan la
semilla del reinicio. La distribución es la misma; cambia qué equipos concretos salen. Las corridas md1–md3 usan carpetas
congeladas con el código anterior.

**Decisiones de diseño de la etapa 0** (se pueden cambiar antes de fijar las reglas):
- **J juega series completas en sus enfrentamientos** (16 series por hijo en vez de 32 partidas). Todo lo que J aprende sale
  de ellos y, con partidas sueltas, la memoria de serie estaría siempre vacía. I y K la entrenan en sus rollouts.
- **La parte por arquetipo usa el grupo `train`, no solo `val`.** En el pool v2, `val` tiene 3 equipos de clima y 4 de trick
  room; elegir con eso sería elegir para esos equipos. `train` tiene 39 y 28. El costo es que la base ya entrenó contra la
  mayoría, pero eso afecta a todas las élites por igual. El grupo `eval` no se toca.
- **H 2.3 no participa en la elección:** queda como rival no visto para la evaluación final.
- **Los descriptores siguen siendo los de M-C** (agresividad y foco de ataque). Cambiarlos por otros ligados al arquetipo
  sigue abierto.

**Verificación:** 23 pruebas nuevas (`tests/test_qd_md_line.py`) y las anteriores de la familia QD. Ensayos en vivo en el
portátil con Showdown de Reg M-D, la base BCMD s0, `pvMD` y el BC M-D: I, J, K y el control
completaron el ciclo entero (entrenar, archivo, elección por arquetipo) sin errores. El pareo se comprobó con 6
enfrentamientos jugados dos veces, la segunda en orden inverso: mismo rival y mismo equipo en los 6. Son ensayos de funcionamiento, sin valor
como resultado.

**Por decidir:** la base y la vista previa salen de md3. Con eso se fijan las reglas y se pide el visto bueno para encolar.

### 4.51 Base Reg M-D v3: más partidas, pool v3 y BC reentrenado (fijado el 10-12-2026, antes de medir)

Pedido del usuario (10-12-2026): al terminar la cola actual (md3), dejar lista la base para lo que siga con lo que el robot
haya recolectado hasta ese momento, las partidas guardadas en Showdown y más equipos M-D. El robot sigue recolectando; se
trabaja sobre una foto.

**Decisiones del usuario**

| Tema | Decisión |
|---|---|
| Alcance | Datos, equipos y BC con su vista previa. La base PPO se reentrena después, solo si el BC nuevo mejora |
| Evaluación | Los 100 equipos `eval` no cambian (md1–md3 siguen comparables); grupo nuevo `eval_md` |
| Publicación | Los equipos sacados de repeticiones quedan solo en el servidor; al repositorio van código, conteos y equipos de MetaVGC |
| Pool | Se suman los M-D válidos y distintos y se conserva M-C; rival M-D al 50 % en entrenamiento (`PS_TEAM_MD_PROB=0.5`) |
| Arquetipos | El repositorio M-D y el entrenamiento del BC deben ser representativos por arquetipo |
| Descarga | Se adelanta la noche del 10-12 y al terminar md3 solo se baja lo que falte |

**Datos.** BO3 con rating ≥ 1200 y BO1 ≥ 1400, con las dos hojas abiertas (umbrales del 06-12), más el robot (`md_live`).
Se unen sin repetir id y se marca a los bots de las tres fuentes (`md_snapshot`).

**Pool v3** (`pool_v3`, `PS_TEAM_POOL=v3`, fuera del repositorio)
1. v2 entra intacto, con sus grupos.
2. Equipos nuevos: hoja distinta de todo v2, legales con el validador M-D y como mucho 3 por grupo de clones contando v2.
3. **Cuota por arquetipo:** entre los nuevos, cada una de las 5 clases queda entre 10 % y 35 %. Lo que sobra de las clases
   dominantes va a una reserva, no se borra. Si los datos no permiten cumplirla, el informe lo dice.
4. Separación por grupos de clones completos: los grupos que ya están en v2 heredan su lado; de los nuevos, 30 % de cada
   clase va a `eval_md` y 15 % del resto a `val`.

**BC.** Misma receta que md1 (m1, m2, m3 y vista previa) con tres cambios:
- Balance por arquetipo dentro de cada regulación, con piso de 15 % del peso por clase (`HUMAN_BC_CLASS_BALANCE=por_reg`).
  El tope del 3 % por jugador se mantiene y manda si choca con el piso.
- Tres cuotas de peso M-D: 0,10, 0,25 (la de md1) y 0,50. Se elige la de menor NLL M-D en **validación**.
- **Parada temprana por cuota** (`HUMAN_BC_VAL=cuota`): la NLL de validación de cada regulación se pondera con su cuota.
  Motivo, visto en el ensayo: el BC de md1 memorizó sus 1 832 decisiones M-D de entrenamiento (NLL 0,15) y en jugadores
  nuevos da 3,03 en validación (44 filas) y 2,74 en prueba (89 filas, 3 jugadores), frente a 1,36 en M-C. La validación
  conjunta era casi toda M-C y no lo mostró.

**R-B (adopción), una sola mirada en prueba.** Se comparan el BC de md1 y el nuevo en las mismas decisiones de jugadores que
ninguno vio. Intervalo remuestreando jugadores, de un lado al 95 %. El nuevo reemplaza al de md1 si cumple las dos:
- M-D: la diferencia de NLL es negativa y su límite superior también.
- M-C: el límite superior de la diferencia no pasa del 1 % de la NLL de md1.

Con menos de 10 jugadores M-D de prueba no se adopta. Se decide por separado para m3 (compañero de entrenamiento) y para la
vista previa; m1, m2 y el detalle por arquetipo son descriptivos.

**El rival de evaluación `htr_md` no cambia:** sigue con el m1 y la vista previa de md1, para que la vara sea la misma.

**Límites declarados**
- La hoja abierta no trae los stat points. Los equipos de repeticiones usan el reparto más común por especie y naturaleza,
  congelado al armar el pool, y no alimentan el prior de SP. Un rival así es algo más fácil de inferir que uno real.
- R-B mide imitación (NLL), no fuerza de juego. Que el BC nuevo entrene mejores agentes se mide recién al reentrenar la base.
- `eval_md` sale de las mismas partidas que entrenan al BC: es nuevo para los agentes RL, no para el BC.
- Los grupos de clones usan 6 especies iguales; el informe cuenta los `eval_md` que comparten 5 de 6 con entrenamiento.

- **Vocabulario de la vista previa.** Se armó con el pool v2 y no tiene a Heatran, Regieleki, Regidrago, Latios, Latias,
  Dondozo ni Tatsugiri. En el ensayo, 122 de 158 equipos nuevos tenían algún nombre fuera. La red ve sus tipos,
  estadísticas y movimientos, pero no su identidad. Se mantiene el vocabulario en esta etapa porque el BC debe convivir con
  pvMD en el mismo proceso; ampliarlo obliga a reentrenar las vistas previas y se decide junto con la base PPO.

- Las 89 filas M-D de prueba del conjunto de md1 ya se miraron en el ensayo; la prueba definitiva las incluye junto con
  muchas más.

**Ensayo en seco (10-12-2026, con lo bajado hasta las 23:48, 734 partidas; carpeta aparte, sin valor como resultado).** El
conjunto se recortó a 70 series y el BC a 2 épocas. Con el piso inicial de 12 % quedaban 158 equipos nuevos y 104 en
reserva, porque clima solo tenía 19 candidatos; el piso se bajó a 10 % antes de armar el pool definitivo.

**Cola:** `scripts/server/md_base_v3_queue.sh` → `~/iapsvgc_runs/mdbase`; espera MD3_DONE. Al final escribe `base_v3.env`,
que G/H (§4.49) e I/J/K (§4.50) leerán. No lanza ninguna de esas colas.

### 4.52 Vocabulario completo de Reg M-D en la vista previa (BORRADOR del 11-12-2026, no fijado)

**Problema (§4.51):** la vista previa reconoce a los Pokémon por una lista de nombres armada con el pool v2. Heatran,
Regieleki, Regidrago, Latios, Latias, Dondozo, Tatsugiri y otros entran como "desconocido".

**Pedido del usuario (11-12-2026):** hacer los pasos 1 a 3, solo código y pruebas, sin encolar nada.

| Paso | Estado |
|---|---|
| 1. Lista con todo lo legal en M-D según el validador (`PREVIEW_VOCAB=md2`), no con los equipos del pool | Hecho |
| 2. Conservar lo aprendido: los nombres nuevos empiezan con los pesos de "desconocido" | Hecho |
| 3. Cargar vistas previas anteriores (M-C y M-D) con la lista nueva, para jugar o para seguir entrenando | Hecho |
| 4. Reentrenar la vista previa PPO y la del BC con el pool v3 | Pendiente: después de §4.51 y con OK del usuario |
| 5. Medir la vista previa nueva contra la vigente | Pendiente: reglas por fijar antes de medir |

Tamaños: 304 especies, 178 objetos y 228 habilidades (antes 156, 104 y 122). Las formas solo estéticas (Vivillon,
Alcremie) comparten nombre con la base; las de Tatsugiri se separan porque cambian su efecto con Dondozo.

**Comprobado el 11-12-2026** con los 158 equipos nuevos del ensayo de §4.51:
- Con la lista nueva, ninguno tiene una especie desconocida.
- pvMD y la vista previa del BC de md1 reciben la misma entrada que antes en 77 de 79 enfrentamientos. Los otros 2 cambian
  porque tenían una variante estética de Maushold o Sinistcha, antes desconocida y ahora reconocida como el Pokémon base.
- Los pesos ensanchados deciden igual que el modelo original y la columna de Heatran recibe gradiente, o sea, se puede
  aprender.

**Límite:** la red de combate sigue con la lista M-C (104 especies) y tampoco identifica a estos Pokémon. Ampliarla obliga a
reentrenar la base PPO, y se decide con ella.

### 4.53 E y F en Reg M-D: F (PPO) con el equipo B y E (DDQN) con el equipo A (FIJADO el 11-12-2026, antes de medir)

Pedido del usuario (11-12-2026): dejar listos a E y F en Reg M-D, reentrenando los dos aunque el BC nuevo de §4.51 no
mejore, con registros para analizar por arquetipo. Ese mismo día dio un equipo propio para cada uno. Aprobado para encolar:
arranca sola cuando §4.51 termine bien.

**Equipos** (`showdown/rl/data/md_team_a.txt` y `md_team_b.txt`; los dos validados como legales en el motor M-D)

| Agente | Equipo | Pokémon |
|---|---|---|
| E (DDQN) | A | Raichu (Raichunite Y), Salamence (Salamencite), Rillaboom, Heatran, Sneasler, Basculegion |
| F (PPO) | B | Whimsicott, Regidrago, Gholdengo, Sneasler, Charizard (Charizardite Y), Rillaboom |

El usuario dio especies, objetos, habilidades, naturalezas y movimientos, y pidió completar los stat points (SP) con lo
registrado en M-D. Se usó el reparto más repetido, no un promedio: los repartos registrados son casi siempre uno solo por
combinación, y promediar daría valores que nadie juega.

| Pokémon | SP (PS/At/Def/AtE/DefE/Vel) | Fuente |
|---|---|---|
| Raichu | 32/0/11/0/0/23 | 8 de 8 en M-D (mismo objeto y naturaleza) |
| Salamence | 32/0/2/0/0/32 | 4 de 4 en M-D |
| Rillaboom (A y B) | 32/15/0/0/19/0 | 14 de 14 en M-D |
| Sneasler (A, Grassy Seed) | 0/32/0/0/2/32 | 1 de 1 en M-D |
| Sneasler (B, White Herb) | 0/32/0/0/2/32 | 4 de 4 en M-D |
| Basculegion | 0/32/0/0/2/32 | 2 de 2 en M-D |
| Whimsicott | 2/0/0/32/0/32 | 6 de 6 en M-D |
| Charizard | 15/0/18/1/0/32 | 8 de 8 en M-D |
| Gholdengo | 17/0/0/17/0/32 | 5 de 5 Modest en M-D, pero con Life Orb: nadie registró Choice Specs |
| Heatran | 2/0/0/32/0/32 | **Sin registros.** Reparto de los otros atacantes Modest con Life Orb en M-D |
| Regidrago | 2/0/0/32/0/32 | **Sin registros.** Reparto más repetido de los atacantes Timid sin Mega en M-D |

**Qué cambió respecto del borrador, y por qué**
- Ya no hay vista previa común (se retiran R-V1 y R-V2): cada agente trae Pokémon distintos. Además, la vista previa y las
  redes vigentes solo se entrenaron con el equipo anterior, y las redes rinden mucho menos con otro equipo (cola 19: DDQN
  17–22 %, PPO 28–34 % con equipos al azar). Elegir los 4 Pokémon aportó +23 puntos en DDQN y +11 en PPO (cola 20).
- Los brazos dejan de compartir vista previa: ahora se comparan **agentes completos** (equipo, vista previa y combate).
- El presupuesto de combate no cambia (1,05 M y 1 M de pasos por semilla): con el equipo anterior, 2 M no mejoraron a 1 M
  (cola 17).
- Con 3 semillas en vez de 6, cada una juega el doble de partidas, para tener los mismos pares que en md1–md3.

**Procedimiento, igual para cada agente (primero F, después E)**

| Paso | Qué hace |
|---|---|
| 1. `pv1` | Vista previa de su equipo desde cero, piloto `greedy_joint`, 200 actualizaciones (receta del kick-off oficial). Rivales de `fit` del pool v3, 50 % M-D, pilotados por `greedy_joint`, niveles 3 y 4, y expectimax. `obs_field` = resultado de md3 |
| 2. Combate | 3 semillas con `pv1`, `--combat-vocab md2`, contadores de turnos, series BO3 y 50 % de rivales M-D |
| 2a. F | Desde BCMD s*k*, receta BCMD: memoria de serie, tarea auxiliar, BC compañero de §4.51, currículo de trick room 0,6 |
| 2b. E | Desde DDQN v3 s*k*, receta DDQN v3: heurísticas con nivel 4, sin BC ni memoria (§5.35 y §5.23: no le sirvieron) |
| 3. `pv2` | `pv1` + 100 actualizaciones con el combate nuevo de piloto (la mejor semilla en `val` con `pv1`) |
| 4. Elección | Por `val` del pool v3: 200 partidas por rival, media de las 3 heurísticas, desempate por el nivel 3. Primero `pv1` o `pv2` (media de las 3 semillas) y luego la semilla. Nunca con `eval` ni `eval_md` |
| 5. Evaluación | Agente anterior completo frente al nuevo completo, en las mismas partidas |

Agente anterior = equipo de siempre (`ddqn_team.txt`), vista previa vigente de md3 (`pvMDF` si md3 mejora; si no, `pvMD`)
de la semilla *k*, y combate BCMD s*k* o DDQN v3 s*k*.

**Reglas**

| Regla | Comparación | Dónde | Criterio |
|---|---|---|---|
| **R-FM1** | F anterior → F nuevo | `eval_md`, N2a (H 2.3 y `htr_md`; clima, trick room y tailwind), 240 partidas por clase, rival y semilla | Mejora, McNemar de un lado con Holm (m = 2, junto con R-EM1) |
| **R-FM2** | F anterior → F nuevo | 100 `eval`: N2a (240) y N2b (400 por heurística) | Sin retroceso, cota > −1,5 en las dos |
| **R-EM1** | E anterior → E nuevo | Igual que R-FM1 | Mejora, misma familia de Holm |
| **R-EM2** | E anterior → E nuevo | Igual que R-FM2 | Sin retroceso |

- **Los equipos los decidió el usuario**, así que no cumplir las reglas no los descarta. Dice que el agente con su equipo
  nuevo no supera al anterior, y el usuario decide qué hacer.
- El informe parcial de F exige p < 0,025 hasta que termine E, para no aprobar algo que Holm rechazaría después.
- Semillas de partidas nuevas: 53000–55000 (F), 56000–58000 (E), 60000 y 61000 (`val`).

**Descriptivo, sin regla**
- **Aporte del entrenamiento:** el combate anterior con el equipo y la vista previa nuevos, sin reentrenar (`eval_md`, 120
  partidas por clase).
- Series BO3 (20 por clase y rival) y clases `sin plan` y `terreno` de `eval_md` (120 partidas).

**Registros por arquetipo**

| Registro | Contenido |
|---|---|
| `episodios/*.jsonl` | Cada partida de entrenamiento (combate y vista previa): rival, equipo, clase, regulación, resultado y formación; en el combate, también turnos y partida de la serie |
| `diag/*.json` | Cada partida de evaluación, con clase y regulación del equipo rival, formación, turnos, hábitos y uso por contexto |
| `replays/*.jsonl` | Log de Showdown completo de N2a (`eval_md` y `eval`) y de las clases descriptivas |
| `ef.md` / `ef.json` | Reglas; victoria por clase, rival y semilla; N2b por clase; si el plan rival se activa y qué pasa; hábitos; formaciones; equipos más difíciles; curvas de aprendizaje por clase |

**Costo estimado.** ~55 h en total: F ~24 h (vista previa ~6, combate ~10, evaluación ~8) y E ~31 h (vista previa ~6, combate
~15, evaluación ~10). Son unas 10 h más que el borrador, por las vistas previas y las partidas por semilla. La duración de
DDQN en M-D y la de `pv1` no están medidas.

**Orden frente a lo demás.** I, J y K (§4.50) parten del combate de F, así que van después. G y H (§4.49) no dependen de esta
etapa, pero no corren a la vez.

**Nombres nuevos en el combate (aprobado por el usuario e implementado el 11-12-2026, rl_env_spec v1.50 §3.h)**
- La red de combate usaba la lista de M-C (104 especies). En la prueba del pool v3 hecha en la laptop, 35 de los 46 equipos
  M-D de `eval_md` llevan alguna especie que no identificaba.
- Con `--combat-vocab md2` recibe el índice de cada especie, objeto y habilidad nuevos (200, 103 y 139 nombres). Las tablas
  arrancan en 0: al empezar, la red decide igual que la de origen.
- El BC compañero y el rival `htr_md` siguen con la lista de M-C; no se reentrenan por esto.
- Se corrigió el arranque en caliente: borraba los contadores de turnos aunque el origen ya los hubiera aprendido. Habría
  afectado a F, que parte de BCMD. Ninguna corrida terminada se vio afectada.
- Comprobado en vivo en la laptop: los contadores de turnos llegan a DDQN (tailwind y clima, 100 % de las decisiones con el
  efecto activo). El de terreno llega en el 87–88 %, igual en PPO que en DDQN; se informa y no se cambia.

**Límites declarados**
- Se compara el agente completo: si mejora o empeora, no se separa cuánto viene del equipo, de la vista previa o de los pasos.
  El brazo sin reentrenar solo da una idea.
- E y F ya no llevan el mismo equipo. Una comparación entre los dos mezcla algoritmo y equipo; no sirve para decir que PPO
  es mejor que DDQN o al revés.
- Las dos vistas previas tienen una sola semilla cada una.
- Con 3 semillas, un efecto chico (1 a 2 puntos) puede quedar sin demostrar. Sumar semillas exige un pre-registro nuevo.
- `eval_md` tendrá pocos equipos de clima; su resultado por clase será impreciso.
- Los SP de Heatran y Regidrago son un supuesto, porque no hay equipos registrados con ellos.

### 4.54 Corte del 20-12: pool común de 5 arquetipos, E y F con el pool y cadena de fases (FIJADO el 12-12-2026, antes de medir)

**Decisión del usuario (11 y 12-12-2026).** Hay un corte preliminar de todos los agentes para el domingo 20-12 a las
18:00 (hora de Perú). Es **temporal**: después se sigue mejorando cada agente. Cada fase se analiza y se documenta al
terminar. Todo el corte sirve para **validar el FODA de cada agente** y termina con un **plan de mejoramiento por agente**
(`docs/foda_agentes.md` v0.1, pre-registrado junto con esta sección). La cadena corre sola y sigue tras un reinicio del
servidor (`resume_queues.sh`).

**Pool común de 5 equipos (uno por arquetipo).** Lo usan todos los agentes en la Conclusión 2.0, y E, F, I, J y K para
entrenar.

- Fuentes: partidas M-D del robot espectador y de Showdown (BO3 y BO1), sin repetidos y sin bots: 1227 partidas, 393 hojas
  abiertas distintas.
- Regla de selección, que cambia la del borrador v2.0 (desviación declarada): por clase, la hoja más representativa
  (suma de la frecuencia de sus especies dentro de la clase) entre las que tienen al menos 2 jugadores o 10 partidas,
  con a lo sumo 3 especies compartidas con otro equipo del pool. El usuario aprobó los 5 resultantes el 12-12. Para
  tailwind usó su Equipo B, que coincide especie por especie con la hoja más usada de M-D (8 jugadores).
- Stat points: los de `convert.default_sp`, igual que todos los equipos de repeticiones del pool v3. Equipo B: los del
  archivo `md_team_b.txt`.
- Los 5 pasan el validador M-D y el detector de arquetipos da una clase distinta a cada uno. Viven fuera del repositorio
  (`~/iapsvgc_data/pool5`, un `.txt` por clase): salen de repeticiones.
- Esos 5 equipos no aparecen como rivales en ningún grupo (`PS_TEAM_EXCLUDE_DIR`: se quita la misma hoja, sin contar stat
  points ni naturaleza).
- El detector ya resuelve la Mega por su piedra (Charizard Y → Drought). Un equipo con Charizard Y sin quién aproveche el
  sol queda en tailwind; no hace falta arreglarlo.

**Fase 1: E y F con el pool** (`scripts/server/corte_ef_queue.sh`, reemplaza a `ef_md_queue.sh` de §4.53, que se detuvo
antes de medir).

- Igual que §4.53 salvo:
  - Equipo propio: el pool de 5, sorteado por serie con un generador propio (`pick_own_team`; la vista previa sortea por
    episodio).
  - 1,5M pasos (las fases de §4.53 × 1,5).
  - Evaluación reducida: 160 partidas por clase y rival en N2a, 240 por rival en N2b, 80 en las clases descriptivas, 12
    series por clase y 80 en el brazo «combate anterior con el equipo nuevo».
- **Sin regla de adopción.** E y F entran al corte con su versión nueva. Las reglas de §4.53 se calculan igual y se
  informan como análisis.
- Se agrega la matriz de victoria por arquetipo propio × arquetipo rival y la curva de aprendizaje por arquetipo propio
  (registro `clase_propia` en `policy_diag` y en `episode_log`).
- Orden: F primero y después E. La cola espera `MDBASE_DONE ok` y escribe `ef.env` (vista previa, combate y semilla
  elegidos por `val`; equipo = el pool).

**Fases siguientes** (se encadenan; cada una se fija aquí, en una subsección propia, antes de medir):

1. I, J y K etapa 1, desde el F del corte, con lo que muestre el análisis de F. La etapa 2 corre solo si el 15-12 quedan
   al menos 2 días de margen.
2. G y H, §4.49 (H-P1 y H-P2 en M-D).
3. Conclusión 2.0 completa: 8 series por combinación; etapa 2 con 800 series por par contiguo.

**Límites declarados**

- Con 5 equipos propios, el resultado de E/F/I/J/K vale para ese pool; no se generaliza a cualquier equipo.
- E y F cambian a la vez de equipo, de pasos y de vista previa respecto del agente anterior: la comparación no separa
  las causas.
- Las hojas elegidas tienen muestras chicas (11 a 34 partidas, casi siempre de un jugador). Representan el meta joven
  de M-D de diciembre.

### 4.55 Corte del 20-12, fase I/J/K: etapa 1 de §4.50 desde el F del corte (FIJADO el 14-12-2026, antes de medir)

**Decisión del usuario (13 y 14-12-2026).** I, J y K parten del F del corte, aunque quedó debajo del F anterior en
`eval` (§5.50). La cadena es E → G/H → I/J/K → Conclusión 2.0, y la propuesta de abajo se aprobó tal cual.

| Pieza | Valor |
|---|---|
| Base | El F del corte elegido por `val` (combate `ppo_Fmd_s2`, vista previa pv2; se leen de `corte_ef/val/pick_ppo.json`) |
| Brazos | I (QD-PPO), J (QD-PGA), K (QD-PPGA) y **control** (el mismo PPO que sigue entrenando, sin archivo). 1 semilla (0), **+1M pasos** cada uno, en serie |
| Equipo propio | El pool de 5 (sorteo por serie, como E y F) |
| Vista previa | pv2 del F del corte, congelada e igual en los 4 brazos |
| Rivales de entrenamiento | Mosaico `bcmd` de la etapa 0 (BC 25 %; random, solo, joint, nivel 3 y nivel 4 al 14 %; expectimax 5 %). BC compañero = m3, con el currículo de TR (0,6) y el apoyo al TR de md1, como el F del corte |
| Desplegado | Como en la etapa 0: 10 mejores élites, 400 partidas generales (`val`) y 200 por arquetipo (`train`). Repertorio por arquetipo solo si la especialista supera al mejor agente único con partidas nuevas |
| A la Conclusión entra | La élite desplegada de cada QD (`best_elite.pt`), con su repertorio si tiene especialistas. El control no entra |

**Evaluación (análisis, sin regla de adopción).** Los 4 brazos juegan las mismas partidas (semilla base 70 000):

- N2a en `eval_md` y en `eval` (clima, trick room y tailwind; rivales H 2.3 y BC `htr_md`; 160 por clase y rival).
- N2b en `eval` (las 3 heurísticas y el nivel 3; 240 por rival).
- Clases descriptivas en `eval_md` (sin plan y terreno; 80).

Cada QD se compara con el control en las mismas partidas: diferencia con IC 95 % por bootstrap, McNemar en `eval_md` y
cota de no retroceso en N2a y N2b (−1,5), todo **descriptivo**. Llena los puntos del FODA de la familia QD
(`foda_agentes.md`): Q-F1 (celdas del archivo), Q-D1 (QD − control en `eval`), Q-D2 (brecha entre `val` y `eval`) y
Q-O2 (repertorio por arquetipo). Q-O1 (frente a los I/J/K de M-C) no se mide: aquellos se midieron en otra regulación y
con otros equipos.

**Qué no corre.** La etapa 2 de §4.50 (réplica con 2 semillas más) queda fuera: §4.54 la pide solo con 2 días de margen
el 15-12, y el calendario no lo da.

**Cola:** `scripts/server/ijk_corte_queue.sh` → `~/iapsvgc_runs/ijk_corte`, marca IJK_DONE. Espera `EF_DONE ok` y
GH_MD_DONE (un método a la vez). Antes de entrenar: pruebas, y un humo en vivo de los 4 brazos con una evaluación corta,
que comprueba combate `md2`, contadores de turnos y equipo propio del pool. Al final escribe `ijk.md`, `ijk.json` y
`ijk.env` (checkpoints para la Conclusión). Estimación: ~16–20 h de entrenamiento + ~2–3 h de evaluación.

**Límites declarados**

- Una sola semilla: el efecto de un QD frente al control varía entre semillas (−4,2 a +7,2 en md1 y md2).
- La parte por arquetipo de la elección usa el grupo `train`, que el F del corte ya vio. Afecta a todas las élites por
  igual.
- La élite desplegada se elige con `val`, así que su resultado en `val` está inflado (es lo que mide Q-D2).

### 4.56 Arreglo de la Mega en F, memoria de serie en Reg M-D y base refrescada (FIJADO el 16-12-2026, antes de medir)

**Origen.** Partida online del 16-12 (`online_web_partidas.md`): con su megapiedra, el perfil de la observación usaba la
forma Mega (habilidad, tipos, stats, especie en la calculadora) antes de megaevolucionar. El Raichu rival con Raichunite Y
se veía con No Guard y no con Lightning Rod. El usuario pidió la versión en paralelo (16-12).

**Arreglo** (`obs_mega_live`, rl_env_spec v1.52, apagado por defecto). El perfil sigue la forma actual. El bloque
`MEGA_DIM` = 882 describe la Mega posible: habilidad, tipos y stats; daño y velocidad contra las dos formas; y por
movimiento propio, el daño y la atracción si el rival megaevoluciona. Lo leen PPO, DDQN, el BC y los I/J/K.

**Decisión del usuario (16-12).** Se fija solo con F. La cola considera dos pendientes: la información de las partidas
anteriores dentro del BO3 (la memoria de serie, confirmada solo en M-C, §5.23) y todo el repositorio de equipos y
partidas guardadas al terminar lo encolado.

| Pieza | Valor |
|---|---|
| Agente | **F** (PPO): es la base de I/J/K. E (DDQN) queda fuera: su entrenador no tiene el brazo de control de §4.55 y su corte ya quedó debajo del E anterior (§5.51) |
| Brazos | `ctl` = F del corte + 1M pasos, sin la bandera; `mega` = lo mismo con `--obs-mega-live 1`. Receta del control de §4.55: `train2 --control`, mosaico `bcmd`, pool de 5, vista previa pv2 congelada, semilla 0. **Optimizador nuevo en los dos** (`--reset-optim`), porque el brazo Mega no puede reutilizar el estado de Adam de su primera capa |
| Arranque | Desde `ppo_Fmd_s2` (elección por `val`). En `mega`, la primera capa recibe las 882 columnas en 0 |
| Base de datos | **Refrescada al arrancar** (paso 0b, `md_base_v3_queue.sh` con carpetas nuevas → `mdbase4`): última descarga incremental, partidas del robot espectador, pool v4 (mismo constructor que v3, con un grupo `eval_md` nuevo), conjunto M-C + M-D y BC m1/m2/m3 + vista previa. Regla R-B (§4.51) frente al BC vigente (`mdbase`); si no se adopta, sigue el vigente. El rival de evaluación `htr_md` sigue siendo el de md1 |
| Evaluación | Pareada, semilla base 70 000, como §4.55: N2a en `eval_md` y en `eval` (clima, TR, tailwind; H 2.3 y BC `htr_md`; 160 por clase y rival), N2b en `eval` (3 heurísticas + nivel 3; 240), `descmd` (80) |

**Reglas propuestas.**
- **R-MG1 (adopción, no inferioridad).** Cota inferior pareada de mega − ctl > −1,5 pts en N2a (`eval_md` y `eval`
  juntos) **y** en N2b. Es un arreglo de un error de información, así que basta con que no empeore.
- **R-MG2 (mejora, secundaria).** mega > ctl en N2a `eval_md` (McNemar de un lado, α = 0,05). Es descriptiva para la
  adopción.
- **R-MG3 (memoria de serie en Reg M-D).** Series BO3 en `eval_md` (clima, TR, tailwind; H 2.3 y BC; 40 series por clase y
  rival) jugadas dos veces por brazo, con la memoria y con la memoria en blanco (`RL_SERIES_MEMORY_BLANK=1`: cada partida
  se ve como la 1 de la serie, sin reentrenar). Pares por serie de los dos brazos juntos (480); McNemar de un lado,
  α = 0,05. Descriptivo: partidas 2–3.
- Se adopta `obs_mega_live` en F (y en lo que parta de F) si R-MG1 se cumple. Si R-MG3 no se cumple, la memoria de serie
  de F pasa al FODA como "sin evidencia en Reg M-D" y el plan de mejora la revisa; no se quita sin otra prueba.

**Expectativa (antes de medir).** Efecto pequeño. Solo cambian las partidas con un Pokémon con megapiedra cuya
habilidad o tipos cambien al megaevolucionar, y el bloque nuevo parte en 0. Probable: R-MG1 ✅, R-MG2 sin confirmar
(+0 a +1,5 pts). R-MG3: +0 a +3 pts en series, confirmación dudosa (en M-C, PPO v3 sin tarea auxiliar dio −1,8, §5.16).

**Límites declarados.** El pool v4 cambia el grupo `eval_md`, así que las cifras absolutas no se comparan con el corte;
las comparaciones de §4.56 son pareadas dentro de la cola. Los dos brazos parten del F del corte, entrenado con la base
v3; la base nueva entra por el mosaico de rivales y la evaluación.

**Cola:** `scripts/server/mega_fix_queue.sh` → `~/iapsvgc_runs/mega_fix`, marca MEGA_DONE. Espera `CONC_DONE ok` (la
Conclusión 2.0 es la última cola de la cadena) y después refresca la base. Antes de entrenar: pruebas y humo en vivo de los 2 brazos. El humo
comprueba `obs_mega_live` en el checkpoint y en los workers, `md2` y los contadores de turnos. Al final escribe
`mega.md` y `mega.json` (`showdown/rl/mega_fix_report.py`). Registrada y lanzada el 16-12 a las 17:42 en `_v12`; ensayo previo ok (ver changelog). Equipo propio: el pool de 5, como pide el usuario para toda mejora de E y F.

**Enmienda B (17-12-2026, antes de medir): entrada condicional en el corte.** Pedido del usuario: que el arreglo entre en
el corte del 20-12 si alcanza el tiempo. Regla fija, sin mirar resultados:
- **Plazo:** `MEGA_DONE ok` escrito en `~/iapsvgc_runs/mega_fix/queue.log` antes del **20-12-2026 a las 14:00** (hora de
  Perú). Así quedan 4 h para documentar antes del corte (18:00).
- **Si se cumple:** §5.x de §4.56 (R-MG1, R-MG2, R-MG3, refresco de la base) entra en el documento del corte, y el FODA
  de F se actualiza con esos veredictos. Si R-MG1 ✅, F con `obs_mega_live` pasa a ser el F vigente después del corte. Los
  cruces de la Conclusión 2.0 **no se rehacen**: ya están medidos con el F del corte, así que el corte lo declara.
- **Si no se cumple** (cola sin terminar, `MEGA_DONE` con error o escrito después de las 14:00): §4.56 queda como
  resultado posterior al corte. El corte menciona solo el diseño fijado y el estado de la cola. La cola **no se corta ni
  se acorta** para llegar: sigue hasta terminar y se documenta después.
- Pase lo que pase, la cola no cambia. Esta enmienda solo decide si el resultado entra en el documento del corte.

### 4.57 Equipos nuevos: ¿la ventaja de F e I sobre G viene de pilotar los equipos con los que entrenaron? (FIJADO el 22-12-2026, antes de medir)

**Origen.** En la Conclusión 2.0 (§5.54), F e I quedan por encima de G. F gana a G el 57 % en su cruce, e I el 55 %. Pero F
e I entrenaron pilotando esos mismos 5 equipos del pool, y G no entrena. El paper (HCII 2027) lo declaraba como
hipótesis. El usuario pidió medirlo (22-12) y aprobó la ejecución.

| Pieza | Valor |
|---|---|
| Participantes | F, G e I **tal como jugaron la Conclusión 2.0** (mismos checkpoints, md5 comprobado, misma configuración y misma base `mdbase`) |
| Cruces | F–G, I–G (confirmatorios) y F–I (descriptivo). 25 combinaciones × 32 repeticiones = **800 series BO3 por cruce**, con asientos alternados |
| Condición `p5` | El pool de 5 de la Conclusión (los equipos con que entrenaron F e I) |
| Condición `n5` | 5 equipos que F e I **nunca vieron** (ni como propios ni como rivales), uno por arquetipo, del grupo `eval_md` del pool v3 con el que entrenaron |
| Programa | `v2_run` de la Conclusión (etapa 1, repeticiones 1–32), con series nuevas en las dos condiciones |

**Regla de elección de `n5`** (`novel5.select_novel5`, fija, sin mirar resultados; es la del pool de 5 de §4.54 con
los datos que guarda el pool v3). Por clase, en orden fijo:
- el equipo de `eval_md` cuya clase (en el pool y según el detector) es esa clase;
- con la mayor suma de frecuencias de sus 6 especies entre los equipos M-D de esa clase;
- con a lo sumo 3 especies compartidas con cada equipo del pool de 5 y con cada equipo nuevo ya elegido;
- con hoja distinta de las del pool de 5.
- Desempate: hash fijo. Si una clase no tiene candidato, se toma de `reserva.json` (tampoco vistos) y se declara.
- Los equipos quedan fuera del repositorio (`~/iapsvgc_data/pool_new5`).

**Pruebas** (Holm m = 2, α = 0,05, una cola). Ventaja propia de X = victoria de X contra G en `p5` − victoria de X contra
G en `n5`.
- **R-NV1:** la ventaja propia de F es > 0.
- **R-NV2:** la ventaja propia de I es > 0.
- p por aproximación normal con el error estándar del bootstrap por grupos (combinación × bloque de 4 repeticiones,
  como `v2_report`), 2 000 réplicas, independiente por condición.

**Descriptivo.**
- Victoria de F e I contra G en `n5` con su IC: ¿siguen por encima de G con equipos nuevos?
- F–I en las dos condiciones.
- Filas por equipo propio y segundos por serie.

**Cómo se lee (fijado ahora).**
- R-NV1/R-NV2 ✅ → parte de la ventaja de los agentes que aprenden viene de conocer sus equipos.
- Si además el IC de F–G en `n5` queda debajo de 50 % → con equipos nuevos, G es más fuerte. El paper recomienda la
  búsqueda para equipos que el agente no conoce.
- Si el IC de F–G en `n5` queda encima de 50 % → F sigue por encima de G aun con equipos nuevos.
- En otro caso → sin diferencia demostrada con equipos nuevos.

**Potencia.** Con 800 series por cruce y condición, el error estándar de la diferencia es ≈ 2,5 pts. Se detecta una
ventaja propia de ~7 pts con ~80 % de potencia (Holm). Una ventaja de 3–4 pts quedaría sin evidencia.

**Expectativa (antes de medir).** Ventaja propia positiva, de +3 a +10 pts. Con equipos nuevos, F cerca de G (45–55 %).

**Límites declarados.**
- 5 equipos por condición: un arquetipo = un equipo.
- `n5` no tiene la misma "fuerza" que el pool de 5. En cada cruce los dos agentes juegan las 25 combinaciones con los
  mismos equipos, así que la fuerza de los equipos afecta a los dos lados.
- Una sola versión de cada agente: la del corte, sin el arreglo de la Mega.

**Cola:** `scripts/server/novel5_queue.sh` → `~/iapsvgc_runs/novel5`, marca NOVEL5_DONE. Pasos: elección de `n5`,
participantes con md5, pruebas, humo en `n5`, `p5`, `n5` e informe (`novel5.md` / `novel5.json`). Estimación:
~2 h con 16 procesos.

### 4.58 Los tres primeros con el arreglo de la Mega, contra personas en el ladder de Reg M-D BO3 (FIJADO el 22-12-2026, antes de medir)

**Decisión del usuario (22-12).**
- Se reentrenan los tres primeros de la Conclusión 2.0 con la corrección de la Mega y el millón de pasos extra.
- Se prueban contra personas en el ladder `gen9championsvgc2026regmdbo3`, jugando desde el laptop, con el pool de 5.
- El resultado va al paper.
- El ladder no empieza todavía: se deja implementado.

**Desviación declarada.** `obs_mega_live` no pasó R-MG1 (§5.55): no se adoptó por falta de precisión, con un efecto
≈ 0. Se usa igual por decisión del usuario: corrige un error de información visto en partidas reales.

**Quiénes.** Los tres primeros por Bradley-Terry: I, F y J. Comparten el puesto 1 con K; ningún par entre ellos se
confirmó (§5.54).

| Agente | Qué juega | Origen |
|---|---|---|
| F' | Brazo `mega` de §4.56: F del corte + 1M pasos con `obs_mega_live` | Ya entrenado (`mega_fix/mega/final.pt`); no se reentrena |
| I' | QD-PPO + 1M pasos **desde F'** | Parte A |
| J' | QD-PGA + 1M pasos **desde F'** | Parte A |

Todos usan la vista previa pv2 del corte, congelada.

**Parte A: I' y J'** (`scripts/server/ijk_mega_queue.sh` → `~/iapsvgc_runs/ijk_mega`, marca IJKM_DONE).
- Receta de §4.55 con F' como base: pool de 5, mosaico `bcmd`, base `mdbase4` (la de F', con el BC m3 nuevo), 1 semilla,
  y elección del desplegado y del repertorio igual.
- La bandera de la Mega viaja en el checkpoint. El humo comprueba que I' y J' la tengan, en el checkpoint y en el
  entorno.
- Evaluación pareada **descriptiva** como §4.55, con F' en el lugar del control. Sin regla de adopción: los tres van al
  ladder.
- Espera `NOVEL5_DONE` (§4.57; un método a la vez). Estimación: 8–16 h de entrenamiento + ~2 h de evaluación.

**Parte B: ladder** (`scripts/online/ladder_md_bo3.py`, laptop, CPU).
- Una cuenta por agente, para que cada uno tenga su propio rating.
- N series BO3 por agente; N lo fija el usuario antes de empezar, y la propuesta es 50.
- Cada serie: equipo del pool de 5 sorteado con semilla fija, memoria de serie en vivo y la acción más probable. I' y
  J' cambian de red según el arquetipo del equipo rival (hoja abierta).
- Se guarda por serie, fuera del repositorio:
  - rival **anonimizado** (hash con sal; nunca el nombre);
  - clase propia y clase del rival;
  - partidas y resultado;
  - rating antes y después;
  - decisiones y errores.
- Repeticiones locales, fuera del repositorio.

**Métricas (descriptivas, sin prueba confirmatoria).** El emparejamiento del ladder depende del rating, así que la
victoria de cada agente tiende al 50 % y no se compara entre agentes como si fueran el mismo experimento.
- Rating del ladder al final y su máximo.
- Victoria en series con IC de Wilson, en total y por clase propia y rival.
- Victoria por partida 1, 2 y 3.
- Fallos de decisión y series incompletas.

**En el paper.** Solo cifras agregadas: ningún nombre de jugador ni repetición identificable. Las partidas son del
ladder público, entre cuentas anónimas.

**Límites declarados.**
- Rivales no controlados: rating, hora y experiencia distintos.
- Un agente por cuenta y sin orden aleatorio entre agentes: el meta del ladder puede cambiar entre uno y otro.
- Las personas no saben que juegan contra un programa.

**Enmienda A (22-12-2026, antes de medir): entra K.** Decisión del usuario: los cuatro que comparten el puesto 1
(I, F, J y K) juegan el ladder.
- K' = QD-PPGA + 1M pasos desde F', con la misma receta. Se agrega a la cola, que entrena I', J' y K' en serie y los
  evalúa junto a F'.
- La cola de I'/J' se detuvo mientras esperaba, sin haber entrenado nada, y se relanzó con K desde una carpeta nueva.
- Estimación: +6–7 h de entrenamiento.
- El ladder usa una cuenta por agente: 4 cuentas.

**Enmienda B (23-12-2026, antes de jugar): cómo se corre el ladder.** Decisiones del usuario: N = **50 series BO3 por
agente**; arranca solo cuando la cola de I'/J'/K' termine (`IJKM_DONE`); la cuenta de K' puede jugar sin registrar.
- **Cuentas:** cuatro nombres neutros, uno por agente, que no indican que se trata de un programa. Los nombres no van
  al repositorio ni al paper. Con el nombre, un lector podría encontrar las repeticiones públicas y a los rivales. Las
  de F', I' y J' están registradas; la de K' juega como nombre sin registrar (sin contraseña). Si Showdown no guarda
  el rating de un nombre sin registrar, K' se informa sin rating y se declara.
- **Credenciales fuera del repositorio:** `~/.iapsvgc/ladder.env` (opción `--env-file` del script). El `.env` del
  repositorio está versionado y no se usa para estas cuentas. La sal del anonimato es nueva y solo está en ese archivo.
- **De a uno y en rondas** (`scripts/online/ladder_rotation.sh`): F', I', J' y K' juegan en rondas de 5 series cada
  uno, uno a la vez, hasta 50.
  - Uno a la vez para que nuestras cuentas no se crucen. La regla 4 de Showdown prohíbe manipular el ladder jugando
    contra cuentas propias, y sus reglas no mencionan los bots.
  - En rondas para que, si el laptop se detiene, los cuatro agentes tengan datos parecidos.
  - Esto reemplaza el límite "un agente por cuenta y sin orden aleatorio": el orden ahora rota cada 5 series.
- **Series entre cuentas propias:** si igual ocurre una, queda marcada `contra_propia` y se excluye del análisis.
- **Comprobaciones previas:**
  - inicio de sesión de las tres cuentas registradas;
  - md5 de los 11 checkpoints copiados del servidor;
  - ensayo sin conexión de los cuatro agentes: `obs_mega_live`, memoria de serie, vocabulario md2 y repertorio;
  - calculadora de daño local en el laptop.

**Enmienda C (23-12-2026, con el ladder en marcha): falla del repertorio en CPU, series excluidas y repetidas.**
- **Falla.** Las élites del repertorio de I', J' y K' (`elite_*.pt`) se guardaron en la GPU del servidor. Al cambiar de
  red en la vista previa, el laptop (solo CPU) no pudo cargarlas: el agente no eligió equipo y perdió o quedó trabado.
  El ensayo sin conexión solo cargaba la red principal, así que no la detectó.
- **Afectadas:** solo las series contra un arquetipo con élite propia.
  - I': series 0, 2 y 4 (rivales trick room y clima).
  - J': la serie 1, que quedó trabada y no se anotó.
  - F' no usa repertorio y K' aún no había jugado.
- **Corrección** (`ladder_md_bo3.py`): toda recarga de red usa `map_location='cpu'`, y el ensayo sin conexión carga
  ahora todas las redes del repertorio. Se comprobaron los 12 cambios de I', J' y K'.
- **Tratamiento:**
  - Las series afectadas pasan a `series_excluidas.jsonl`, con el motivo.
  - No cuentan para las 50 y se juegan otras en su lugar.
  - La serie trabada de J' sí movió el rating del ladder. Por eso se informa el rating final como está, con esta nota.
- **Fuera de las 50 por agente se informan:** el número de series excluidas por agente y su resultado.

**Enmienda D (23-12-2026, con el ladder en marcha): serie decidida que no se cerraba.**
- **Falla.** En BO3, poke-env cuenta la serie en la sala del BO3 y `ladder(1)` solo vuelve cuando llega el «win» de esa
  sala. La serie 1 de J' (15:15) terminó 0-2, pero ese mensaje no llegó, probablemente porque el rival salió de la sala.
  El ejecutor quedó esperando ~2 h. Su corte por inactividad (4 min) no actuaba porque corría después de `ladder(1)`.
- **Corrección** (`ladder_md_bo3.py`):
  - `ladder(1)` corre como tarea en paralelo y la serie la cierra el bucle propio: decidida, o 4 min sin cambios.
  - Si poke-env no termina en 90 s, la tarea se cancela y su contador de partidas se vacía para la serie siguiente.
  - La fila lleva `cierre_forzado`. Hay una prueba nueva que reproduce el caso, y las 7 pruebas pasan.
- **Tratamiento:**
  - Esta serie **sí cuenta**: el juego no se afectó, solo el registro. Excluirla quitaría una derrota y sesgaría el
    resultado a favor.
  - Se anotó desde las repeticiones locales, con la marca `anotada_desde_replay`: resultado, turnos, equipo propio,
    clase del rival por las hojas vistas y rival anonimizado.
  - Los campos que no se pueden recuperar (rating, decisiones, duración) quedan vacíos.
- **Se informan:** el número de series con `cierre_forzado` por agente.

**Enmienda E (23-12-2026, con el ladder en marcha): la cuenta sin registrar de K' no iniciaba sesión.**
- **Falla.** El modo sin contraseña de poke-env manda una assertion vacía, que solo sirve en servidores locales. El
  servidor oficial respondió «nametaken … authentication token was invalid». K' no jugó nada entre las 17:33 y las 19:05,
  y la rotación quedó detenida en K'.
- **Corrección** (`ladder_md_bo3.py`):
  - Las cuentas sin contraseña piden su assertion al servidor de cuentas con `act=getassertion`, como hace el cliente web.
  - Se probó contra el servidor oficial y la sesión abre con el nombre de K'.
  - Si no hay sesión en 120 s, el ejecutor sale con código 3 y la rotación sigue con el agente siguiente.
  - Hay una prueba nueva, y las 8 pruebas pasan.
- **Tratamiento:** no se jugó ninguna serie de K', así que no hay nada que excluir.

### 4.59 Base Reg M-D v5: solo M-D (23-12-2026, prerregistrado antes de medir)

**Decisiones del usuario (23-12-2026).** Han pasado varias semanas de Reg M-D. Por eso:
- El BC se reentrena **solo con partidas M-D**: el robot espectador más las descargas de Showdown. Se descarta M-C
  sin comparar un brazo mixto ("solo M-D directo").
- Los equipos se actualizan con las hojas M-D nuevas (**pool v5**), y los rivales de entrenamiento futuros salen
  **solo de M-D** (`PS_TEAM_MD_PROB=1`).

**Datos al prerregistrar** (antes de la última pasada de descarga):

| Fuente | Partidas BO3 |
|---|---|
| Descargas de Showdown (`md_bo3`) | 4 825 |
| Robot espectador (`md_live`) | 1 446 |
| Repetidas entre las dos | 260 |
| **M-D únicas** | **≈ 6 000** |

- Hay además 726 BO1, que solo aportan si tienen hojas abiertas.
- Como referencia, la base v3 (§5.49) se armó con 1 366 partidas M-D.

**Qué se hace** (`scripts/server/md_base_v5_queue.sh`, salida `~/iapsvgc_runs/mdbase5`, marca `MDBASE5_DONE`):
1. Pruebas, incluida `tests/test_md_base_v5.py`.
2. Última pasada de descarga y foto congelada (`md_snapshot_v5`). El robot sigue corriendo; la foto ya no cambia.
3. Auditoría y pool v5. Es el mismo armador que v3/v4: hojas M-D nuevas, cuota por arquetipo y grupo `eval_md`.
   - Se informa cuántos equipos M-D hay por grupo y por arquetipo (`showdown.rl.md_only_pool`).
4. Conjunto M-D (`human_bc_dataset_plan_md_v5`), sin unión con M-C.
5. BC m1, m2, m3 y vista previa con la misma receta que §4.51, pero con peso natural (todo M-D).
   - El rating queda en la escala M-D propia: sin M-C no hay mapeo por percentil, y el BC juega en el percentil 90
     de sus propios datos.
6. Comparación con el BC vigente sobre jugadores M-D no vistos (`bc_compare`).
   - Vigente: combate mdbase4 `bc_s10` m1–m3 y vista previa de md1.
   - Es **descriptiva**: por decisión del usuario, la adopción es directa.
   - Si el nuevo resulta peor en M-D con IC que excluye 0, se informa y se consulta antes de usarlo.
7. Humo en vivo: entrenamiento corto con rivales solo M-D y 4 partidas en `eval_md`.
8. `base_v5.env` para las colas siguientes.
   - BC m3 y vista previa nuevos; pool v5; `PS_TEAM_MD_PROB=1.0`.
   - El rival de evaluación `htr_md` sigue congelado en md1, para comparar con resultados anteriores.

**No cambia:** los agentes del ladder (§4.58) siguen como están. La base v5 es para entrenamientos futuros.

**Se informa (§5):**
- Partidas, jugadores y hojas de la foto.
- Equipos del pool v5 por grupo, regulación y arquetipo.
- NLL de prueba M-D nuevo vs vigente, con IC por jugador, global y por arquetipo.
- Duración.

### 4.60 BC: solo M-D frente a preentrenar con M-C y ajustar con M-D (23-12-2026, prerregistrado antes de medir)

**Estado:** terminada el 23-12; resultados en §5.59. **Orden decidido por el usuario:** primero el BC, después F;
todavía sin autojuego.

**Pregunta.** §4.59 descarta M-C y con eso la mayoría de los datos. ¿Imita mejor a jugadores M-D un BC que aprende
primero con M-C y luego se ajusta con M-D? Además, ¿sirve dar menos peso a las decisiones de partidas perdidas?

**Brazos** (3 semillas de entrenamiento; receta m1, `--plan-obs`; todos ven la misma foto M-D, `md_snapshot_v5`):

| Brazo | Combate | Vista previa |
|---|---|---|
| `md` | Desde cero, solo M-D | v2.1b → M-D |
| `pre` | M-C → ajuste M-D (lr 1e-4) | v2.1b → M-C → M-D (lr 1e-4) |
| `gana` | Como `pre`; en el ajuste, las decisiones de partidas perdidas pesan 0,5 (`HUMAN_BC_LOSS_WEIGHT`) | — |

**Reglas.** El conjunto de prueba son jugadores M-D no vistos; el reparto por jugador es el mismo en M-C y M-D.

| Regla | Condición |
|---|---|
| R-BC1 (combate) | NLL de `pre` < `md`: promedio de las 3 semillas por fila, un lado, remuestreo por jugador, Holm (m = 2, α = 0,05), ≥ 2 de 3 semillas a favor y ≥ 10 jugadores |
| R-BC2 (vista previa) | Lo mismo con la vista previa |
| R-BC3 (partidas ganadas) | Solo si R-BC1 ✅. `gana` reemplaza a `pre` si F' le gana menos (IC 95 % pareado que excluye 0) y su NLL en decisiones de partidas ganadas no empeora más de 1 % (límite superior de 95 %) |
| R-BC4 (curva de datos, informativa) | El ganador de cada pieza se entrena también con el 25 y el 50 % de las series M-D de entrenamiento, 3 semillas. «Faltan datos» si el 100 % baja la NLL frente al 50 % con el criterio de R-BC1 (Holm propio, m = 2) |

- Si R-BC1 o R-BC2 falla, esa pieza queda en `md`.
- R-BC4 se pidió el 23-12, antes de medir. No cambia el BC elegido: orienta si conviene juntar más partidas o cambiar la
  red. Los recortes son anidados y por serie completa (`HUMAN_BC_DATA_FRAC`); la etapa M-C no se recorta. Que no haya
  mejora demostrada no prueba que los datos basten.
- **Fuerza:** F' juega contra la semilla elegida por val de cada brazo, 200 partidas por clase (5 clases) en `eval_md`,
  con la misma semilla base y la misma vista previa BC. `pre` frente a `md` es descriptivo.
- **Salida:** ajuste m3 (clima y trick room) desde el ganador y `base_v6.env`, que no se activa sola.

**Limitaciones.** La NLL mide imitación, no fuerza contra personas. R-BC3 usa solo a F' como rival.

**Código:** `scripts/server/bc_pretrain_queue.sh` (marca `BCPRE_DONE`, espera `MDBASE5_DONE ok`),
`showdown/human_bc/bc_pretrain_report.py`, `tests/test_bc_pretrain.py`.

### 4.61 F con más peso del BC humano (23-12-2026, prerregistrado antes de medir)

**Estado:** terminada el 26-12 (`_v20`, código `9c5b0c6`), con el BC de `base_v6.env` (§5.59 y §5.62); resultados en §5.63.

**Pregunta.** F entrenó con el BC en el 25 % de sus partidas (mosaico `bcmd`). ¿Mejora si sube al 50 %?

| Rival de entrenamiento | `ctl` (`bcmd`) | `bch` (`humano`) |
|---|---|---|
| BC humano | 25 % | 50 % |
| Aleatorio | 14 % | 5 % |
| Greedy solo | 14 % | 7 % |
| Greedy joint | 14 % | 8 % |
| Joint nivel 3 | 14 % | 12 % |
| Joint nivel 4 | 14 % | 12 % |
| Expectimax | 5 % | 6 % |

- Los dos brazos salen de F' (§4.56, brazo `mega`), con +1M pasos, optimizador nuevo, 3 semillas, pool de 5, pool v5 con
  rivales solo M-D y el BC de `base_v6.env`.
- **Sin autojuego:** ningún rival de entrenamiento es una copia de F ni de otro agente aprendido propio.
- **Evaluación pareada** como §4.56, sin series. Los rivales `htr_md` y H no se usan para entrenar.

| Regla | Condición |
|---|---|
| R-FB1 (mejora) | `bch` > `ctl` en N2a `eval_md`: McNemar de un lado, p < 0,05 con las semillas juntas, y ≥ 2 de 3 semillas a favor |
| R-FB2 (sin retroceso) | Cota inferior pareada > −1,5 pts en N2b y en N2a `eval` |

Se adopta `humano` si pasan las dos. **Limitación:** `htr_md` también es un BC, así que un mosaico con más BC puede
favorecerse en ese rival; se informa además el resultado solo contra H. La prueba final es la escalera contra personas.

**Código:** `scripts/server/f_bc_queue.sh` (marca `FBC_DONE`), `showdown/rl/f_bc_report.py`, `tests/test_bc_pretrain.py`.

### 4.62 BC avanzado: memoria de turnos y vista previa con contexto (23-12-2026, prerregistrado antes de medir)

**Estado:** terminada el 24-12 (`_v18`, código `8654126`); resultados en §5.60.

**Pregunta.** El BC ve un solo turno y elige la vista previa sin saber qué pasó en la serie. ¿Imita mejor si ve sus últimas
decisiones de la partida y el historial de la serie?

| Pieza | Control | Brazo |
|---|---|---|
| Combate | `cont`: ajuste extra sin nada nuevo | `tmem`: atención sobre las últimas 8 decisiones de la partida |
| Vista previa | `pv_cont`: ajuste extra sin nada nuevo | `pv_ctx`: 52 entradas con lo que trajo cada lado antes, el marcador de la serie y el plan de cada equipo |

- Todo parte del BC que elija §4.60, antes de su ajuste m3, con el mismo conjunto M-D: lr 1e-4, hasta 40 épocas con parada y 3 semillas.
- Las ramas nuevas empiezan en cero, así que la red ampliada calcula al inicio lo mismo que la original.

| Regla | Condición |
|---|---|
| R-AV1 (combate) | NLL de `tmem` < `cont` en jugadores M-D no vistos: un lado, remuestreo por jugador, Holm (m = 2, α = 0,05), ≥ 2 de 3 semillas a favor |
| R-AV2 (vista previa) | Lo mismo con `pv_ctx` frente a `pv_cont` |
| R-AV3 (vista previa desplegada) | `pv_ctx` reemplaza a la regla `arq` si R-AV2 ✅ y F' le gana menos series (IC 95 % pareado entero bajo 0) |

- Queda `tmem` si R-AV1 ✅ y F' no le gana más series (el IC 95 % pareado no queda entero sobre 0).
- **Fuerza:** 120 series BO3 de F' por clase rival (5 clases) y brazo, con las mismas semillas y equipos.
- **Salida:** ajuste m3 desde el ganador y `base_v7.env`, que no se activa sola.

**Limitaciones.** Con pocos datos M-D la memoria puede sobreajustar; por eso el control recibe el mismo ajuste extra. F' es el único
rival de la prueba de fuerza.

**Código:** `scripts/server/bc_adv_queue.sh` (marca `BCADV_DONE`, espera `BCPRE_DONE ok`), `showdown/human_bc/bc_adv_report.py`,
`preview_ctx.py`, `tests/test_bc_advanced.py`, `tests/test_bc_adv_report.py`.

### 4.63 F con el imitador humano como ancla (23-12-2026, prerregistrado antes de medir)

**Incidencia (28-12):** la evaluación cerró a las 05:59 con 53 de 54 pruebas. `s2/n2amd_anc_trick_room` se cortó dos veces porque una
partida no inició en 90 s. Se reanudó a las 06:16 solo para esa prueba, con las mismas semillas y sin mirar los resultados de los brazos.

**Estado:** terminada el 28-12 (`_v21`, código `65aec6b`); resultados en §5.64.

**Pregunta.** ¿Mejora F si durante el PPO se castiga alejarse de lo que jugaría un humano?

- **Brazos:** `ctl` = F' + 1M pasos; `anc` = lo mismo más `coef · KL(F ‖ imitador)`, con `coef` lineal hasta 0. Los dos usan el mosaico
  que deje §4.61 (`MOS_CTL`), 3 semillas y optimizador nuevo. Las partidas de evaluación son nuevas (semillas desde 91000).
- **Imitador:** red con la forma de F y sus mismas entradas, entrenada con las partidas M-D de §4.60. Hay dos arranques (de cero y desde F) y
  se usa el de menor NLL de validación. Su política se mezcla con un 1 % uniforme para que la KL sea finita.
- **Peso:** 0,02, 0,05 o 0,1, elegido con pilotos de 200k pasos (semilla 9) por el puntaje de validación del entrenador, nunca con `eval`.

| Regla | Condición |
|---|---|
| R-FA1 (mejora) | Como R-FB1 (§4.61), `anc` > `ctl` |
| R-FA2 (sin retroceso) | Como R-FB2 (§4.61) |

Se adopta si pasan las dos. La diferencia con piKL (§5.33, falló) es que aquel ajustaba el BC al jugar; este ajusta el entrenamiento de F.

**Desviación declarada (26-12-2026, antes de entrenar y evaluar los brazos; OK del usuario).** El brazo `ctl` no se vuelve a entrenar: se
reutilizan los tres `ctl` de §4.61 (`f_bc/s0..s2/ctl`, copiados a `f_ancla/s0..s2/ctl` con la misma suma sha256).

- **Por qué valen:** §4.61 no cambió nada, así que coinciden el F de partida, la mezcla `bcmd`, el BC, la vista previa, los equipos, las
  semillas (0, 1, 2), 1M pasos y el optimizador nuevo. Entre los dos commits (`9c5b0c6` y `65aec6b`) el entrenamiento solo añade el
  autojuego de §4.68, que aquí no se usa.
- **Qué no cambia:** el brazo `anc`, las reglas y la evaluación. Los dos brazos juegan las partidas nuevas (semillas desde 91000).
- **Qué se pierde:** el resultado de estos controles en las partidas de §4.61 ya se conocía, y §4.61 y §4.63 comparten control, así que
  sus resultados no son independientes entre sí.
- **Qué se gana:** unas 25 h de servidor.

**Limitación.** El rival `htr_md` también viene de datos humanos; se informa aparte el resultado solo contra H.

**Código:** `scripts/server/f_ancla_queue.sh` (`EXP=ancla` de `f_bc_queue.sh`) (marca `FBC_DONE`), `PPOAgent.set_anchor`, `tests/test_bc_anchor.py`.

### 4.64 G guiado por la red de F (23-12-2026, prerregistrado antes de medir)

**Estado:** preparada, sin encolar. Va después de §4.61 / §4.63 para usar el F que quede.

**Pregunta.** G reparte sus simulaciones con un prior de daño hecho a mano. ¿Gana más si la raíz mezcla ese prior con la política de F?

- **Brazos:** `GS` = G 8; `GN` = G 8 con prior `(1 − w)·daño + w·F`. Sufijo 3 = contra greedy_joint nivel 3; 0 = contra el joint normal.
- **Peso `w`:** 0,25, 0,5 o 0,75, por series ganadas contra el nivel 3 en `val` (semillas 9101–9104); en empate, el menor.
- **Muestra:** bloque nuevo **C22 = 11501–11534** (34 semillas), todos los equipos de `eval_md`, ida y vuelta, SP estándar para los dos.

| Regla | Condición |
|---|---|
| R-GN1 (mejora) | `GN3` > `GS3` en series: McNemar de un lado, p < 0,05 |
| R-GN2 (sin retroceso) | `GN0` no inferior a `GS0`, margen 1,5 pts, p < 0,05 |

Se adopta si pasan las dos; como se exigen juntas, no se corrige por dos pruebas.

**Limitaciones.** F entrenó con los 5 equipos del pool y pierde 28 pts con equipos nuevos (§5.56), así que su política puede ser mala
guía con los equipos de `eval_md`. El valor de F en las hojas no se prueba: pediría armar la observación con la calculadora unas 200
veces por decisión.

**Código:** `scripts/server/g_net_queue.sh` (marca `GNET_DONE`), `showdown/rl/mcts_puct/net_guide.py`, `net_report.py`,
`tests/test_mcts_net_guide.py`, `tests/test_mcts_net_report.py`.

### 4.65 Diagnóstico de E y H, y retornos de 3 pasos para E (23-12-2026, prerregistrado antes de medir)

**Estado:** preparada, sin encolar. La parte B se aprueba aparte.

**Parte A, diagnóstico** (equipos de `val`):

| Agente | Qué se mide | Lectura |
|---|---|---|
| E | Q de la jugada elegida frente al retorno descontado real: 300 partidas contra cada uno de 4 rivales (BC, joint, joint nivel 3 y expectimax) | R-EQ: en los turnos 1 a 3, \|sesgo\| ≥ 0,10 con IC 95 % que excluye 0, o correlación por rangos < 0,20 |
| H | Celdas de la matriz de la raíz sin visitar y acuerdo con G, con 200 y 800 simulaciones (semillas 9201–9204, contra el nivel 3) | Descriptivo: dice si H necesita más simulaciones o una matriz más chica |

**Parte B, solo si R-EQ se cumple.** `n3` = E con retornos de 3 pasos; `ctl` = E con 1 paso. Los dos salen del E del corte, con 1M pasos,
su receta y 3 semillas. Evaluación pareada como §4.61, contra `htr_md`, H y las heurísticas.

| Regla | Condición |
|---|---|
| R-EN1 (mejora) | Como R-FB1, `n3` > `ctl` |
| R-EN2 (sin retroceso) | Como R-FB2 |

**Limitaciones.** Q estima el retorno de la política con la que se aprendió y el objetivo está acotado a ±2, así que un sesgo pequeño es
esperable. Los retornos de 3 pasos no corrigen por las jugadas exploratorias (5 %) que quedan dentro de la ventana.

**Código:** `scripts/server/eh_diag_queue.sh` (marca `EHDIAG_DONE`), `showdown/rl/ddqn/q_diag.py`, `policy_diag --q-log`, `train --n-step`,
`tests/test_ddqn_nstep.py`.

### 4.66 I, J y K heredan el F mejorado (23-12-2026, prerregistrado antes de medir)

**Estado:** preparada, sin encolar. Solo corre si §4.61 o §4.63 cambian F.

Misma receta, evaluación y reglas que I', J' y K' (§4.58); cambian el F de partida, el BC y el mosaico, que salen de `f_next.env`. El
control es ese F sin entrenar más. Semillas nuevas desde 86000.

**Código:** `scripts/server/ijk_next_queue.sh` (marca `IJKM_DONE` en `~/iapsvgc_runs/ijk_next`), que llama a `ijk_mega_queue.sh`.

### 4.67 BC fijo, solo se entrena la rama nueva (24-12-2026, prerregistrado antes de medir; exploratorio)

**Estado:** terminada el 24-12 (`_v19`, código `6ea62f3`); resultados en §5.62.

**Pregunta.** En §5.60 las ramas nuevas casi no aprendieron, porque se ajustaba toda la red y la parada temprana cortaba antes.
Con el BC de §4.60 congelado, ¿la memoria de turnos o el contexto de la serie mejoran la imitación?

| Brazo | Qué se entrena | Para qué |
|---|---|---|
| `base`, `pv_base` | Nada: `pre` s2 y `pv_md` s1 de §5.59, sin cambios | Control |
| `tm8` | Solo la memoria de las últimas 8 decisiones | Combate |
| `tm1` | La misma rama, que ve solo la decisión actual | Separa la historia de la capacidad extra |
| `pv_ctx` | Solo la rama con las 52 entradas de contexto | Vista previa |

- 3 tasas (3e-4, 1e-3 y 3e-3) × 3 semillas por brazo, hasta 60 épocas, parada a las 8. La tasa se elige por la NLL media de
  **validación**; la prueba se mira una sola vez, con la tasa ya elegida.
- La época 0, es decir, el BC sin cambios, también compite: si la rama no mejora en validación, queda el BC de origen.

| Regla | Condición |
|---|---|
| R-RC1 (combate) | NLL de `tm8` < `base` en jugadores M-D no vistos, con el criterio de R-AV1 (Holm, m = 2) |
| R-RC2 (vista previa) | NLL de `pv_ctx` < `pv_base`, mismo criterio |
| R-RC3 (viene de la historia) | `tm8` − `tm1` con IC 95 % entero bajo 0 |

- **Adopción provisional.** Combate: R-RC1 y R-RC3 ✅ y F' no le gana más series (el IC no queda entero sobre 0). Vista previa:
  R-RC2 ✅ y F' le gana menos series que a la regla `arq` (IC entero bajo 0).
- **Fuerza:** 120 series BO3 de F' por clase (5 clases) y brazo, semilla 83000. Solo se mide lo que pasa la imitación.
- **Salida:** `base_v7.env` en `bc_rama` solo si algo cambia. No se activa sola.

**Limitaciones.** Es exploratoria: los jugadores de prueba ya se miraron en §4.60 y §4.62. Un resultado positivo debe confirmarse
con jugadores nuevos. La red congelada se ajustó a los jugadores de entrenamiento, así que la rama aprende sobre errores menores
que los que vería con jugadores nuevos.

**Código:** `scripts/server/bc_branch_queue.sh` (marca `BCRAMA_DONE`), `showdown/human_bc/bc_branch_report.py`,
`--freeze-base` en `train_bc` y `preview_bc`, `tests/test_bc_branch.py`.

### 4.68 F con autojuego y rivales mixtos (24-12-2026, prerregistrado antes de medir)

**Diseño cambiado el 28-12, antes de ver resultados:** revisión tras 2 semillas y posible parada (§4.74).

**Estado:** terminada el 30-12: parada tras 2 semillas, no se adopta (§5.67). Encolada el 26-12-2026 con el OK del usuario, en cadena: §4.63 → §4.70 → §4.72 (parte A) → **§4.68** → §4.69 → §4.71.
- Cada una espera a que la anterior termine bien; si una falla, la cadena queda en pausa.
- **Controles compartidos (fijado antes de medir):** si el control de una corrida tiene la misma receta que el de la anterior (F de partida,
  mezcla, ancla, recompensa, BC, pool, pasos, semillas y código), se copian sus 3 controles en vez de entrenarlos de nuevo. Las partidas de
  evaluación son nuevas. A cambio, las comparaciones que comparten control no son independientes entre sí.

**Incidencia (28-12, durante el control de la semilla 0; causa y corrección).** Al 75 % van 35 reinicios de entornos; en §4.61 y §4.63 hubo
de 3 a 21 por entrenamiento.
- **Causa de 4 de los 35:** un equipo de entrenamiento del pool v6 (terreno) lleva la especie escrita `Tatsugiri Curly`, que poke-env no
  reconoce (`KeyError`; la forma base se llama `Tatsugiri`). Cada vez que sale, esa partida se descarta y el entorno se reinicia.
- **Alcance:** es 1 de 1 598 equipos de entrenamiento y afecta por igual a los dos brazos. No hay ninguno en `val`, `eval` ni `eval_md`.
- **Los otros 31** no tienen causa conocida, igual que los de §5.63. El entrenamiento solo se detiene si un mismo entorno pasa de 20.

**Corrección de Tatsugiri y de otras Megas (28-12, pedido del usuario; antes de ver ningún resultado de §4.68).**

| Fallo | Alcance en `train` (1 598 equipos) | Corrección |
|---|---|---|
| Nombre `Tatsugiri Curly` | 1 equipo | `Tatsugiri` en los datos del pool v6 y en el recolector. El armador descarta y cuenta las especies que poke-env no conoce |
| La Mega de Tatsugiri (forma base) se llama `Tatsugiri-Curly-Mega` y la función que proyecta la Mega aún sin usar no la encontraba | 81 equipos (34 en `eval_md`) | La función usa la tabla de piedras del dex |
| La misma función daba la Mega normal para las piedras Z de Garchomp, Lucario y Absol | 39, 17 y 5 equipos | Igual |
| No encontraba la de Meganium, porque descartaba todo nombre que contenga «mega» | 32 equipos | Igual |

- **Efecto:** B, C y D calculaban con datos equivocados el daño de esas Megas en el turno en que podían usarlas: el suyo y, donde proyectan
  la Mega del rival, también el de este. Una vez usada la Mega, el daño ya salía
  de los datos correctos; las creencias sobre los puntos de Tatsugiri podían quedar en una ficha aparte, y ahora comparten la de la forma base. El tamaño del efecto en las victorias no se ha medido.
- **Nuestros equipos:** ninguno de los 5 de pool5 lleva estas piedras.
- **Resultados anteriores:** no se repiten. En los que usan B, C o D como rivales, los dos brazos se midieron con el mismo fallo.
- **Sin desviación: el control de la semilla 0 se repite entero.** El primero murió hacia las 16:32 sin dejar modelo, al pasar del
  entrenamiento a la medición final con `val`; su registro se perdió porque el reintento lo sobrescribió. La cola lo volvió a empezar y a
  las 20:05 se detuvo a propósito, al 38 %, para que los seis entrenamientos y toda la evaluación usen la corrección. No se vio ninguna comparación.
- **Para que no se pierda otro entrenamiento:** `train2 --control` guarda `entrenado.pt` antes de la medición final. Si esta falla, al reanudar solo
  se repite la medición, y el registro del intento anterior se conserva.
- **Por qué falló la medición final (encontrado el 28-12 a las 20:13 con un ensayo que la reprodujo):** la web escribe `No Item` cuando un
  Pokémon no lleva objeto, y Showdown rechaza el equipo (`"noitem" is an invalid item`). La partida no empieza, el entorno agota la espera y
  la medición se corta. En el pool v6 hay 1 equipo así en `train` y 1 en `val`; como la medición recorre `val`, fallaba siempre. El objeto vacío sí se acepta.
  - Corrección: el export omite el objeto si no hay ninguno. No cambian los datos ni el reparto de equipos.
  - El armador no lo detectaba porque validaba el texto con el lector de Showdown, y al jugar lo lee poke-env. Ahora se valida también el equipo
    tal como se envía.
  - No está probado que los reinicios de corridas anteriores (pool v5) vengan de esto.
  - El control de la semilla 0, relanzado a las 20:14, se detiene otra vez para que toda la corrida use el mismo código.
  - Comprobado: los 1 998 equipos del pool v6 son válidos tal como se envían, y el ensayo de la medición final termina sin errores (20:28). Las cinco
    colas se relanzaron a las 20:28 con `cfa954d`.
- **Código:** `greedy.py` (`_mega_from_stone`), `vgc_utility.py`, `stat_inference.py`, `API/PokemonData.py`, `scrape_metavgc.py`, `pool_v3.py`
  (`known_species`), `tests/test_mega_names.py`; `team_factory.py` (`has_item`), `validate_regmc_teams.py`, `validate_regmc_batch.js`, `tests/test_no_item.py`.

**Pregunta.** ¿Mejora F si entrena también contra copias anteriores de sí mismo y contra I', J' y K'?

| Rival de entrenamiento | `ctl` | `liga` |
|---|---|---|
| Copias anteriores de F | — | 40 % |
| BC humano | La mezcla vigente tras §4.61 (`bcmd` o `humano`) | 30 % |
| Joint nivel 3, joint nivel 4, expectimax | Según esa mezcla | 8 %, 8 %, 4 % |
| I', J' y K' (§5.57), fijos, uno al azar | — | 10 % |

Las cuotas son un punto de partida razonado, no medido. G y H no entran en el entrenamiento.

- **Arranque:** los dos brazos parten del F y la mezcla que deje la última corrida de F (`f_next.env`), con +1M pasos, optimizador
  nuevo y 3 semillas. Si §4.63 adopta el ancla humana, la llevan los dos brazos.
- **Copias de F:** una foto al empezar y otra cada 50 000 pasos. En cada serie, la mitad de las veces juega la más nueva y la otra
  mitad una cualquiera de la historia.
- **Cómo juegan los rivales aprendidos:** sortean la jugada (temperatura 1), con la vista previa de F, memoria de serie propia y
  un equipo del pool de 5 sorteado aparte del equipo del agente.
- **Evaluación:** pareada como §4.61, con partidas nuevas (semillas desde 96000).

| Regla | Condición |
|---|---|
| R-FL1 (mejora) | Como R-FB1 (§4.61), `liga` > `ctl` |
| R-FL2 (sin retroceso) | Como R-FB2 (§4.61) |

Se adopta el F de `liga` si pasan las dos. Se informan sin decidir: los cambios voluntarios por partida en N2a `eval_md`, las
partidas ganadas al F de partida (200 por semilla y brazo) y el resultado solo contra H.

**Limitaciones.**
- `liga` cambia varias cosas a la vez (copias, I'/J'/K' y cuotas). Si gana, no se sabrá cuál de ellas ayudó.
- Los agentes casi no cambian de Pokémon por decisión propia (0,11 por partida frente a 0,95 de sus rivales del ladder). El
  autojuego puede reforzar ese hábito; por eso se mide.
- Las copias juegan los mismos 5 equipos que F, así que el 50 % de las partidas de `liga` no enseña equipos nuevos.
- La prueba final es el ladder contra personas, que esta sección no mide.

**Código:** `EXP=liga scripts/server/f_bc_queue.sh` (marca `FBC_DONE` en `f_liga`), `showdown/rl/league.py`, mosaico `liga`,
`showdown/rl/f_bc_report.py`, `tests/test_league.py`.

### 4.69 F con entradas nuevas: bloque táctico (26-12-2026, prerregistrado antes de medir)

**Diseño cambiado el 28-12, antes de ver resultados:** revisión tras 2 semillas y posible parada (§4.74).

**Estado:** terminada el 31-12: parada tras 2 semillas, no se adopta (§5.68). Encolada el 26-12-2026 con el OK del usuario, después de §4.68 (cadena y controles compartidos, en §4.68).

**Pregunta.** ¿Mejora F si recibe ya hechas cuatro cuentas que hoy tendría que deducir, o que no ve?

| Parte (132 valores en total) | Valores | Qué dice | ¿La red ya podía deducirlo? |
|---|---|---|---|
| Cambio | 36 | Daño que recibiría cada reserva, cuánto ganaría cada activo al salir y si está en peligro; mismos umbrales que `ladder_analisis_cambios.md` | Sí, combinando las matrices de daño y velocidad |
| Velocidad | 56 | Quién actúa antes si cambiara cada Tailwind (matrices completas) o Trick Room (resumen) | Sí, con más dificultad |
| Daño sumado | 16 | Si los dos activos juntos debilitan a un rival, y al revés | Sí, sumando |
| Hábitos del rival | 24 | En esta partida: Protect, ataques de área, dos ataques al mismo objetivo y cambios voluntarios; también por Pokémon | No: solo veía el último turno y las partidas anteriores de la serie |

- **Brazos:** `ctl` = el F vigente + 1M pasos; `tac` = lo mismo con el bloque en la entrada. Los dos con optimizador nuevo y 3 semillas.
- **Arranque:** el F, la mezcla, el BC y la vista previa que deje la última corrida de F (`f_next.env` de `f_liga`, `f_ancla` o `f_bc`,
  la última que exista). El ancla humana (§4.63) y el autojuego (§4.68) van en los dos brazos si se adoptaron.
- **Pesos nuevos en cero:** antes de entrenar, `tac` juega igual que `ctl`. Una prueba lo comprueba.
- **Evaluación:** pareada como §4.61, con partidas nuevas (semillas desde 101000).

| Regla | Condición |
|---|---|
| R-OB1 (mejora) | Como R-FB1 (§4.61), `tac` > `ctl` |
| R-OB2 (sin retroceso) | Como R-FB2 (§4.61) |

Se adopta el F de `tac` si pasan las dos. Se informan sin decidir: los cambios voluntarios por partida en N2a `eval_md`, las partidas
ganadas al F de partida (200 por semilla y brazo) y el resultado solo contra H. Solo si se adopta, se mide qué parte usa la red
poniendo cada una en cero (`RL_TACTIC_BLANK`); esa medida es exploratoria.

**Limitaciones.**
- Las cuatro partes entran a la vez. Si gana, la regla no dice cuál ayudó.
- Se espera poco de la parte de cambio: en el ladder, cambiar cuando había un cambio claramente mejor no ganó de forma demostrada entre
  humanos (+1,8 puntos, IC de −1,5 a +4,7), y el problema de F parece de hábito más que de información.
- El daño es el esperado de un turno con la forma actual: no cuenta Protect, la Mega aún sin usar ni a quién apuntará el rival.
- Un cambio cuenta como voluntario si ocurre antes del primer movimiento del turno. El objetivo de un ataque es el que muestra el
  registro, ya redirigido por Follow Me o Lightning Rod.
- Los rivales de entrenamiento (baselines, BC) tienen hábitos distintos de los de una persona. Los hábitos pueden ayudar menos aquí que en
  el ladder, que esta sección no mide.
- Si §4.63 adopta el ancla, el imitador lee la observación sin el bloque, porque no se entrenó con él.

**Código:** `EXP=entradas scripts/server/f_bc_queue.sh` (marca `FBC_DONE` en `f_entradas`), `showdown/rl/tactic_obs.py`,
`train2 --obs-tactic 1`, `showdown/rl/f_bc_report.py`, `tests/test_obs_tactic.py`. Detalle del bloque: rl_env_spec v1.53.

### 4.70 BC reajustado con las partidas nuevas y pool v6 (26-12-2026, prerregistrado antes de medir)

**Estado:** terminada el 28-12 (`_v22`, código `9441975`); resultados en §5.65.

**Pedido del usuario (26-12-2026).** Antes de comparar recompensas (§4.71), dar al BC un entrenamiento más con las partidas nuevas
del robot espectador y del repositorio de Showdown, y agregar los equipos M-D nuevos de la web. El pool debe seguir siendo diverso.

**Motivo.** §5.59 midió que al BC todavía le faltan datos M-D. Además, el recolector de MetaVGC estaba perdiendo casi todos los equipos:
seguía enlaces en vez del índice del sitio (que falló por tiempo) y descartaba las fichas a las que les falta el reparto de algún Pokémon.
Tenía 53 equipos M-D; el índice lista 2 659 cuyo enlace nombra Reg M-D.

**Equipos: pool v6** (mismo armador que v3–v5, con dos reglas nuevas)

| Regla | Valor |
|---|---|
| Cuota por arquetipo (sin cambio) | Cada una de las 5 clases, entre 10 y 35 % de los equipos M-D |
| Clones (sin cambio) | Como mucho 3 equipos con los mismos 6 Pokémon |
| **Casi iguales (nueva)** | Un equipo entra si comparte 5 de sus 6 Pokémon con menos de 3 de los que ya entraron |
| **Lado heredado (nueva)** | Los grupos de clones del pool v5 conservan su lado: lo que era evaluación no pasa a entrenamiento, ni al revés |
| Control | La cola se detiene si el v6 tiene menos especies, menos especies efectivas, menos combinaciones o más casi iguales por equipo que el v5 |
| Repartos que la web no publica | El estándar (`convert.default_sp`), igual que en las hojas de repeticiones |

El tope de 3 se eligió mirando solo medidas de diversidad (con 661 equipos de la web ya bajados y sin validador), nunca resultados de
juego. Los rivales de entrenamiento siguen saliendo solo de M-D (`PS_TEAM_MD_PROB=1`).

**BC.** Receta ganadora de §4.60, sin cambios: combate = etapa M-C ya entrenada y ajuste con todas las partidas M-D; vista previa = v2.1b y
ajuste con M-D; 3 semillas cada una; m3 del combate elegido por validación. No se sigue desde el BC vigente: se repite el ajuste con todos
los datos, para que las partidas viejas y nuevas pesen igual.

| Regla | Condición |
|---|---|
| R-AC1 (combate) | No es peor: el límite superior del 95 % (un lado, por jugador) de la diferencia de NLL con el vigente es < +0,01, con ≥ 10 jugadores no vistos |
| R-AC2 (vista previa) | Lo mismo |
| R-AC3 (juego) | F' no le gana más al BC nuevo que al vigente (IC 95 % pareado que excluye 0; 200 partidas por clase, 1 000 pares) |

- Cada pieza se adopta por separado si pasa su regla; si falla R-AC3, sigue el BC vigente entero. Se adopta con «no es peor» porque el nuevo
  aprende de datos más recientes; una **mejora demostrada** se informa aparte (p con Holm, m = 2).
- En las dos ramas, `base_v7.env` lleva el pool v6. El rival de evaluación `htr_md` sigue congelado.
- §4.68, §4.69 y §4.71 usarán `base_v7.env` en sus dos brazos si esta cola termina bien. Por el cambio de pool y de BC, sus controles se
  entrenan de nuevo: los de §4.61 ya no sirven.

**Limitaciones.**
- Desde la foto anterior (23-12) han pasado pocos días: se esperan pocas partidas nuevas y, por eso, una mejora pequeña del BC. El cambio
  grande está en los equipos.
- Los repartos de la web se parecen mucho entre equipos: pueden ser estimaciones del sitio, no los reales del jugador.
- Medido el 26-12 en los 2 332 equipos: 2 852 de 13 992 Pokémon (20 %) no traen reparto, y 1 748 equipos tienen al menos uno. Casi todos son
  especies nuevas de Reg M-D (Heatran, Regidrago, Regieleki…), sin ningún reparto publicado en la web. De ellos, 2 491 usan la regla por
  naturaleza (32 / 32 / 2) y 361, el reparto más usado de la especie en nuestro compendio.
- Los repartos publicados casi siempre se repiten: en 10 557 de 10 791 casos (98 %), el Pokémon lleva el reparto más común en la web para su
  especie y naturaleza. Por eso parecen estimaciones del sitio.
- `eval_md` crece y cambia, así que sus porcentajes no se comparan con los de secciones anteriores.
- Las partidas de nuestros agentes en el ladder no entran: son de 1000 a 1181 puntos, por debajo del umbral de 1200.

**Código:** `scripts/server/bc_refresh_queue.sh` (marca `BCREF_DONE` en `bc_ref`, espera a §4.63), `scrape_metavgc.append_from_sitemap`,
`pool_v3 --near-cap 3 --prev`, `showdown/human_bc/bc_refresh_report.py`, `tests/test_bc_refresh.py`, `tests/test_pool_v3.py`.

### 4.71 F con otra recompensa: descuento 0,99 y premios intermedios que bajan (26-12-2026, prerregistrado antes de medir)

**Diseño cambiado el 28-12, antes de ver resultados:** revisión tras 2 semillas y posible parada (§4.74).

**Estado:** encolada el 26-12-2026 con el OK del usuario, después de §4.69 (cadena y controles compartidos, en §4.68).

**Pregunta.** ¿Mejora F si la recompensa mira más lejos, o si al final solo cuenta ganar?

| Brazo | Descuento por turno | Premios intermedios (debilitar ±0,15; daño +0,05) |
|---|---|---|
| `ctl` | 0,95 | Siempre |
| `g99` | **0,99** | Siempre |
| `fin` | 0,95 | **Bajan en línea recta de 100 % a 0 en la primera mitad**; en la segunda solo cuentan +1 al ganar y −1 al perder |

- **Motivo.** Con 0,95, una victoria a 7 turnos vale 0,70. Con los premios de hoy, ganar vale entre +1,35 y +1,8 según el margen, así que se
  premia el margen además de la victoria.
- **Lo ya probado.** Castigar los PS propios no ayudó (§5.24). El 0,99 solo tuvo un piloto de DDQN, corto y de una semilla (26 frente a 30 %
  de victorias), que no concluye. No se premia cambiar de Pokémon: en el ladder no se demostró que cambiar más gane más.
- **Arranque:** el F, la mezcla, el ancla y las entradas que deje la última corrida de F, y el BC y el pool de §4.70, en los tres brazos. +1M
  pasos, optimizador nuevo y 3 semillas.
- **Evaluación:** pareada como §4.61, con partidas nuevas (semillas desde 107000). La validación y la evaluación cuentan victorias, así que
  no dependen de la recompensa.

| Regla | Condición |
|---|---|
| R-RG1, R-RF1 (mejora) | Como R-FB1 (§4.61), `g99` > `ctl` y `fin` > `ctl`, con Holm (m = 2, α = 0,05) |
| R-RG2, R-RF2 (sin retroceso) | Como R-FB2 (§4.61) |

Se adopta el brazo que pase sus dos reglas; si pasan los dos, el que más gane en N2a `eval_md`. No se combinan sin medirlo aparte. Se
informan sin decidir los cambios voluntarios por partida, el resultado contra el F de partida y el resultado solo contra H.

**Limitaciones.**
- El crítico de F aprendió con la recompensa vieja y tiene que reajustarse dentro del millón de pasos: puede perjudicar a `g99` y `fin`.
- Sin premios intermedios la señal es más escasa y ruidosa. Por eso `fin` baja poco a poco.
- Son nueve entrenamientos: a 7 u 8 h cada uno, unos 3 días, más la evaluación.
- E (DDQN) no entra: primero hay que saber si sus valores Q aciertan (§4.65).

**Código:** `EXP=recompensa scripts/server/f_bc_queue.sh` (marca `FBC_DONE` en `f_recompensa`), `train2 --gamma` y `--dense-until`,
`showdown/rl/reward.py` (`blend_reward`), `showdown/rl/f_bc_report.py` (`g99,fin`), `tests/test_reward_mix.py`.

### 4.72 Un BC por arquetipo frente al BC global (26-12-2026, prerregistrado antes de medir)

**Estado:** parte A terminada el 28-12 (`_v23`, código `c39bdb5`): ninguna copia adoptada, §5.66. La parte B no corre.

**Pregunta del usuario.** ¿Entrenaría mejor F si el rival humano tuviera un BC por arquetipo, en vez de uno global?

**Lo ya probado.** El criterio 3 de §4.26 solo afinaba una copia si el BC global fallaba en una clase. Ninguna falló (§5.25), así que nunca
se entrenó una copia. El ajuste a clima y trick room juntos sí ayudó en Trick Room (§5.32) y ya está en el BC vigente.

**Parte A: ¿la copia es mejor imitador?** (`bc_class_queue.sh`)

- Cinco clases (clima, sin plan, tailwind, terreno, trick room) y 3 semillas. Cada copia **parte del BC de combate de `base_v7.env`** y se
  afina solo con las decisiones M-D de su clase: lr 1e-4, hasta 20 épocas, paciencia 3. No se entrena desde cero: faltan datos (§5.59).
- La vista previa no cambia. La semilla de cada clase se elige por NLL de validación.

| Regla (por clase) | Condición |
|---|---|
| R-CA1 (imita mejor) | NLL menor que la del global en decisiones de esa clase de jugadores no vistos: p < 0,05 con Holm (m = 5), 2 de 3 semillas a favor y ≥ 10 jugadores |
| R-CA2 (no juega peor) | F' no gana más contra la copia que contra el global (diferencia ≤ 0; 400 partidas pareadas, equipos `eval_md` de la clase). Solo se juega si pasa R-CA1 |

Se adopta la copia que pasa las dos; en las demás clases sigue el global. Una **mejora de fuerza demostrada** (IC 95 % bajo 0) se informa aparte.

**Parte B: ¿entrena mejor F?** (`EXP=arquetipos f_bc_queue.sh`; necesita al menos una copia adoptada y otro OK del usuario)

| Brazo | Rival BC en el entrenamiento |
|---|---|
| `ctl` | El global |
| `cls` | La copia de su clase, si se adoptó; si no, el global |

- Los dos parten del F, la mezcla, el ancla y la recompensa que deje la última corrida de F, con el BC y el pool de §4.70. +1M pasos y 3 semillas.
- Evaluación pareada como §4.61, con partidas nuevas (semillas desde 113000). El rival BC de evaluación (`htr_md`) es el mismo en los dos
  brazos y nunca usa copias.
- **R-AR1 (mejora)** y **R-AR2 (sin retroceso):** como R-FB1 y R-FB2 (§4.61). Se adopta si pasan las dos.

**Corrección previa.** El rival buscaba la copia de Trick Room con otro nombre (espacio en vez de guion bajo): la cargaba, pero jugaba el
global sin avisar. No afecta a ningún resultado, porque nunca hubo copias. Ahora las dos colas se detienen si la copia no juega.

**Limitaciones.**
- Clima y trick room tienen pocos datos: con el conjunto v5, 9 394 y 6 279 decisiones de entrenamiento y solo 12 y 11 jugadores de prueba
  (tailwind: 32 192 y 43). Pueden no pasar R-CA1 aunque la idea sea buena. Contado en un ensayo que comparó el BC consigo mismo.
- Los jugadores de prueba son los mismos que deciden §4.70.
- Con 400 partidas, R-CA2 solo detecta diferencias grandes (IC de unos ±6 puntos): evita copias claramente peores, no prueba que sean más fuertes.
- Durante el entrenamiento, la validación de `cls` también usa las copias; por eso ese puntaje no se compara entre brazos.
- La clase es la del plan principal del equipo; un equipo con dos planes usa una sola copia.

**Código:** `scripts/server/bc_class_queue.sh` (marca `BCCLS_DONE` en `bc_clases`), `showdown/human_bc/bc_class_report.py`,
`f_bc_queue.sh` (`EXP=arquetipos`, marca `FBC_DONE` en `f_arquetipos`), `tests/test_bc_class.py`.

### 4.73 Vista previa de F: medir el techo y variar entre partidas (27-12-2026, prerregistrado antes de medir)

**Estado:** paso 1 **encolado** el 27-12-2026 con el OK del usuario; empieza cuando §4.71 termine bien. Paso 2 **encolado** el 27-12-2026 con el OK del usuario; empieza
cuando el paso 1 termine bien. No entrena nada.

**Motivo** (`ladder_examen_y_vista_previa.md`): en el ladder F repite la pareja inicial el 98 % de las veces tras perder, usa 2 o 3 de las 90
formaciones y ninguna cola toca la vista previa. Antes de reentrenarla hay que saber cuánto se puede ganar con ella.

**Con qué F.** El F, la vista previa y el BC que deje la última corrida de la cadena (§4.71): el valor de una formación depende del
combate que la juega. Equipos propios: los 5 del pool.

#### Paso 1: el techo

- 75 enfrentamientos: 5 equipos propios × 15 rivales de `val` (3 por arquetipo, sorteo fijo). No se usa `eval_md`, para no gastar esos
  equipos antes de un posible reentrenamiento.
- **Búsqueda contra el BC**, con las mismas semillas para todas: 90 formaciones × 4 partidas; las 30 mejores × 8 más; las 10 mejores × 24
  más; las 3 mejores × 60 más. Gana la de mayor tasa acumulada.
- **Confirmación en partidas nuevas:** esa formación y la que elige la red, 100 partidas cada una contra el BC y 40 contra H 2.3, que no
  participa en la búsqueda. Si son la misma, la diferencia cuenta 0.

| Regla | Condición |
|---|---|
| R-T1 (hay margen) | Mejor − actual contra el BC: cota inferior del 95 % (un lado, por enfrentamiento) > +5 puntos |
| R-T2 (se mantiene) | Lo mismo contra H: cota inferior > 0 |

| R-T1 | R-T2 | Qué sigue |
|---|---|---|
| ✅ | ✅ | Preparar el reentrenamiento de la vista previa (paso 3) |
| ✅ | ❌ | El margen depende del rival: no entrenar contra uno solo; revisar antes de seguir |
| ❌ | — | La vista previa no es el freno principal: seguir con el combate |

Se informan sin decidir el margen por equipo propio y, en el equipo de Trick Room, cuánto se gana si quien lo pone abre, queda en la
reserva o no va, con las 90 formaciones jugadas por igual.

#### Paso 2: variar sin entrenar

*(Reglas del 27-12-2026, reescritas antes de medir porque el primer rival no castigaba repetir; ver la comprobación al final.)*

| Brazo (`PREVIEW_VARY`) | Qué hace |
|---|---|
| `fija` | Siempre la más probable, como en el ladder |
| `sorteo` | Sortea en cada partida, con las probabilidades de la red, entre las que tienen al menos el 10 % de la mejor |
| `cambia` | La más probable; tras perder, la más probable que no abra con una pareja que ya perdió en esa serie; tras ganar, repite |

| Rival (combate del BC en los tres) | Qué hace en las partidas 2 y 3 | Series por brazo |
|---|---|---|
| `castiga` | Supone que repetimos la pareja anterior y juega la formación que más nos gana contra ella, **buscada en partidas simuladas** | 4 500 |
| `humano` | Vista previa del BC con contexto de la serie (§5.62) | 4 500 |
| `quieto` | Regla de arquetipos, sin memoria | 9 000 |

- **Cómo se construye `castiga`.** 75 enfrentamientos: los 5 equipos propios × 15 rivales de `val` (3 por arquetipo, sin repetir las mismas 6
  especies). En cada uno, por cada pareja con que F puede abrir (las tres primeras y las que puede sortear, hasta 4), se prueban las 90
  formaciones del rival: 90 × 2 partidas, 30 × 6, 10 × 16 y 3 × 40. Su regla de siempre juega todas las rondas y se queda si ninguna la mejora. Las semillas de la búsqueda no se usan en las series.
- Los tres rivales y los tres brazos juegan los mismos 75 enfrentamientos con las mismas semillas: 60 series BO3 por enfrentamiento (120
  contra `quieto`).
- Diferencias pareadas por serie; intervalos y p remuestreando enfrentamientos dentro de cada equipo propio.

| Regla | Condición |
|---|---|
| R-V0 (la prueba sirve) | Con `fija` se gana menos contra `castiga` que contra `quieto`: cota inferior de un lado del 95 % > 0 |
| R-V1 (mejora) | Gana más series que `fija` contra `castiga` (un lado, Holm m = 2, α = 0,05) y no gana menos contra `humano` |
| R-V2 (sin retroceso) | Contra `quieto`, cota inferior > −1,5 puntos |

Se adopta el brazo que cumpla R-V1 y R-V2, solo si se cumple R-V0. Si pasan los dos, el que más gane contra `castiga`.
El paso 2 no depende del resultado del paso 1.

**Lo ya probado, que no se repite.** Ocultarle a la red los rivales que no aparecieron pierde 7–8 puntos (§5.16, S1). Por eso el paso 2 no
usa lo que trajo el rival; responder a eso queda para el paso 4. El sorteo con la vista previa antigua no costó nada (+0,3 puntos), pero casi
no cambiaba la pareja.

**Limitaciones.**
- El techo conoce el equipo rival exacto y usa miles de partidas simuladas: una red no lo alcanzará entero. A la vez, las rondas pueden
  descartar por azar la mejor formación, lo que lo baja.
- Los rivales son bots. `castiga` conoce de antemano la mejor respuesta: es más duro que una persona y mide el peor caso. Adoptar `sorteo` o `cambia` no demuestra que gane
  más en el ladder; allí se mirará la partida 2 y 3 y si repite la pareja.
- `castiga` solo mira la pareja de la última partida y supone que se repite; no intenta adivinar el cambio.

**Dos rivales descartados antes de medir.** El primer rival adaptable usaba la regla de arquetipos solo con los Pokémon que llevamos antes. Al
comprobarlo cambió de formación en 0 de 38 vistas previas, porque esa regla decide por su plan. El segundo, `adapta`,
respondía a la pareja anterior con una cuenta de daño y velocidad:

**¿Castiga `adapta` la repetición? Comprobado antes de encolar** (`val`, vista previa fija, 600 series iguales contra cada rival):

| Con la vista previa fija gana F | Contra `quieto` | Contra `adapta` |
|---|---|---|
| Series | 84,5 % | 83,2 % (−1,3 puntos; p = 0,27) |
| Partida 1 / 2 / 3 | 79,8 / 78,3 / 69,5 % | 78,5 / 74,0 / 69,9 % |

`adapta` cambia de formación en el 97 % de las vistas previas de las partidas 2 y 3, pero **no se demostró que castigue repetir**. Si el efecto real
fuera de 1,3 puntos, R-V0 tendría más o menos la mitad de probabilidad de pasar con 3 000 series. Se reemplazó por `castiga`.

**¿Castiga `castiga`? Comprobado antes de encolar** (27-12-2026; 10 enfrentamientos de `val`, 2 por equipo propio; solo la pareja habitual de F;
150 partidas nuevas por condición y enfrentamiento, distintas de las de la búsqueda):

| Enfrentamiento (clase del rival) | F gana contra la respuesta buscada | F gana contra la regla de siempre | Diferencia |
|---|---|---|---|
| 0 (clima) | 23,3 % | 33,3 % | −10,0 |
| 1 (tailwind) | 19,3 % | 78,0 % | −58,7 |
| 100 (sin plan) | 94,7 % | 96,0 % | −1,3 |
| 101 (terreno) | 59,3 % | 94,0 % | −34,7 |
| 200 (tailwind) | 82,7 % | 99,3 % | −16,7 |
| 201 (clima) | 50,7 % | 62,7 % | −12,0 |
| 300 (trick room) | 48,7 % | 89,3 % | −40,7 |
| 301 (sin plan) | 68,7 % | 28,7 % | **+40,0** |
| 400 (clima) | 72,7 % | 86,7 % | −14,0 |
| 401 (tailwind) | 56,7 % | 61,3 % | −4,7 |
| **Media** | **57,7 %** | **72,9 %** | **−15,3** |

- F gana menos en 9 de 10, así que sirve para la prueba. Con solo 10 enfrentamientos la media es imprecisa (error estándar de unos 8 puntos); la prueba formal es
  R-V0.
- **Excepción, corregida antes de encolar.** En el 301 la búsqueda acabó en una respuesta mucho peor que la regla: las primeras rondas (2 partidas por
  formación) descartan por azar opciones buenas. Ahora la regla compite en todas las rondas y se queda si ninguna respuesta la mejora. La
  corrección está probada con pruebas unitarias; no se repitió la comprobación con ella. Cuesta cerca de un 10 % más de búsqueda.

**Duración estimada:** unas 15 h el paso 1 (H tarda unos 23 s por partida; el BC, 1,4 s) y unas 21 h el paso 2 (13 de búsqueda y 8 de
series), con el servidor cargado como hoy.

**Código:** `scripts/server/preview_plan_queue.sh` (marca `PREV_DONE` en `preview_plan`), `preview_vary_queue.sh` (marca `VARY_DONE` en
`preview_vary`), `showdown/rl/preview_ceiling.py`, `preview_vary.py`, `preview_punish.py`, `preview_vary_report.py`, `showdown/human_bc/foe.py` (`punish_order`), `tests/test_preview_plan.py`.

### 4.74 Parada temprana en las corridas de F (28-12-2026, fijada antes de ver resultados de §4.68, §4.69 y §4.71)

**Pedido del usuario (28-12-2026).** Reducir el tiempo de entrenamiento. Cambia el diseño de §4.68, §4.69 y §4.71; sus reglas de adopción no
cambian. Al fijarla solo estaba en curso el control de la semilla 0 de §4.68: no había ninguna comparación.

| Paso | Qué se hace |
|---|---|
| 1 | Se entrenan las semillas 0 y 1 de todos los brazos |
| 2 | **Revisión:** solo N2a `eval_md` con esas dos semillas (1 920 pares por brazo) |
| 3 | Sigue el brazo cuya diferencia con el control, con las dos semillas juntas, es **> 0**. Si no sigue ninguno, no se adopta nada y F queda igual |
| 4 | Con los que siguen se entrena la semilla 2, se hace la evaluación completa y se aplican las reglas de siempre con las 3 semillas |

- **No facilita adoptar.** La revisión solo puede parar: para adoptar siguen haciendo falta las 3 semillas y las dos reglas. La
  probabilidad de adoptar algo que no mejora no sube.
- **Costo:** se puede descartar por azar una mejora pequeña y real. No se ha medido con qué frecuencia.
- **§4.71 (dos brazos):** cada brazo se revisa por separado. Uno parado cuenta en Holm con p = 1, así que m sigue siendo 2.
- **Si se para:** no hay N2b, N2a `eval`, terreno y sin plan ni partidas contra el F de partida. El resultado se informa como «parada
  temprana», no como prueba de que el cambio no sirve.
- **Ahorro estimado por corrida parada:** el entrenamiento de la semilla 2 (unas 9 h por brazo nuevo, y 9 h del control si no se copia) y
  la mayor parte de la evaluación.
- **Con los datos ya vistos (ilustración, no validación):** §4.61 se habría parado (−1,4 y −2,2) y §4.63 habría seguido (+2,3 y −1,4).
- **Evaluaciones cortadas:** cada una tiene ahora 3 intentos en vez de 2, por la incidencia de §4.63.

**Traslado.** Las tres colas pasan a `_v27`. El control de la semilla 0 de §4.68, que iba a conservarse, se perdió y se repite (incidencia en
§4.68). Las colas de §4.73 (`_v25` y `_v26`) también pasan al código corregido.

**Código:** `scripts/server/f_parada.sh`, `f_bc_queue.sh` (`PARADA=1` en `liga`, `entradas` y `recompensa`), `f_bc_report vistazo`,
`tests/test_early_stop.py`.

## 5. Plantilla de reporte

| Hipótesis | Victorias / N | Tasa | IC 95 % (cluster) | p | p Holm | Semillas > 50 % | Veredicto |
|---|---|---|---|---|---|---|---|
| H1 | … | … | … | … | … | …/34 | … |

Cada afirmación lleva su alcance: "en Reg M-C, con el pool MetaVGC de 300 equipos e
información simétrica".

### 5.1 Resultados de la confirmación (15-11-2026, commit a6d706c)

| Hipótesis | Victorias / N | Tasa | IC 95 % (cluster) | p | p Holm | Semillas > 50 % | Veredicto |
|---|---|---|---|---|---|---|---|
| H1 expectimax v1.9 > joint v1.8 (C1+C2) | 5119 / 10103 | 50,67 % | [49,82; 51,51] | 0,18 | 0,18 | 23/34 | **Sin diferencia demostrada** (C1 49,71 %, C2 51,62 %: tampoco hay consistencia) |
| H2 joint v1.8 > solo v1.8 (C1) | 2609 / 5054 | 51,62 % | [50,53; 52,74] | 0,022 | 0,044 | 12/17 | **Superioridad estadística, ventaja pequeña (+1,6 pts)**; no práctica (límite inferior < 55 %) |
| H3 expectimax v1.9 > solo v1.8 (C1) | 2677 / 5049 | 53,02 % | [51,83; 54,18] | 1,9·10⁻⁵ | 5,6·10⁻⁵ | 16/17 | **Superioridad estadística, ventaja pequeña (+3,0 pts)**; no práctica |

Secundarias (p sin ajustar, C1):

| Id | Resultado | Lectura |
|---|---|---|
| S1 v1.9 frente a v1.8, ambos contra joint | McNemar +0,04 pts (84 frente a 82 discordantes), p = 0,94 | La ganancia de la Fase 2c (+0,82 pts en exploración) **no se replica** |
| S2 oráculo frente a v1.9, ambos contra joint | McNemar +1,17 pts (384 frente a 326), p = 0,032 | Contra lo esperado, **el oráculo de SP sí aporta algo** (secundaria, sin ajustar) |
| S3 v1.9 frente a random | 99,78 %, 17/17 semillas | Control de cordura correcto |

**Diagnóstico exploratorio (agregado tras ver H1 C1, no confirmatorio):** expectimax v1.9
contra joint con la regla anterior (`--sp-info-b none`) en C1 = **52,22 %** [51,12; 53,36],
15/17 semillas. McNemar frente a H1 C1: +2,33 pts (595 frente a 479), p = 0,0004.

**Réplica en C2** (misma corrida, semillas 9301–9317): contra joint con la regla anterior,
**51,90 %** [50,72; 53,07], 14/17 semillas; McNemar frente a H1 C2: **+0,32 pts** (517 frente
a 501), p = 0,64. El efecto grande de C1 **no se replica**.

| Bloque | expectimax contra joint `none` | contra joint `meta` (H1) | Efecto de C en joint (McNemar) |
|---|---|---|---|
| C1 | 52,22 % | 49,71 % | +2,33 pts (p = 0,0004) |
| C2 | 51,90 % | 51,62 % | +0,32 pts (p = 0,64) |
| C1+C2 | ≈ 52,1 % | 50,67 % | **+1,33 pts** (1112 frente a 980; p = 0,004) |

Lectura (exploratoria): contra el joint con la regla anterior, expectimax gana ~52 % de forma
estable en los dos bloques. La opción C fortalece a joint contra expectimax en ~1,3 pts en
promedio, con mucha variación entre bloques (C1 probablemente sobrestima). En espejo, la
exploración daba +0,48 pts. **C no empeora a joint y lo mejora un poco, más contra
expectimax que contra sí mismo.** Eso, sumado al sesgo de selección (53,5 % en exploración
frente a ~52 % en confirmación), explica que H1 quede sin diferencia demostrada.

**Escalera confirmada:** expectimax > solo y joint > solo (estadística, ventajas pequeñas).
**No confirmada:** expectimax > joint. Ninguna comparación alcanza el umbral práctico.

### 5.2 Resultados de la confirmación de G (20-11-2026, código congelado `bb9ef00`)

Pre-registro: §4.1 (G1–G3 + control G4, solo baselines, preview greedy). Cola
`scripts/server/mcts_g_confirm.sh` (commit de ejecución `65f271e`: solo cambia la caché de
la calculadora, por corrida; ningún valor de daño cambia). 0 anomalías del player. Las
corridas que fallaron por el disco lleno (11:36–11:43, sin reporte) se repitieron completas.

| Hipótesis | Victorias / N | Tasa | IC 95 % (cluster) | p | p Holm | Semillas > 50 % | Veredicto |
|---|---|---|---|---|---|---|---|
| G1 G v3.1 > greedy_joint (C3+C4) | 5710 / 10146 | 56,28 % | [55,44; 57,11] | 1,1·10⁻³⁶ | 2,1·10⁻³⁶ | 34/34 | **Superioridad práctica** (+6,3 pts; límite inferior ≥ 55 %, por 0,44) |
| G2 G v3.1 > expectimax v1.9 (C3+C4) | 5702 / 10137 | 56,25 % | [55,42; 57,10] | 2,4·10⁻³⁶ | 2,4·10⁻³⁶ | 34/34 | **Superioridad práctica** (+6,3 pts; límite inferior ≥ 55 %, por 0,42) |
| G3 G v3.1 > greedy_solo (C3+C4) | 6047 / 10146 | 59,60 % | [58,81; 60,41] | 9,5·10⁻⁸⁴ | 2,8·10⁻⁸³ | 34/34 | **Superioridad práctica** (+9,6 pts) |

Consistencia por bloque (regla §3.3):

| Hipótesis | C3 | C4 |
|---|---|---|
| G1 | 56,57 % [55,43; 57,81], 17/17 | 55,99 % [54,81; 57,15], 17/17 |
| G2 | 56,81 % [55,61; 58,02], 17/17 | 55,69 % [54,59; 56,89], 17/17 |
| G3 | 59,46 % [58,33; 60,57], 17/17 | 59,74 % [58,58; 60,91], 17/17 |

Control G4 (C3): G contra random 5073 / 5080 = 99,86 % [99,76; 99,94], 17/17. Correcto.

Lectura: G v3.1 supera a todos los baselines con ventaja grande y en las 34 semillas de
los dos bloques. Para G1 y G2 el nivel práctico se cumple con el IC combinado (C3+C4),
pero por poco (0,4 puntos); en C4 solo, el límite inferior queda en 54,8 % y 54,6 %. La
frase en la tesis: "G es claramente superior a greedy_joint y a expectimax (+6,3 pts,
IC [55,4; 57,1]), aunque el margen sobre el umbral práctico es estrecho". Alcance: Reg
M-C, pool MetaVGC de 300 equipos (`all`), información simétrica, preview greedy común.

### 5.3 Resultados de la confirmación de G v4 (21-11-2026, código congelado `0df75cb`)

Pre-registro: §4.2. Cola `scripts/server/mcts_g_confirm_v4.sh` (commit de ejecución
`debcda9`; preview greedy por la regla del diagnóstico §7, porque el preview Nash empeoraba
a G). 0 anomalías del player; código congelado verificado al arrancar.

| Hipótesis | Victorias / N | Tasa | IC 95 % (cluster) | p | p Holm | Semillas > 50 % | Veredicto |
|---|---|---|---|---|---|---|---|
| V1 v4 > greedy_joint (C5+C6) | 6360 / 10158 | 62,61 % | [61,80; 63,41] | 6·10⁻¹⁴⁴ | 2·10⁻¹⁴³ | 34/34 | **Superioridad práctica** (+12,6 pts) |
| V2 v4 > expectimax v1.9 (C5+C6) | 6215 / 10158 | 61,18 % | [60,34; 62,11] | 2·10⁻¹¹³ | 5·10⁻¹¹³ | 34/34 | **Superioridad práctica** (+11,2 pts) |
| V3 v4 > greedy_solo (C5+C6) | 6534 / 10162 | 64,30 % | [63,47; 65,08] | 4·10⁻¹⁸⁵ | 1·10⁻¹⁸⁴ | 34/34 | **Superioridad práctica** (+14,3 pts) |
| V4 v4 > v3.1 (McNemar, ambos contra joint) | 1582 frente a 1066 discordantes (10 128 emparejadas) | +5,09 pts | — | 1·10⁻²³ | 1·10⁻²³ | — | **Confirmada** |

Consistencia por bloque: V1 62,98 % / 62,24 %; V2 61,17 % / 61,19 %; V3 63,20 % / 65,40 %;
V4 +5,10 / +5,09 pts (C5 / C6), todos con 17/17 semillas > 50 %. Referencia: v3.1 contra joint
en las mismas series 57,53 % [56,73; 58,39]. Control V5: v4 contra random 99,84 %, 17/17.

**Consecuencia (regla del pre-registro):** v4 pasa a ser el valor por defecto de G
(`MCTS_PUCT_VERSION=4`). Ahora todos los niveles prácticos se cumplen con holgura (límites
inferiores ≥ 60,3 %), a diferencia de v3.1, que superaba el 55 % por solo 0,4 puntos.

### 5.4 Resultados de la confirmación de G v5 (21-11-2026, código congelado `cce1356`)

Pre-registro: §4.3. Cola `scripts/server/mcts_g_confirm_v5.sh` (commit de ejecución
`79b0cb1`; preview greedy; 07:45–14:18). Tests 38/38, smoke sin errores, **0 anomalías del
player** en toda la cola; código congelado verificado al arrancar.

| Hipótesis | Victorias / N | Tasa | IC 95 % (cluster) | p | p Holm | Semillas > 50 % | Veredicto |
|---|---|---|---|---|---|---|---|
| W1 v5 > greedy_joint (C7+C8) | 6665 / 10172 | 65,52 % | [64,68; 66,34] | 1·10⁻²¹⁸ | 4·10⁻²¹⁸ | 34/34 | **Superioridad práctica** (+15,5 pts) |
| W2 v5 > expectimax v1.9 (C7+C8) | 6468 / 10170 | 63,60 % | [62,72; 64,44] | 1·10⁻¹⁶⁷ | 3·10⁻¹⁶⁷ | 34/34 | **Superioridad práctica** (+13,6 pts) |
| W3 v5 > greedy_solo (C7+C8) | 6795 / 10172 | 66,80 % | [65,96; 67,57] | 2·10⁻²⁵⁶ | 6·10⁻²⁵⁶ | 34/34 | **Superioridad práctica** (+16,8 pts) |
| W4 v5 > v4 (McNemar, ambos contra joint) | 1535 frente a 1080 discordantes (10 155 emparejadas) | +4,48 pts | — | 6·10⁻¹⁹ | 6·10⁻¹⁹ | — | **Confirmada** |

Consistencia por bloque (C7 / C8): W1 65,32 % / 65,72 %; W2 64,00 % / 63,19 %; W3 66,14 % /
67,47 %; W4 +3,46 pts (p = 1·10⁻⁶) / +5,50 pts (p = 8·10⁻¹⁵); todas con 17/17 semillas > 50 %.
Referencia: v4 contra joint en las mismas series 61,05 % [60,21; 61,91]. Control W5: v5 contra
random 99,82 % [99,71; 99,92], 17/17.

**Consecuencia (regla del pre-registro):** W4 se confirma y W1–W3 se mantienen, así que v5
pasa a ser el valor por defecto de G (`MCTS_PUCT_VERSION=5`). Frente a v4 confirmada (§5.3),
v5 sube +2,9 pts contra joint, +2,4 contra expectimax y +2,5 contra solo, con un costo de
~25 % más de tiempo por decisión.

### 5.5 Resultados de la confirmación del preview por búsqueda de G (22-11-2026, código congelado `3269711`)

Pre-registro: §4.4 (diagnóstico §8). Cola `scripts/server/mcts_g_search_preview.sh` (commit de
ejecución `cf73765`, `MCTS_PREVIEW_DEADLINE=90`; exploración 17:51–20:07, confirmación
20:07–04:16). Variante confirmada: `mean` (selección de la exploración, diagnóstico §8.1).
**0 errores de serie, 0 fallbacks del preview y 0 anomalías** en toda la cola. Bloques C9
(10001–10017) y C10 (10101–10117), × 300 BO3, en pareado (mismas series, solo cambia el preview).

| Hipótesis | Comparación | Discordantes (A mejor / B mejor) | Diferencia | p | p Holm | Por bloque (C9 / C10) | Veredicto |
|---|---|---|---|---|---|---|---|
| X1 búsqueda > greedy, contra greedy_joint | 10 112 series emparejadas | 1979 / 1563 | **+4,11 pts** | 3·10⁻¹² | 6·10⁻¹² | +4,76 (p = 2·10⁻⁸) / +3,47 (p = 2·10⁻⁵) | **Confirmada** |
| X2 búsqueda > greedy, contra expectimax v1.9 | 10 104 series emparejadas | 2011 / 1601 | **+4,06 pts** | 1·10⁻¹¹ | 1·10⁻¹¹ | +4,33 (p = 3·10⁻⁷) / +3,78 (p = 7·10⁻⁶) | **Confirmada** (no solo no empeora: mejora) |

| Brazo (C9+C10) | Victorias / series | Tasa | IC 95 % (cluster) | Semillas > 50 % |
|---|---|---|---|---|
| G v5 + búsqueda contra joint (X1s) | 7007 / 10 152 | **69,02 %** | [68,19; 69,89] | 34/34 |
| G v5 + greedy contra joint (X1g) | 6600 / 10 166 | 64,92 % | [64,11; 65,75] | 34/34 |
| G v5 + búsqueda contra expectimax (X2s) | 6873 / 10 152 | **67,70 %** | [66,86; 68,55] | 34/34 |
| G v5 + greedy contra expectimax (X2g) | 6462 / 10 161 | 63,60 % | [62,75; 64,45] | 34/34 |

**Consecuencia (regla del pre-registro):** X1 se confirma (Holm m = 2, mismo signo en ambos
bloques) y X2 no es negativa (es significativamente positiva), así que el **preview por búsqueda
(`mean`) pasa a ser el preview por defecto de G** (`MCTS_PREVIEW=search`; `MCTS_PREVIEW=greedy`
vuelve al anterior). Frente a v5 con greedy (§5.4), G sube ~+4 pts contra los dos rivales; coste:
~7 s por preview en el servidor (una vez por BO3 gracias al memo) y ~+60 % de tiempo por semilla
en la cola (≈ 240 s frente a ≈ 150 s, con 28 procesos).

### 5.6 Resultados de la confirmación de la fase 3e de G (22-11-2026, código congelado `8efb619`)

Pre-registro §4.5; exploración en diagnóstico §10.1 (+1,90 pts, p = 0,0086, pasó a confirmación).
C11 = 10201–10217 y C12 = 10301–10317, × 300 BO3, terminada 17:33.

| Hipótesis | Victorias / series | Tasa / diferencia | IC 95 % (cluster) | C11 | C12 | p Holm | Resultado |
|---|---|---|---|---|---|---|---|
| Z1 v7 > greedy_joint | 7198 / 10 146 | 70,94 % | [70,08; 71,87] | 71,74 % | 70,15 % | ≈ 0 | confirmada (34/34 semillas) |
| Z2 v7 > expectimax v1.9 | 7046 / 10 146 | 69,45 % | [68,57; 70,27] | 69,29 % | 69,60 % | ≈ 0 | confirmada (34/34) |
| Z3 v7 > greedy_solo | 7426 / 10 148 | 73,18 % | [72,36; 74,03] | 73,07 % | 73,28 % | ≈ 0 | confirmada (34/34) |
| **Z4 v7 > v5.2** (McNemar, contra joint) | 1319 frente a 1243 (10 054 emparejadas) | **+0,76 pts** | — | +1,55 (p = 0,031) | **−0,04 (p = 0,98)** | **0,138** | **no confirmada** |

Referencia: v5.2 contra joint (Zj5) 7116 / 10 148 = 70,12 % [69,26; 70,98]. Tiempo por semilla:
v7 229 s frente a v5.2 219 s contra joint (+4 %). 0 errores de serie y 0 fallbacks del preview en
las 136 corridas.

**Decisión (regla pre-registrada): Z4 no se confirma (p Holm = 0,138) → G se queda en v5.2.** El
efecto de la exploración se replica en C11 pero desaparece en C12; lo más probable es que la ganancia
real de los objetos dinámicos sea menor que 1 pt, por debajo de lo que este diseño puede separar.
v7 queda disponible con `MCTS_PUCT_VERSION=7`. Z1–Z3 confirman de paso que G con objetos sigue
por encima de los tres baselines.

### 5.7 Resultados de la confirmación del agente H 2.0 (23-11-2026, código congelado `c70f0f2`)

Pre-registro §4.6; exploración: H 2.0 62,06 % contra joint, +51,7 pts sobre H 1.7 (p = 3·10⁻¹⁵⁸),
pasó a confirmación. C13 = 10401–10417 y C14 = 10501–10517, × 300 BO3, terminada el 23-11 a las 10:02.

| Hipótesis | Victorias / series | Tasa / diferencia | IC 95 % (cluster) | C13 | C14 | p Holm | Resultado |
|---|---|---|---|---|---|---|---|
| W1 H 2.0 > greedy_joint | 6254 / 10 158 | 61,57 % | [60,71; 62,51] | 61,25 % | 61,88 % | 6·10⁻¹²¹ | confirmada (34/34 semillas) |
| W2 H 2.0 > expectimax v1.9 | 6274 / 10 164 | 61,73 % | [60,79; 62,60] | 61,07 % | 62,38 % | 4·10⁻¹²⁴ | confirmada (34/34) |
| W3 H 2.0 > greedy_solo | 6431 / 10 155 | 63,33 % | [62,44; 64,20] | 63,17 % | 63,49 % | 4·10⁻¹⁶⁰ | confirmada (34/34) |
| **W4 H 2.0 frente a G 5.2** (McNemar bilateral, contra joint) | 1087 frente a 1815 (10 038 emparejadas) | **−7,25 pts** | — | −7,37 (p = 2·10⁻²²) | −7,13 (p = 5·10⁻²¹) | 6·10⁻⁴² | **rechaza H0: G 5.2 es mejor** |

Referencia: G 5.2 contra joint (Gj) 6978 / 10 124 = 68,93 % [68,09; 69,81]. Tiempo por semilla:
H 2.0 378 s (joint), 421 s (expectimax), 368 s (solo); G 5.2 219 s contra joint (H cuesta 1,7×).
0 errores de serie, 0 fallbacks del preview y 0 anomalías en las 136 corridas.

**Decisión (regla pre-registrada): W1–W3 se confirman → H 2.0 es el H de la Conclusión.** W4 responde
la pregunta de la tesis en contra del backup de Nash: con el mismo modelo S3, el mismo preview, el mismo
SP y las mismas 200 sims, el open-loop con media de G gana 7,25 pts más contra joint que el SM-MCTS con
valor de Nash, de forma igual en los dos bloques y como en la exploración (−7,18). Hipótesis no probadas
(spec de H §4b): la matriz de 12 × 8 celdas es demasiado dispersa para 200 sims, y el valor de Nash
supone un rival del peor caso mientras que los baselines son explotables. Una H 2.1 necesitaría un
pre-registro nuevo en semillas 10601+.

### 5.8 Resultados de la confirmación del agente H 2.1 (24-11-2026, código congelado `4db8267`)

Pre-registro §4.7; exploración: gana H3 (matriz 8/6/4 + decisión por visitas), +3,24 pts sobre H 2.0
(p = 1,6·10⁻⁵). C15 = 10601–10617 y C16 = 10701–10717, × 300 BO3, terminada el 24-11 a las 11:28.

| Hipótesis | Victorias / series | Tasa / diferencia | IC 95 % (cluster) | C15 | C16 | p Holm | Resultado |
|---|---|---|---|---|---|---|---|
| V1 H 2.1 > greedy_joint | 6703 / 10 160 | 65,97 % | [65,11; 66,81] | 65,73 % | 66,22 % | 7·10⁻²³¹ | confirmada (34/34 semillas) |
| V2 H 2.1 > expectimax v1.9 | 6664 / 10 151 | 65,65 % | [64,76; 66,51] | 64,85 % | 66,44 % | 2·10⁻²²¹ | confirmada (34/34) |
| V3 H 2.1 > greedy_solo | 6851 / 10 155 | 67,46 % | [66,60; 68,34] | 67,49 % | 67,44 % | 2·10⁻²⁷⁶ | confirmada (34/34) |
| **V4 H 2.1 > H 2.0** (McNemar, contra joint) | 1665 frente a 1213 (10 127 emparejadas) | **+4,46 pts** | — | +4,17 (p = 3·10⁻⁸) | +4,75 (p = 2·10⁻¹⁰) | 4·10⁻¹⁷ | **confirmada** |

Referencias contra joint en las mismas series: H 2.0 (Hj) 6246 / 10 159 = 61,48 %; G 5.2 (Gj)
6995 / 10 126 = 69,08 %. Descriptivo H 2.1 frente a G 5.2: −3,17 pts (1011 frente a 1330, p = 5·10⁻¹¹;
con H 2.0 era −7,25). Tiempo por semilla: H 2.1 373 s (joint), 419 s (expectimax), 361 s (solo); H 2.0
383 s; G 5.2 221 s. 0 errores de serie, 0 fallbacks del preview y 0 anomalías en las 170 corridas.

**Decisión (regla pre-registrada): V1–V4 se confirman → H 2.1 (H3) es el default del player y el H de
la Conclusión.** Las dos correcciones del paso 0 (menos celdas y decidir por visitas) explican más de la
mitad de la distancia con G; el resto sigue a favor del open-loop con media.

**Paso A (descriptivo, 24-11, mismas series C15/C16; spec de H §4c):** G 5.2 contra expectimax 68,57 %
y contra solo 71,51 %. H 2.1 frente a G 5.2: −3,17 pts contra joint, −3,00 contra expectimax
(p = 4·10⁻⁹) y −4,09 contra solo (p = 10⁻¹⁸). La desventaja de H frente a G es de 3–4 pts contra los tres
baselines.

### 5.9 Resultados de la confirmación de H 2.2 = B2 (25-11-2026, código congelado `0f56856`)

Pre-registro §4.9; exploración: B2 (H 2.1 + RM+) no inferior a H3 (−0,04 pts, cota −1,09) en el 57 % del
tiempo. C17 = 10801–10817 y C18 = 10901–10917, × 300 BO3, terminada el 25-11 a las 19:19.

| Hipótesis | Victorias / series | Tasa / diferencia | IC 95 % (cluster) | C17 | C18 | p Holm | Resultado |
|---|---|---|---|---|---|---|---|
| U1 B2 > greedy_joint | 6689 / 10 124 | 66,07 % | [65,15; 66,98] | 66,26 % | 65,88 % | 5·10⁻²³³ | confirmada (34/34 semillas) |
| U2 B2 > expectimax v1.9 | 6616 / 10 149 | 65,19 % | [64,26; 66,11] | 64,75 % | 65,62 % | 2·10⁻²⁰⁸ | confirmada (34/34) |
| U3 B2 > greedy_solo | 6872 / 10 133 | 67,82 % | [66,94; 68,66] | 67,58 % | 68,06 % | 3·10⁻²⁸⁷ | confirmada (34/34) |
| **U4 B2 no inferior a H 2.1** (McNemar, margen −1,5 pts) | 1092 frente a 1092 (10 068 emparejadas) | **+0,00 pts**, cota inferior 95 % −0,76 | — | +0,22 (cota −0,87) | −0,22 (cota −1,29) | 6·10⁻⁴ | **confirmada** |

Condición de tiempo: B2 218 s/semilla frente a H 2.1 385 s contra joint = **57 %** (tope 85 %), cumple.
Referencias contra joint en las mismas series: H 2.1 (Hj) 6701 / 10 153 = 66,00 %; G 5.2 (Gj)
6939 / 10 142 = 68,42 % (231 s/semilla). Descriptivo **B2 frente a G 5.2 al mismo coste: −2,37 pts**
(1144 frente a 1382, p = 2·10⁻⁶; C17 −2,28, C18 −2,46). B2 contra expectimax tardó 288 s y contra
solo 218 s. 0 errores de serie, 0 fallbacks del preview y 0 anomalías en las 171 corridas.

**Decisión (regla pre-registrada): U1–U4 se confirman y se cumple el tiempo → H 2.2 (B2) es el default
del player y el H de la Conclusión.** H 2.2 juega exactamente como H 2.1 (empate 1092–1092 en las
series discordantes) con el 57 % del tiempo, es decir, al coste de G. Con el mismo modelo, preview, SP,
200 sims y el mismo tiempo, el open-loop con media (G 5.2) gana 2,4 pts más contra joint que el
SM-MCTS con valor de Nash (H 2.2): la diferencia entre los dos métodos ya no se explica por tiempo ni
por el resolvedor.

### 5.10 Resultados de F1 de la familia QD 2.0 (26-11-2026, código congelado `bc7f716`)

**Despliegue (1a, 1000 partidas `val`).** Se eligieron I 8,3 (91,4 %), J 7,6 (91,5 %) y K 6,3 (88,5 %).
I y K coinciden con la elección de 300 partidas; J cambia de 7,4 a 7,6.

**Partidas (1b).** 4000 enfrentamientos `eval` por heurístico, 12 000 por agente, 0 caídas. Tasa de
victorias con IC 95 % de Wilson:

| Agente | greedy_solo | greedy_joint | expectimax | **3 heur.** |
|---|---|---|---|---|
| I 2.0 | 83,0 [81,9–84,2] | 84,2 [83,0–85,3] | 71,4 [70,0–72,8] | **79,5 %** [78,8–80,3] |
| J 2.0 | 82,2 [81,0–83,4] | 83,5 [82,3–84,6] | **78,9** [77,6–80,1] | **81,5 %** [80,8–82,2] |
| K 2.0 | 82,4 [81,2–83,6] | 82,6 [81,4–83,8] | 72,1 [70,7–73,4] | **79,0 %** [78,3–79,8] |
| **Control** (PPO v2 s1 + 1M) | **85,8** [84,7–86,9] | **84,9** [83,7–85,9] | 75,9 [74,5–77,2] | **82,2 %** [81,5–82,9] |
| PPO v2 s1 (arranque) | 82,7 [81,5–83,8] | 83,9 [82,7–85,0] | 74,5 [73,1–75,8] | 80,3 % [79,6–81,1] |

**Pruebas (Holm m = 4):**

| Prueba | d (pts) | Cota inf. 95 % | p | p Holm | Resultado |
|---|---|---|---|---|---|
| **S_J**: J > control contra expectimax | **+3,00** | +1,72 | 5,5·10⁻⁵ | 2,2·10⁻⁴ | **Confirmada** |
| N_J: J no inferior al control | −0,64 | −1,31 | 0,017 | 0,051 | No confirmada (por poco: la cota pasa el margen −1,5, pero p = 0,017 > α/3 = 0,0167 en Holm) |
| N_I: I no inferior al control | −2,64 | −3,31 | 0,998 | 1 | No confirmada |
| N_K: K no inferior al control | −3,14 | −3,81 | 1,000 | 1 | No confirmada |

**Lectura:**
1. **El control es el mejor agente en el promedio** (82,2 %). Supera a I (−2,6 pts) y a K (−3,1 pts) más
   allá del margen, así que esos dos rinden menos que PPO con el mismo presupuesto. La exploración de
   200 partidas (I ≈ K ≈ control) no tenía resolución para verlo.
2. **J es el único QD que se acerca al control** (−0,6 pts), y **castiga mejor a expectimax: +3,0 pts,
   confirmado.** Es el primer resultado confirmatorio a favor de un QD. A cambio, pierde contra greedy_solo
   (−3,6) y greedy_joint (−1,3): su estilo rinde distinto según el rival. Eso es justo lo que el selector
   de F2 intenta aprovechar.
3. **El control mejora al arranque** en +1,8 pts (± 0,8). El 1M de pasos extra sí sirve, y por eso el
   control era necesario para no atribuirle esa mejora a QD.
4. **Los QD no mejoran al arranque.** J: +1,2 pts; I y K: −0,8 y −1,3 pts. Su presupuesto rinde menos
   que el de PPO puro.
5. **Frente a la hipótesis a priori (§4.10):** I ≈ control no se cumple (I queda por debajo). K algo peor
   se cumple. J por encima del control no se cumple en el promedio, pero sí contra expectimax.
6. **Consecuencia para la Conclusión.** Se puede afirmar: "J 2.0 (PGA-ME) supera a PPO con el mismo
   presupuesto contra expectimax, por +3,0 pts". No se puede afirmar que algún QD rinda en promedio igual
   que PPO. I y K quedan por debajo del control.

### 5.11 Resultados de F2: selector de élite por rival (26-11-2026, código `463c736`, exploración)

Repertorio: 10 élites (5 de I y 5 de J; ninguna de K entró en el top-10 de `val`). Datos: 3000
enfrentamientos `fit` por élite, de 89 equipos rivales. Prueba: 3000 enfrentamientos `eval` de 58
equipos rivales, 0 caídas. λ = 10 por validación cruzada agrupada.

| Brazo (`eval`, 1000 por rival) | solo | joint | expectimax | **3 heur.** |
|---|---|---|---|---|
| Control | 85,6 | 87,6 | 75,2 | **82,8 %** |
| **Selector** | 84,5 | 82,8 | 75,2 | **80,8 %** |
| Mejor élite única (J 6,5, elegida en `fit`) | 82,5 | 84,1 | 74,8 | 80,5 % |
| PPO v2 s1 | 83,2 | 84,5 | 73,6 | 80,4 % |
| Oráculo por equipo (optimista) | 91,3 | 93,1 | 87,8 | 90,7 % |

- **Primaria:** selector − control = **−1,97 pts** (± 1,53). El selector rinde menos que el control.
- Selector − mejor élite única = +0,37 (± 1,40): elegir por rival no aporta nada medible.
- Por rival frente al control: solo −1,1; joint −4,8; expectimax 0,0.
- El selector eligió sobre todo J 7,6 (47 %), J 6,5 (16 %) e I 9,3 (16 %).

**Lectura:**
1. **El selector no funciona con este diseño, y la causa está en los datos de entrenamiento.** En `fit`
   todas las élites ganan entre 95 y 97 %: son los equipos con los que se entrenaron y los tienen
   memorizados (la brecha de memorización de §19). Sin diferencias entre élites en `fit`, el modelo no
   tiene nada que aprender sobre qué élite le va mejor a cada rival, y en `eval`, con equipos nuevos,
   elige casi al azar entre élites parecidas.
2. **El oráculo (90,7 %) no prueba que haya margen.** Elige la mejor de 10 élites por equipo con ~52
   partidas por equipo en la misma muestra. El error estándar por equipo es de ~5,5 pts y el máximo de 10
   lo infla en ~8 pts, así que casi toda la distancia es ruido de selección.
3. **Expectativa a priori (§4.12):** se esperaba una ganancia de 0 a +2 pts. Salió −2,0 frente al control
   y +0,4 frente a la mejor élite única, en la zona baja de lo esperado.
4. **Mejora posible (no encolada):** entrenar el selector con equipos que los agentes no vieron
   (`val`, o una parte de `eval` separada de la prueba), donde sí hay diferencias entre élites. El costo
   es menos equipos para el selector.

### 5.12 Resultados de F3: réplica desde s4 y K con N = 10 (27-11-2026, código `463c736`)

Despliegue con 1000 partidas `val`: J4 4,3 (87,0 %), K4 6,3 (85,2 %), K10 7,4 (91,7 %). Partidas: 2000
enfrentamientos `eval` por heurístico, 6000 por agente, 0 caídas.

| Agente | solo | joint | expectimax | **3 heur.** | Archivo |
|---|---|---|---|---|---|
| control4 (PPO v2 s4 + 1M) | 88,8 | 88,9 | 79,7 | **85,8 %** | — |
| PPO v2 s4 (arranque) | 86,8 | 89,6 | 81,3 | **85,9 %** | — |
| J4 | 86,2 | 86,7 | 78,6 | 83,8 % | 31 celdas, QD-score 61 |
| K4 | 84,4 | 85,5 | 76,8 | 82,2 % | 83 celdas, QD-score 153 |
| control1 (de F1) | 85,5 | 85,2 | 76,1 | 82,2 % | — |
| K10 (N = 10, desde s1) | 82,3 | 83,0 | 74,0 | 79,8 % | 54 celdas, QD-score 85, 23 iteraciones |
| K1 (K de F1) | 83,2 | 83,9 | 72,2 | 79,8 % | 87 celdas, QD-score 162 |

**F3a (réplica s4, Holm m = 3):**
- N_J4: −1,95 pts (cota −2,85), no rechaza.
- N_K4: −3,60 pts (cota −4,51), no rechaza.
- **S_J4: −1,00 pts contra expectimax (p = 0,83), no rechaza: la ventaja de J contra expectimax de F1 no se
  replica desde s4.**

**F3b (K10 frente a control1):**
- N_K10: −2,47 pts, igual que K1 (−2,48). Las iteraciones del paper no mejoran el rendimiento.
- K10 cubre menos mapa (54 frente a 87 celdas), porque con N = 10 caben menos iteraciones en el mismo
  presupuesto.

**Lectura:**
1. **El patrón de F1 se replica:** los QD rinden menos que el control. J queda más cerca (−0,6 en s1 y
   −2,0 en s4) y K más lejos (−3,1 y −3,6).
2. **La ventaja de J contra expectimax depende de la semilla.** En s1 fue +3,0 (confirmada); en s4 es
   −1,0. La afirmación de F1 se mantiene para el agente desplegado desde s1, pero no se puede generalizar
   a "PGA-ME castiga mejor a expectimax".
3. **Desde s4, el control no mejora al arranque** (−0,1 ± 1,0). s4 ya estaba en su techo con esta receta
   (85,9 %). Ningún QD lo supera: J4 −2,1 y K4 −3,7 frente al arranque.
4. **La reducción N = 3 de K no explica su rendimiento:** con N = 10 rinde igual y cubre menos.
5. **Frente a la expectativa (§4.13):** el patrón QD ≈ control se cumple en la forma "QD ≤ control". La
   expectativa de que K10 rindiera igual o algo mejor que K1 se cumple: rinde igual.

### 5.13 Resultados de F4b: PPO con el archivo de K como pool de rivales (27-11-2026, código `463c736`)

PPO v2 s1 + 1M pasos con el mosaico `pool`: el 20 % de las partidas contra las 5 mejores élites de K en
espejo. Entrenó en 1 h 40 min con 22 reinicios de entorno (el control tuvo 0: los rivales PPO en espejo
son menos estables). Partidas: los mismos 12 000 enfrentamientos `eval` de F1 (bloque 40001), pareados
con el control. 0 caídas.

| Agente | solo | joint | expectimax | **3 heur.** |
|---|---|---|---|---|
| Control (mosaico de PPO v2) | 85,8 | 84,9 | 75,9 | **82,2 %** |
| **Pool** (20 % élites de K) | 84,4 | 82,2 | 77,4 | **81,3 %** |
| PPO v2 s1 (arranque) | 82,7 | 83,9 | 74,5 | 80,3 % |

- **N_pool:** −0,87 pts (cota inferior 95 % −1,56). No rechaza por muy poco: la cota apenas cruza el
  margen −1,5 (p = 0,067).
- **Por rival frente al control:** expectimax +1,52 (± 1,60), solo −1,45 (± 1,26), joint −2,67 (± 1,41).
- **Frente al arranque:** +0,97 (± 0,83). El control mejora +1,83.

**Lectura:**
1. **Entrenar contra la diversidad de K no mejora a PPO contra las heurísticas.** Queda casi igual al
   control y un poco por debajo, porque el 20 % de las partidas contra élites le resta práctica contra
   las heurísticas, que son la métrica.
2. **Hay un desplazamiento como el de J:** mejora contra expectimax (+1,5, no significativo) y pierde
   contra greedy_joint. Lo que aporta la diversidad parece cambiar contra quién rinde, no cuánto rinde.
3. **Frente a la expectativa (§4.14):** se esperaba pool ≈ control. Se cumple (−0,9 pts). La posible
   ganancia en robustez frente a estilos variados no se mide contra las heurísticas; habría que medirla
   contra personas o contra un pool aparte.

### 5.14 Resultados de F2b: selector entrenado con equipos no vistos (27-11-2026, código `b4426d4`, exploración)

Datos: el mismo repertorio de F2 jugó 2000 enfrentamientos `val` por heurístico (bloque 50002). Salieron
20 equipos rivales distintos, de los 30 de `val`. Prueba: la parte `eval` de F2 (las mismas 3000
partidas). λ = 300: la validación cruzada prefiere la regularización máxima, casi una constante.

| Brazo (`eval`) | solo | joint | expectimax | **3 heur.** |
|---|---|---|---|---|
| Mejor élite única (J 4,6, elegida en `val`) | 83,4 | 86,5 | 79,3 | **83,1 %** |
| Control | 85,6 | 87,6 | 75,2 | **82,8 %** |
| Selector F2b | 82,9 | 85,1 | 73,4 | 80,5 % |
| Selector F2 (con `fit`) | 84,5 | 82,8 | 75,2 | 80,8 % |

- **Primaria:** selector − control = −2,33 pts (± 1,57). Selector − mejor élite única = −2,60 (± 1,33).
- La mejor élite única elegida en `val` iguala al control: +0,27 (± 1,50).

**Lectura:**
1. **El selector tampoco funciona con equipos no vistos.** En `val` las élites ganan entre 88,9 y 90,6 %:
   hay más margen que en `fit`, pero las diferencias entre élites siguen siendo de ~1,5 pts. Con 20
   equipos de entrenamiento, el modelo no aprende qué élite le va mejor a cada rival y elegir
   "por rival" resta frente a quedarse con una sola.
2. **Hallazgo lateral:** la élite J 4,6, elegida con 6000 partidas en `val`, rinde lo mismo que el control
   (83,1 frente a 82,8 %) y mejor contra expectimax (+4,1). Elegir la élite con más partidas acerca a J al
   control. Es descriptivo y su selección no estaba pre-registrada; no cambia la conclusión de F1.
3. **Conclusión del selector (F2 y F2b):** con este repertorio, las élites se parecen demasiado en
   rendimiento por rival para que elegir según el equipo rival aporte algo. El oráculo optimista (90,7 %)
   es ruido de selección.

### 5.15 Resultados parciales de la cola v3: P1, S1 y D1/D2 (27-11-2026, código `7dc00bf`)

Las pruebas formales de P1 y S1 las calcula el informe final (`v3_report.py`). Aquí van las cifras descriptivas,
con victorias contra las 3 heurísticas.

**P1, máscara del Protect consecutivo, sin reentrenar** (5 semillas, 600 partidas cada una, `eval`):

| Familia | Sin máscara | Con máscara | Diferencia |
|---|---|---|---|
| PPO v2 | 85,2 % | 86,2 % | +1,0 |
| DDQN v1 | 63,5 % | 63,6 % | +0,2 |

**S1, preview condicionado a la serie, sin reentrenar** (series BO3, 3 semillas; todas las partidas, incluida la
1, que es igual en los dos brazos):

| Familia | Sin condicionar | Condicionado | Diferencia |
|---|---|---|---|
| PPO v2 | 83,6 % | 76,4 % | **−7,2** |
| DDQN v1 | 64,7 % | 59,4 % | **−5,3** |

Muy por debajo de la regla (+1,5 pts): **no se adopta**. Coincide con la expectativa de M1 (≤ 0): el preview v2.1b
nunca vio una entrada con 4 rivales conocidos y cae en una formación por defecto.

**D1/D2, diagnósticos por arquetipo** (PPO v2, 3000 partidas, `d1_report.md`):
- Los heurísticos casi nunca ejecutan su control de velocidad: Trick Room activado en el **0,1 %** de las partidas
  en que su equipo lo tiene (675) y Tailwind en el **1,6 %** (2020). Confirma la cola 19 (§14.2 de
  memorizacion_equipos).
- PPO usa Tailwind en el 14 % de las partidas en que trae a Staraptor.
- El preview trae a Arcanine-Hisui en el 94 % de las partidas. Reacciona a algunos arquetipos: contra lluvia trae
  menos a Raichu (20 frente a 50 %) y más a Staraptor (91 frente a 68 %).
- Victorias por arquetipo: nieve 77 %, sol 83 %, Tailwind 84 %, lluvia 85 % y arena 95 %. Los equipos de clima
  apenas cuestan contra los heurísticos porque estos no juegan el clima como plan (§4.17).

### 5.16 Resultados de la cola v3: PPO v3 / DDQN v2 (28-11-2026, código `7dc00bf`)

La cola terminó a las 01:51 del 28-11. El vigía de la caché actuó una vez (18:38 del 27-11, 251 GB) y se perdieron
~13 min. Informe: `~/iapsvgc_runs/v3/v3_report.md`. P1, S1 y D1 están en §5.15; aquí van las cifras formales y la
memoria de serie.

| Prueba | PPO | DDQN | Regla / expectativa (§4.16, §4.18) |
|---|---|---|---|
| **P1** máscara del Protect consecutivo (3000 pares) | +1,00 pts, cota −0,07: **no inferior** | +0,17, cota −1,39: **no inferior** | Se adopta (E1 ✓) |
| **S1** preview condicionado (partidas 2–3, 900 series) | −8,06 pts | −7,06 pts | No se adopta (expectativa ≤ 0 ✓) |
| **V − C** memoria de serie, partidas 2–3 (3 semillas) | 81,7 → 79,9 %: **−1,79 pts** (IC ± 13,1), p = 0,84, p Holm = 1 | 60,4 → 57,6 %: **−2,75 pts** (IC ± 9,8), p = 0,91, p Holm = 1 | **V1 y V2 no se confirman** (E2 ✗, E3 ✓ ≈ 0) |
| Partida 1, V − C | +1,89 (cota −0,90): no inferior | +1,00 (cota −2,76): no demostrada | E4: PPO ✓, DDQN sin demostrar |
| Series ganadas, C → V | 85,7 → 85,7 % | 63,2 → 61,4 % | E7 ✓ |

PPO por semilla (partidas 2–3, C → V): s0 79,4 → 82,4; s1 79,5 → 78,5; s2 86,3 → 78,9. Con rivales que sortean:
+3,9, −2,7 y +2,2. C le gana a PPO v2 sin entrenamiento adicional en las 3 semillas (+1,6, +2,8 y +3,1).

**Lectura:**
1. **La memoria de serie no mejora a ninguna de las dos familias** contra los heurísticos. Hay una semilla a favor
   y otras en contra, y nada es significativo. Contra rivales deterministas que no cambian de plan entre
   partidas, recordar no da información que la política no tenga ya.
2. **La máscara del Protect consecutivo se adopta** según la regla pre-registrada: se activa en la web para las
   versiones actuales y entra en las próximas versiones.
3. **El entrenamiento adicional en series con la máscara (brazo C) sí suma** frente a PPO v2 (+1,6 a +3,1 pts,
   descriptivo).
4. **Pendiente de decisión del usuario:** qué se llama oficialmente PPO v3 / DDQN v2. La memoria no se confirmó.
   Las opciones son: el brazo C (v2/v1 + 1M en series + máscara), mantener v2/v1 con la máscara activada, o
   esperar a entrenar contra el nivel 3 (§5.17).

### 5.17 Resultados de D3: el nivel 3 de arquetipos contra PPO v2 y DDQN v1 (28-11-2026, código `9fdfd8f`)

Victorias contra greedy_joint por nivel (`eval`, 200 partidas por rival y semilla, 5 semillas, partidas sueltas):

| Familia | Nivel 0 | Nivel 2 | **Nivel 3** | Caída 0 → 3 |
|---|---|---|---|---|
| PPO v2 | 87,7 % | 78,7 % | **63,4 %** | **−24,3** |
| DDQN v1 | 69,0 % | 61,6 % | **46,8 %** | **−22,2** |

Las 5 semillas de PPO caen al rango 62,0–66,0 %; las de DDQN, al 41,0–51,5 %.

**¿El rival ejecuta su plan?** (fracción de partidas en que lo activó cuando su equipo lo tiene; partidas contra
PPO y contra DDQN):

| Plan | Nivel 0 | Nivel 2 | **Nivel 3** |
|---|---|---|---|
| Trick Room | 0,0–0,5 % | 34–47 % | **46–64 %** |
| Tailwind | 0,0–1,6 % | 31–39 % | **39–46 %** |
| Lluvia | 46–48 % | 72 % | **78 %** |
| Sol | 47–48 % | 36 % | **73–76 %** |
| Arena | 100 % | 100 % | 45–47 % |
| Nieve | 0 % | 67 % | 0 % (25 partidas) |

**Lectura:**
1. **El nivel 3 es un rival mucho más duro de lo esperado.** PPO cae 24 pts (se esperaba bajar a ~72–76 %; E10 ✗,
   mucho peor) y DDQN 22 pts (se esperaba ~45–50 %; E11 ✓). La fuerza medida contra los heurísticos de siempre
   sobreestima a los dos agentes frente a rivales que juegan planes.
2. **Ejecuta sus planes:** Trick Room 46–64 % (E9 ✓), lluvia 78 % y sol 73–76 % (E8 ✓ para los dos climas
   principales). La arena baja respecto del nivel 0, porque el preview del nivel 3 a veces elige otro plan del
   equipo en lugar de abrir con Tyranitar. La nieve no se activa (25 partidas, sin abusadores detectados).
3. **Corrección parcial a §4.17:** con el nivel 0, lluvia y sol ya se activaban en ~48 % de las partidas por
   habilidades que entran solas. Lo que faltaba era *planificarlos* (abrir con quien los pone y quien los
   aprovecha), no el clima en sí.
4. **Cuando el rival ejecuta su plan, los agentes pierden mucho más.** PPO frente a un Trick Room activado gana el
   32,7 % (si no se activa, 82,6 %). Es la misma debilidad que con las personas.

### 5.18 Resultados de G y H contra arquetipos (28-11-2026, código `17d4f20`)

X1 = 11001–11017, 300 BO3 por semilla (~5070 series por brazo), 0 errores de serie; smoke sin anomalías.

| Brazo | Victorias en series (IC 95 %) | s/semilla |
|---|---|---|
| G 5.2 contra nivel 0 | 69,12 % [67,91; 70,27] | 236 |
| **G 5.2 contra nivel 3** | **67,58 %** [66,36; 68,76] | 240 |
| H 2.2 contra nivel 0 | 66,70 % [65,51; 67,92] | 232 |
| **H 2.2 contra nivel 3** | **63,17 %** [61,87; 64,48] | 234 |

- Caída 0 → 3: **G −1,41 pts (p = 0,09)**; **H −3,44 pts (p = 5·10⁻⁵)**.
- Brecha H − G: −2,40 pts en el nivel 0 y −4,46 en el nivel 3. **La hipótesis sobre H no se cumple**: el criterio
  de Nash no lo vuelve más robusto contra rivales con planes; la brecha con G se agranda.

**Lectura:**
1. **Los agentes de búsqueda son mucho más robustos que los de RL contra rivales con planes.** G casi no cae
   (−1,4) y H cae −3,4, frente a −24 de PPO y −22 de DDQN. Su simulador modela Trick Room, Tailwind y el clima, así
   que su fuerza no depende de que el rival los evite.
2. **Comparación aproximada:** contra el nivel 0, PPO (87,7 % de partidas) supera a G (69,1 % de series BO3).
   Contra el nivel 3, PPO baja a 63,4 % y G queda en 67,6 %. Las métricas no son idénticas (partidas sueltas con
   equipo fijo frente a series BO3 con equipos del pool), así que la comparación es solo indicativa.
**Parte 2 (exploración contra el nivel 3, terminada el 28-11 a las 16:55):**

| Agente | Extensión | Victorias | vs base | p | ¿Candidata? | s/semilla |
|---|---|---|---|---|---|---|
| G (base 67,58 %) | A arquetipos | 68,55 % | +0,97 | 0,11 | no | 361 (+50 %) |
| G | **S serie BO3** | **70,57 %** | **+2,99** | 2·10⁻⁵ | **sí** | 324 (+35 %) |
| G | F hoja con campo | 67,75 % | +0,16 | 0,74 | no | 278 (+16 %) |
| H (base 63,17 %) | **A arquetipos** | **65,28 %** | **+2,11** | 4·10⁻⁴ | **sí** | 387 (+65 %) |
| H | **S serie BO3** | **66,65 %** | **+3,49** | 8·10⁻⁷ | **sí** | 448 (+91 %) |
| H | F hoja con campo | 63,14 % | 0,00 | 1 | no | 342 (+46 %) |

**Lectura:**
3. **La memoria de serie (S) es la mejora más fuerte en los dos agentes** (+3,0 en G, +3,5 en H). Con S, G contra el
   nivel 3 (70,6 %) supera a G 5.2 contra joint normal (69,1 %). Contraste con PPO (§5.16): ahí la memoria no
   ayudó (−1,8). La información de la serie vale; lo que importa es cómo la consume el agente. La búsqueda la usa
   directamente, mientras que la red tendría que aprender a usarla. Esto respalda el pendiente del preview
   condicionado para PPO / DDQN.
4. **El modelo del rival consciente de arquetipos (A) sirve a H (+2,1) y no a G (+1,0, sin significancia).** H
   resuelve un equilibrio sobre la matriz de celdas, y un rival mejor modelado cambia ese equilibrio.
5. **La hoja con control de velocidad (F) no aporta** en ninguno de los dos.
6. **Costo:** las candidatas cuestan entre 35 y 91 % más de tiempo por semilla. Las confirmaciones deben incluir la
   comparación a igual costo, como en §4.9.
7. **Siguiente paso (requiere pre-registro y aprobación):** confirmar GS, HA y HS (y quizás H con A + S) en
   bloques nuevos (11101+), contra el nivel 3 y contra el nivel 0, para verificar que no empeoran contra los
   baselines de siempre.

### 5.19 Resultados del entrenamiento contra greedy_joint nivel 3: PPO v3 / DDQN v2 (29-11-2026, código `c81ba9d`)

Pre-registro en §4.20. Cola `l3_queue.sh` terminada el 29-11 a las 00:30 (6 entrenamientos de 52–79 min y 18
evaluaciones; informe `~/iapsvgc_runs/l3/l3_report.md`). Partidas pareadas por rival y semilla, 200 por rival,
equipos `eval`, máscara activada.

| Prueba | Pares | L3 − C | Cota inf. 95 % | p | p Holm | Resultado |
|---|---|---|---|---|---|---|
| T_PPO: L3 > C contra el nivel 3 | 600 | **+13,83 pts** | +9,96 | 2,1·10⁻⁹ | 8,4·10⁻⁹ | **se confirma** |
| T_DDQN: L3 > C contra el nivel 3 | 600 | **+11,83 pts** | +7,42 | 5,1·10⁻⁶ | 1,0·10⁻⁵ | **se confirma** |
| N_PPO: L3 no inferior a C contra las 3 heurísticas | 1800 | **+3,44 pts** | +1,85 | 1,8·10⁻⁷ | 5,4·10⁻⁷ | **se confirma** |
| N_DDQN: L3 no inferior a C contra las 3 heurísticas | 1800 | **+3,44 pts** | +1,00 | 4,4·10⁻⁴ | 4,4·10⁻⁴ | **se confirma** |

**Promedio de las 3 semillas (% de victorias):**

| Familia | Brazo | Nivel 3 | 3 heurísticas | greedy_joint |
|---|---|---|---|---|
| PPO | prev (v2) | 61,8 | 84,7 | 87,0 |
| PPO | C | 64,5 | 83,5 | 84,5 |
| PPO | **L3 = PPO v3** | **78,3** | **87,0** | **90,3** |
| DDQN | prev (v1) | 49,0 | 64,8 | 68,8 |
| DDQN | C | 40,8 | 60,0 | 62,2 |
| DDQN | **L3 = DDQN v2** | **52,7** | **63,4** | **63,5** |

Por semilla, contra el nivel 3: PPO L3 82,5 / 81,0 / 71,5 % y DDQN L3 53,0 / 46,0 / 59,0 %.

**Decisión pre-registrada:** T y N se confirman en las dos familias, así que **el brazo L3 es PPO v3 y DDQN v2**
(checkpoints `~/iapsvgc_runs/l3/<fam>_L3_s<k>/final.pt`).

**Lectura:**
1. **Entrenar contra el nivel 3 cierra la mitad de la brecha.** PPO pasa de 64,5 a 78,3 % contra el nivel 3. La caída
   respecto de joint normal baja de ~−23 pts (D3, §5.17) a −12. En DDQN, de 40,8 a 52,7 % (caída de −11 pts).
2. **Transferencia positiva:** contra las otras heurísticas mejora +3,4 pts en las dos familias, en lugar de quedar
   igual. Un rival que juega planes de campo parece enseñar respuestas que también sirven contra joint, solo y
   expectimax.
3. **Contra las expectativas (§4.20):** T_PPO (+13,8) y T_DDQN (+11,8) quedan **por encima** de los rangos esperados
   (+6 a +12 y +4 a +10), y N queda por encima del rango −1 a +1. Se cumplió que los dos siguen por debajo de su
   nivel contra joint normal. Esto confirma la hipótesis de §4.18: la siguiente mejora de RL era entrenar contra
   el nivel 3.
4. **Matiz de DDQN (descriptivo):** el brazo C de DDQN había quedado por debajo de v1 (la semilla s2 de C es
   débil). Frente a v1, DDQN v2 gana +3,7 contra el nivel 3 pero queda −1,4 contra las heurísticas y −5,3 contra
   joint. La prueba pre-registrada es contra C. La comparación v2 − v1 no es confirmatoria y debe reportarse
   aparte.
5. **Variabilidad entre semillas:** PPO s2 (71,5 %) y DDQN s1 (46,0 %) quedan claramente por debajo de las demás.
   Para la web y la Conclusión hace falta elegir semilla. No se pre-registró la regla; la propuesta es elegir por
   `val`, como en PPO v2, y requiere decisión del usuario.

### 5.20 Resultados de la confirmación de G 8 / H 2.3 (29-11-2026, código `8917954`)

Pre-registro en §4.21. Bloque C19 = 11101–11117, 300 BO3 por semilla y brazo (~5080 series por brazo). Cola
`gh_conf_queue.sh`, terminada el 29-11 a las 21:19, con 0 errores de serie.

**Tasa de victorias por brazo:**

| Brazo | Contra el nivel 3 | Contra el nivel 0 (joint normal) | s/semilla (nivel 3) |
|---|---|---|---|
| G 5.2 | 67,86 % | 69,74 % | 245 |
| **G 8 = G + serie** | **69,65 %** | **70,53 %** | 315 |
| G 5.2 con 270 simulaciones (igual costo) | 67,86 % | — | 288 |
| H 2.2 | 62,95 % | 65,49 % | 239 |
| H + arquetipos | 64,13 % | 67,17 % | 333 |
| H + serie | 65,88 % | 67,40 % | 311 |
| **H 2.3 = H + arquetipos + serie** | **66,22 %** | **67,95 %** | 425 |
| H 2.2 con 380 simulaciones (igual costo) | 63,89 % | — | 332 |

**Pruebas (Holm m = 8):**

| Prueba | Diferencia | Cota inf. 95 % | p Holm | Resultado |
|---|---|---|---|---|
| Sup_GS (contra el nivel 3) | +1,78 | +0,64 | 0,010 | **se confirma** |
| NI_GS (contra el nivel 0, margen −1,5) | +0,77 | −0,30 | 7·10⁻⁴ | **se confirma** |
| Sup_HA | +1,13 | +0,14 | 0,030 | **se confirma** |
| NI_HA | +1,68 | +0,74 | 8·10⁻⁸ | **se confirma** |
| Sup_HS | +2,89 | +1,72 | 1·10⁻⁴ | **se confirma** |
| NI_HS | +1,90 | +0,80 | 1·10⁻⁶ | **se confirma** |
| Sup_HAS | +3,28 | +2,06 | 2·10⁻⁵ | **se confirma** |
| NI_HAS | +2,51 | +1,35 | 6·10⁻⁸ | **se confirma** |

**Decisión pre-registrada:**
- **G 8 = G 5.2 + serie BO3.**
- **H 2.3 = H 2.2 + arquetipos + serie BO3:** A + S está confirmada y su diferencia contra el nivel 3 (+3,28) no es
  menor que la de S sola (+2,89).
- Las extensiones pasan a ser el default de los players: `ext_defaults`, con `MCTS_SERIES=0` / `MCTS_ARCH=0` para
  volver atrás.

**Igual costo (descriptivo):**

| Comparación contra el nivel 3 | Diferencia | p unilateral |
|---|---|---|
| G + serie − G con 270 simulaciones | +1,74 | 0,007 |
| H + serie − H con 380 simulaciones | +1,88 | 0,005 |
| H 2.3 − H con 380 simulaciones | +2,27 | 0,001 |
| G con 270 − G 5.2 | +0,04 | 0,46 |
| H con 380 − H 2.2 | +0,91 | 0,045 |

**Lectura:**
1. **La ganancia viene de la idea, no del tiempo extra.** En G, más simulaciones no aportan nada (+0,04). En H
   aportan ~+0,9, pero la serie y los arquetipos siguen ~2 pts por encima a igual costo.
2. **Las ganancias se encogieron respecto de la exploración (§5.18):** GS de +2,99 a +1,78, HA de +2,11 a +1,13 y HS
   de +3,49 a +2,89. Es lo esperado por la selección de candidatas. HA sobrevive Holm por poco.
3. **Las extensiones también ayudan contra joint normal** (NI con diferencia positiva en las 4 variantes; H entre
   +1,7 y +2,5).
4. **Contra las expectativas (§4.21):**
   - Sup_GS: se esperaba +2 a +3; dio +1,78, apenas por debajo.
   - Sup_HS: se esperaba +2,5 a +3,5; dio +2,89, dentro del rango.
   - Sup_HA: se esperaba +1 a +2; dio +1,13, dentro.
   - HAS ≥ HS: se cumplió.
   - NI: se cumplió.
   - Igual costo: se esperaba +0,5 a +1 por las simulaciones extra; dio 0 en G y +0,9 en H.
5. **Costo:** G 8 tarda ~29 % más por semilla que G 5.2, y H 2.3 ~78 % más que H 2.2.

### 5.21 Resultados de la fase 0 de PPO v4 / DDQN v3 (29-11-2026, código `622efd4` / `4550c6b`)

Diagnóstico, no confirmatorio (§4.23). Informe: `~/iapsvgc_runs/rl4_p0/rl4_phase0_report.md`.

**D-acts y validación del nivel 4 v1.** % de las acciones; 600 partidas por rival y familia.

| Quién | Rival | Gana el agente | Protect | Cambios voluntarios | Ataques al Protect |
|---|---|---|---|---|---|
| PPO v3 | 3 heurísticas | 81–89 % | 13–15 % | 3,1–3,3 % | 0–0,4 % |
| PPO v3 | nivel 3 / nivel 4 v1 | 79,0 / 78,8 % | 20,0 / 16,8 % | 2,2 / 2,7 % | 0,3 / 1,8 % |
| DDQN v2 | nivel 3 / nivel 4 v1 | 52,7 / 57,8 % | 18,2 / 17,0 % | 9,5 / 8,1 % | 0,5 / 1,6 % |
| PPO v3 | personas (web) | 33 % | 24,0 % | 0 % | 13,6 % |
| Rivales heurísticos y nivel 3 | — | — | 0–1,4 % | 0,3–1,2 % | — |
| Rival nivel 4 v1 | — | — | 2,8 % | 4,9 % | — |
| Personas | — | — | 9,9 % | 6,2 % | — |

**D-search-preview.** PPO v3 en series BO3, 240 series por rival, pareado por serie. Preview por búsqueda menos v2.1b:

| Rival | Series | Partida 1 |
|---|---|---|
| joint | −17,5 pts | −16,7 |
| nivel 3 | −10,0 | −12,5 |
| nivel 4 | −3,3 | −4,2 |

**D-team.** G 8 contra el nivel 3, bloque 11301–11304, % de series ganadas según la clase del equipo rival:

| Clase del equipo rival | Con el equipo fijo | Con el pool |
|---|---|---|
| sin plan | 81,6 % | 72,5 % |
| clima | 64,7 % | 50,6 % |
| Trick Room | 82,1 % | 79,5 % |
| Tailwind | 67,3 % | 67,1 % |
| terreno | 85,9 % | 69,2 % |

Además, G 8 rinde +5,7 pts mejor contra el nivel 4 v1 que contra el nivel 3.

**Lectura y decisiones:**
1. **La recompensa no se toca (regla §4.23).** El agente sí cambia contra los baselines (PPO 2–4 %, DDQN 6–9 %). Que
   PPO no cambie contra personas es un cambio de distribución.
2. **Los baselines casi nunca usan Protect** (0–1,4 %). Por eso el agente no aprendió a anticiparlo: contra personas,
   el 13,6 % de sus ataques pega contra un Protect.
3. **El nivel 4 v1 no es más difícil.** Lo muestran PPO (−0,2), DDQN (+5,1) y G (+5,7), y no reproduce el Protect
   humano. H-L4-2 no se cumple, lo que llevó al **nivel 4 v2** (§4.23) y a su revalidación.
4. **H-SP rechazada.** El preview por búsqueda de G es **peor** para PPO que el v2.1b, sobre todo contra joint (−17,5).
   Coincide con los jugadores experimentados ("buenos leads"): el preview no es el problema.
5. **H-TEAM rechazada.** El equipo fijo no explica las derrotas. Con él, G rinde igual o mejor que con los equipos del
   pool en todas las clases (+14 contra clima). Los equipos de clima siguen siendo los más difíciles también para G
   con el equipo fijo (64,7 %), así que el problema es de juego, no de equipo.

**Revalidación del nivel 4 v2** (29-11-2026 23:40, código `782b6bf`, `rl4_reval_queue.sh`; 600 partidas por rival
y familia):

| Quién | Rival | Gana el agente | Protect | Cambios | Ataques del agente al Protect |
|---|---|---|---|---|---|
| PPO v3 | joint / nivel 3 / **nivel 4 v2** | 88,5 / 78,5 / **79,3 %** | 12,6 / 19,8 / 17,2 % | 3,3 / 2,4 / 2,8 % | 0,2 / 0,3 / **6,0 %** |
| DDQN v2 | joint / nivel 3 / **nivel 4 v2** | 65,2 / 49,3 / **56,3 %** | 15,8 / 18,5 / 17,1 % | 6,9 / 9,5 / 7,9 % | 0,4 / 0,5 / **5,8 %** |
| Rival nivel 4 v2 | — | — | **9,2 %** (personas 9,9) | **4,6 %** (personas 6,2) | — |

**Criterio para lanzar la fase 2:**
- Protect 6–14 %: ✅
- Cambios 3–9 %: ✅
- PPO v3 al menos 3 pts peor contra el nivel 4 v2 que contra el nivel 3: ❌ (+0,8)

El nivel 4 v2 ya se parece a las personas en sus hábitos, y el agente se enfrenta ~20 veces más a situaciones de
Protect (sus ataques al Protect pasan de 0,3 % a 6,0 %). Pero no es más difícil en victorias. Según §4.23, se revisa
con el usuario antes de entrenar.

### 5.22 Resultados de la fase 2 de PPO v4 / DDQN v3: L4 frente a C4 (30-11-2026, código `ec197a4`)

Confirmatorio, pre-registrado en §4.23. Cola `l4_queue.sh` (23:44 del 29-11 a 15:26 del 30-11, 12 entrenamientos con
rc=0, 0 reinicios). Informe: `~/iapsvgc_runs/l4/l4_report.md`. Evaluación con `policy_diag` sobre `eval`, 200
partidas por rival y semilla, 6 rivales.

| Prueba | Pares | L4 − C4 | Cota inf. 95 % | p | p Holm | Resultado |
|---|---|---|---|---|---|---|
| T4 PPO: L4 > C4 contra el nivel 4 | 600 | +2,00 pts | −1,70 pts | 0,187 | 0,187 | no se confirma |
| N4 PPO: L4 no inferior a C4 (3 heurísticas + nivel 3) | 2400 | +2,42 pts | +1,00 pts | 2,8·10⁻⁶ | 1,1·10⁻⁵ | **se confirma** |
| T4 DDQN: L4 > C4 contra el nivel 4 | 600 | +5,67 pts | +1,30 pts | 0,0165 | 0,0329 | **se confirma** |
| N4 DDQN: L4 no inferior a C4 (3 heurísticas + nivel 3) | 2400 | +2,62 pts | +0,58 pts | 4,6·10⁻⁴ | 0,0014 | **se confirma** |

**Decisión (regla §4.23):**
- **DDQN:** T4 y N4 se confirman, así que **el brazo L4 es DDQN v3**. Checkpoints
  `~/iapsvgc_runs/l4/ddqn_L4_s{0,1,2}/final.pt`. Semilla elegida por `val` el 02-12-2026: **s2** (§5.26).
- **PPO:** T4 no se confirma, así que **PPO se queda en v3** (brazo L3, §5.19). No hay PPO v4 en esta fase.

**Tasa de victorias media de las 3 semillas** (descriptivo; `prev` = PPO v3 / DDQN v2, el punto de partida sin
entrenamiento adicional):

| Familia | Brazo | 3 heurísticas | nivel 3 | nivel 4 |
|---|---|---|---|---|
| PPO | prev (v3) | 87,6 % | 77,3 % | 78,2 % |
| PPO | C4 | 85,0 % | 76,8 % | 79,2 % |
| PPO | L4 | 87,1 % | 80,2 % | 81,2 % |
| DDQN | prev (v2) | 63,6 % | 51,3 % | 53,5 % |
| DDQN | C4 | 57,6 % | 52,5 % | 51,0 % |
| DDQN | L4 (**v3**) | 59,4 % | 57,3 % | 56,7 % |

**Hábitos contra el nivel 4** (% de las acciones):

| Familia | Brazo | Protect | Cambio voluntario | Setup | Ataque al Protect |
|---|---|---|---|---|---|
| PPO | prev | 17,1 % | 2,6 % | 4,0 % | 6,8 % |
| PPO | C4 | 13,4 % | 4,3 % | 4,5 % | 5,4 % |
| PPO | L4 | 16,6 % | 3,6 % | 4,4 % | 6,5 % |
| DDQN | prev | 16,9 % | 7,8 % | 4,0 % | 5,9 % |
| DDQN | C4 | 18,2 % | 7,7 % | 3,6 % | 6,2 % |
| DDQN | L4 | 17,8 % | 7,6 % | 3,9 % | 6,3 % |

Referencia de las personas (web, 29–30-11): Protect ~9 %, cambios ~6,5 %.

**Hipótesis de la fase:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-L4-3 (T4) | +8 a +15 pts | PPO +2,0 (no se confirma); DDQN +5,7 (se confirma, debajo de lo esperado) |
| H-L4-4 (N4) | −1 a +2 pts | PPO +2,4, DDQN +2,6: se confirma en ambas |
| H-L4-5 (hábitos) | Cambios > 2 %, ataques al Protect < 10 % | Se cumple, pero ya se cumplía en `prev`: entrenar contra el nivel 4 no cambia los hábitos. El Protect sigue en 17–18 % (las personas ~9 %) |

**Lectura:**
1. **El nivel 4 v2 enseña algo a DDQN y casi nada a PPO.** Era lo esperable: la revalidación (§5.21) ya mostró que
   el nivel 4 v2 no es más difícil para PPO v3 (+0,8 pts). Un rival que no presiona deja poco que aprender.
2. **DDQN v3 frente a DDQN v2** (descriptivo, sin prueba): +6,0 contra el nivel 3 y +3,2 contra el nivel 4, pero
   **−4,2 contra las 3 heurísticas**. El control C4 cae todavía más contra las heurísticas (−6,0). La caída parece
   venir del millón de pasos adicionales y no del nivel 4; N4 compara con C4 y por eso no la detecta.
3. **Los hábitos no se mueven.** El agente usa el doble de Protect que las personas y entrenar contra un rival que lo
   castiga un 6 % de las veces no lo corrige. Esto apoya la fase 3 (memoria y modelado del rival) y la liga, más que
   seguir con la mezcla de rivales.

**Punto de partida de la fase 3 (§4.24):**
- **DDQN:** L4 (DDQN v3), como se pre-registró.
- **PPO:** el pre-registro deja la elección al usuario. Se propone PPO v3 (`~/iapsvgc_runs/l3`, brazo L3).

### 5.23 Resultados de la fase 3 de PPO v4 / DDQN v3: memoria de serie con tarea auxiliar, M frente a N (01-12-2026, código `7839f0c`)

Confirmatorio, pre-registrado en §4.24. La cola `mem_queue.sh` corrió del 30-11 a las 15:59 al 01-12 a las 07:25: 12
entrenamientos con rc=0, 0 reinicios y 24 evaluaciones. Puntos de partida: PPO v3 (L3) y DDQN v3 (L4), según la
decisión del usuario.

Informes:
- `~/iapsvgc_runs/mem/mem_report.md`, regenerado con la tabla de hábitos; el original está en `mem_report_cola.md`;
- `aux_probe_report.md`: la sonda H-M1, código `0b58ef8`.

Se revisó la integridad: 80 series por rival y 200 partidas sueltas por rival en todas las corridas, sin ciclos de
semilla.

| Prueba | Pares | M − N | Cota inf. 95 % | p | p Holm | Resultado |
|---|---|---|---|---|---|---|
| TM PPO: M > N en series contra el nivel 4 | 240 | +6,25 pts | +1,60 pts | 0,0135 | 0,041 | **se confirma** |
| NM PPO: M no inferior a N (3 heurísticas + nivel 3) | 2400 | +0,92 pts | −0,53 pts | 0,0030 | 0,012 | **se confirma** |
| TM DDQN: M > N en series contra el nivel 4 | 240 | −5,00 pts | −11,11 pts | 0,91 | 0,91 | no se confirma |
| NM DDQN: M no inferior a N (3 heurísticas + nivel 3) | 2400 | −0,92 pts | −3,02 pts | 0,32 | 0,65 | no se confirma |

**Decisión (regla §4.24):**
- **PPO:** TM y NM se confirman, así que **el brazo M es PPO v4**. Checkpoints
  `~/iapsvgc_runs/mem/ppo_M_s{0,1,2}/final.pt`; semilla elegida por `val` el 02-12-2026: **s1** (§5.26).
- **DDQN:** no se confirma ninguna, así que **DDQN se queda en v3** (L4, §5.22).

**Series y partidas, descriptivo** (victorias de M / N):

| Familia | Rival | Series M − N | Partida 1 M / N | Partidas 2–3 M / N |
|---|---|---|---|---|
| PPO | joint | +2,50 pts | 88,8 / 85,0 % | 85,4 / 83,0 % |
| PPO | nivel 3 | −0,42 pts | 76,7 / 74,2 % | 71,6 / 74,6 % |
| PPO | nivel 4 | **+6,25 pts** | 78,8 / 72,9 % | 81,0 / 77,2 % |
| DDQN | joint | −10,00 pts | 59,6 / 60,8 % | 53,7 / 63,9 % |
| DDQN | nivel 3 | −10,83 pts | 48,8 / 56,2 % | 46,1 / 54,9 % |
| DDQN | nivel 4 | −5,00 pts | 50,8 / 57,9 % | 54,7 / 56,6 % |

**Sonda auxiliar (H-M1)** sobre los checkpoints M, 80 series por rival y 3 semillas. Fila clave: «traído, oculto,
primera decisión», es decir, los Pokémon rivales aún no vistos en la primera decisión de la partida.

| Familia | Rival | Partida 1 | Partidas 2–3 | Δ |
|---|---|---|---|---|
| PPO | todos | 62,1 % (base 51,4 %) | 77,8 % (base 51,4 %) | **+15,7 pts** |
| PPO | nivel 4 | 54,3 % | 67,1 % | +12,9 pts |
| DDQN | todos | 62,0 % (base 54,5 %) | 76,5 % (base 54,2 %) | **+14,5 pts** |
| DDQN | nivel 4 | 53,2 % | 67,3 % | +14,0 pts |

«Traído» en todos los bloques y todas las decisiones: PPO 83,8 → 90,1 %, DDQN 85,8 → 90,5 %.

**Hábitos contra el nivel 4** (series, % de las acciones):

| Familia | Brazo | Protect | Cambio voluntario | Setup | Ataque al Protect |
|---|---|---|---|---|---|
| PPO | N | 16,5 % | 4,1 % | 5,0 % | 5,8 % |
| PPO | M | 17,2 % | 2,5 % | 5,0 % | 5,7 % |
| DDQN | N | 17,6 % | 7,3 % | 4,1 % | 6,1 % |
| DDQN | M | 18,4 % | 6,8 % | 4,0 % | 5,7 % |

**Hipótesis de la fase:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-M1 | La red usa la memoria: el acierto auxiliar de «traído» sube en las partidas 2–3 (> 80 %) | **Se cumple en ambas.** «Traído» llega al 90 % en las partidas 2–3, y la fila clave sube +15,7 (PPO) y +14,5 pts (DDQN), cuando en la partida 1 apenas supera la tasa base |
| H-M2 (TM) | +3 a +6 pts | PPO +6,25 (se confirma); DDQN −5,0 |
| H-M3 (NM) | Sin pérdida en partidas sueltas | PPO sí; DDQN no se confirma (−0,92, cota −3,0) |
| H-M4 | La ganancia se concentra en las partidas 2–3 | **No se cumple en PPO.** Contra el nivel 4, M gana +5,9 pts en la partida 1 y +3,8 en las 2–3 |

**Lectura:**
1. **Por primera vez, la red de RL usa la memoria de serie.** Con la tarea auxiliar, la red anticipa en las partidas
   2–3 qué traerá el rival, ~15 pts mejor que en la partida 1. El brazo V de §5.16 (memoria sin tarea auxiliar) no
   lo había logrado.
2. **En PPO, la ganancia en victorias no viene solo de la memoria.** M también gana más en la partida 1, donde la
   memoria está vacía. La tarea auxiliar parece mejorar la representación del rival en general (qué tiene atrás, con
   quién abrió). PPO v4 es mejor, pero no hay que atribuir toda la ganancia a la memoria.
3. **En DDQN, la memoria y la tarea auxiliar empeoran el juego** (−10 pts en series contra joint y contra el nivel 3).
   Aun así, la red predice igual de bien. Es el mismo patrón del brazo V (DDQN −2,8 en §5.16): la Q conjunta de 1 600
   salidas no aprovecha bien las 69 columnas nuevas, y la pérdida auxiliar compite con la de Huber sobre el mismo
   torso.
4. **Los hábitos no cambian; PPO M hasta cambia menos** (2,5 % frente a 4,1 %). Saber qué trae el rival no se convierte
   en cambios voluntarios: la recompensa no los premia. Ese problema sigue abierto para la liga o la recompensa (§4.23).

### 5.24 Resultados de la fase 4 de PPO v4 / DDQN v3 (02-12-2026, código `cab4509`)

Pre-registrada en §4.25. La cola `phase4_queue.sh` corrió del 01-12 a las 09:10 al 02-12 a las 04:05: 15
entrenamientos con rc=0, 0 reinicios, 48 evaluaciones. Informe: `~/iapsvgc_runs/p4/phase4_report.md`.

**1. Revalidación del nivel 4 v3** (600 partidas por fila):

| Rival | PPO v4 gana | DDQN v3 gana | Protect del rival | Cambios del rival |
|---|---|---|---|---|
| nivel 3 | 79,0 % | 58,3 % | 0,8 % | 0,7 % |
| nivel 4 v2 | 78,0 % | 56,2 % | 10,0 % | 4,4 % |
| nivel 4 v3a (menos azar) | 79,7 % | 53,8 % | 8,9 % | 4,3 % |
| nivel 4 v3b (menos azar + lecturas) | 77,5 % | 53,8 % | 9,7 % | 4,9 % |

- Las dos variantes cumplen los hábitos humanos.
- Ninguna es 3 pts más difícil para PPO v4 que el nivel 3: v3a −0,7 y v3b +1,5. **Según la regla, R / C usan el
  nivel 4 v2.**
- Para DDQN v3 sí son más difíciles (−4,5 pts frente al nivel 3).
- H-L4v3 no se cumple. Ni quitar azar ni leer el Protect hace más fuerte al nivel 4 para PPO. El techo parece estar
  en la decisión del baseline (greedy a un turno) y no en el ruido.

**2. Brazo A (PPO): tarea auxiliar sin memoria**, frente a N y M de la fase 3:

| Prueba | Pares | Diferencia | Cota inf. 95 % | p Holm (m = 3) | Resultado |
|---|---|---|---|---|---|
| TA: A > N en series contra el nivel 4 | 240 | +3,75 pts | −1,50 pts | 0,24 | no se confirma |
| TMA: M > A en series contra el nivel 4 | 240 | +2,50 pts | −2,04 pts | 0,24 | no se confirma |
| NA: A no inferior a N en partidas | 2400 | +1,62 pts | +0,18 pts | 0,00058 | **se confirma** |

| Brazo | Series vs joint | Series vs nivel 3 | Series vs nivel 4 | Cambios (nivel 4) | Protect (nivel 4) |
|---|---|---|---|---|---|
| N (ni memoria ni tarea auxiliar) | 87,1 % | 77,9 % | 80,4 % | 4,1 % | 16,5 % |
| A (tarea auxiliar) | 86,2 % | 79,6 % | 84,2 % | 4,2 % | 17,7 % |
| M (memoria + tarea auxiliar = PPO v4) | 89,6 % | 77,5 % | 86,7 % | 2,5 % | 17,2 % |

**Atribución** (descriptiva, porque TA y TMA no se confirman):
- De los +6,25 pts de M sobre N contra el nivel 4 (§5.23), unos +3,75 pts aparecen con la tarea auxiliar sola y +2,5
  pts más con la memoria.
- Las dos partes van en la dirección esperada, pero ninguna sola alcanza la potencia del diseño (~6 pts).
- La tarea auxiliar sola no empeora las partidas sueltas (NA se confirma, +1,6 pts).
- Esto es coherente con H-M4 (§5.23): M gana también en la partida 1, donde la memoria está vacía.
- La versión no cambia: PPO v4 sigue siendo M.

**3. Brazos R / C: recompensa con vida propia** (mezcla con el nivel 4 v2):

| Prueba | Pares | R − C | Cota inf. 95 % | p Holm (m = 4) | Resultado |
|---|---|---|---|---|---|
| TR PPO | 240 | −4,17 pts | −8,79 pts | 1 | no se confirma |
| NR PPO | 2400 | −2,92 pts | −4,33 pts | 1 | no se confirma |
| TR DDQN | 240 | +2,92 pts | −3,24 pts | 0,87 | no se confirma |
| NR DDQN | 2400 | −0,92 pts | −2,98 pts | 0,96 | no se confirma |

| Familia | Brazo | Protect (nivel 4) | Cambio voluntario (nivel 4) | Setup (nivel 4) |
|---|---|---|---|---|
| PPO | C | 16,1 % | 3,6 % | 4,3 % |
| PPO | R | 15,5 % | 2,9 % | 6,1 % |
| DDQN | C | 18,8 % | 6,7 % | 4,1 % |
| DDQN | R | 18,8 % | 6,6 % | 4,4 % |

**Decisión:** no se confirma en ninguna familia. **PPO v4 sigue siendo M (§5.23) y DDQN v3 sigue siendo L4 (§5.22).**

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-L4v3 | Alguna variante v3 cumple la regla | No (v3a −0,7, v3b +1,5 frente al nivel 3) |
| H-A1 (TA) | +2 a +5 pts | +3,75, dentro de lo esperado, pero no se confirma (potencia) |
| H-A2 (TMA) | +0 a +3, probablemente no se confirma | +2,5, no se confirma |
| H-R1 (TR) | +0 a +3 pts | PPO −4,2; DDQN +2,9; no se confirma |
| H-R2 (NR) | Sin pérdida | **PPO pierde** (−2,9 pts, cota −4,3); DDQN no se confirma |
| H-R3 | Más cambios y menos Protect | **No:** cambios PPO 2,9 frente a 3,6 % y DDQN igual; Protect −0,6 / 0 pts. PPO R hace más setup (+1,8 pts) |

**Lectura:**
1. **La recompensa con vida propia no enseña a cambiar.** Castigar los PS perdidos no vuelve más valioso el cambio:
   PPO responde con más setup y algo menos de Protect, y pierde en partidas sueltas. Queda cerrada la vía de la
   recompensa simétrica. Para el cambio voluntario queda la liga, o un rival que castigue explícitamente al que nunca
   cambia.
2. **El nivel 4 no se puede endurecer con parámetros.** Tres versiones (v2, v3a, v3b) rinden lo mismo para PPO. Un
   rival más difícil necesitaría más búsqueda (p. ej. G como rival de entrenamiento), no más lecturas.
3. **La ganancia de PPO v4 se reparte entre la tarea auxiliar y la memoria.** La tarea auxiliar sola es segura (NA)
   y aporta más de la mitad del efecto, descriptivamente.

### 5.25 Resultados del baseline 5 (BC): fases A y B (02-12-2026, código `c299cf2` / `8b8b4a9`)

Pre-registro: §4.26. Corrida completa en el servidor: descarga → auditoría → conversión → entrenamiento → vista
previa → copias por arquetipo → fase B.

**Datos (conversión).**

| Dato | Valor |
|---|---|
| Partidas BO3 | 9 913 (206 de menos de 3 turnos, excluidas) |
| Perspectivas | 18 590 |
| Decisiones | 175 721 (32 516 son cambios forzados) |
| Jugadores (entrenamiento / validación / prueba) | 700 / 74 / 81 |
| Legalidad de las etiquetas | 99,9 % en cada slot |
| Calculadora de daño | Real en el 100 % de las observaciones |
| Equipos humanos legales | 1 774 (tailwind 588, clima 369, terreno 356, trick room 292, sin plan 169) |

**Fase A, fuera de línea** (prueba = jugadores no vistos):

| Variante | NLL val | NLL prueba | Top-1 | Top-3 |
|---|---|---|---|---|
| **cero_todo (elegida)** | **1,352** | 1,322 | 48,8 % | 81,9 % |
| v4_todo | 1,426 | 1,384 | 47,4 % | 79,9 % |
| cero_alto | 1,414 | 1,389 | 46,3 % | 79,7 % |
| v4_alto | 1,509 | 1,465 | 44,2 % | 76,5 % |
| PPO v4 (referencia) | — | 3,074 | 32,7 % | 61,9 % |

Criterios de aceptación de la fase A:
1. **Mejor que el azar:** 48,8 % ≥ 2 × 22,6 % = 45,2 %. ✅
2. **Imita mejor que PPO v4:** NLL 1,322 frente a 3,074. ✅
3. **Ningún arquetipo roto:** top-1 de 44,2 a 50,8 % en todas las clases, umbral 39,1 %. ✅ No se afinó ninguna copia.

En los cambios forzados acierta el 84 %; en las decisiones de turno, el 43,6 % (azar 15,2 %).

**Vista previa** (descriptivo): la elegida es la entrenada desde cero.
- Top-1 de formación: 5,6 %, frente a 1,4 % por azar y 1,1 % de la vista previa de PPO v4.
- Top-1 del par de abridores: 11,3 %, frente a 5,3 % de PPO v4.
- Es débil, pero imita mejor que la de PPO v4.

**Fase B, en vivo** (`eval`, nivel 4 v2, BC con τ = 1). Integridad: 15 789 decisiones del BC y 0 excepciones.

| Criterio | Resultado |
|---|---|
| 4. Hábitos (Protect 6–14 %, cambios 3–9 %) | ❌ Frente a PPO v4: Protect 14,5 %, cambios 10,7 %. Frente a DDQN v3: 12,9 % y 11,2 %. Como referencia, el nivel 4 hace 10,8 % y 4,3 %, y las personas en la web ~9 % y ~6,5 % |
| 5. Activa su plan al menos como el nivel 4 | ❌ Clima 71,4 % frente a 100 %; trick room 28,6 % frente a 55,7 %; tailwind 26,4 % frente a 44,3 % |
| 6. H-BC1: PPO v4 gana menos contra el BC | ❌ **Al revés:** PPO v4 gana **más** contra el BC. Clima 87,3 % frente a 73,9 % contra el nivel 4 (−13,4 pts); trick room 90,0 % frente a 77,6 % (−12,4 pts); tailwind 82,1 % frente a 76,9 % (descriptivo). En series BO3 contra el BC gana el 95 % |

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-BC0 (criterios 1–3) | ~80 % | Se cumple |
| H-BC-arranque (v4 gana a cero) | ~60 % | **No:** arrancar desde PPO v4 empeora la NLL (+0,07 a +0,10) |
| H-BC-rating (alto no gana a todo) | ~65 % | Se cumple: la mitad de los datos pesa más que la calidad extra |
| H-BC1 (≥ 8 pts menos contra el BC) | ~50 % | **No**, y con el signo contrario |

**Conclusión: el BC pasa la fase A y no pasa la fase B.** Por la regla de §4.26 **no entra** en la mezcla de
entrenamiento ni como rival de la métrica secundaria.

**Lectura** (exploratoria):
1. **Imitar decisiones sueltas no es jugar como una persona.** El BC acierta la jugada humana la mitad de las veces,
   pero al muestrear a τ = 1 elige con frecuencia jugadas poco probables. Eso le cuesta fuerza, cambios de más
   (10,7 %) y planes sin ejecutar.
2. **El plan empieza en la vista previa.** Con un 5,6 % de acierto de formación, el BC a menudo no abre con quien
   activa el clima o el trick room. Eso explica que active trick room en el 28,6 % de las partidas, frente al 55,7 %
   del nivel 4.
3. **La brecha de PPO contra personas no la reproduce un imitador de este tamaño.** Para el problema de arquetipos
   sigue abierta la vía de un rival con búsqueda (§5.24, lectura 2).

Posibles siguientes pasos, cada uno con su propia decisión y pre-registro: muestrear el BC a menor temperatura
(τ ≈ 0,3–0,5); una vista previa con más datos o por reglas del plan; o el BC como prior de política de un rival
con búsqueda.

### 5.26 Elección de semilla de PPO v4 / DDQN v3 por `val` (02-12-2026, código `8b8b4a9`)

Mismo criterio que PPO v2 y v3: media de las 3 heurísticas en `val`, 200 partidas por rival, con desempate por el
nivel 3. El nivel 4 es descriptivo.

| Familia | Semilla | 3 heurísticas | Nivel 3 | Random | Nivel 4 | Elegida |
|---|---|---|---|---|---|---|
| PPO v4 | s0 | 87,3 % | 80,5 % | 99,5 % | 73,0 % | |
| PPO v4 | s1 | 94,0 % | 80,0 % | 99,0 % | 76,0 % | **sí** |
| PPO v4 | s2 | 84,7 % | 81,0 % | 100,0 % | 77,5 % | |
| DDQN v3 | s0 | 64,5 % | 54,5 % | 97,0 % | 54,5 % | |
| DDQN v3 | s1 | 60,0 % | 55,5 % | 96,0 % | 55,0 % | |
| DDQN v3 | s2 | 68,3 % | 56,5 % | 98,5 % | 54,5 % | **sí** |

**PPO v4 = `mem/ppo_M_s1`; DDQN v3 = `l4/ddqn_L4_s2`.** La publicación (congelar la versión y llevarla a la web)
queda a decisión del usuario.

### 5.68 F con entradas nuevas (§4.69): no mejora; parada tras 2 semillas (R-OB1 ❌); sigue F' (31-12-2026, código `cfa954d`)

Cola `f_entradas_queue.sh` en `_v27`, del 30-12 a las 09:23 al 31-12 a las 08:00 (`FBC_DONE ok`). Controles de las semillas 0 y 1 copiados de §4.68 (misma
receta); las partidas de evaluación son nuevas. Regla de parada: §4.74.

**Revisión tras 2 semillas** (N2a `eval_md`, rivales BC y H 2.3, 1 920 partidas por brazo)

| Brazo | Control | Entradas nuevas | Diferencia [IC 95 %] | Semilla 0 | Semilla 1 | ¿Sigue? (diferencia > 0) |
|---|---|---|---|---|---|---|
| `tac` | 70,9 % | 70,3 % | −0,6 [−3,0, +1,8] | +1,2 | −2,4 | ❌ |

**Decisión.** No se entrena la tercera semilla y las entradas nuevas no se adoptan. R-OB2 no se midió. Sigue F' con la mezcla `bcmd`, que hereda §4.71.
Como no se adopta, no se mide qué parte del bloque usa la red.

**Desglose** (descriptivo)

| Corte | Control | Entradas nuevas |
|---|---|---|
| Contra el BC | 77,0 % | 76,2 % |
| Contra H 2.3 | 64,8 % | 64,4 % |
| Rival de clima | 71,4 % | 67,7 % |
| Rival de Tailwind | 70,0 % | 71,6 % |
| Rival de Trick Room | 71,2 % | 71,7 % |
| Cambios voluntarios por partida | 0,41 | 0,36 |
| Protect por partida | 1,33 | 1,44 |

En `val`, al terminar: semilla 0, 0,637 → 0,640; semilla 1, 0,633 → 0,599 (clima 80,0 → 73,5 %).

**Lectura.**
- No hay indicio de mejora ni prueba de retroceso. Las dos semillas van en sentido contrario, como en §5.67.
- Tener a la vista el valor de cambiar no hizo que F cambiara más. Encaja con lo previsto en §4.69: el problema parece de hábito, no de información.
- El resultado en clima es el más bajo, pero es un corte de 640 partidas elegido después de mirar; no se toma como efecto.
- **Van cuatro intentos seguidos sin mejorar a F'** partiendo de él con +1M de pasos: BC al 50 % (§5.63), ancla humana (§5.64), autojuego
  (§5.67) y entradas nuevas (§5.68). Las cuatro diferencias en N2a `eval_md` están entre −0,9 y −0,3. Es compatible con que F' esté cerca de lo que rinde
  esta receta, o con que 1M de pasos sea poco para aprovechar el cambio; estas pruebas no distinguen entre las dos.
- No se midió contra personas.

**Validez.** 0 equipos rechazados por Showdown; reinicios de entornos: 3 y 5. El control y las semillas son los de §5.67, así que los dos resultados no son independientes.
El mismo control dio 70,1 % allí y 70,9 % aquí con otras partidas.

### 5.67 F con autojuego y rivales mixtos (§4.68): no mejora; parada tras 2 semillas (R-FL1 ❌); sigue F' (30-12-2026, código `cfa954d`)

Cola `f_liga_queue.sh` en `_v27`, del 28-12 a las 20:28 al 30-12 a las 09:22 (`FBC_DONE ok`). Regla de parada: §4.74.

**Revisión tras 2 semillas** (N2a `eval_md`, rivales BC y H 2.3, 1 920 partidas por brazo)

| Brazo | Control | Autojuego | Diferencia [IC 95 %] | Semilla 0 | Semilla 1 | ¿Sigue? (diferencia > 0) |
|---|---|---|---|---|---|---|
| `liga` | 70,1 % | 69,8 % | −0,3 [−2,8, +2,3] | +2,1 | −2,6 | ❌ |

**Decisión.** No se entrena la tercera semilla y el autojuego no se adopta. R-FL2 no se midió. Sigue F' con la mezcla `bcmd`, que hereda §4.69.

**Desglose** (descriptivo)

| Corte | Control | Autojuego |
|---|---|---|
| Contra el BC | 74,8 % | 75,7 % |
| Contra H 2.3 | 65,3 % | 63,9 % |
| Rival de clima | 67,0 % | 66,9 % |
| Rival de Tailwind | 71,2 % | 71,1 % |
| Rival de Trick Room | 71,9 % | 71,4 % |
| Cambios voluntarios por partida | 0,39 | 0,23 |
| Protect por partida | 1,41 | 1,18 |

Al terminar cada entrenamiento, en `val`, el puntaje fue menor con autojuego en las dos semillas: 0,637 → 0,578 y 0,633 → 0,590.

**Lectura.**
- No hay indicio de mejora, pero tampoco prueba de que empeore: el IC admite de −2,8 a +2,3 puntos y las dos semillas van en sentido contrario.
- F con autojuego cambia menos de Pokémon y usa menos Protect. Es el riesgo previsto en la FODA: jugar contra sí mismo puede reforzar el
  hábito de no cambiar, que en el ladder es una de sus debilidades.
- Solo se probó una dosis (40 % de copias anteriores) y 1M de pasos. No dice nada de un autojuego más largo ni de otras cuotas.
- No se midió contra personas.

**Validez.** 0 equipos rechazados por Showdown en los cuatro entrenamientos; reinicios de entornos: 6 y 10 en los controles, 6 y 3 con autojuego. Una de
las 12 pruebas (`s0`, control, Trick Room) no dejó resultado la primera vez y se repitió entera.

### 5.66 Un BC por arquetipo (§4.72, parte A): ninguna copia se adopta; sigue el BC global (28-12-2026, código `c39bdb5`)

Cola `bc_class_queue.sh` en `_v23`, el 28-12 hasta las 06:48 (`BCCLS_DONE ok`). Global = combate de `base_v7.env` (§5.65).

**R-CA1: imitación en decisiones de su clase, jugadores no vistos** (NLL: menos es mejor)

| Clase | Decisiones de entrenamiento | Jugadores de prueba | Global | Copia | Diferencia [IC 95 %] | p Holm | R-CA1 |
|---|---|---|---|---|---|---|---|
| Clima | 13 325 | 14 | 1,369 | 1,373 | +0,005 [−0,007, +0,013] | 1,00 | ❌ |
| Sin plan | 13 611 | 28 | 1,299 | 1,304 | +0,005 [−0,006, +0,018] | 1,00 | ❌ |
| Tailwind | 124 989 | 44 | 1,406 | 1,391 | −0,014 [−0,025, −0,011] | 0,001 | ✅ |
| Terreno | 13 349 | 24 | 1,411 | 1,410 | −0,002 [−0,008, +0,005] | 1,00 | ❌ |
| Trick Room | 7 428 | 15 | 1,374 | 1,382 | +0,008 [−0,003, +0,016] | 1,00 | ❌ |

**R-CA2: juego, solo Tailwind** (400 partidas pareadas)

| F' contra el global | F' contra la copia | Diferencia [IC 95 %] | R-CA2 (≤ 0) |
|---|---|---|---|
| 78,2 % | 82,8 % | +4,5 [−0,8, +9,8] | ❌ |

**Decisión.** Sigue el BC global en las 5 clases. La parte B (entrenar a F con las copias) no se puede correr: exige al menos una copia adoptada.

**Lectura.**
- Solo mejora la imitación la clase con muchos datos: Tailwind tiene unas 9 a 17 veces más decisiones que las demás. En clima y Trick Room
  hay pocos datos y 14 y 15 jugadores de prueba, así que no se descarta que la idea sirva con más partidas.
- En Tailwind la copia imita mejor, pero no juega mejor: F' le ganó 4,5 puntos más. La diferencia no está demostrada (el IC incluye 0).

### 5.65 BC reajustado y pool v6 (§4.70): entra el combate nuevo (R-AC1 ✅, R-AC3 ✅), la vista previa no (R-AC2 ❌) (28-12-2026, código `9441975`)

Cola `bc_refresh_queue.sh` en `_v22`, del 28-12 06:00 al 06:35 (`BCREF_DONE ok`). La foto tiene 18 144 partidas M-D (la anterior, 7 599) y
da 224 126 muestras. Se esperaban pocas partidas nuevas y llegaron más del doble.

**Imitación en jugadores no vistos** (NLL: menos es mejor)

| Pieza | Jugadores | Vigente | Nueva | Diferencia [IC 95 %] | Cota superior (regla: < +0,01) | Regla |
|---|---|---|---|---|---|---|
| Combate | 83 | 1,395 | 1,382 | −0,013 [−0,014, −0,005] | −0,006 | R-AC1 ✅; mejora demostrada, p Holm = 0,0016 |
| Vista previa | 82 | 4,386 | 4,509 | +0,123 [−0,038, +0,192] | +0,176 | R-AC2 ❌ |

**Juego: victorias de F' contra cada BC** (200 partidas pareadas por clase, `eval_md` del pool v6)

| Clase | Contra el vigente | Contra el nuevo |
|---|---|---|
| Clima | 78,0 % | 79,0 % |
| Sin plan | 83,0 % | 74,5 % |
| Tailwind | 81,0 % | 80,5 % |
| Terreno | 81,5 % | 77,0 % |
| Trick Room | 77,0 % | 78,0 % |
| **Total (1 000 pares)** | **80,1 %** | **77,8 %** |

Diferencia: −2,3 puntos [−5,5, +0,9]. F' no le gana más al nuevo: R-AC3 ✅. No se demuestra que el BC nuevo juegue mejor.

**Pool v6:** más diverso que el v5, así que pasó el control.

| Medida (equipos M-D) | v5 | v6 |
|---|---|---|
| Equipos | 1 164 | 1 998 |
| Combinaciones de 6 Pokémon | 971 | 1 860 |
| Especies / especies efectivas | 157 / 32,0 | 229 / 41,1 |
| Casi iguales por equipo: media / p90 / máximo | 4,49 / 12 / 41 | 0,9 / 2 / 10 |
| Pokémon más usado (Rillaboom) | 51,7 % | 44,8 % |

Cuotas del v6: Tailwind 35,0 % (en el tope), Trick Room 17,6 %, terreno 16,8 %, sin plan 16,1 % y clima 14,6 %.

**Decisión.** `base_v7.env` = combate nuevo (`bc_ref/final_m3/bc.pt`), vista previa vigente (`bc_pretrain/pv_md_s1`) y pool v6. Lo usan
§4.72, §4.68, §4.69 y §4.71.

**Lectura.** Con más partidas mejora la imitación del combate, sobre todo en Trick Room (−0,023) y Tailwind (−0,014); en clima y terreno
casi no cambia. La vista previa nueva empeora en las 3 semillas; la causa no se investigó.

**Incidencia.** Desde las 06:16 corrió a la vez una prueba suelta de §4.63, con otros puertos y otra caché. No comparten datos.

### 5.64 F con el imitador humano como ancla (§4.63): no mejora (R-FA1 ❌, R-FA2 ❌); sigue F' (28-12-2026, código `65aec6b`)

Cola `f_ancla_queue.sh` en `_v21`, del 26-12 al 28-12 07:16 (`FBC_DONE ok`): 3 entrenamientos de unas 8 h con peso 0,02 y 54 pruebas. Los
tres controles son los de §4.61 (desviación declarada en §4.63).

| Medida (partidas pareadas) | Pares | Sin ancla | Con ancla | Diferencia [IC 95 %] |
|---|---|---|---|---|
| N2a `eval_md` (principal) | 2 880 | 70,7 % | 70,2 % | −0,4 [−2,4, +1,4] |
| N2a `eval` | 2 880 | 73,8 % | 73,5 % | −0,2 [−2,2, +1,6] |
| N2b (heurísticas) | 2 880 | 81,6 % | 82,4 % | +0,8 [−0,9, +2,4] |
| Terreno y sin plan, `eval_md` (descriptivo) | 960 | 66,9 % | 69,2 % | +2,3 [−1,2, +5,5] |

| Regla | Indicador | Resultado |
|---|---|---|
| R-FA1 (mejora) | p = 0,68; por semilla +2,3, −1,4 y −2,2 | ❌ |
| R-FA2 (sin retroceso) | Cota inferior: N2b −0,6 (cumple), N2a `eval` −1,8 (no cumple > −1,5) | ❌ |

| Por clase y rival (descriptivo) | Sin ancla | Con ancla | Diferencia [IC 95 %] |
|---|---|---|---|
| Clima, `eval_md` | 67,7 % | 65,8 % | −1,9 [−5,2, +1,7] |
| Trick Room, `eval_md` | 72,3 % | 73,5 % | +1,2 [−2,0, +4,5] |
| Tailwind, `eval_md` | 72,0 % | 71,4 % | −0,6 [−4,1, +2,8] |
| Clima, `eval` | 68,6 % | 70,2 % | +1,6 [−1,7, +4,9] |
| Trick Room, `eval` | 77,0 % | 78,4 % | +1,5 [−1,7, +4,7] |
| Tailwind, `eval` | 75,7 % | 72,0 % | −3,8 [−7,2, −0,4] |
| Solo H, `eval_md` | 66,9 % | 66,4 % | −0,5 [−3,4, +2,3] |
| Solo H, `eval` | 70,0 % | 71,5 % | +1,5 [−1,2, +4,2] |

**Decisión.** No se adopta. `f_next.env` deja el mismo F' (`mega_fix/mega/final.pt`) y la mezcla `bcmd`. §4.68 corre sin ancla en los dos
brazos.

**Lectura.**
- **Sin mejora detectable:** una mejora de más de 1,4 puntos en la medida principal es poco compatible con los datos. Tampoco se demuestra
  que el ancla empeore a F.
- **Tailwind en `eval`** es el único intervalo por clase que excluye 0, pero son 8 comparaciones sin corregir y en `eval_md` no se repite.
- **Cambios voluntarios por partida:** 0,34 sin ancla y 0,43 con ella (descriptivo, sin prueba). Sigue lejos del 0,95 de los rivales del ladder.
- **Alcance:** se probó un peso (0,02) que baja hasta 0 durante +1M pasos. No dice nada de un ancla constante o más fuerte. Los pilotos de
  0,05 y 0,1 tuvieron peor validación, con una sola semilla. Tampoco mide el juego contra personas.
- §4.61 y §4.63 comparten controles: no son dos pruebas independientes.

### 5.63 F con el BC al 50 % (§4.61): no mejora frente al 25 % (R-FB1 ❌, R-FB2 ❌); sigue F' con el mosaico `bcmd` (26-12-2026, código `9c5b0c6`)

Cola `f_bc_queue.sh` en `_v20`, del 24-12 06:34 al 26-12 16:15 (`FBC_DONE ok`): 50 h de entrenamiento y 7,3 h de evaluación (54 pruebas).

| Medida (partidas pareadas) | Pares | BC 25 % | BC 50 % | Diferencia [IC 95 %] |
|---|---|---|---|---|
| N2a `eval_md` (principal) | 2 880 | 68,7 % | 67,8 % | −0,9 [−3,0, +1,0] |
| N2a `eval` | 2 880 | 72,3 % | 71,2 % | −1,1 [−3,0, +0,9] |
| N2b (heurísticas) | 2 880 | 81,8 % | 81,9 % | +0,1 [−1,5, +1,7] |
| Terreno y sin plan, `eval_md` (descriptivo) | 960 | 68,9 % | 68,5 % | −0,3 [−3,5, +2,9] |

| Regla | Indicador | Resultado |
|---|---|---|
| R-FB1 (mejora) | p = 0,82; por semilla −1,4, −2,2 y +0,8 | ❌ |
| R-FB2 (sin retroceso) | Cota inferior: N2b −1,2 (cumple), N2a `eval` −2,7 (no cumple > −1,5) | ❌ |

| Por rival y clase (descriptivo) | BC 25 % | BC 50 % | Diferencia |
|---|---|---|---|
| BC con regla `htr_md`, `eval_md` | 72,8 % | 73,4 % | +0,6 |
| BC con regla `htr_md`, `eval` | 78,3 % | 74,0 % | −4,3 |
| Solo H, `eval_md` | 64,6 % | 62,2 % | −2,4 [−5,1, +0,6] |
| Solo H, `eval` | 66,2 % | 68,4 % | +2,2 [−0,4, +5,1] |
| Trick Room, `eval_md` | 73,6 % | 71,5 % | −2,2 [−5,4, +1,1] |
| Clima, `eval_md` | 66,0 % | 66,0 % | 0,0 [−3,4, +3,6] |
| Tailwind, `eval_md` | 66,5 % | 65,9 % | −0,5 [−4,0, +3,0] |

**Decisión.** No se adopta `humano`. `f_next.env` deja el mismo F' (`mega_fix/mega/final.pt`) y `bcmd`, que hereda §4.63.

**Lectura.**
- **Sin mejora detectable.** El intervalo de la medida principal va de −3,0 a +1,0: no se demuestra que el 50 % sea peor, pero una mejora
  de más de 1 punto es poco compatible con los datos.
- **Tampoco ayuda contra el propio BC**, el rival al que más favorecería el cambio. La diferencia de §4.61 contra ese rival cambia de
  signo entre `eval_md` y `eval`, igual que contra H, así que no hay un patrón por rival.
- **Alcance:** se compara 25 % con 50 % durante +1M pasos desde F'. No dice nada de quitar el BC, de otras proporciones ni de
  entrenamientos más largos. Tampoco mide el juego contra personas.

**Observaciones añadidas al ver los datos (no cuentan como validación).**

| Medida | BC 25 % | BC 50 % |
|---|---|---|
| Cambios voluntarios por partida (9 600 partidas por brazo) | 0,33 | 0,26 |
| Por semilla | 0,27, 0,46, 0,27 | 0,23, 0,28, 0,28 |
| Reinicios de entornos trabados por entrenamiento | 3, 4, 5 | 5, 21, 14 |

- **Cambiar de Pokémon:** más BC no aumentó los cambios; la diferencia viene casi toda de la semilla 1. El hábito de no cambiar
  (0,11 por partida en el ladder, §5.61) no se corrigió con más partidas contra el BC.
- **Partidas trabadas:** hubo más en los tres entrenamientos con BC al 50 %. Se recuperaron solas y todos dieron 1M pasos. La causa no se
  conoce y queda pendiente.

### 5.62 BC fijo con la rama nueva (§4.67): el contexto imita mejor la vista previa (R-RC2 ✅), pero desplegado pierde más; no cambia el BC (24-12-2026, código `6ea62f3`)

Cola `bc_branch_queue.sh` en `_v19`, de 05:59 a 06:25 (26 min). Pruebas y ensayo ok; `BCRAMA_DONE ok`. Exploratoria.

| Comparación | Filas | NLL antes | NLL después | Diferencia [IC 95 %] | Regla |
|---|---|---|---|---|---|
| Combate `tm8` − `base` | todas (16 264; 73 jugadores) | 1,345 | 1,345 | 0,000 | R-RC1 ❌, R-RC3 ❌ |
| Vista previa `pv_ctx` − `pv_base` | todas (1 189; 71 jugadores) | 4,350 | 4,180 | −0,171 [−0,282, −0,096] | R-RC2 ✅ (p Holm 0,0002) |
| Vista previa | partidas 2 y 3 (637; 59 jugadores) | 4,345 | 4,024 | −0,322 [−0,494, −0,184] | descriptivo |

| Fuerza: series BO3 que gana F' (menos = BC más fuerte) | Pares | Antes | Después | Diferencia [IC 95 %] |
|---|---|---|---|---|
| `pv_ctx` en modo `bc` − regla `arq` | 600 | 84,5 % | 89,5 % | **+5,0 [+1,5, +8,7]** |

| Partidas que gana F' (descriptivo) | Partida 1 | Partida 2 | Partida 3 |
|---|---|---|---|
| Regla `arq` | 79,5 % | 79,7 % | 67,1 % |
| `pv_ctx` | 81,7 % | 81,5 % | 77,8 % |

**Decisión.** Combate `base` y vista previa `arq`: sigue `base_v6.env`. No se escribe `base_v7.env`.

**Lectura.**
- **Combate:** con las 3 tasas y las 3 semillas ganó la época 0. La rama no mejoró la validación en ningún momento, tampoco sin
  historia. Con estos datos y esta arquitectura, la memoria de turnos no aporta.
- **Vista previa:** saber qué trajo cada lado y el marcador sí ayuda a predecir qué trae una persona, y la mejora está en las
  partidas 2 y 3, como se esperaba. Esto confirma que la causa de §5.60 era la receta.
- **Imitar mejor no es jugar mejor.** Desplegada, esa vista previa pierde más series que la regla. La comparación mezcla dos
  cambios, imitar en vez de usar la regla y añadir el contexto, así que no se puede atribuir la pérdida al contexto.
- La tasa elegida (3e-3) es la mayor de las probadas; una mayor podría imitar todavía mejor.
- Uso posible, sin probar: como **predictor** de lo que traerá el rival en las partidas 2 y 3, no como forma de elegir.

### 5.61 Ladder Reg M-D BO3 contra rivales reales (§4.58, parte B): los cuatro agentes ganan alrededor de 1 de cada 4 series (24-12-2026)

F', I', J' y K' jugaron 50 series cada uno en rondas de 5, del 23-12 13:35 al 24-12 06:13 (`LADDER_DONE`). Resultado
**descriptivo**: rivales no controlados. Informe: `scripts/online/ladder_report.py`.

| Agente | Series ganadas [IC 95 % de Wilson] | Partida 1 | Partida 2 | Partida 3 |
|---|---|---|---|---|
| F' | 15/48 = 31.2 % [19.9, 45.3] | 25 % (48) | 40 % (48) | 47 % (17) |
| I' | 10/47 = 21.3 % [12.0, 34.9] | 19 % (47) | 23 % (47) | 50 % (12) |
| J' | 9/47 = 19.1 % [10.4, 32.5] | 30 % (47) | 21 % (47) | 20 % (10) |
| K' | 11/46 = 23.9 % [13.9, 37.9] | 26 % (46) | 24 % (46) | 47 % (15) |
| Total | 45/188 = 23.9 % [18.4, 30.5] | 25 % (188) | 27 % (188) | 43 % (54) |

| Agente | Rating final | Rating máximo | Rating mediano del rival | Series jugadas | Sin decidir | Contra propia | Excluidas | Cierre forzado | Decisiones | Excepciones | Rivales distintos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F' | 1089 | 1163 | — | 50 | 2 | 0 | 0 | 1 | 2727 | 0 | 21 |
| I' | 1030 | 1160 | 1043 | 50 | 3 | 0 | 3 | 0 | 2711 | 0 | 25 |
| J' | 1000 | 1146 | — | 50 | 3 | 0 | 0 | 2 | 2386 | 0 | 24 |
| K' | 1013 | 1181 | 1000 | 50 | 4 | 0 | 0 | 2 | 2781 | 0 | 25 |

| Clase del equipo propio | Series ganadas [IC 95 %] | Partida 1 | Partida 2 | Partida 3 |
|---|---|---|---|---|
| clima | 8/44 = 18.2 % [9.5, 32.0] | 23 % (44) | 20 % (44) | 40 % (15) |
| sin plan | 7/23 = 30.4 % [15.6, 50.9] | 26 % (23) | 30 % (23) | 60 % (5) |
| tailwind | 16/57 = 28.1 % [18.1, 40.8] | 26 % (57) | 28 % (57) | 54 % (13) |
| terreno | 6/22 = 27.3 % [13.2, 48.2] | 36 % (22) | 41 % (22) | 22 % (9) |
| trick_room | 8/42 = 19.0 % [10.0, 33.3] | 19 % (42) | 24 % (42) | 42 % (12) |

| Clase del equipo rival | Series ganadas [IC 95 %] | Partida 1 | Partida 2 | Partida 3 |
|---|---|---|---|---|
| clima | 4/10 = 40.0 % [16.8, 68.7] | 40 % (10) | 40 % (10) | 50 % (4) |
| sin plan | 7/23 = 30.4 % [15.6, 50.9] | 30 % (23) | 35 % (23) | 43 % (7) |
| tailwind | 24/121 = 19.8 % [13.7, 27.8] | 19 % (121) | 22 % (121) | 47 % (30) |
| terreno | 3/11 = 27.3 % [9.7, 56.6] | 27 % (11) | 36 % (11) | 40 % (5) |
| trick_room | 7/23 = 30.4 % [15.6, 50.9] | 43 % (23) | 35 % (23) | 25 % (8) |

- Marcadores: 2-1: 23, 2-0: 22, 1-2: 31, 0-2: 112.
- Turnos medianos: ganadas 6, perdidas 7.
- Partidas de 3 turnos o menos: ganadas 13, perdidas 5.
- Rivales distintos en total: 53; con 3 series o más: 12 (143 series).

**Concentración de rivales.** Solo hubo 53 rivales, y 3 de ellos jugaron 80 de las 188 series decididas. Las series contra el
mismo rival no son independientes:

| Corte | Series ganadas |
|---|---|
| Total, IC 95 % con remuestreo por rival | 23,9 % [19,5, 29,5] |
| Los 3 rivales más repetidos (los 3 casi siempre con tailwind) | 18/80 = 22,5 % |
| Los otros 50 | 27/108 = 25,0 % |
| Rivales con 1 o 2 series | 14/45 = 31,1 % |

**Lectura.**
- **Los agentes son débiles frente al ladder**, también al quitar a los rivales más repetidos. El rating empieza en 1000, que es
  el piso, y los cuatro terminaron entre 1000 y 1089. El máximo fue 1181.
- Entre agentes no hay diferencia clara: todos los intervalos se cruzan. F' tiene la cifra más alta (31,2 %).
- **La victoria interna no se traslada.** Estos agentes ganan ≈ 70 % al BC (§5.54) y aquí ≈ 24 % de las series: el BC es un rival
  mucho más débil que las personas de este ladder.
- Ganan la partida 1 el 25 % de las veces, la 2 el 27 % y la 3 el 43 %. La 3 solo existe cuando ya ganaron una de las dos
  primeras, así que ese 43 % no demuestra adaptación.
- 112 de 143 derrotas fueron 0-2. No hubo excepciones de decisión ni errores de memoria: no es una falla del programa.
- Las clases más flojas del equipo propio son clima (18,2 %) y trick room (19,0 %), sin separación estadística. Tailwind rival es
  el 64 % de las series.

**Límites.**
- 12 series sin decidir quedan fuera de los porcentajes; en 7 el agente iba ganando, en 2 iba perdiendo y en 3 iban iguales cuando se cortó.
- 3 series de I' se excluyeron y se repitieron (enmienda C).
- No se sabe si los rivales eran personas. Los dos más repetidos jugaron 33 y 31 series a lo largo de unas 15 horas; puede haber
  programas entre ellos.
- El rating del rival casi nunca quedó registrado.

**Análisis de las derrotas** (posterior, descriptivo): `ladder_analisis_derrotas.md`. Hábitos y vista previa: `ladder_examen_y_vista_previa.md`. Lo más claro: los agentes hacen 0,11 cambios
voluntarios por partida y sus rivales 0,95.

### 5.60 BC avanzado (§4.62): ni la memoria de turnos ni el contexto de la serie mejoran con esta receta (R-AV1 ❌, R-AV2 ❌, R-AV3 ❌) (24-12-2026, código `8654126`)

Cola `bc_adv_queue.sh` en `_v18`, de 00:04 a 00:34 (30 min). Pruebas y ensayo previo ok; `BCADV_DONE ok`.

| Pieza | Filas | Decisiones | Jugadores | NLL control | NLL brazo | Diferencia [IC 95 %] | Regla |
|---|---|---|---|---|---|---|---|
| Combate (`tmem` − `cont`) | todas | 16 264 | 73 | 1,348 | 1,349 | +0,000 [−0,001, +0,002] | R-AV1 ❌ |
| Combate | turno 2 en adelante | 13 834 | 73 | 1,325 | 1,325 | −0,000 [−0,002, +0,002] | descriptivo |
| Vista previa (`pv_ctx` − `pv_cont`) | todas | 1 189 | 71 | 4,355 | 4,355 | +0,000 [−0,000, +0,000] | R-AV2 ❌ |
| Vista previa | partidas 2 y 3 | 637 | 59 | 4,353 | 4,353 | +0,000 [−0,000, +0,001] | descriptivo |

| Fuerza: series BO3 que gana F' (menos = BC más fuerte), 600 pares | Antes | Después | Diferencia [IC 95 %] |
|---|---|---|---|
| `tmem` − `cont` | 84,0 % | 82,8 % | −1,2 [−4,5, +2,3] |
| Vista previa con contexto − regla `arq` (R-AV3 ❌) | 84,0 % | 86,8 % | +2,8 [−1,0, +6,7] |

**Decisión.** No se adopta ninguna de las dos ramas; la vista previa desplegada sigue con la regla `arq`. El BC de trabajo es
el de **`base_v6.env`** (§5.59). `base_v7.env` guarda el control `cont` s1 y no aporta: su receta da una NLL igual o algo
mayor que la de §5.59 (combate 1,348 frente a 1,346; vista previa 4,355 frente a 4,348; descriptivo).

**Revisión posterior (no prerregistrada).** Una diferencia tan exacta podía ser un error, así que se revisaron los pesos:
- Las ramas nuevas sí recibieron gradiente. Pero sus capas de salida, que empiezan en 0, quedaron con pesos de ≈ 0,001: la
  red ampliada calcula casi lo mismo que la original.
- Causa probable: se ajusta toda la red desde un modelo que ya convergió. La NLL de validación empeora desde la época 1 o 2 y
  la parada temprana se queda con un punto en el que la rama casi no aprendió.
- Por eso el resultado dice que **esta receta** no sirve. No demuestra que la memoria o el contexto carezcan de información.
- Una prueba mejor congela la red base y entrena solo la rama nueva con una tasa mayor. Sería exploratoria, porque estos
  jugadores de prueba ya se miraron.

### 5.59 BC con M-C y ajuste M-D (§4.60): el combate mejora y se adopta (R-BC1 ✅); la vista previa no pasa (R-BC2 ❌); faltan datos (23-12-2026, código `84e9023`)

Cola `bc_pretrain_queue.sh` en `_v17`. Arrancó al terminar §4.59 (22:44) y escribió `BCPRE_DONE ok` a las 23:18.
Prueba: 16 264 decisiones de combate de 73 jugadores M-D no vistos y 1 189 vistas previas de 71 jugadores.

| Pieza | Comparación | NLL antes | NLL después | Diferencia [IC 95 %] | Semillas a favor | Regla |
|---|---|---|---|---|---|---|
| Combate | `pre` − `md` | 1,414 | 1,346 | −0,068 [−0,078, −0,060] | 3 de 3 | R-BC1 ✅ (p Holm 0,0002) |
| Vista previa | `pre` − `md` | 4,348 | 4,279 | −0,069 [−0,159, +0,015] | 3 de 3 | R-BC2 ❌ (p Holm 0,078) |
| Combate, partidas ganadas | `gana` − `pre` | 1,355 | 1,359 | +0,003 [−0,001, +0,009] | 0 de 3 | — |

| Fuerza: victorias de F' (menos = BC más fuerte), 1 000 pares | Antes | Después | Diferencia [IC 95 %] |
|---|---|---|---|
| `pre` − `md` (descriptivo) | 82,4 % | 77,4 % | −5,0 [−8,1, −1,9] |
| `gana` − `pre` (R-BC3 ❌) | 77,4 % | 78,4 % | +1,0 [−2,4, +4,3] |

**Curva de datos (R-BC4, informativa):**

| Pieza | NLL 25 % | NLL 50 % | NLL 100 % | 50 → 100 % [IC 95 %] | Lectura |
|---|---|---|---|---|---|
| Combate | 1,368 | 1,360 | 1,346 | −0,014 [−0,021, −0,007] | faltan datos |
| Vista previa | 4,371 | 4,358 | 4,348 | −0,010 [−0,017, −0,005] | faltan datos |

**Decisión.** Combate `pre` s2; vista previa `md` s1; peso normal a las partidas perdidas. `base_v6.env` = ajuste m3 de
`pre` s2 más `pv_md_s1`. No se activa sola: es el punto de partida de §4.62 y §4.61.

**Lectura.**
- M-C sigue sirviendo como etapa previa del combate. Esto corrige la decisión de §4.59 de descartarlo.
- La mejora del combate se repite en las cinco clases (−0,061 a −0,093, descriptivo).
- La vista previa apunta en la misma dirección, pero con 71 jugadores el intervalo incluye 0. No se demostró mejora ni
  tampoco igualdad.
- Más partidas M-D todavía ayudan, así que conviene seguir descargando.

### 5.58 Base Reg M-D v5, solo M-D (§4.59): pool v5 listo; el combate entrenado sin M-C imita peor que el vigente (23-12-2026, código `e689c4d`)

Cola `md_base_v5_queue.sh` en `_v16`, de 20:52 a 22:44 (1 h 52 min, 98 min de descarga). `MDBASE5_DONE ok`.
- Las descargas recorrieron todas sus listas (BO3 367 de 367; BO1 14 534, de las que 518 tenían hojas abiertas). BO1 cerró
  con `rc=1` de todos modos. La revisión de bots se cortó por falta de respuesta de la web: quedaron 45 de 779 jugadores
  sin revisar.

| Foto `md_snapshot_v5` | Valor |
|---|---|
| Partidas | 7 599 (5 417 descargas BO3, 1 449 del robot, 733 BO1) |
| Repetidas descartadas | 293 |
| Jugadores / hojas únicas | 779 / 1 545 |
| Muestras de combate del conjunto M-D | 91 041 |

| Pool v5 | Total | M-D | clima | sin plan | tailwind | terreno | trick room |
|---|---|---|---|---|---|---|---|
| `train` | 1 015 | 846 | 115 | 154 | 290 | 154 | 133 |
| `val` | 153 | 127 | 17 | 25 | 43 | 23 | 19 |
| `eval` | 100 | 16 | 4 | 0 | 10 | 1 | 1 |
| `eval_md` | 349 | 349 | 43 | 65 | 123 | 64 | 54 |

- `eval_md` tiene 225 de 349 equipos con 5 de 6 Pokémon iguales a alguno de `train`: no equivale a equipos nuevos.

**BC solo M-D frente al vigente** (jugadores M-D no vistos; las clases de combate van todas en el mismo sentido):

| Pieza | NLL vigente | NLL nuevo | Diferencia | Límite sup. 95 % |
|---|---|---|---|---|
| m1 | 1,369 | 1,424 | +0,055 | +0,068 |
| m2 | 1,372 | 1,423 | +0,051 | +0,064 |
| m3 | 1,370 | 1,437 | +0,067 | +0,085 |
| Vista previa | 4,357 | 4,351 | −0,005 | +0,007 |

**Consecuencia.** El combate solo M-D es peor que el vigente, así que `base_v5.env` no se usa para entrenar agentes.
§4.60 resolvió el problema con el preentrenamiento M-C (§5.59). El pool v5 y los rivales solo M-D sí se mantienen.

### 5.57 I', J' y K' desde F' (§4.58 parte A): ninguno se separa de F'; los cuatro van al ladder (23-12-2026, código `aba39f3`)

Cola `ijk_mega_queue.sh` en `_v15`. Arrancó a las 10:31 del 22-12, al terminar §4.57, y escribió `IJKM_DONE ok` a las
13:30 del 23-12.
- Pruebas: 77 ok. Humo ok: la bandera `obs_mega_live` está en los checkpoints y en el entorno de I', J' y K'.
- La caché de 145 GB se borró antes de evaluar, como prevé la cola.
- La evaluación terminó 36 de 36 diagnósticos, sin fallos.

**Entrenamiento** (+1M pasos desde F', 1 semilla):

| Agente | Tiempo | Celdas del archivo | Especialistas por arquetipo |
|---|---|---|---|
| I' (QD-PPO) | 8 h 44 min | 14 | clima, trick room |
| J' (QD-PGA) | 7 h 04 min | 36 | clima, tailwind |
| K' (QD-PPGA) | 6 h 36 min | 65 | clima, tailwind |

**Evaluación pareada frente a F'** (descriptiva; misma partida para los dos; diferencia QD − F' en puntos, IC 95 %):

| Grupo | Pares | F' | I' | J' | K' |
|---|---|---|---|---|---|
| `eval` (rivales n2b) | 960 | 82,3 % | −0,4 [−2,9, +2,0] | −0,4 [−3,0, +2,1] | −1,0 [−3,3, +1,4] |
| N2a (nivel 4, clima + TR + tailwind) | 960 | 72,8 % | +1,0 [−2,3, +4,0] | −2,2 [−5,2, +0,6] | −1,4 [−4,5, +1,5] |
| N2a M-D | 960 | 72,4 % | −0,5 [−3,9, +2,8] | −2,0 [−4,9, +1,0] | −2,5 [−5,5, +0,5] |
| `eval_md` descriptivo (sin plan + terreno) | 320 | 65,9 % | −0,6 [−6,6, +5,3] | +2,5 [−3,4, +8,4] | −1,6 [−7,2, +4,1] |
| QD − F' en `eval` (indicador Q-D1) | — | — | +0,3 [−1,8, +2,3] | −1,3 [−3,3, +0,7] | −1,2 [−3,2, +0,7] |

Celdas por arquetipo con IC que excluye 0:
- I' contra clima en N2a: −6,9 [−12,2, −1,2].
- I' contra trick room en N2a: +6,2 [+1,2, +11,2].
- J' contra clima en N2a: −7,8 [−13,1, −2,5].

Hay 36 celdas sin corrección por multiplicidad, así que esas tres se leen como pistas, no como hallazgos.

**Lectura.**
- **Ninguno se separa de F'.** Todos los IC globales incluyen 0. Ninguno cumple "sin retroceso" con cota −1,5: las cotas
  inferiores en N2b van de −2,6 a −3,1, y en N2a de −1,5 a −4,7. Igual que en §5.53, el archivo no mejora la política
  desplegada.
- **Diferencia con §5.53.** Allí el control era F con el mismo millón de pasos extra, y los QD perdían 4–6 pts. Aquí el
  control es F' *sin* pasos extra, y los QD quedan a la par. Es coherente con que el millón extra de §5.53 ayudó al
  control.
- **Diversidad.** J' y K' superan las 20 celdas (Q-F1), con 36 y 65; I' queda en 14, como en el corte.
- **Ladder.** Sin regla de adopción (§4.58): F', I', J' y K' van al ladder tal como están.

**Límites declarados.**
- Una semilla.
- El informe automático (`ijk.md`) lleva el título de §4.55 y llama "control" a F'. Aquí el control es F', no F + 1M.

**FODA (indicadores):**

| Indicador | I' | J' | K' |
|---|---|---|---|
| Q-F1 (> 20 celdas) | no (14) | sí (36) | sí (65) |
| Q-D1 (QD − control ≤ 0) | no (+0,3) | sí (−1,3) | sí (−1,2) |
| Q-D2 (val − eval > 5) | no | no | no |
| Q-O2 (ronda 2, > 3 en algún arquetipo) | sí | sí | no |

Todos los IC incluyen 0, así que los veredictos de Q-D1 son "sin evidencia".

### 5.56 Equipos nuevos (§4.57): con equipos que nunca vieron, F e I caen muy por debajo de G (R-NV1 ✅, R-NV2 ✅) (22-12-2026, código `63bc46c`)

Cola `novel5_queue.sh` en `_v13`: arranque 07:49, `NOVEL5_DONE ok` a las 10:26 del 22-12. Pruebas, md5 de los
participantes y humo ok. Series válidas: `p5` 2 400 y `n5` 2 400, **0 fallidas**. Tiempo: `p5` ~2 h y `n5` 84 min con
16 procesos.

**Elección de `n5`.** Completa desde `eval_md`, sin usar la reserva. Candidatos por clase: clima 6, sin plan 9,
tailwind 17, terreno 11, trick room 8. Los equipos quedan fuera del repositorio (`~/iapsvgc_data/pool_new5`).

**Cruces** (victoria del primero en series BO3, IC 95 % por bootstrap por grupos):

| Condición | Cruce | Series | Victoria del primero | IC 95 % |
|---|---|---|---|---|
| `p5` (pool de 5) | F > G | 800 | 55,4 % | [50,3, 60,5] |
| `p5` | I > G | 800 | 56,0 % | [50,9, 61,0] |
| `p5` | F > I | 800 | 47,0 % | [41,5, 52,9] |
| `n5` (nuevos) | F > G | 800 | **27,1 %** | [23,0, 31,3] |
| `n5` | I > G | 800 | **23,9 %** | [19,8, 27,9] |
| `n5` | F > I | 800 | 46,2 % | [40,5, 51,8] |

**Pruebas confirmatorias** (Holm m = 2):

| Prueba | Agente | Ventaja propia (`p5` − `n5`) | IC 95 % | p (Holm) | Resultado |
|---|---|---|---|---|---|
| R-NV1 | F | **+28,3 pts** | [21,9, 35,1] | < 0,0001 | ✅ |
| R-NV2 | I | **+32,1 pts** | [25,7, 38,5] | < 0,0001 | ✅ |

**Victoria por equipo propio** (%, todas las series del agente en la condición):

| Condición | Agente | clima | sin plan | tailwind | terreno | trick room |
|---|---|---|---|---|---|---|
| `p5` | F | 37,5 | 57,5 | 45,3 | 57,8 | 57,8 |
| `p5` | I | 31,6 | 63,1 | 58,8 | 67,2 | 51,9 |
| `p5` | G | 29,1 | 50,9 | 60,0 | 40,3 | 41,2 |
| `n5` | F | 35,3 | 56,2 | 50,6 | 15,0 | 26,2 |
| `n5` | I | 29,4 | 49,1 | 56,6 | 12,2 | 46,9 |
| `n5` | G | 61,6 | 78,8 | 78,1 | 80,9 | 73,1 |

**Costo** (segundos por serie, media): `p5` F 23,6, I 23,8, G 34,3; `n5` F 27,1, I 27,6, G 39,7. Esta cola corrió con
16 procesos y el servidor cargado, por eso los tiempos son mayores que los de §5.54.

**Lectura (con la regla fijada en §4.57).**
- **R-NV1 y R-NV2 ✅.** Una parte grande de la ventaja de F e I sobre G viene de conocer sus equipos. El efecto
  (+28 y +32 pts) queda muy por encima de la expectativa (+3 a +10).
- **El IC de F–G en `n5` queda debajo de 50 %** (y el de I–G también). Con equipos nuevos, G es más fuerte que los dos.
  El paper recomienda la búsqueda para equipos que el agente no conoce.
- **F–I no cambia** (47,0 % y 46,2 %): la familia QD no generaliza mejor ni peor que PPO a equipos nuevos.
- **Dónde caen.** Con los equipos nuevos de terreno (F 15 %, I 12 %) y trick room (F 26 %) el RL casi no gana. Con clima,
  sin plan y tailwind queda parecido a `p5`. G gana con los cinco equipos nuevos (62–81 %).

**Límites declarados.**
- En `n5` los dos lados juegan con equipos nuevos. La caída del RL y la subida de G (de ~44 % a ~75 % de victoria por
  equipo) no se pueden separar: la prueba mide la diferencia entre condiciones, no qué lado cambia.
- Un equipo por arquetipo. Lo de terreno y trick room puede ser de esos dos equipos, no del arquetipo.
- Una sola versión de cada agente: la del corte, sin el arreglo de la Mega. F', I', J' y K' (§4.58) no se midieron así.

**FODA.** Confirma con evidencia la debilidad "depende de los equipos con que entrena" del RL (F, I) y la fortaleza de
G "no necesita entrenar con el equipo". Entra en la próxima versión de `docs/foda_agentes.md`.

### 5.55 Posterior al corte: el arreglo de la Mega no pasa la no inferioridad (R-MG1 ❌, R-MG2 ❌) y la memoria de serie no muestra efecto en Reg M-D (R-MG3 ❌); la base se refresca con un BC m3 nuevo (21-12-2026, código `2c58e58`)

Pre-registro §4.56. **Por la enmienda B, este resultado queda fuera del corte:** `MEGA_DONE ok` se escribió el
21-12 a las 18:30, después del plazo (20-12 14:00). El servidor estuvo apagado del 18-12 18:59 al 21-12 08:42 (ver
§5.54), y la cola esperaba a la Conclusión. Corrió del 21-12 12:15 al 18:30, sin errores: pruebas 102 ✅, humo ✅,
30 evaluaciones.

**Decisión según la regla: `obs_mega_live` no se adopta.** El F vigente sigue siendo el del corte (`ppo_Fmd_s2`, sin la
bandera).

| Regla | Indicador | Resultado |
|---|---|---|
| R-MG1 (no inferioridad, adopción) | N2a (`eval_md` + `eval`, 1 920 pares): −0,47, cota −2,38; N2b (960): −0,73, cota −3,02. Margen −1,5 | ❌ |
| R-MG2 (mejora en `eval_md`) | n2amd 70,6 % frente a 70,1 %, b/c = 130/135, p = 0,403 | ❌ |
| R-MG3 (memoria de serie) | Series 70,0 % con memoria frente a 71,2 % en blanco (480 pares), b/c = 45/39, p = 0,777; partidas 2–3: 65,0 % frente a 65,8 % | ❌ |

| Grupo | Pares | ctl | mega | Diferencia (IC 95 %) |
|---|---|---|---|---|
| n2amd | 960 | 70,1 % | 70,6 % | +0,5 [−2,9, +3,9] |
| n2a (`eval`) | 960 | 74,1 % | 72,6 % | −1,5 [−4,5, +1,7] |
| n2b | 960 | 82,2 % | 81,5 % | −0,7 [−3,5, +1,8] |
| descmd | 320 | 69,1 % | 66,2 % | −2,8 [−9,1, +3,4] |
| n2a, trick room | 320 | 76,2 % | 71,9 % | −4,4 [−10,0, +0,9] |
| n2a, tailwind | 320 | 73,8 % | 76,9 % | +3,1 [−1,9, +8,4] |
| descmd, terreno | 160 | 70,0 % | 62,5 % | −7,5 [−16,2, +1,2] |

**Lectura.**
- **R-MG1 falla por falta de precisión, no por un daño medido.** Los efectos puntuales son chicos (−0,5 y −0,7) y todos
  los IC incluyen 0, pero las cotas (−2,4 y −3,0) quedan debajo del margen de −1,5. La expectativa era R-MG1 ✅ con un
  efecto chico. Con estas muestras, la no inferioridad a −1,5 pide un efecto real ≥ 0. Para volver a probarla haría falta
  el doble de pares o más.
- **Por celdas** no hay patrón: mega gana algo con tailwind en `eval` (+3,1) y pierde con trick room en `eval` (−4,4) y
  con terreno (−7,5, 160 pares). Nada excluye 0.
- **R-MG3.** La memoria de serie no ayuda a F en Reg M-D: −1,2 pts en series, −0,8 en las partidas 2–3. Por la regla, pasa
  al FODA como «sin evidencia en Reg M-D» y no se quita sin otra prueba. En M-C se confirmó con la tarea auxiliar (§5.23).
  G 8 sí la aprovecha en M-D (+3,4, §5.52).

**Base refrescada (paso 0b → `mdbase4`).**
- **Foto:** 2 132 partidas (robot espectador 1 275, BO3 649, BO1 208), 377 jugadores, 741 hojas únicas.
- **Pool v4:** 898 equipos (`train` 619, `val` 94, `eval` 100, `eval_md` 179), con cuotas por arquetipo. Conjunto M-D: 29 656
  muestras.
- **R-B frente al BC vigente:**
  - m1 y m3 se adoptan (m3: NLL M-D −0,020, límite −0,010).
  - m2 y la vista previa se quedan los de md1.
  - **BC vigente desde ahora: `mdbase4/bc_s10/m3`.** El de la Conclusión 2.0 fue el de `mdbase`.

**Desviaciones y límites declarados**
- **Descarga incompleta.** La descarga incremental terminó con error en la revisión de bots: un replay BO3 no respondió.
  Encontró 48 BO3 y 25 BO1 nuevos, pero la foto sigue con los mismos BO3 (649) y BO1 (208) del 12-12. Lo nuevo de la base
  viene del robot espectador. La cola siguió con lo ya bajado, como prevé el script.
- **El entrenamiento duró 132–134 min por brazo**, contra 333 min del control de §4.55, por la menor carga del servidor.
  No cambia los pasos (1M).
- **Cifras absolutas no comparables.** El pool v4 cambia `eval_md` (179 equipos frente a 100), así que el control de
  §4.56 no se compara en absoluto con el de §4.55.

**FODA.** No hay hipótesis pre-registradas de la Mega en `foda_agentes.md`. Queda como observación posterior al corte
(§6, v0.2) y entra al plan de F (§5).

### 5.54 Corte, fase 4: Conclusión 2.0; I, F, J y K comparten el primer puesto, G y H debajo (confirmado), E queda entre las heurísticas (21-12-2026, código `5682eba`)

Pre-registro `conclusion_eval_protocol.md` v2.0. Corrió el 18-12 de 17:31 a 18:37 (pruebas, humo y piloto), se
interrumpió por el apagado del servidor y se relanzó sola el 21-12 a las 08:45. Terminó a las 12:13. Hubo 13 200 series en
la etapa 1 (66 cruces × 25 combinaciones × 8; el piloto es la repetición 0) y 8 800 en la etapa 2 (11 pares × 800).
**0 series fallidas, 0 excepciones al decidir, ningún DQ.**

**Ranking (Bradley-Terry de la etapa 1) y tabla final (etapa 2, Holm m = 11)**

| Puesto final | Participante | θ [IC 95 %] | Elo (A = 0) | IC del puesto | Victoria global |
|---|---|---|---|---|---|
| 1 | I · QD-PPO | +6,84 [+6,46, +7,22] | +1188 | 1–2 | 74,0 % |
| 1 | F · PPO + PPO | +6,73 [+6,34, +7,11] | +1170 | 1–4 | 71,9 % |
| 1 | J · QD-PGA | +6,62 [+6,24, +7,01] | +1150 | 2–4 | 69,6 % |
| 1 | K · QD-PPGA | +6,55 [+6,17, +6,94] | +1138 | 2–4 | 68,2 % |
| 5 | G · MCTS-PUCT (G 8) | +6,31 [+5,95, +6,68] | +1096 | 5–5 | 63,0 % |
| 6 | H · MCTS-PUCT Nash (H 2.3) | +6,08 [+5,67, +6,46] | +1056 | 6–6 | 57,9 % |
| 6 | BC · referencia (fuera de A–K) | +5,73 [+5,34, +6,10] | +995 | 7–7 | 50,1 % |
| 8 | D · expectimax bayesiano | +5,20 [+4,82, +5,59] | +904 | 8–10 | 38,9 % |
| 8 | C · greedy conjunto | +5,12 [+4,73, +5,47] | +890 | 8–11 | 37,2 % |
| 8 | B · greedy individual | +5,02 [+4,65, +5,40] | +872 | 8–11 | 35,2 % |
| 8 | E · PPO + DDQN | +4,96 [+4,56, +5,33] | +861 | 9–11 | 34,0 % |
| 12 | A · aleatorio | 0 | 0 | 12–12 | 0,1 % |

| Par contiguo (etapa 2, 800 series) | Victoria del de arriba [IC 95 %] | p | Confirmado (Holm) |
|---|---|---|---|
| I > F | 51,9 % [46,0, 57,8] | 0,153 | no |
| F > J | 51,9 % [45,8, 57,9] | 0,153 | no |
| J > K | 52,4 % [46,5, 58,1] | 0,095 | no |
| **K > G** | 57,6 % [53,1, 62,5] | < 0,0001 | **sí** |
| **G > H** | 58,0 % [53,6, 62,5] | < 0,0001 | **sí** |
| H > BC | 54,6 % [49,1, 60,5] | 0,005 | no |
| **BC > D** | 60,1 % [54,5, 66,0] | < 0,0001 | **sí** |
| D > C | 53,8 % [47,4, 59,8] | 0,019 | no |
| C > B | 46,0 % [39,4, 52,1] | 0,989 | no |
| B > E | 53,2 % [47,4, 59,2] | 0,036 | no |
| **E > A** | 99,6 % [99,1, 100,0] | < 0,0001 | **sí** (y superioridad práctica) |

Solo E > A pasa la superioridad práctica (umbral provisional 55 %, cota del IC). K > G y G > H se confirman, pero sus
cotas (53,1 y 53,6) no llegan al umbral.

**Victoria con cada equipo propio del pool (fila propia, contra todos los rivales)**

| Participante | Clima | Sin plan | Tailwind | Terreno | Trick room | Dispersión |
|---|---|---|---|---|---|---|
| I | 59,8 | 81,8 | 77,3 | 80,7 | 70,5 | 22,0 |
| F | 60,7 | 79,8 | 68,4 | 77,5 | 73,2 | 19,1 |
| J | 63,4 | 72,0 | 69,3 | 75,5 | 68,0 | 12,0 |
| K | 56,4 | 74,8 | 70,0 | 75,9 | 63,9 | 19,5 |
| G | 50,2 | 69,8 | 70,9 | 66,8 | 57,0 | 20,7 |
| H | 45,9 | 60,2 | 71,4 | 65,0 | 46,8 | 25,5 |
| BC | 50,2 | 72,5 | 48,0 | 39,5 | 40,5 | 33,0 |
| D | 35,0 | 48,6 | 56,4 | 35,2 | 19,1 | 37,3 |
| C | 35,0 | 40,2 | 55,0 | 34,8 | 20,9 | 34,1 |
| B | 35,0 | 38,0 | 55,2 | 23,9 | 24,1 | 31,4 |
| E | 25,7 | 44,3 | 36,6 | 42,5 | 20,7 | 23,6 |

**Costo** (segundos por serie, media): G 24, H 29, K 9, BC 8, I y F 6, J 5, E 4, A–D 3. D agotó su plazo en 47 de
32 647 decisiones (0,14 %).

**Lectura (descriptiva).**
- **El RL con el pool de 5 lidera.** I, F, J y K quedan arriba con victoria global de 68–74 % y comparten el puesto 1 (ningún
  par entre ellos se confirma). La búsqueda (G, H) queda debajo, con confirmación, y cuesta 3–5 veces más por serie.
- **I lidera, pero no por el archivo QD.** En §5.53, I queda −6,1 pts debajo de su control (F + 1M pasos sin archivo). En
  la Conclusión entra la élite de I, no el control, y supera a F por poco (51,9 %, sin confirmar). Lo más probable es que
  el millón de pasos extra pese más que el QD. Es post hoc: el control no jugó la Conclusión.
- **E (DDQN) queda con las heurísticas** (puesto compartido 8–11, 34,0 %). Pierde contra B, C y D en sus cruces (48 %, 42 %
  y 38 %; el par B > E no se confirma). Su fila propia de trick room es 20,7 %.
- **El equipo propio de clima es el más difícil para casi todos.** Es la peor fila de I, F, J, K, G y H. En E es la
  segunda peor (después de trick room). El equipo de clima pierde sobre todo contra el tailwind rival (28–38 % en
  I/F/J/K).
- **G y H fallan con trick room y clima propios** contra rivales «sin plan» y tailwind (13,6–43,2 %). Con trick room
  propio contra trick room rival ganan 59–73 %.
- **La partida 3 de la serie** es la peor para todos los agentes fuertes (I 61,2 % frente a 71 % en las partidas 1–2; J y K
  54 %). Las series que llegan a 3 son las parejas.
- **El BC (referencia)** queda sexto, a la par de H (par no confirmado), y por encima de D con confirmación.

**Desviaciones y límites declarados**
- **Apagado del servidor y del acceso.** El servidor se apagó el 18-12 a las 18:59 y volvió el 21-12 a las 08:42 (2 d 13 h
  42 min, `last -x`). La causa no la vemos desde aquí. El puente de acceso tampoco respondió del 18-12 ~20:39 al 22-12
  ~07:20. La Conclusión estaba en la etapa 1. La cola se relanzó sola (`resume_queues.sh`) y siguió con el plan ya
  calculado (R = 8 y 32 repeticiones en la etapa 2, plazo 19-12 18:00). La regla de R se aplicó una sola vez, con el
  piloto y antes del apagado, sin mirar resultados. 32 bloques que estaban empezados se repitieron enteros. Cada serie
  cuenta una vez: 13 200 claves únicas, sin duplicados (verificado sobre `series/*.jsonl`).
- **El corte llega tarde.** La Conclusión terminó el 21-12 a las 12:13, después del corte (20-12 18:00). Se documenta
  el 22-12 y entra al corte como su fase 4, con el atraso declarado. No hubo otra intervención.
- **Velocidad.** Con el servidor sin carga, las etapas 1 y 2 duraron 1 h 47 min y 1 h 41 min, contra las ~7 h que
  predecía el piloto (que corrió con carga alta).
- Siguen los límites de `conclusion_eval_protocol.md` §15: pool de 5 equipos, BC con posible solapamiento con el pool,
  G y H sin reloj de escalera.

**FODA (v0.2).** Los veredictos de P4 están en `foda_agentes.md` §4. Se calcularon con
`series/*.jsonl` (etapa 1 + piloto) y bootstrap por series, 1 000 réplicas. El plan de mejoramiento por agente
está en §5 de ese documento.

### 5.53 Corte, fase 2: I, J y K desde el F del corte; ninguno supera a su control, los tres quedan debajo en `eval` (Q-D1 validada) (18-12-2026, código `9b9eb6e`)

Pre-registro §4.55. Corrió del 17-12 08:11 al 18-12 17:28. Pruebas 55 ✅, humo de los 4 brazos ✅. Entrenamiento
+1M pasos por brazo, en serie: control 333 min, I 489, J 493, K 410. Después, 36 evaluaciones sin errores. La caché se
borró entre trabajos (136 y 122 GB, bajo el límite).

**Sin regla de adopción** (análisis). La élite desplegada de cada QD entró a la Conclusión 2.0 (§5.54).

| QD | Celdas del archivo | Especialistas por arquetipo | QD − control en `eval` (N2a + N2b) | McNemar `eval_md` | No retroceso N2a / N2b (cota > −1,5) |
|---|---|---|---|---|---|
| I · QD-PPO | 14 | clima | −6,1 [−8,2, −4,0] | b/c = 155/116, p = 0,99 | −11,5 ❌ / −5,7 ❌ |
| J · QD-PGA | 35 | clima, tailwind, trick room | −3,6 [−5,8, −1,6] | 127/144, p = 0,17 | −7,3 ❌ / −5,1 ❌ |
| K · QD-PPGA | 64 | clima, tailwind, trick room | −5,2 [−7,3, −3,0] | 151/121, p = 0,97 | −12,4 ❌ / −3,1 ❌ |

| Grupo (pares) | Control | I | J | K |
|---|---|---|---|---|
| n2amd (960) | 69,3 % | −4,1 [−7,4, −0,6] | +1,8 [−1,6, +5,2] | −3,1 [−6,4, +0,1] |
| n2a `eval` (960) | 75,6 % | −8,9 [−12,0, −5,7] | −4,6 [−7,7, −1,6] | −9,6 [−12,8, −6,0] |
| n2b (960) | 82,8 % | −3,3 [−6,2, −0,6] | −2,7 [−5,6, +0,1] | −0,8 [−3,5, +1,8] |
| descmd (320) | 69,4 % | −4,4 [−10,0, +1,2] | −7,2 [−12,8, −1,2] | −1,9 [−7,5, +3,8] |
| n2a `eval`, clima (320) | 75,3 % | −11,2 | −5,9 | −15,0 |
| n2a `eval`, trick room (320) | 78,8 % | −11,2 | −6,6 | −7,5 |
| n2amd, tailwind (320) | 66,6 % | −0,9 | +5,6 [−0,9, +11,9] | +1,2 |

**Lectura.**
- **Ningún QD mejora al control; los tres retroceden.** Es lo mismo que en la familia QD de M-C (F1–F4, §5.10–5.14). La
  pérdida es mayor en `eval` (rivales H 2.3 y BC con equipos de plan) que en `eval_md`.
- **J es el menos malo** y el único que no pierde en `eval_md` (+1,8, IC incluye 0). Gana algo contra tailwind (+5,6). Es
  también el de menor dispersión propia en la Conclusión (12,0).
- **Brecha `val` − `eval` chica** (I −0,5, J −0,4, K −3,2): la élite elegida por `val` no está inflada, al contrario de lo
  esperado.
- **Repertorio.** J y K tienen especialistas en los tres arquetipos, e I solo en clima. Solo J tiene una clase con más de 3
  pts sobre la élite desplegada en la ronda 2 (clima +7,0).

**Desviaciones y límites declarados**
- Una sola semilla (§4.55). La etapa 2 de §4.50 no corrió.
- El control (F + 1M pasos, sin archivo) **no** entró a la Conclusión. La comparación QD − control solo existe aquí.
- Siguen los límites de §4.55: parte por arquetipo de la elección con el grupo `train`; `val` inflado por la elección
  (justo lo que mide Q-D2).

**FODA (v0.2).** Q-F1: validada en J y K (35 y 64 celdas), refutada en I (14). Q-D1: validada en los tres. Q-D2:
refutada en los tres (brechas −3,2 a −0,5; con IC aproximado ±4,7, la cota superior queda debajo de 5). Q-O1: no medida
(§4.55). Q-O2: sin evidencia (solo J pasa los 3 pts, +7,0 en clima, con 200 partidas por clase; IC aproximado ±9).

### 5.52 Corte, fase 3: G y H en Reg M-D; el plan propio no mejora a ninguno (P1_G y P1_H ❌), no daña (NI ✅); la memoria de serie no ayuda más con Trick Room (P2_G ❌) (17-12-2026, código `d743d9d`)

Pre-registro §4.49 (con la enmienda A). La cola corrió del 14-12 21:50 al 17-12 08:08: unas 58 h, contra las 18–24 h
estimadas, por la carga del servidor y una parada. Los 9 brazos tienen las 51 semillas de C21 (11401–11451), con 46 pares
de `eval_md` con ida y vuelta por semilla y 0 errores de serie. Rivales: `greedy_joint` de nivel 3 (sufijo 3) y nivel 0
(sufijo 0).

**Decisión pre-registrada: G se queda en 8; H se queda en 2.3; H-P2 no confirmada.** Las versiones que entran a la
Conclusión 2.0 son G 8 y H 2.3, sin P.

**Pruebas** (Holm m = 5, p unilaterales, `scripts/server/gh_md_stats.py`)

| Id | Prueba | Efecto (pts) | Cota inferior | Discordantes | p | p Holm | Resultado |
|---|---|---|---|---|---|---|---|
| P1_G | GSP3 > GS3 con equipo propio de clima o terreno | +1,05 | −0,16 | 71/55 de 1 530 | 0,077 | 0,231 | ❌ no rechaza |
| P1_H | HASP3 > HAS3, ídem | +0,33 | −0,71 | 49/44 de 1 530 | 0,302 | 0,604 | ❌ no rechaza |
| NI_G | GSP0 no inferior a GS0 (margen −1,5) | +0,00 | −0,43 | 74/74 de 4 692 | 3,6·10⁻⁹ | 1,5·10⁻⁸ | ✅ |
| NI_H | HASP0 no inferior a HAS0 (margen −1,5) | +0,30 | −0,10 | 70/56 de 4 689 | 2,9·10⁻¹⁴ | 1,4·10⁻¹³ | ✅ |
| P2_G | (GS3 − G3) con Trick Room propio > (GS3 − G3) con el resto | −3,32 | −6,19 | TR +0,60 (663 series); resto +3,92 (4 028) | 0,971 | 0,971 | ❌ no rechaza |

- **P1.** El plan propio sube +1,05 pts en G y +0,33 en H con clima o terreno. Va en la dirección esperada, pero no llega
  a la significancia. Estaba dentro del rango esperado (~50 % para +2 a +5): fue menor. Por clase, P ayuda algo con clima
  (+0,4 en G, +1,1 en H) y con terreno (+1,3 en G, +0,0 en H). Con Trick Room resta un poco (−0,6 en G, −1,2 en H); P no
  actúa ahí, así que eso es ruido.
- **NI.** Con P, ninguno de los dos pierde contra el nivel 0. Se podría activar sin costo, pero la regla pide P1 y NI.
- **P2.** La memoria de serie ayuda a G sobre todo **sin** Trick Room (+3,9 pts) y casi nada con Trick Room (+0,6). Es lo
  contrario de lo esperado. La potencia pre-registrada era ~45 %, así que no se descarta un efecto chico. El signo
  contrario sugiere que el beneficio de la memoria no depende del arquetipo propio.

**Victoria en series por brazo y clase del equipo propio** (descriptivo; por brazo, 4 692 series de 92 equipos × 51
semillas)

| Brazo | Total | Sin plan | Clima | Trick Room | Tailwind | Terreno |
|---|---|---|---|---|---|---|
| G3 (G 5.2, nivel 3) | 64,95 % | 63,8 | 64,5 | 64,0 | 67,1 | 64,1 |
| GS3 (G 8) | 68,39 % | 70,0 | 70,8 | 64,6 | 68,5 | 68,0 |
| GSP3 (G 8 + P) | 68,63 % | 70,0 | 71,2 | 64,0 | 68,4 | 69,3 |
| HAS3 (H 2.3) | 65,49 % | 66,1 | 67,1 | 61,7 | 64,9 | 67,3 |
| HASP3 (H 2.3 + P) | 65,35 % | 66,1 | 68,2 | 60,5 | 64,6 | 67,3 |
| GS0 (G 8, nivel 0) | 69,88 % | 69,7 | 71,7 | 66,1 | 70,4 | 71,0 |
| GSP0 | 69,88 % | 69,7 | 70,6 | 65,8 | 70,4 | 71,6 |
| HAS0 (H 2.3, nivel 0) | 67,48 % | 68,3 | 66,2 | 64,7 | 67,8 | 68,5 |
| HASP0 | 67,75 % | 68,3 | 67,3 | 63,6 | 68,3 | 69,3 |

**Lectura (descriptiva, sin prueba).**
- **La memoria de serie de G 8 se sostiene en M-D.** GS3 − G3 = +3,4 pts en total; en M-C fue +1,78 (§5.20). No es una
  prueba pre-registrada en M-D (P2 solo mide la interacción).
- **H queda debajo de G en M-D:** −2,9 pts contra el nivel 3 (HAS3 − GS3) y −2,4 contra el nivel 0. Adelanta H-D1, que se
  decide en la Conclusión.
- **Trick Room es el peor arquetipo propio de G y H** en 8 de los 9 brazos (60,5–66,1 %). En G3 el peor es «sin plan» (63,8). El nivel 3, que juega su plan, apenas
  baja a G y H (−1,5 en G 8, −2,0 en H 2.3).
- **Fallos de inferencia de SP: ninguno** en las muestras. La enmienda A resolvió los 196 falsos fallos de Regidrago del
  humo.

**Desviaciones y límites declarados**
- **Parada y PROCS = 16.** El 16-12 a las 16:00 el usuario detuvo la cola por series colgadas con la carga del servidor.
  Se relanzó con `PROCS=16` (antes 28). Los brazos ya completos no se rehicieron. La semilla s11432 de HASP0 se rehizo
  entera. Con 16 procesos corrieron HASP0 desde s11432 y G3 entero. El número de procesos no cambia la partida (misma
  semilla y mismos equipos), solo el reparto y la carga.
- **Series perdidas por tiempo: 4 de 42 228.** HASP0 s11431 (2) y s11441 (1); G3 s11419 (1). Quedan 4 689 series en
  HASP0 y 4 691 en G3. Las pruebas emparejan por serie, así que esos pares quedan fuera. Ninguna serie terminó con error.
- **Semillas trabadas.** En algunas semillas las 2 últimas series se quedan esperando en salas que el servidor ya cerró,
  hasta que vence el plazo por serie (3 600 s en H, 2 400 en G). La cola no tiene plazo por semilla, así que no se cortó
  ninguna; todas terminaron solas. Duraciones: HASP0 s11431 10 853 s y s11441 10 147 s; G3 s11419 5 817 s, s11440 4 400 s,
  s11443 2 304 s y s11420 1 468 s. Lo normal es 100–500 s. Para colas futuras: plazo por semilla y relanzar solo las
  series que falten.
- 1 decisión de vista previa usó el respaldo greedy por plazo (25 s) en HASP0.
- La cabecera del resumen dice «C21 = 11401–11434», pero es un texto viejo del script: las semillas medidas son
  11401–11451 (51 por brazo, contadas en `reports/`).
- Siguen los límites de §4.49: SP conocidos de más por la enmienda A, solo rivales heurísticos, P de Charizard-Mega-Y
  como si pusiera el sol al entrar.

**FODA (v0.1.6).** G-O1 y H-O2 sin evidencia (P1 no confirmada). H-O1: sin evidencia (se midió en G con P2_G y salió
contrario, −3,3). H-A1: no medida (la cola no registra la cobertura de la raíz). El resto se decide en la Conclusión
2.0 (P4).

### 5.51 Corte, fase 1: E con el pool de 5 no supera al E anterior (R-EM1 ❌, R-EM2 ❌); el entrenamiento aporta +7,8, un tercio de lo que aporta a F (14-12-2026, código `2666685`)

Pre-registro §4.54 (fase 1, E). Sin regla de adopción: E del corte (`Emd`) entra al corte igual; las reglas de §4.53 se
informan como análisis. La parte de E corrió del 13-12 21:27 al 14-12 21:49 (~24,4 h; la cola completa de E y F, ~56,5 h).
La caché llegó a 129, 162 y 207 GB y se borró entre trabajos. Para pv2 el usuario subió el límite del vigía a 350 GB
(14-12 18:05, excepción declarada), pero la caché no pasó de 250 GB.

**Entrenamiento**

| Paso | Resultado |
|---|---|
| Vista previa pv1 (200 actualizaciones, piloto greedy_joint) | +30,1 sobre la base (EE 2,5); F: +32,0 |
| Combate DDQN, 3 semillas × 1,5M pasos (264–279 min y ~188 000 partidas cada una, 0 reinicios) | Al final, contra greedy conjunto 58–60 %, nivel 3 51–52 %, nivel 4 49–51 %, expectimax 51–55 % |
| Vista previa pv2 (100 actualizaciones, 160 min, piloto s0 = mejor semilla con pv1) | +27,1 sobre la base (EE 2,7); F: +20,3 (EE 2,3) |
| Elección por `val` | **pv2 + s2**: 49,8 % frente a las 3 heurísticas y 41,0 % frente al nivel 3 (pv1 + s0: 46,0 / 42,5) |

**Reglas de §4.53, como análisis** (2 880 pares, las mismas partidas en los dos brazos)

| Regla | L4 (E anterior) | Emd (E del corte) | Diferencia | Cumple |
|---|---|---|---|---|
| R-EM1: mejora en `eval_md` | 37,0 % | 34,4 % | −2,6 [−5,2, −0,3], p = 0,983 | ❌ |
| R-EM2: N2a en `eval` sin retroceso | 38,6 % | 37,8 % | −0,8 (cota −2,9) | ❌ |
| R-EM2: N2b en `eval` sin retroceso | 59,4 % | 50,2 % | −9,2 (cota −11,3) | ❌ |
| Series BO3 (descriptivo, 216 pares) | 33,3 % | 37,5 % | +4,2 (cota −3,0) | — |

- **Lo que aporta el entrenamiento** (descriptivo, `eval_md`, 1 440 pares). L4 con el equipo y la vista previa nuevos,
  sin reentrenar, gana 25,7 %; Emd gana 33,5 %: **+7,8 [+4,8, +10,7]**. Por clase: clima +12,7, trick room +6,7,
  tailwind +4,0 (IC incluye 0). Con los mismos pasos, a F el entrenamiento le aporta +22,4: DDQN aprovecha el pool
  mucho peor que PPO.
- **Dónde pierde.** Contra las heurísticas (N2b) pierde en 4 de 5 clases: «sin plan» −19,5, trick room −15,1, terreno
  −11,3, tailwind −11,0; gana contra clima +6,5 [+0,8, +12,1]. En `eval_md` pierde contra terreno −12,5 y contra clima
  −5,8, sobre todo con mcts_h (−22,5). Con human_bc gana en clima (+10,8) y en «sin plan» (+11,2).
- **Nivel absoluto.** E queda lejos de F en todo: 34,4 % frente a 66,9 % en `eval_md`, 50,2 % frente a 78,6 % en N2b.
- **Hábitos.** Comparado con L4, Emd usa menos Protect (8,1–9,4 % frente a 9,9–11,4 %), cambia un poco más y usa más
  ataques de área (10–13 % frente a 5–12 %). Las partidas duran más (7,1–8,2 turnos frente a 5,9–7,5).
- **Matriz arquetipo propio × rival** (Emd, todas las evaluaciones). Por equipo propio: tailwind 43,5 %, «sin plan»
  40,5 %, terreno 37,9 %, clima 31,2 %, trick room 24,7 %. Con el equipo de trick room gana 17,8–22,2 % contra «sin
  plan», terreno y tailwind, y 18,0 % contra clima. Como en F, el equipo propio TR es el peor, aquí con más distancia.
- **Curvas por clase propia en el combate** (tramo 1 → tramo 5, las 3 semillas). Todas bajan (de ~80 % a 62–66 %)
  porque el tramo 1 es casi todo contra random y los rivales fuertes entran después. El equipo TR baja más: de 77–78 %
  a 53–54 %, frente a −16 a −18 pts del resto. Contra el mismo rival, E sí mejora: greedy conjunto 51 → 58–60 %, nivel 3
  42–46 → 51–52 %.
- **Rivales más difíciles para Emd:** contra el de arena de `eval` (Sceptile, Rotom-Heat, Tyranitar y Excadrill) gana
  5,6 % (L4 44,4 %); contra el de arena de `eval_md` (Tyranitar y Excadrill), 11,7 % (L4 80,0 %, 120 pares). El sol y la
  arena de ese tipo son el peor caso, igual que en F.

**Veredictos del FODA** (`docs/foda_agentes.md` §4): E-F1 refutada, E-D1 validada en P1 (falta P4), E-D3 validada con
efecto pequeño, E-O1 sin evidencia y E-A1 sin evidencia. E-D2 se mide en la Conclusión. El detalle está en el FODA.

**Consecuencia para las fases siguientes.** Nada cambia: E entra a la Conclusión con pv2 + s2 (`ef.env`). G/H arrancó
sola a las 21:50 tras `EF_DONE ok`.

Informe completo en el servidor: `~/iapsvgc_runs/corte_ef/ef.md`. Sigue G/H (§4.49).

### 5.50 Corte, fase 1: F con el pool de 5 no supera al F anterior y retrocede en `eval` (R-FM1 ❌, R-FM2 ❌); el entrenamiento aporta +22,4 (13-12-2026, código `2666685`)

Pre-registro §4.54 (fase 1, F). Sin regla de adopción: F del corte (`Fmd`) entra al corte igual; las reglas de §4.53
se informan como análisis. La cola corrió en `_v8` del 12-12 13:22 al 13-12 21:26 (~32 h; informe rc = 0). La caché llegó a
144 GB y 181 GB y se borró entre trabajos; nunca pasó de 250 GB.

**Entrenamiento**

| Paso | Resultado |
|---|---|
| Vista previa pv1 (200 actualizaciones, piloto greedy_joint) | 83,8 % frente a 51,8 % de la base (+32,0, EE 2,4) |
| Combate, 3 semillas × 1,5M pasos (~340–356 min y ~203 000 partidas cada una) | Victoria en la evaluación interna, de 250k a 1,5M pasos: s0 73 → 84,5 %; s1 74 → 82 % |
| Vista previa pv2 (100 actualizaciones, piloto = mejor semilla) | Ventaja sobre la base: +18,4 en la actualización 19, +19,1 en la 39 |
| Elección por `val` | **pv2 + s2**: 81,5 % frente a las 3 heurísticas y 78,0 % frente al nivel 3 (pv1 + s2: 78,5 / 73,0) |

**Reglas de §4.53, como análisis** (2 880 pares, las mismas partidas en los dos brazos)

| Regla | BCMD (F anterior) | Fmd (F del corte) | Diferencia | Cumple |
|---|---|---|---|---|
| R-FM1: mejora en `eval_md` | 68,3 % | 66,9 % | −1,4 [−3,8, +0,9], p = 0,876 | ❌ |
| R-FM2: N2a en `eval` sin retroceso | 72,5 % | 69,4 % | −3,0 (cota −5,0) | ❌ |
| R-FM2: N2b en `eval` sin retroceso | 87,5 % | 78,6 % | −8,9 (cota −10,5) | ❌ |
| Series BO3 (descriptivo, 216 pares) | 75,9 % | 70,4 % | −5,5 (cota −12,5) | — |

- **Lo que aporta el entrenamiento** (descriptivo, `eval_md`, 1 440 pares). BCMD con el equipo y la vista previa nuevos,
  sin reentrenar, gana 45,3 %; Fmd gana 67,7 %: **+22,4 [+19,4, +25,4]**. La ganancia es pareja entre clases: clima
  +20,8, trick room +25,0, tailwind +21,2. El retroceso frente a BCMD no viene de un entrenamiento que no aprende. Viene
  de que BCMD jugaba siempre con un solo equipo y Fmd reparte lo aprendido entre 5. El límite de §4.54 ya lo decía: la
  comparación no separa equipo, pasos y vista previa.
- **Dónde pierde.** Contra las heurísticas (N2b) pierde en todas las clases: «sin plan» −19,9, clima −9,6, tailwind
  −8,8, terreno −5,9, trick room −4,9. En `eval_md` las pérdidas más grandes son contra mcts_h con clima (−20,8) y
  contra la clase «sin plan» (−7,3). Contra tailwind en `eval_md` es el único cambio favorable (+3,1 [−0,8, +7,1]).
- **Hábitos.** Comparado con BCMD, Fmd usa menos Protect (6,7–8,9 % frente a 9,3–13,1 %), cambia menos y usa 2 a 3
  veces más ataques de área (15–21 % frente a 5–15 %). Las formaciones cambian en 98–100 % de los pares, porque el equipo
  es otro.
- **Matriz arquetipo propio × rival** (Fmd, todas las evaluaciones). Por equipo propio: «sin plan» 72,5 %, terreno
  70,0 %, clima 69,0 %, tailwind 66,1 %, trick room 60,1 %. Con el equipo de trick room gana 43,8 % contra «sin plan» y
  49,0 % contra terreno. Es la debilidad más clara de F en el corte.
- **Curvas por clase propia en el combate** (tramo 1 → tramo 5). Clima +1 a +3 pts y trick room −4 a 0 en las 3
  semillas. La vista previa sí aprende a pilotar trick room: en pv1, de 41 % a 72 %. Ojo: en el combate, los rivales
  fuertes entran después, así que la curva por clase propia mezcla aprendizaje y dificultad.
- **Rivales más difíciles para Fmd:** equipos con Sneasler, Kingambit y Rillaboom aparecen en 9 de los 15. Contra el de
  arena (Tyranitar y Excadrill), BCMD ganaba 98,3 % y Fmd gana 35,0 % (120 pares).

**Veredictos del FODA** (`docs/foda_agentes.md` §4): F-F2 sin evidencia, F-D1 refutada, F-D2 validada, F-O1 sin
evidencia y F-A1 validada. El detalle está en el FODA.

**Consecuencia para las fases siguientes.** §4.54 dice que I, J y K parten «del F del corte». Ese F es más débil que el
anterior en `eval`. Se mantiene lo pre-registrado: el control de I/J/K es el mismo F con los mismos pasos, así que la
comparación sigue siendo justa. Cambiar el punto de partida pide el OK del usuario y una desviación declarada.

Informe completo en el servidor: `~/iapsvgc_runs/corte_ef/ef.md`. Sigue E.

### 5.49 Base M-D v3 (mdbase): pool v3 con cuotas por arquetipo y BC m3 nuevo adoptado (R-B ✅); la vista previa BC se queda la de md1 (12-12-2026, código `b966949`)

Pre-registro §4.51. Son 13 pasos y todos dieron rc = 0. La cola esperó a md3, arrancó a las 05:09 y terminó a las 05:37
(28 min). Antes se cortó por el reinicio del servidor del 11-12 y `resume_queues.sh` la relanzó sola.

**Datos (foto del 12-12, 05:28)**

| Fuente | Partidas |
|---|---|
| Robot espectador (`md_live`) | 509 |
| Showdown BO3 (`md_bo3`) | 649 |
| Showdown BO1 (`md_bo1`) | 208 |
| Repetidas (quitadas) | 110 |
| **Total** | **1 366** partidas, 279 jugadores, 8 bots marcados, 407 hojas distintas |

La descarga final duró 19 min y terminó sin error. El pool común de §4.54 se eligió antes, con una foto de 1 227 partidas;
no cambia.

**Pool v3:** 610 equipos.

| Grupo | `train` | `val` | `eval` | `eval_md` |
|---|---|---|---|---|
| Equipos | 418 | 63 | 100 (sin cambio) | 92 |

- Cuota por arquetipo entre los equipos nuevos (10–35 %): sin plan 22,9 %, clima 10,0 %, trick room 13,9 %, tailwind
  30,3 %, terreno 22,9 %. **Cumple**, pero clima queda justo en el piso.
- `eval_md` por clase (registro de la cola del corte): clima 8, sin plan 21, tailwind 28, terreno 21, trick room 13. Con
  8 equipos de clima, el resultado por clase en clima será impreciso, como ya se había declarado.
- Conjunto M-D del BC: 17 638 muestras.

**BC (R-B, una sola mirada en prueba, jugadores que ningún BC vio)**

| Pieza | Cuota M-D elegida en `val` | M-D: NLL md1 → nueva (dif., lím. sup.) | M-C: dif. (lím. sup.) | Jugadores M-D de prueba | Decisión |
|---|---|---|---|---|---|
| **m3** (compañero de entrenamiento) | 0,10 | 2,335 → 1,464 (**−0,871**, −0,747) | −0,052 (−0,041) | 29 | **✅ se adopta** |
| **Vista previa** | 0,25 | 4,348 → 4,351 (+0,003, +0,026) | −0,010 (−0,004) | 27 | ❌ se queda la de md1 |
| m1 (descriptivo) | 0,10 | 2,237 → 1,448 (−0,789) | −0,054 | 29 | — |
| m2 (descriptivo) | 0,10 | 2,236 → 1,450 (−0,787) | −0,048 | 29 | — |

- La cuota 0,50 fue la peor en las tres piezas de combate (NLL de prueba 1,37–1,40 frente a 1,32 con 0,10).
- Por arquetipo (m3, M-D, descriptivo), todas las clases mejoran: sin plan −1,00, trick room −0,96, tailwind −0,94,
  terreno −0,74, clima −0,37. Clima tiene solo 103 decisiones de 3 jugadores.
- **Lectura.** La caída de la NLL M-D de 2,3 a 1,5 confirma el diagnóstico de §4.51: el BC de md1 había memorizado sus
  pocas decisiones M-D. Con la parada por cuota y más jugadores, el nuevo generaliza a jugadores nuevos sin empeorar
  M-C.
- **La vista previa no mejora.** 161 decisiones M-D de prueba son pocas, y elegir 4 de 6 parece depender más de los
  equipos que de los datos.

**Salida (`base_v3.env`):**
- Pool v3 con rivales M-D al 50 %.
- `MDBASE_BC` = m3 nuevo (cuota 0,10); `MDBASE_BC_PREVIEW` = vista previa de md1.
- El rival `htr_md` sigue con el m1 y la vista previa de md1, como estaba fijado.
- Los humos de entrenamiento con el pool v3 y de evaluación en `eval_md` dieron rc = 0.
- La cola del corte (§4.54) lee este archivo: arrancó con `BC nuevo=1`.

**Límites.** R-B mide imitación, no fuerza de juego: que el BC nuevo entrene mejores agentes se ve recién en el corte.
`eval_md` sale de las mismas partidas que entrenan al BC.

### 5.48 Línea M-D v3 (md3): la vista previa con efectos de campo mejora clima (+6,0) sin retroceso general (R-F1, R-F2, R-F3 ✅), pero pierde en trick room (12-12-2026, código `e08ec4e`)

Pre-registro §4.48 con la enmienda A. Son 170 trabajos con rc = 0 y ninguno con error: pruebas, vistas previas y 162
evaluaciones. La cola terminó a las 05:08. Se usan los mismos checkpoints de combate BCMD (md1) en 6 corridas (s0–s2 y
s10–s12); solo cambia la vista previa:
- **BCMDc:** control, sin efectos de campo.
- **BCMDF:** `pvMDF`, con efectos de campo.
- **BCMDv21:** referencia v2.1b, sin reentrenar.

**BCMDc → BCMDF**

| Regla | Pares | BCMDc | BCMDF | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-F1: N2a clima** | 1 440 | 68,1 % | 74,1 % | **+6,0 [+3,1, +9,0]** | b/c = 192/279, p < 0,0001 | ✅ |
| **R-F2: N2a 3 clases sin retroceso** | 4 320 | 71,5 % | 72,1 % | +0,6 | cota −0,8 > −1,5 | ✅ |
| **R-F2: N2b sin retroceso** | 4 800 | 85,5 % | 86,6 % | +1,1 | cota +0,1 > −1,5 | ✅ |
| **R-F2: N2sol sin retroceso** | 2 880 | 59,8 % | 69,6 % | +9,9 | cota +8,0 > −1,5 | ✅ |
| **R-F3: Primarina contra sol** | 2 880 | 56,7 % | 49,9 % | −6,8 (v2.1b 46,9 %) | umbral BCMDc − 10 | ✅ |
| S-F1: N2a 3 clases mejora | 4 320 | 71,5 % | 72,1 % | +0,6 [−1,0, +2,2] | b/c = 661/687, p = 0,248 | ❌ |
| S-F2: N2sol mejora | 2 880 | 59,8 % | 69,6 % | +9,9 [+7,6, +12,0] | b/c = 413/697, p < 0,0001 | ✅ |
| S-F3: N2md mejora | 1 440 | 69,9 % | 73,1 % | +3,2 [+0,4, +6,0] | b/c = 198/244, p = 0,016 | ✅ |
| S-F4: N2c sin retroceso | 720 | 73,9 % | 75,7 % | +1,8 | cota −1,4 > −1,5 | ✅ |

En R-F3, BCMDc y BCMDF son el % de partidas N2sol que traen a Primarina, no el % de victorias.

**Por clase (N2a):**

| Clase | Diferencia (IC 95 %) |
|---|---|
| Clima | +6,0 [+3,1, +9,0] |
| Trick room | **−3,6 [−6,4, −0,8]** |
| Tailwind | −0,6 [−3,5, +2,5] |

**S-F5: referencia v2.1b (BCMDv21)**

| Comparación | Clima | 3 clases | N2sol |
|---|---|---|---|
| BCMDv21 → BCMDF | +5,7 [+2,6, +8,8] ✅ | +5,2 [+3,6, +6,8] ✅ | +4,8 [+2,5, +7,2] ✅ |
| BCMDv21 → BCMDc | −0,3 [−3,5, +2,7] ❌ | +4,6 [+2,9, +6,3] ✅ | −5,1 [−7,5, −2,6] ❌ |

**Mecanismo** (descriptivo):

| Clase | Victoria si cambia de formación (c → F) | Arcanine-H traída (c → F) | Primarina traída (c → F) |
|---|---|---|---|
| Clima | 61,5 → 70,7 % | 81 → 91 % | 53 → 45 % |
| Sol (N2sol) | 52,6 → 68,4 % | 80 → 95 % | 57 → 50 % |
| Trick room | 77,3 → 69,9 % | 93 → 98 % | 77 → 83 % |

- **Los efectos de campo arreglan lo que señalaban §5.38 (sin respuesta al clima) y la auditoría de §5.42 (anexo 3).** Contra clima y sol la vista previa cambia de
  formación más y mejor, y trae más a Arcanine-H (+10 a +15 pts).
- **BCMDF recupera y supera a la v2.1b.** El control sin efectos de campo (BCMDc) había perdido 5,1 pts contra sol
  frente a la v2.1b; BCMDF queda 4,8 pts por encima.
- **El costo está en trick room (−3,6, IC que no toca el 0).** BCMDF gana menos cuando cambia de formación contra trick
  room (77,3 → 69,9 %) y trae menos a Raichu (24 → 17 %). No es una regla pre-registrada y R-F2 se cumple en el total
  de las 3 clases, pero la pérdida es real y va al FODA de F como debilidad a vigilar en el corte.
- S-F3 (+3,2 contra rivales M-D) es secundaria y no tiene corrección por las demás secundarias.

**Hipótesis:**

| Id | Hipótesis | Veredicto |
|---|---|---|
| H-F1 | R-F1 | ✅ |
| H-F2 | R-F2 | ✅ |
| H-F3 | S-F2 | ✅ |
| H-F4 | Arcanine-H contra sol ≥ 15 pts más que en BCMDc | ✅, en el límite (80 → 95 %, porcentajes redondeados) |
| H-F5 | R-F3 | ✅ |
| H-F6 | Sin retroceso frente a BCMDv21 en N2sol | ✅ (cota +2,8) |

**Siguiente paso** (regla de §4.48). **BCMDF mejora**, así que `obs_field` pasa a la vista previa de la línea M-D. El
afinado conjunto de vista previa y combate que proponía §4.48 lo cubre ya el corte §4.54: la cola del corte arrancó
con `vista previa vigente con efectos de campo=1` y reentrena pv1 y pv2 con su pool. La pérdida en trick room se sigue
allí, en la matriz por arquetipo.

### 5.47 Línea M-D v2 (md2): la regla de tailwind no mejora a BCMD (R-MW1 ❌), pero BCMDW supera a C5MD (R-MW3 ✅) (10-12-2026, código `e08ec4e`)

Pre-registro §4.47. Son 6 entrenamientos y 162 evaluaciones, todos con rc = 0. Partidas nuevas, las mismas para los tres
brazos.

**BCMD → BCMDW (¿suma la regla de tailwind?)**

| Regla | Pares | BCMD | BCMDW | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-MW1a: N2a tailwind** | 1 440 | 67,2 % | 67,8 % | +0,7 [−2,3, +3,5] | p = 0,337 | ❌ |
| **R-MW1b: tailwind contra `htw_md`** | 720 | 67,5 % | 66,9 % | −0,6 [−4,9, +3,8] | p = 0,625 | ❌ |
| **R-MW2: N2a 3 clases sin retroceso** | 4 320 | 70,6 % | 71,4 % | +0,7 | cota −0,6 > −1,5 | ✅ |
| **R-MW2: N2b sin retroceso** | 4 800 | 84,4 % | 84,6 % | +0,2 | cota −0,9 > −1,5 | ✅ |
| S-MW1: N2a 3 clases mejora | 4 320 | 70,6 % | 71,4 % | +0,7 [−0,9, +2,4] | p = 0,196 | ❌ |
| S-MW2: N2c | 720 | 71,8 % | 73,3 % | +1,5 | cota −1,6 > −1,5 | ❌ |
| S-MW3: trick room sin retroceso | 1 440 | — | — | −1,4 | cota −3,7 > −1,5 | ❌ |
| S-MW4: N2md mejora | 1 440 | — | — | +3,0 [+0,1, +5,8] | p = 0,024 | ✅ |

La regla estuvo activa: tailwind rival en el 84,7–85,0 % de las partidas contra `htw_md` (se pedía ≥ 60 %).

**C5MD → BCMDW (¿entrenar con el BC mejora a PPO ante arquetipos?)**

| Regla | Pares | C5MD | BCMDW | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-MW3: N2a 3 clases** | 4 320 | 68,8 % | 71,4 % | **+2,6 [+0,9, +4,3]** | p = 0,0011 | ✅ |
| **R-MW3: N2b sin retroceso** | 4 800 | 84,0 % | 84,6 % | +0,6 | cota −0,4 > −1,5 | ✅ |
| N2c (descriptivo) | 720 | 70,6 % | 73,3 % | +2,8 | cota −0,6 | — |

Por clase: trick room +5,3 [+2,4, +8,1]; tailwind +1,7 [−1,0, +4,4]; clima +0,8 [−2,5, +3,6].

**Por corrida, N2a de las 3 clases** (descriptivo, `md2_runs.py`; la t usa las 6 corridas como unidad):

| Comparación | s0 | s1 | s2 | s10 | s11 | s12 | Media | t(5) |
|---|---|---|---|---|---|---|---|---|
| C5MD → BCMDW | −0,3 | +5,0 | +4,0 | +2,2 | +0,1 | +4,6 | **+2,6** | 2,80 |
| C5MD → BCMD | +0,1 | +7,2 | +1,0 | +1,2 | −2,6 | +4,3 | +1,9 | 1,34 |
| BCMD → BCMDW | −0,4 | −2,2 | +3,1 | +1,0 | +2,8 | +0,3 | +0,7 | 0,91 |

**C5MD → BCMD con las partidas de md1 y md2 juntas** (descriptivo y posterior a los datos: son los mismos checkpoints):
total +1,6 [+0,4, +2,7]; trick room +6,9 [+5,0, +8,8]; clima −2,5 [−4,6, −0,4]; tailwind +0,3 [−1,8, +2,4].

- **La regla de tailwind no mejora tailwind.** Ni contra H 2.3 y `htr_md` ni contra el rival que sí juega ese plan. El
  mecanismo tampoco aparece: el Fake Out del turno 1 al que pone el tailwind no sube (18,2 % → 13,6 %; en M-C subió).
- **Con la receta combinada sí se cumple la pregunta del baseline 5 en M-D** (R-MW3): PPO entrenado con el BC supera al
  que se entrena sin él, sin retroceso general. Ninguna de las 6 corridas retrocede más de 0,3 pts, y la diferencia se
  mantiene con la corrida como unidad (t = 2,80, p bilateral ≈ 0,04).
- **R-MW3 ✅ no prueba que BCMDW sea mejor que BCMD.** La diferencia directa es +0,7 y no es significativa. La ganancia
  frente a C5MD viene sobre todo de lo que ya tenía BCMD (trick room).
- S-MW4 (+3,0 contra equipos M-D) es secundaria y no tiene corrección por las demás secundarias.
- Trick room: con −1,4 y cota −3,7 no se puede descartar que la regla nueva le quite algo.

**Hipótesis:** H-MW1 ❌, H-MW2 ✅, H-MW3 ✅, H-MW4 ❌, H-MW5 ❌.

**Siguiente paso** (regla de §4.47): R-MW1 no se cumple, así que **BCMD sigue como base** y `trtw` queda solo como
herramienta de evaluación (`htw_md`). md3 ya usa los checkpoints de BCMD, así que no cambia. En el borrador de G y H
(§4.49), tailwind queda fuera del plan propio.

### 5.46 Línea M-D (md1): la receta BC no supera a C5 en el total (R-MD1 ❌); mejora trick room (09-12-2026, código `e08ec4e`)

Pre-registro §4.46. Son 12 entrenamientos y 144 evaluaciones, todos con rc = 0 (los incidentes previos y el reinicio del
servidor están en el historial). Configuración de las reglas condicionales: compañero BC6TR, sin apoyo al TR y currículo
de TR 0 en `pvMD`.

**R-MD1: C5MD → BCMD**

| Regla | Pares | C5MD | BCMD | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-MD1: N2a 3 clases** | 4 320 | 68,6 % | 69,8 % | +1,3 [−0,4, +3,0] | b/c = 682/737, p = 0,076 | ❌ |
| **R-MD1: N2b sin retroceso** | 4 800 | 83,8 % | 83,6 % | −0,1 | cota −1,2 > −1,5 | ✅ |
| S-MD1: N2md (solo rivales M-D) | 1 440 | 71,7 % | 72,2 % | +0,5 [−2,2, +3,3] | p = 0,387 | ❌ |
| S-MD2: N2c | 720 | 71,8 % | 72,6 % | +0,8 | cota −2,3 > −1,5 | ❌ |

**S-MD3: BC6TRmc → BCMD** (reentrenar en M-D frente a transferir los checkpoints M-C)

| Bloque | Pares | BC6TRmc | BCMD | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| N2a 3 clases | 4 320 | 66,1 % | 69,8 % | +3,8 [+2,0, +5,4] | p < 0,0001 | ✅ |
| N2b | 4 800 | 82,1 % | 83,6 % | +1,6 | cota +0,4 | ✅ |
| N2md | 1 440 | 67,2 % | 72,2 % | +5,0 [+1,9, +8,1] | p = 0,0009 | ✅ |

**Desglose de C5MD → BCMD en N2a** (descriptivo, sin corrección por comparaciones múltiples; `md1_breakdown.py`):

| Corte | Pares | C5MD | BCMD | Diferencia (IC 95 %) |
|---|---|---|---|---|
| **Trick room** | 1 440 | 70,1 % | 77,1 % | **+7,0 [+4,3, +9,7]** |
| Clima | 1 440 | 68,0 % | 65,2 % | −2,8 [−5,8, +0,4] |
| Tailwind | 1 440 | 67,6 % | 67,2 % | −0,4 [−3,3, +2,7] |
| H 2.3 | 2 160 | 75,2 % | 75,1 % | −0,0 [−2,3, +2,3] |
| `htr_md` | 2 160 | 61,9 % | 64,5 % | +2,6 [−0,0, +5,2] |
| Equipos rivales M-C | 3 564 | 69,8 % | 70,0 % | +0,2 [−1,7, +2,0] |
| Equipos rivales M-D | 756 | 62,6 % | 69,0 % | +6,5 [+2,1, +10,8] |
| Clima, equipos M-C | 1 116 | 70,0 % | 65,3 % | −4,7 [−8,1, −1,2] |
| Clima, equipos M-D | 324 | 61,1 % | 64,8 % | +3,7 [−2,8, +10,2] |

Por corrida: s0 +0,0; s1 +6,4; s2 −1,5; s10 +1,0; s11 −4,2; s12 +6,0.

- **R-MD1 no se cumple.** En M-D no queda demostrado que entrenar con el BC haga mejor a PPO ante los tres arquetipos
  juntos. El estimado (+1,3) es menor que en M-C (R-D3: +2,2) y el intervalo incluye el 0.
- **La ganancia está en trick room** (+7,0, contra los dos rivales), que es lo que apuntan el currículo de TR y la regla
  `tr` del compañero. En clima hay una caída probable (−2,8) y en tailwind no cambia nada.
- El efecto varía mucho entre corridas (de −4,2 a +6,4). Los intervalos por partida no incluyen esa variación, así que
  son optimistas.
- **Equipos M-D: evidencia mixta.** En N2a la diferencia es +6,5, pero N2md, el bloque pre-registrado para esa pregunta,
  da +0,5. El corte de N2a es posterior a los datos y sale de pocos equipos repetidos. No se concluye una mejora.
- **Reentrenar en M-D sí suma** frente a transferir los checkpoints M-C (S-MD3 ✅ en los tres bloques). BC6TRmc usa además
  la vista previa v2.1b, así que la comparación mezcla el combate con la vista previa. En clima el sentido es el contrario
  (−3,6 [−6,7, −0,6]): reentrenado pierde más.
- **La vista previa no explica la caída en clima de BCMD frente a C5MD.** Los dos brazos usan la misma `pvMD`
  (`obs_field = False`, sin efectos de campo cruzados), así que esa diferencia sale de la política de combate. Además,
  C5MD con `pvMD` queda casi igual que BC6TRmc con la v2.1b en clima (68,0 % y 68,8 %).
- md3 (§4.48) mide si una vista previa con efectos de campo sube el nivel de BCMD en clima. No mide por qué BCMD cae
  frente a C5MD.

**Hipótesis:** H-MD1 ❌ (se esperaba ~40 %), H-MD2 ❌ (~25 %), H-MD3 ✅ (~45 %).

**Siguiente paso** (regla de §4.46): R-MD1 no se cumple, así que la receta BC no pasa sola a ser la base de la línea M-D
y decide el usuario. md2 y md3 siguen como estaban pre-registradas: ninguna depende de que R-MD1 se cumpla.

### 5.45 BC13: dejar fuera a Primarina contra sol no mejora (R-P1 ❌) (07-12-2026, código `23c53de`)

Pre-registro §4.45. Son 12 evaluaciones (BC6TR × 6 corridas, con Primarina y sin ella, contra los equipos de clima de
`eval` que ponen sol), todas con rc = 0.
- Incidente declarado: el puerto 8765 estaba tomado por un servicio ajeno. Las 5 evaluaciones lanzadas en él fallaron
  con HTTP 404 y se repitieron con 5 puertos (8760–8764), con las mismas semillas.

| Regla | Pares | Con Primarina (v2.1b) | Sin Primarina | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-P1: sin Primarina mejora** | 1 440 | 72,6 % | 70,4 % | −2,2 [−5,6, +1,1] | b/c = 306/274, p = 0,91 (bilateral 0,198) | ❌ |
| H 2.3 (secundaria) | 720 | 68,8 % | 77,9 % | +9,2 [+4,7, +13,6] | p = 0,0001 | — |
| `htr_arq` (secundaria) | 720 | 76,5 % | 62,9 % | −13,6 [−17,9, −9,0] | — | — |

Por corrida (con → sin): s0 83,8 → 69,6; s1 72,1 → 78,3; s2 73,3 → 70,8; s10 65,4 → 66,7; s11 76,2 → 67,5;
s12 65,0 → 69,6.

**Mecanismo** (descriptivo):

| Brazo | Sol rival puesto | Victoria con sol / sin sol | Traídos (% de partidas) |
|---|---|---|---|
| Con Primarina | 65,2 % | 73,1 % / 71,9 % | Staraptor 100, Arcanine-H 99, Primarina 80, Rillaboom 57, Gholdengo 45 |
| Sin Primarina | 65,7 % | **60,4 %** / 89,7 % | Staraptor 100, Arcanine-H 93, Gholdengo 92, Rillaboom 84 |

- **R-P1 no se cumple.** Primarina no es un error contra sol: sin ella, el agente pierde mucho más cuando el sol llega a
  ponerse (60,4 % frente a 73,1 %).
- El efecto depende del rival. Sin Primarina se gana más contra H 2.3 (+9,2) y bastante menos contra `htr_arq`
  (−13,6). En la suma no hay ganancia.
- Arcanine-H ya va en el 99 % de las partidas con la v2.1b. Por eso la pérdida de los reentrenados de BC12 (anexo a
  §5.44) no está en "Primarina en vez de Arcanine-H", sino en vistas previas que dejan a Arcanine-H.
- **Según la regla de §4.45, R-P1 ❌ implica "no se toca la vista previa por el sol".**
- **Desvío declarado:** la línea M-D v3 (§4.48, opción 2) la pidió el usuario el 07-12-2026, antes de este resultado,
  a partir del diagnóstico de BC12. No se apoya en R-P1, sino en que las vistas previas reentrenadas pierden contra sol
  sin efectos de campo.
  - BC13 apunta en la misma dirección: la v2.1b sin reentrenar (con Primarina y Arcanine-H) ya gana el 72,6 % contra
    sol, y el problema aparece al reentrenar.
  - La lectura de §4.48 no cambia: R-F1 y R-F2 deciden.
  - Queda como riesgo nuevo que una vista previa con efectos de campo vea a Primarina debilitada por el sol y la deje
    fuera, que es justo lo que BC13 muestra que cuesta. El mecanismo de md3 informa el porcentaje de partidas con
    Primarina.

### 5.44 BC12: ni la vista previa ante TR ni el apoyo al TR mejoran; los dos empeoran trick room (07-12-2026, código `f880cf5`)

Pre-registro §4.44. Base BC6TR (6 corridas de BC10). 30 combinaciones evaluadas con las mismas partidas (semilla
17000 + 1000·índice). La cola terminó a las 12:51 sin errores.

**Parte T: vista previa ante TR (BC6TR con v2.1b → con `pvTR`)**

| Regla | Pares | v2.1b | `pvTR` | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-T1: N2a trick room** | 1 440 | 73,6 % | 70,7 % | −2,9 [−6,0; −0,2] | p = 0,98 | ❌ |
| **R-T2: N2a 3 clases sin retroceso** | 4 320 | 73,1 % | 68,9 % | −4,2 | cota −5,6 | ❌ |
| **R-T2: N2b sin retroceso** | 4 800 | 84,4 % | 83,1 % | −1,2 | cota −2,3 | ❌ |
| R-T3: `pvC` → `pvTR` en trick room | 1 440 | 74,0 % | 70,7 % | −3,3 [−6,2; −0,5] | p = 0,99 | ❌ |
| N2c (secundaria) | 720 | 74,2 % | 69,4 % | −4,7 | cota −8,1 | ❌ |

**La vista previa ante TR no mejora: empeora todas las clases** (clima −6,1, trick room −2,9, tailwind −3,5). R-T3
muestra que la pérdida es del currículo: `pvTR` queda por debajo de `pvC`, que se reentrenó igual pero sin currículo.

**Parte S: apoyo al TR en el BC (BC6TR → BC6TRS)**

| Regla | Pares | BC6TR | BC6TRS | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-S1: N2a trick room** | 1 440 | 73,6 % | 70,8 % | −2,8 [−5,5; −0,1] | p = 0,98 | ❌ |
| **R-S2: N2a 3 clases sin retroceso** | 4 320 | 73,1 % | 70,6 % | −2,5 | cota −3,8 | ❌ |
| **R-S2: N2b sin retroceso** | 4 800 | 84,4 % | 84,3 % | −0,0 | cota −1,0 | ✅ |
| N2c (secundaria) | 720 | 74,2 % | 71,7 % | −2,5 | cota −5,7 | ❌ |
| **R-S3: C5 → BC6TRS, N2a 3 clases** | 4 320 | 70,4 % | 70,6 % | +0,3 [−1,3; +1,9] | p = 0,38 | ❌ |
| R-S3: N2b | 4 800 | 83,8 % | 84,3 % | +0,5 | cota −0,5 | ✅ |

**El apoyo al TR no mejora** y R-S3 no se cumple. Entrenar contra un TR protegido no le enseña al agente a cortarlo
mejor: trick room baja −2,8 frente a BC6TR.
- Frente a C5, BC6TRS gana en trick room (+5,2) pero pierde en clima (−5,2).

**Descriptivo (mismas partidas):** C5 → BC6TR en N2a de las 3 clases da 70,4 → 73,1 % (+2,7). La ventaja de BC6TR
sobre C5 (R-D3, §5.42) aparece de nuevo con partidas nuevas.

**Mecanismo** (descriptivo, `htr_arq` en trick room, 720 partidas por brazo):

| Brazo | Victoria | Con / sin bloqueo | KO al que pone antes del TR (sin bloqueo) | Lentos / rápidos traídos |
|---|---|---|---|---|
| C5 | 50,1 % | 47,8 / 55,6 % | 23,1 % | 61,1 / 74,0 % |
| BC6TR | 63,2 % | 59,3 / 72,2 % | 17,1 % | 60,8 / 70,6 % |
| BC6TRpvC | **80,1 %** | 75,2 / 91,7 % | 16,7 % | 66,6 / 58,7 % |
| BC6TRpvTR | 62,4 % | 63,1 / 60,6 % | 0,0 % | 67,9 / 64,4 % |
| BC6TRS | 58,1 % | 58,9 / 56,0 % | 28,2 % | 60,2 / 69,3 % |

- `pvC` (vista previa reentrenada sin currículo) gana mucho contra `htr_arq` en trick room (80 % frente a 63 %), pero
  en N2a trick room queda igual que v2.1b (74,0 frente a 73,6 %). Es decir, pierde contra H 2.3 lo que gana contra el
  BC: es un intercambio, no una mejora. Es un dato post hoc y no se usa para decidir.
- `pvTR` trae más lentos (+7 pts) y menos rápidos (−6 pts), en la dirección esperada pero por debajo de los +10 de
  H-T3, y aun así pierde.

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-T1 (R-T1) | ~40 % | ❌ (en contra) |
| H-T2 (R-T2) | ~55 % | ❌ |
| H-T3 (`pvTR` trae +10 pts de lentos) | ~60 % | ❌ (+7) |
| H-S1 (R-S1) | ~30 % | ❌ (en contra) |
| H-S2 (R-S2) | ~65 % | ❌ (N2b sí, N2a no) |
| H-S3 (R-S3) | ~45 % | ❌ |

**Siguiente paso fijado (§4.44):** ninguna parte mejora, así que el hueco frente a TR con bloqueo sigue en el juego
durante el TR. Decide el usuario. **Efecto en la línea M-D (§4.46):** por las reglas condicionales, md1 usa BC6TR como
compañero (sin apoyo) y la vista previa `pvMD` sin currículo de TR. La versión 2 (§4.47) hereda lo mismo.

#### Anexo a §5.44: diagnóstico con las repeticiones existentes (07-12-2026, descriptivo y post hoc, `bc12_diag.py` `a9c76b7`)

Pedido del usuario: entender por qué ninguna parte de BC12 mejoró, sin entrenar nada. Se compararon pares por partida
(mismo equipo rival, semilla y rival) frente a BC6TR, con las repeticiones N2a de las 6 corridas.

**1. Parte T: la pérdida está entera en las partidas donde la vista previa cambió de formación, y sobre todo contra sol.**

| Brazo | Clase | % de partidas con otra formación | Victoria con la misma (BC6TR / brazo) | Victoria con otra (BC6TR / brazo) |
|---|---|---|---|---|
| `pvTR` | clima | 45,8 % | 76,0 / 79,6 % | 77,9 / **60,3 %** |
| `pvTR` | trick room | 50,0 % | 73,5 / 72,1 % | 73,8 / 69,3 % |
| `pvTR` | tailwind | 72,5 % | 77,8 / 75,5 % | 65,4 / 61,4 % |
| `pvC` | clima | 68,3 % | 77,0 / 79,2 % | 76,8 / **57,2 %** |
| `pvC` | trick room | 60,0 % | 78,1 / 74,7 % | 70,6 / 73,6 % |

- Contra **sol** (384 partidas por brazo): BC6TR 66,7 %, `pvTR` **43,2 %**, `pvC` **34,4 %**. Contra lluvia, `pvTR`
  queda igual (81,9 frente a 81,8 %).
- En clima, las vistas previas reentrenadas dejan a **Arcanine-H** (`pvC` −40 pts, `pvTR` −17), el contraataque de Roca y
  Fuego contra Charizard-Mega-Y. Traen más **Gholdengo** (Acero; `pvTR` +20) y **Rillaboom** (Planta; `pvC` +23), los
  dos débiles al Fuego potenciado por el sol.
- Es lo que predice la auditoría de Mega (anexo 3 de §5.42): la vista previa no aplica el clima rival a los movimientos,
  así que no ve cuánto pega el Fuego bajo sol. Reentrenarla con más presión la empuja a elecciones que empeoran ese
  punto ciego.
- `pvC` (sin currículo) gana mucho contra `htr_arq` en trick room (75,2 % con bloqueo frente a 59,3 %): abre con
  Staraptor y Gholdengo (+30 pts cada uno) y deja de abrir con Raichu (−30). Como N2a trick room queda igual (74,0 frente
  a 73,6 %), pierde contra H 2.3 lo que gana contra el BC.

**2. El currículo de TR cambió el plan contra trick room: acepta el TR en lugar de presionar a quien lo pone.**

| Brazo | Bloqueo | Victoria | TR activado | KO al que pone antes del TR |
|---|---|---|---|---|
| BC6TR | con (504) | 59,3 % | 99,4 % | 0,6 % |
| BC6TR | sin (216) | 72,2 % | 82,9 % | 17,1 % |
| `pvTR` | con | **63,1 %** (+3,8) | 99,4 % | 0,6 % |
| `pvTR` | sin | **60,6 %** (−11,6) | 100,0 % | **0,0 %** |

- Con bloqueo (el TR es inevitable), traer lentos ayuda: +3,8.
- Sin bloqueo, `pvTR` ya no llega nunca al KO previo a quien pone el TR. En las partidas que BC6TR ganaba y `pvTR`
  pierde, BC6TR había logrado ese KO en el 28 % y `pvTR` en el 0 %.
- La vista previa necesitaría decidir **según** haya o no bloqueador; el currículo, en cambio, desplazó toda la
  elección hacia un solo plan.

**3. Parte S: el apoyo al TR cambió el combate, no las formaciones (son idénticas en el 100 % de los pares).**
- Sin bloqueo, BC6TRS pierde 52 pares y gana 17 frente a BC6TR.
- BC6TRS ataca más a quien pone el TR antes de que salga (0,40 frente a 0,23 ataques por partida) y lo mata más
  (28,2 frente a 17,1 %). Pero cuando el TR sale igual, juega peor: en los pares que pierde, el TR se activó en los dos
  brazos en el 100 %, y cambia menos durante el TR (0,21 frente a 0,33 por partida).
- Lectura: entrenar contra un TR protegido le enseñó a volcarse sobre quien lo pone; contra un rival sin apoyo, ese
  esfuerzo sale caro cuando no alcanza.
- En clima, BC6TRS pierde contra lluvia (75,6 frente a 81,8 %) y sin clima rival (66,8 frente a 76,3 %), pero gana
  contra sol (74,2 frente a 66,7 %). Apoya en parte la hipótesis de desplazamiento por exposición.
- Por rival, pierde sobre todo contra el BC en trick room (−5,1).

**4. Dato lateral:** con la misma vista previa (v2.1b), BC6TR rinde peor que C5 contra sol (66,7 frente a 76,0 %, 384
pares). Entrenar con el BC y el currículo de TR ya había costado algo contra sol.

**Conclusiones** (descriptivas; orientan, no deciden):
- El fracaso de la parte T es de **la vista previa contra sol** (efectos de campo ausentes) y de **un plan único contra
  TR** que no distingue si hay bloqueador. No es de desplazamiento del aprendizaje del combate: la red de combate es la
  misma.
- El fracaso de la parte S es de **comportamiento aprendido contra un compañero que el rival de evaluación no imita**.
  Se descarta.
- Las vistas previas reentrenadas sí encuentran valor contra TR (`pvC` +16 pts contra `htr_arq` con bloqueo), pero lo
  pagan contra sol. Una vista previa que aplique los efectos de campo podría quedarse con lo primero sin lo segundo.
  Es la "opción 2" (efectos de campo en la vista previa), que pasa a ser la mejora más respaldada; BC13 la mide
  indirectamente.

### 5.43 BC11: la regla de tailwind no mejora a BC6T (R-W1 ❌), pero BC6TW > C5 (R-W3) se cumple (06-12-2026, código `02a8b6b`, informe `90ca7b6`)

Pre-registro §4.43. 6 corridas BC6TW (semillas 0, 1, 2, 10, 11, 12) frente a BC6T y C5 de las mismas semillas. Los
18 checkpoints se evaluaron de nuevo con las mismas partidas. La cola terminó a las 23:04. Su informe falló por el
desborde binomial ya conocido (código viejo) y BC12 lo rehizo a las 23:06 con el código corregido (`90ca7b6`).

**Comprobación de la regla:** el tailwind rival se activa contra `htw_arq` en el 92,4 / 89,6 / 79,7 % de las
partidas (C5 / BC6T / BC6TW), con decisiones forzadas en los 3 brazos. La regla funciona, así que R-W1b es informativa.

| Regla | Pares | BC6T | BC6TW | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-W1a: N2a tailwind (H 2.3 + `htr_arq`)** | 1 440 | 67,9 % | 70,7 % | +2,8 [−0,1; +5,6] | b/c = 196/236, p = 0,030 | ❌ (Holm: pedía < 0,025) |
| **R-W1b: tailwind contra `htw_arq`** | 720 | 58,5 % | 61,9 % | +3,5 [−1,2; +8,1] | b/c = 132/157, p = 0,079 | ❌ |
| **R-W2: N2a 3 clases sin retroceso** | 4 320 | 71,9 % | 72,8 % | +0,9 | cota −0,5 > −1,5 | ✅ |
| **R-W2: N2b sin retroceso** | 4 800 | 85,0 % | 84,9 % | −0,2 | cota −1,2 > −1,5 | ✅ |
| S1: N2a 3 clases mejora | 4 320 | 71,9 % | 72,8 % | +0,9 [−0,7; +2,5] | p = 0,15 | ❌ |
| S2: N2c series | 720 | 73,3 % | 70,6 % | −2,8 | cota −5,9 | ❌ |

**BC6TW mejora a BC6T (R-W1 y R-W2): no.** El tailwind sube en las dos pruebas (+2,8 y +3,5 pts), pero ninguna
pasa Holm. R-W1a quedó cerca: p = 0,030 frente a 0,025.

**R-W3, pregunta del baseline 5 (C5 → BC6TW):**

| Indicador | Pares | C5 | BC6TW | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| N2a 3 clases | 4 320 | 70,2 % | 72,8 % | **+2,6** [+0,9; +4,2] | p = 0,0012 | ✅ |
| N2b | 4 800 | 83,8 % | 84,9 % | +1,0 | cota +0,0 > −1,5 | ✅ |
| N2c (descriptivo) | 720 | 67,4 % | 70,6 % | +3,2 | cota +0,1 | — |

**R-W3 se cumple:** entrenar con el BC con la regla de tailwind hace mejor a PPO ante arquetipos que el control sin BC.
- Por clase (C5 → BC6TW): clima −0,1 [−2,8; +2,6]; trick room +3,5 [+0,6; +6,4]; tailwind +4,4 [+1,6; +7,2];
  tailwind contra `htw_arq` +8,5 [+4,0; +13,1].
- Referencia C5 → BC6T con las mismas partidas: +1,7 [+0,1; +3,4].
- Es la segunda vez que la pregunta del baseline 5 se responde que sí con una receta BC; la primera fue BC6TR en
  §5.42 (+2,2, p = 0,005).

**Mecanismo** (descriptivo, clase tailwind, BC6T → BC6TW): 5 de las 6 direcciones fijadas se cumplen en los dos rivales.

| Medida | `htr_arq` | `htw_arq` |
|---|---|---|
| Fake Out t1 al que pone (si puede) | 19,2 → **34,7 %** | 20,1 → **37,4 %** |
| KO al que pone en t ≤ 2 | 31,8 → 37,1 % | 34,3 → 40,3 % |
| Tailwind propio con el rival activo | 5,4 → 5,8 % | 26,8 → 28,5 % |
| % de turnos de TW rival con velocidades igualadas | 11,2 → 13,4 % | 16,7 → 19,5 % |
| % de ataques al que aprovecha durante el TW | 63,6 → 57,4 % (✗) | 62,3 → 64,0 % |
| Brecha de victoria con / sin TW rival | 5,2 → 4,7 pts | 33,0 → 25,4 pts |

- BC6TW aprendió a cortar el tailwind antes de que salga: casi duplica el Fake Out al que lo pone y mata más a ese
  Pokémon en los dos primeros turnos.
- Por eso el tailwind rival se activa menos contra BC6TW (79,7 % frente a 89,6 %).

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-W1 (R-W1) | ~40 % | ❌ (cerca en N2a) |
| H-W2 (R-W2) | ~65 % | ✅ |
| H-W3 (tailwind propio > 10 % contra `htw_arq`) | ~35 % | La premisa era errónea: contra `htw_arq` ya era 23–27 % en los 3 brazos; BC6TW sube +1,7 pts. Contra `htr_arq` queda en 5,8 % |
| H-W4 (S1) | ~20 % | ❌ |
| H-W5 (R-W3) | ~35 % | ✅ |

**Siguiente paso fijado (§4.43):** R-W1 no se cumple, así que exponer al agente a un tailwind bien ejecutado no basta
para superar a BC6T en tailwind. R-W3 sí se cumple: como en §5.42, una receta BC supera a C5. Para la línea M-D
(§4.46), la regla `trtw` no entra sola, y la regla condicional lo registra como "no mejora".

### 5.42 BC10, opción D: el currículo de TR no pasa R-D1, pero BC6TR > C5 (R-D3) se cumple (06-12-2026, código `a8e302a`, informe `90ca7b6`)

Pre-registro §4.42. 6 corridas por brazo (semillas 0, 1, 2, 10, 11, 12). C5, BC6T y BC6TR se evaluaron de nuevo en la
misma corrida (126 evaluaciones, todas con rc = 0).

**Incidente (no cambia datos ni criterios):**
- El informe de la cola falló por un desborde numérico en la prueba binomial: `2.0 ** n` no cabe en un float con
  n > 1023 pares discordantes.
- Corrección `90ca7b6` (división entera exacta) y el informe se rehízo sobre los mismos json.
- BC9 (p = 0,0514) y los informes anteriores no cambian: tenían n < 1024.

**Reglas (BC6T → BC6TR):**

| Regla | Pares | BC6T | BC6TR | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **R-D1: N2a trick room** | 1 440 | 70,0 % | 71,7 % | +1,7 [−1,3, +4,7] | McNemar b/c = 228/253, p = 0,137 | ❌ |
| **R-D2: N2a 3 clases sin retroceso** | 4 320 | 71,6 % | 72,8 % | +1,2 | cota −0,3 > −1,5 | ✅ |
| **R-D2: N2b sin retroceso** | 4 800 | 85,1 % | 85,6 % | +0,5 | cota −0,5 > −1,5 | ✅ |
| S1: N2a 3 clases mejora | 4 320 | 71,6 % | 72,8 % | +1,2 [−0,5, +2,8] | p = 0,093 | ❌ |
| S2: N2c series | 720 | 71,5 % | 74,9 % | +3,3 | cota +0,2 > −1,5 | ✅ |

**BC6TR no mejora a BC6T** (R-D1 no se cumple).

**R-D3 (pregunta del baseline 5, C5 → BC6TR):**

| Indicador | Pares | C5 | BC6TR | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| N2a 3 clases | 4 320 | 70,6 % | 72,8 % | **+2,2 [+0,5, +3,8]** | **p = 0,0053** | ✅ |
| N2b | 4 800 | 82,8 % | 85,6 % | +2,8 | cota +1,8 > −1,5 | ✅ |
| N2c (descriptivo) | 720 | 67,5 % | 74,9 % | +7,4 | cota +4,2 | — |

- **R-D3 se cumple:** con la regla pre-registrada, entrenar con el BC (BC6TR) hace mejor a PPO ante arquetipos que C5.
- Por clase (C5 → BC6TR): clima +0,5 [−2,2, +3,3]; **trick room +3,9 [+0,8, +6,9]**; tailwind +2,2 [−0,7, +5,0].
- Referencia en la misma corrida, C5 → BC6T: +1,0 [−0,6, +2,8]. La ventaja sobre C5 se reparte entre las dos piezas
  (turnos en la observación y currículo), y ninguna es significativa por separado.

**Detalle:**
- Por rival × clase (BC6TR − BC6T): `htr_arq` en trick room +7,1; H 2.3 en trick room −3,6. El currículo ayuda contra
  el BC, que es el rival con el que se entrenó, pero no se transfiere a H 2.3.
- Trick room por corrida (BC6T → BC6TR): s0 78,3 → 64,6; s1 72,5 → 76,2; s2 66,7 → 74,6; s10 64,2 → 78,3;
  s11 64,6 → 67,9; s12 73,8 → 68,8. Sube en 4 de 6 corridas, con mucha variación entre corridas.

**Mecanismo contra `htr_arq` en trick room** (descriptivo, direcciones de §4.42):

| Medida | BC6T | BC6TR | Esperado | ¿Se movió así? |
|---|---|---|---|---|
| Victoria | 54,6 % | 61,7 % | ↑ | sí |
| Fake Out t1 al que pone (si puede) | 0,0 % | 0,0 % | ↑ | no |
| Fake Out t1, a cualquiera (si puede) | 23,3 % | 43,3 % | ↑ | sí |
| Durante TR: % ataques al que lo pone | 38,8 % | 42,7 % | ↓ | no |
| Durante TR: % prioridad | 1,8 % | 2,3 % | ↑ | apenas |
| Durante TR: % Protect | 35,4 % | 39,2 % | ↓ | no |
| Durante TR: daño a los demás / partida | 104 | 96 | ↑ | no |
| TR activado en el turno 1 | 89,2 % | 94,0 % | ↓ | no |

- **H-D3 no se cumple:** el Fake Out al que pone sigue en 0 %. BC6TR usa más Fake Out en el turno 1, pero contra el
  otro rival.
- La victoria contra `htr_arq` en TR sube 7 pts sin una conducta clara detrás. Puede ser que el agente reconozca los
  equipos TR de entrenamiento (13), pero los de `eval` no se vieron.

**Nota posterior sobre el mecanismo (06-12-2026, revisión de los equipos; descriptiva):** el 0 % de Fake Out al que
pone el TR **no es una falla clara del agente**.
- La mayoría de los que ponen el TR bloquean la prioridad:
  - Farigiraf con Armor Tail bloquea la prioridad contra todo su bando;
  - Indeedee-F con Psychic Surge bloquea la prioridad contra objetivos en tierra.
- Equipos trick room con un bloqueador de prioridad: 9 de 13 en `train` y 7 de 10 en `eval`. En 8 / 13 y 4 / 10, todos
  los que ponen el TR son bloqueadores.
- La observación ya marca esa prioridad anulada (`observation.py`, `_PRIORITY_BLOCK`). Así, evitar Fake Out, Extreme
  Speed y Grassy Glide en esos casos es correcto, y explica también la prioridad baja bajo TR (0–2 %).
- **`tr_phase` contaba "si puede" sin descontar los bloqueos**, así que las medidas de Fake Out y de prioridad de §4.42
  (y del anexo de §5.40) sobrestiman las oportunidades. La dirección "Protect ↓" también es discutible: con Protect y
  cambios se gastan turnos de TR, que es una respuesta humana común.
- Además, 11 de 13 equipos TR de `train` (8 de 10 en `eval`) llevan su propio Fake Out para proteger al que pone el TR.

**Hipótesis:** H-D1 ❌, H-D2 ✅, H-D3 ❌, H-D4 ❌, H-D5 ✅.

**Siguiente paso** (§4.42): R-D1 no se cumple, así que el currículo de exposición no basta para trick room y decide el
usuario. El caso "R-D1 ❌ y R-D3 ✅" no estaba en la lista de siguientes pasos; se informa sin elegir receta. BC11
(§4.43, tailwind) sigue en curso con BC6T como base.

#### Anexo a §5.42: reanálisis de trick room con `tr_phase` v2 y propuestas implementadas (06-12-2026, código `5e674a2`)

Pedido del usuario: rehacer el análisis de TR descontando los bloqueos de prioridad, e implementar las mejoras
propuestas para PPO y el BC. Logs de BC10: 6 corridas × 120 partidas por rival en la clase trick room. Es descriptivo.

**Turno 1 según el bloqueo de prioridad, contra `htr_arq`** (bloqueo = Armor Tail / Queenly Majesty / Dazzling en el
bando rival, o Psychic Terrain activo, al empezar el turno 1):

| Medida | Bloqueo | C5 | BC6T | BC6TR |
|---|---|---|---|---|
| Partidas | con / sin | 504 / 216 | 504 / 216 | 504 / 216 |
| **Victoria** | con | 53 % | 55 % | 57 % |
| | sin | 51 % | 53 % | **72 %** |
| TR activado | con / sin | 97 / 76 % | 98 / 70 % | 99 / 82 % |
| Ataca al que pone en t1 / con los dos huecos | con | 50 / 17 % | 50 / 14 % | 50 / 7 % |
| KO al que pone antes del TR | con | 3 % | 2 % | 1 % |
| | sin | 24 % | 30 % | 18 % |
| Victoria con / sin ese KO (sin bloqueo) | sin | 98 / 37 % | 98 / 34 % | 95 / 67 % |
| Fake Out t1 si puede (a cualquiera) | sin | 0 % | 25 % | **83 %** |

**Lecturas:**
- **Con bloqueo (70 % de las partidas) el TR es casi inevitable.**
  - Se activa en el 97–99 % de las partidas, y el KO al que pone antes del TR es de 1–3 %: Farigiraf aguanta (Sitrus).
  - Atacar entre los dos al que pone en el turno 1 no paga. La victoria queda en 53–57 %: el margen está en cómo se
    juegan los turnos con TR y en qué se trae.
- **Sin bloqueo, BC6TR gana el 72 %** (frente a 51–53 %). Toda la mejora de BC6TR en TR está ahí.
  - Usa Fake Out en el turno 1 en el 83 % de las partidas en que puede, al compañero del que pone el TR.
  - El Fake Out al que pone sigue en 0 % porque en esos equipos suele ser Sinistcha, de tipo Fantasma e inmune a
    Fake Out.
  - Matar pronto al que pone vale mucho (95–98 % de victoria), pero BC6TR lo logra menos (18 %). Gana por otra vía.
- **La vista previa es igual en los tres brazos** (v2.1b congelada).
  - Contra TR trae a los rápidos: Arcanine-H 86–89 % y Staraptor 79–80 %. A los lentos: Primarina 75 %, Gholdengo
    65–68 %, Rillaboom 39–40 %.
  - Abre con Primarina + Raichu en el 40 % de las partidas. Bajo TR, los rápidos juegan en contra.
- **Durante el TR:** el 38–42 % de las acciones gastan el turno (Protect o cambio), pero casi sin cambios (0,2 por
  partida).
- H 2.3 casi no juega TR (lo activa en 36–41 % de las partidas, en el turno 1 en el 18–20 %), así que no informa sobre
  esto.

**Propuestas, según el reanálisis y el criterio del usuario:**

| Propuesta | Estado |
|---|---|
| Más variedad de equipos TR (PPO y BC) | **Descartada**: el usuario indica que el meta actual tiene poca variedad de TR |
| PPO: atacar entre los dos al que pone en el turno 1 | **No se implementa**: con bloqueo no paga, y sin bloqueo BC6TR ya gana el 72 %. Queda como medida de `tr_phase` |
| **PPO: vista previa ante TR** | **Implementada, apagada por defecto:** `PREVIEW_TR_CURRICULUM=p` en `team_preview_env.py`. Con prob. p, el rival de la vista previa es un equipo TR del grupo de entrenamiento (generador propio; con p = 0 el sorteo no cambia). Prueba `test_preview_tr_curriculum.py` |
| **BC: regla de apoyo al TR** | **Implementada, apagada por defecto:** `HUMAN_BC_TR_SUPPORT=1` en `foe.py`. Mientras la regla de plan fuerza Trick Room en un hueco, el otro hace Fake Out (solo en su primer turno) al rival más ofensivo que no sea Fantasma, o Follow Me / Rage Powder. Cuenta `apoyo` / `apoyo_no_legal` en `plan`. Prueba en `test_human_bc_hybrid.py` |
| Medición | `tr_phase` v2: bloqueo, ataques al que pone en t1, KO antes del TR, cambios y turnos gastados |

Ninguna se ha medido ni encolado. Para medirlas hace falta un pre-registro, después de BC11.

#### Anexo 2 a §5.42: la vista previa contra equipos de sol (06-12-2026, descriptivo)

Pregunta del usuario: contra un equipo de sol, ¿no convendría dejar fuera a Primarina? Su Agua pierde fuerza con sol, y
Charizard siempre megaevoluciona (Charizard-Mega-Y, con Drought). ¿La vista previa lo sabe?

**Qué ve la vista previa** (`team_preview_obs.py`):
- Con la hoja abierta ve el objeto del rival (Charizardite Y).
- Codifica la forma Mega efectiva: stats, tipos Fuego / Volador y la habilidad Drought, con su marca de "sol".
- Pero el perfil de los movimientos propios no aplica el clima del rival. El sol solo aparece como marca de habilidad
  del rival, y la red tiene que aprender la interacción sola.

**Qué hace** (logs de BC10, BC6TR, clase clima):

| Clima rival | Rival | Partidas | Victoria | Primarina traída | Primarina de entrada | Charizard rival |
|---|---|---|---|---|---|---|
| Lluvia | `htr_arq` | 498 | 85 % | 60 % | 33 % | 22 % |
| Lluvia | H 2.3 | 326 | 82 % | 47 % | 30 % | — |
| **Sol** | `htr_arq` | 222 | **67 %** | **100 %** | **100 %** | 100 % |
| **Sol** | H 2.3 | 162 | 79 % | **100 %** | **100 %** | 100 % |

- Todos los equipos de sol de `eval` usan Charizard-Mega-Y.
- **La vista previa no aprendió la interacción:** contra sol trae a Primarina y abre con ella siempre (las tres recetas
  usan v2.1b). Probablemente ve "Agua contra Fuego" y no el sol.
- **El sol es donde más pierde dentro de clima:** 67 % contra `htr_arq`, frente a 85 % con lluvia.
- **Es una asociación:** no hay partidas sin Primarina contra sol para comparar. Medir el efecto requiere forzar otra
  vista previa.
- La parte T de BC12 (`pvTR`) no toca esto: su currículo es solo de TR.

#### Anexo 3 a §5.42: auditoría de las Mega en la vista previa y en la observación de combate (06-12-2026)

Pregunta del usuario: casi siempre quien lleva una piedra Mega megaevoluciona. ¿El código aplica los efectos que trae
la Mega, como el sol de Charizard-Mega-Y? Y analizar también las Mega de la Regulación M-D.

**Mega en los equipos (Reg M-C, 300 equipos), agrupadas por su efecto:**

| Efecto de la habilidad Mega | Mega (apariciones `train` + `eval`) |
|---|---|
| **Pone clima** | Charizard-Mega-Y, Drought (31); Froslass-Mega, Snow Warning (14); Tyranitar-Mega, Sand Stream (13) |
| **Pone campo** | Raichu-Mega-X, Electric Surge (3) |
| **Aura para todo el campo** | Floette-Mega, Fairy Aura (96: sube los ataques Hada de los cuatro, también el Moonblast de Primarina) |
| Depende del clima | Swampert-Mega, Swift Swim (19); Meganium-Mega, Mega Sol (2) |
| Cambia tipo o daño de sus ataques | Salamence-Mega, Aerilate (136); Golisopod-Mega, Tough Claws (44); Raichu-Mega-Y, No Guard (45); Staraptor-Mega, Contrary (21); Gardevoir-Mega, Pixilate; Kangaskhan-Mega, Parental Bond; Mawile-Mega, Huge Power; y otras |
| Cambia de tipo al megaevolucionar | Golisopod (Bicho / Acero), Staraptor (Lucha / Volador), Charizard-Mega-X (Fuego / Dragón), Absol-Mega-Z (Siniestro / Fantasma), Meganium (Planta / Hada), Aggron (Acero) |

**Qué se aplica hoy:**

| Efecto | Vista previa | Observación de combate (calculadora real) |
|---|---|---|
| Forma Mega: stats, tipos y habilidad | ✅ (forma efectiva si lleva su piedra) | ✅ (forma efectiva, incluso antes de megaevolucionar) |
| Habilidades de daño propio (-ate, Tough Claws, Huge Power, Adaptability, Parental Bond…) | ✅ en la mayoría | ✅ |
| Fairy Aura de un Pokémon en el campo | ❌ solo para los ataques del propio Floette | ✅ (cualquiera de los cuatro, con su habilidad Mega) |
| **Clima / campo que pone una Mega, sobre los ataques de los demás** | ❌ solo como marca de habilidad; las matrices de daño y velocidad no lo aplican | ✅ cuando ya está en el campo; ❌ **en la decisión del turno en que la Mega aún no evolucionó** (el sol de Drought todavía no está) |
| Velocidad por clima (Swift Swim, Chlorophyll) | ❌ (solo marca) | ✅ cuando el clima está activo |

- **La brecha principal está en la vista previa:** ningún efecto de campo cruzado entra en sus matrices de daño y
  velocidad. Le falta el clima (Drought, Sand Stream, Snow Warning), el campo (Electric Surge), Fairy Aura sobre los
  ataques ajenos y la velocidad por clima. El caso de Primarina contra Charizard-Mega-Y es uno de ellos (§4.45 lo mide).
- **En combate, la brecha es pequeña:** solo afecta la decisión del turno en que la Mega todavía no evolucionó. Desde
  ahí, la calculadora usa el clima y el campo reales.

**Regulación M-D** (desde el 02-12-2026; el proyecto sigue en M-C por decisión del usuario). Agrega 4 Mega:

| Mega M-D | Tipos | Habilidad (fuentes públicas) | En nuestro dex (`champions_dex_snapshot.json`) | Relevancia |
|---|---|---|---|---|
| Latias-Mega / Latios-Mega | Dragón / Psíquico | Levitate | Levitate ✅ | Inmune a Tierra (ya cubierto por `IMMUNITY_ABILITIES` y la calculadora) |
| **Heatran-Mega** | Fuego / Acero | **Water Compaction** (Defensa +2 al recibir Agua) | **Flash Fire ❌ (desactualizado)** | Afecta directo a Primarina: sus ataques de Agua le suben la Defensa |
| **Tatsugiri-Mega** (3 formas) | Dragón / Agua | **Special Order** | **Commander ❌ (desactualizado)** | Habilidad nueva, sin modelar |

- **Para jugar M-D haría falta:**
  - actualizar el dex (habilidades de Heatran-Mega y Tatsugiri-Mega);
  - modelar Water Compaction (no es un modificador de daño: es una subida de Defensa tras el golpe) y Special Order;
  - conseguir equipos M-D (los 300 actuales son M-C);
  - revisar que la calculadora (`@smogon/calc` Champions) conozca las habilidades nuevas.
- Ninguna de las 4 Mega de M-D pone clima, campo ni aura, así que no agrega brechas de "efecto de campo" como la del
  sol.

### 5.41 BC9: la réplica independiente de BC6T > C5 queda en p = 0,051 (06-12-2026, código `02a8b6b`)

Pre-registro §4.41. Corridas nuevas de C5 y BC6T (semillas de entrenamiento 10–12). La evaluación se repitió tras el
incidente declarado en §4.41, con las mismas semillas; 42 evaluaciones, todas con rc = 0.

| Regla | Pares | C5 | BC6T | Diferencia (IC 95 %) | Prueba | Cumple |
|---|---|---|---|---|---|---|
| **Principal: N2a, corridas nuevas** | 2 160 | 69,2 % | 71,2 % | +2,0 [−0,4, +4,4] | McNemar b/c = 310/353, **p = 0,0514** | ❌ |
| **Principal: N2b, corridas nuevas** | 2 400 | 83,1 % | 85,0 % | +1,9 | cota +0,5 > −1,5 | ✅ |
| N2c, corridas nuevas | 360 | 67,5 % | 70,8 % | +3,3 | cota −1,1 > −1,5 | ✅ |
| Descriptivo: N2a, 6 corridas | 3 240 | 70,1 % | 72,2 % | +2,1 [+0,2, +4,0] | p = 0,018 (no decide) | — |
| Descriptivo: N2b, 6 corridas | 4 800 | 82,5 % | 85,0 % | +2,5 | cota +1,4 | — |
| Descriptivo: N2c, 6 corridas | 720 | 69,0 % | 72,2 % | +3,2 | cota +0,1 | — |

- **La regla principal no se cumple** (p = 0,0514 frente a 0,05). Por el pre-registro, BC6T > C5 sigue sin confirmarse.
  Esta era la última mirada.
- **Coherencia:** el efecto es estable, +2,0 a +2,2 pts en BC8, BC9 y BC10. BC6T queda por encima en 4 de 6 corridas
  (s0 +3,3, s1 +5,6, s2 −2,2, s10 −0,1, s11 +0,4, s12 +5,7). Es un efecto pequeño, del orden de lo que estas pruebas
  apenas detectan.
- Por rival × clase (BC6T − C5): H 2.3 clima −0,6, trick room +4,4, tailwind +1,7; `htr_arq` +2,4 / +2,4 / +2,0.
- Conducta (TR + tailwind): Protect con plan activo 31,7 → 30,8 %; daño a los demás 263 → 273 [+5,6, +14,5].

### 5.40 BC8: la réplica no confirma BC6T > C5; BC6T > BC5 sí se replica; `pv7` no suma (05-12-2026, código `d554c2f`)

Pre-registro: §4.40. Cola `human_bc_bc8_queue.sh` (worktree bc25, salida `~/iapsvgc_runs/bc8`):
- pruebas: 21 pasan;
- 66 trabajos con rc = 0 (36 N2a con log, 12 N2b, 18 N2c); informe rc = 0;
- de 17:08 a 18:26 (1 h 18 min);
- todas las partidas son nuevas y de esta corrida (semillas de partida s + 1000).

| Pregunta | A → B | N2a A → B | Efecto (IC 95 %) | McNemar p | N2b A → B | N2b cota | Cumple |
|---|---|---|---|---|---|---|---|
| **Q1:** `pv7` suma sobre BC6T | BC6T → BC6Tpv7 | 74,2 → 71,7 % | −2,5 [−6,1, +0,9] | 0,93 | 84,9 → 85,0 % | −1,49 | ❌ |
| **Q2:** BC6T > C5 | C5 → BC6T | 71,9 → 74,2 % | +2,2 [−1,0, +5,6] | 0,10 | 81,9 → 84,9 % | +1,56 | ❌ (N2a) |
| Q2b *(secundaria)*: BC6T > BC5 | BC5 → BC6T | 70,5 → 74,2 % | +3,7 [+0,6, +6,9] | 0,012 | 84,5 → 84,9 % | −1,01 | ✅ |

**Q3: series BO3 (C5 → BC6T):** 360 series, 70,6 → 73,6 % (+3,1 pts), cota −1,25 > −1,5 ✅.

| Por semilla (N2a) | s0 | s1 | s2 |
|---|---|---|---|
| Q1 BC6T → BC6Tpv7 | 76,1 → 72,5 % | 75,8 → 73,1 % | 70,6 → 69,4 % |
| Q2 C5 → BC6T | 72,8 → 76,1 % | 70,3 → 75,8 % (p = 0,027) | 72,8 → 70,6 % |
| Q2b BC5 → BC6T | 73,3 → 76,1 % | 68,1 → 75,8 % (p = 0,004) | 70,0 → 70,6 % |

| Por rival y clase (pts) | H 2.3 clima | H 2.3 TR | H 2.3 TW | `htr_arq` clima | `htr_arq` TR | `htr_arq` TW |
|---|---|---|---|---|---|---|
| Q1 BC6T → BC6Tpv7 | +2,8 | **−16,7** | −10,0 | 0,0 | +3,3 | +5,6 |
| Q2 C5 → BC6T | −1,7 | +4,4 | −1,1 | −1,1 | **+11,1** | +1,7 |
| Q2b BC5 → BC6T | −0,6 | +1,1 | +9,4 | +5,0 | +6,1 | +1,1 |

Conducta (trick room + tailwind, logs de N2a):

| Comparación | B3 Protect con plan activo | B2 daño a los demás |
|---|---|---|
| C5 → BC6T | 33,1 → 35,0 % [−0,4, +4,3] | 265 → 277 [+6,5, +18,1] |
| BC5 → BC6T | 29,4 → 35,0 % [+3,2, +8,1] | 266 → 277 [+5,8, +17,0] |

**Lectura.**
- **BC6T es estable entre corridas** (74,3 % en §5.39, 74,2 % aquí). Lo que se movió fue C5: subió de 69,4 a 71,9 %
  en N2a, y en N2b bajó de 84,5 a 81,9 %.
  - Contra C5, la ventaja de BC6T en N2a baja de +4,8 a +2,2, y su IC incluye 0.
  - En N2b, BC6T queda por encima de C5 (cota +1,56).
- **La mejora de BC6T sobre BC5 se replica:**
  - +3,7 aquí frente a +4,4 en §5.39;
  - es la semilla s1 la que la sostiene en las dos corridas, y s2 sigue sin efecto;
  - BC6T hace más daño a los demás que C5 y BC5 (+12 en las dos comparaciones). Es lo que A3 asociaba con ganar
    bajo TR.
- **BC5 vuelve a quedar por debajo de C5 en N2a** (70,5 frente a 71,9 %), igual que en §5.35. BC6T recupera esa
  pérdida y suma algo más, pero no lo suficiente para confirmar que supera a C5.
- **`pv7` sobre BC6T resta**, con el patrón que anticipó A2: pierde contra H 2.3 en trick room (−16,7) y tailwind
  (−10,0), y gana poco contra `htr_arq`.

**Hipótesis de §4.40:**

| Id | Hipótesis | Expectativa | Resultado |
|---|---|---|---|
| H-Q1 | BC6Tpv7 mejora a BC6T | ~25 % | ❌ |
| H-Q2 | BC6T supera a C5 en la réplica | ~55 % | ❌ (+2,2, p = 0,10) |
| H-Q2b | BC6T supera a BC5 en la réplica | ~45 % | ✅ |
| H-Q3 | Las series de BC6T no retroceden | ~70 % | ✅ |

**Conclusión (paso fijado en §4.40):**
- Q2 no se cumple, así que la ventaja de BC6T sobre C5 de §5.39 se toma como no confirmada (en parte, ruido de
  corrida de C5). Decide el usuario.
- `pv7` queda descartada como vista previa del baseline 5.
- BC6T sí es una mejora replicada sobre la receta BC5, la oficial del baseline 5 en §5.35.
- Tablero oficial: sigue 16 de 27.

#### Anexo a §5.40: conducta frente a trick room por fase (descriptivo, 05-12-2026; previo a la opción D)

Pedido del usuario: separar la conducta antes, durante y al final del TR, y medir el Fake Out del turno 1.
- Herramienta: `tr_phase.py` sobre los logs de BC8 (C5, BC5 y BC6T de la misma corrida, clase trick room, 180
  partidas por brazo y rival).
- Equipo del agente: Fake Out en Raichu y Rillaboom; prioridad en Grassy Glide (con campo de hierba) y Extreme Speed.

**Contra `htr_arq`** (el que pone el TR sale de entrada en el 100 % de las partidas):

| Medida | C5 | BC5 | BC6T |
|---|---|---|---|
| Victoria | 49 % | 54 % | 61 % |
| TR activado en el turno 1 | 95 % | 90 % | 91 % |
| Raichu o Rillaboom de entrada | 50 % | 50 % | 50 % |
| Fake Out en el turno 1, si puede (cualquier objetivo) | 7 % | 7 % | 13 % |
| **Fake Out en el turno 1 al que pone el TR** | **0 %** | **0 %** | **0 %** |
| Durante el TR: % de ataques al que lo pone | 43 % | 46 % | 41 % |
| Durante el TR: % Protect | 37 % | 32 % | 40 % |
| Durante el TR: % prioridad (con Rillaboom o Arcanine en campo el 58–66 % de esos turnos) | 0 % | 2 % | 2 % |
| Durante el TR: daño al que lo pone / a los demás, por partida | 59 / 91 | 58 / 90 | 48 / 100 |
| Último turno del TR: % de ataques al que lo pone | 20 % | 18 % | 27 % |
| Después del TR: daño a los demás, por partida | 71 | 55 | 82 |

- **Contra H 2.3:** el TR se activa solo en el 36–38 % de las partidas, y el que lo pone sale de entrada en el 40 %.
- **No es un fallo de máscara.** Fake Out sí se elige (35–52 veces en el turno 1 con Raichu de entrada, y más en
  turnos posteriores tras un cambio). En el turno 1, Raichu usa Zap Cannon en ~70 % de las partidas en que sale de
  entrada.
- **Los líderes son los mismos en los tres brazos**, porque la vista previa v2.1b es la misma (primarina + raichu en
  el 40 % de las partidas).

**Lectura** (descriptiva; el usuario aportó el criterio de que el que pone el TR suele tener poco poder ofensivo):
- **Las tres políticas nunca intentan impedir el TR**, aunque haya Fake Out disponible el turno en que se activa.
- **Bajo TR casi no usan prioridad**, y se protegen en ~40 % de las acciones.
- **Siguen gastando ~40 % de los ataques en el que pone el TR.** BC6T reparte algo mejor (más daño a los demás),
  lo que encaja con su mejora en trick room.
- **En el último turno del TR casi no presionan al que lo pone** (18–27 %), que es justo cuando importa, para que no
  vuelva a ponerlo.
- **Matices:**
  - con Indeedee (Psychic Surge), la prioridad y Fake Out fallan contra rivales en el suelo;
  - Protect también es una respuesta legítima al TR, pero solo uno por turno;
  - Fake Out sobre el que pone solo impide el TR ese turno.

**Implicancia para la opción D** (no pre-registrada). La secuencia ausente es:
1. Fake Out al que pone el TR en el turno 1;
2. prioridad y daño a los atacantes lentos durante el TR;
3. presión al que lo pone en el último turno del TR.

Hoy el agente ve el TR en pocos pasos: `k_tr_arq` está en el 25 % de los pasos, y el TR es una de tres clases.

#### Anexo 2 a §5.40: conducta frente a tailwind y clima por fase (descriptivo, 05-12-2026)

Pedido del usuario: el mismo análisis que el de trick room, muy detallado, para tailwind y clima.
- Herramienta: `plan_phase.py` sobre los logs de BC8 (C5, BC5 y BC6T de la misma corrida, 180 partidas por brazo,
  rival y clase).
- Roles del rival según su hoja (`detect_plans`): el que pone el plan y los que lo aprovechan. Hoja encontrada en el
  100 % de las partidas.

**Tailwind**

| Medida | Rival | C5 | BC5 | BC6T |
|---|---|---|---|---|
| Victoria | `htr_arq` | 66 % | 66 % | 67 % |
| | H 2.3 | 72 % | 62 % | 71 % |
| **Tailwind rival activado** (partidas) | `htr_arq` | **37 %** | 34 % | 36 % |
| | H 2.3 | **7 %** | 9 % | 6 % |
| Turnos con tailwind rival activo | `htr_arq` / H 2.3 | 16 / 3 % | 15 / 4 % | 15 / 3 % |
| Victoria con / sin tailwind rival | `htr_arq` | 58 / 70 % | 53 / 73 % | **68 / 67 %** |
| Fake Out en el turno 1 al que pone (si puede) | `htr_arq` | 14 % | 27 % | 14 % |
| Tailwind propio (partidas) / como respuesta con el rival activo | `htr_arq` | 19 / 4 % | 27 / 7 % | 24 / 5 % |
| Turnos de tailwind rival con velocidades igualadas | `htr_arq` | 8 % | 12 % | 10 % |
| Antes del tailwind: % ataques al que pone / a los que aprovechan | `htr_arq` | 28 / 61 % | 26 / 63 % | 24 / 65 % |
| Durante: % ataques al que pone / Protect | `htr_arq` | 40 / 31 % | 35 / 27 % | 36 / 30 % |
| Victoria con / sin KO al que pone en t ≤ 2 | `htr_arq` | 75 / 61 % | 77 / 60 % | 79 / 61 % |

- **El tailwind rival casi no se ejecuta:** se activa en ~1/3 de las partidas contra `htr_arq` y en < 10 % contra
  H 2.3. Las partidas se deciden sobre todo antes de cualquier tailwind (~8 acciones por partida en esa fase, frente a
  ~1 durante).
- **El hueco de la clase (~66 % de victoria) es de juego general** contra equipos rápidos, no una falla frente al
  tailwind:
  - el agente ya ataca sobre todo a los que aprovechan (61–65 %);
  - dejar KO pronto al que pone se asocia a +14–18 pts.
- **BC6T es el único brazo cuya victoria no cae cuando el rival logra el tailwind** (68 frente a 67 %, contra
  58 / 70 % de C5). Encaja con los turnos restantes en la observación, pero son solo 65 partidas: es una asociación.
- **Respuestas específicas poco usadas:**
  - Tailwind propio como respuesta: 4–7 %;
  - velocidades igualadas: ≤ 12 % de los turnos;
  - Fake Out al que pone: 14–27 %. Es mejor que en trick room (0 %), y BC5 llega al 27 %.

**Clima** (en esta muestra, lluvia 2/3 y sol 1/3; sin arena ni nieve)

| Medida | Rival | C5 | BC5 | BC6T |
|---|---|---|---|---|
| Victoria | `htr_arq` | 83 % | 77 % | 82 % |
| | H 2.3 | 80 % | 79 % | 78 % |
| Clima activo desde el turno 0–1 | `htr_arq` / H 2.3 | 100 / 57 % | 100 / 59 % | 100 / 59 % |
| Turnos con clima rival | `htr_arq` | 71 % | 74 % | 75 % |
| Reactivaciones por partida | `htr_arq` | 1,17 | 1,19 | 1,21 |
| Victoria con lluvia / con sol | `htr_arq` | 85 / 78 % | 79 / 72 % | 82 / 80 % |
| % de ataques propios debilitados por el clima (Fuego con lluvia, Agua con sol) | `htr_arq` | 3,1 % | 6,4 % | 4,2 % (sol 8,0 %) |
| % de ataques propios potenciados por el clima | `htr_arq` | 10,3 % | 9,1 % | 8,5 % |
| Durante: % ataques al que pone / a los que aprovechan | `htr_arq` | 24 / 53 % | 25 / 53 % | 23 / 51 % |
| KO al que pone en t ≤ 2 | `htr_arq` | 18 % | 18 % | 21 % |
| Victoria con / sin ese KO temprano | `htr_arq` | 94 / 80 % | 94 / 73 % | 86 / 80 % |
| Victoria con / sin clima (H 2.3) | H 2.3 | 87 / 65 % | 82 / 71 % | 77 / 81 % |

- **Clima es la clase donde mejor juega el agente** (77–83 %), con pocos errores de tipo:
  - 1–8 % de ataques debilitados;
  - la mitad de los ataques van a los que aprovechan el clima.
- **No hay un hueco claro como el 0 % de Fake Out en trick room.**
- **Detalles menores:**
  - BC6T usa más Agua con sol (Hyper Voice de Primarina por Liquid Voice: 8 frente a 3 %);
  - el KO temprano al que pone el clima es raro (18–21 %), aunque se asocia a ganar más;
  - el clima se reactiva en ~20 % de las partidas.
- Contra H 2.3, C5 gana más cuando hay clima (87 frente a 65 %): la lluvia potencia la Hyper Voice (Agua) de
  Primarina.

**Lectura general.**
- **La única falla de plan clara está en trick room.**
  - En tailwind, el plan rival casi nunca se ejecuta en la evaluación, así que esa clase mide sobre todo juego general
    contra equipos rápidos.
  - En clima, el agente ya juega bien.
- **Consecuencia para la tesis:** la evaluación por arquetipo prueba el plan ejecutado solo en clima (100 % contra
  `htr_arq`) y en trick room contra `htr_arq` (92 %).
  - H 2.3 activa trick room en ~37 % de las partidas y tailwind en < 10 %.
  - `htr_arq` activa tailwind en ~35 %. Su regla de plan es la de trick room (`HUMAN_BC_PLAN=tr`): el tailwind queda a
    cargo del modelo BC, que lo ejecuta poco.
- **Implicancia (no pre-registrada):** un currículo de tailwind como el de trick room serviría poco, porque ni el BC de
  entrenamiento ni los rivales de evaluación ejecutan el tailwind. Para que el BC sea un buen compañero también en
  tailwind, haría falta darle una regla de plan de tailwind (como la de TR). Decide el usuario.
- **Terreno no se mide** en N2a.

### 5.39 BC7: `pv7` no pasa la regla P por 0,014 pts; BC6T sí mejora a BC5 (05-12-2026, código `0363c35`)

Pre-registro: §4.39. Cola `human_bc_bc7_queue.sh` (worktree bc24, salida `~/iapsvgc_runs/bc7`):
- pruebas: 23 pasan;
- 57 trabajos con rc = 0 (humos, vista previa, evaluación P, 6 entrenamientos, evaluación O); informe rc = 0;
- de 09:19 a 16:50 (7 h 31 min);
- la caché del calculador se borró 3 veces al pasar de 120 GB (154, 126 y 125 GB), sin llegar al límite de 250 GB.

**CPU (modo pares, 4fdd0af).** Con un entrenamiento solo quedaba un 36 % de CPU libre, menos del 40 % fijado como
umbral (~18 de 32 hilos ocupados; 16 núcleos físicos). Los entrenamientos se corrieron en serie.

**Parte P: `pv7` (BC5 con `pv7` − BC5 con la v2.1b).**

| Indicador | Pares | v2.1b | `pv7` | Diferencia | Prueba | Cumple |
|---|---|---|---|---|---|---|
| N2a, no vistos | 1 080 | 69,9 % | 73,8 % | +3,9 pts | McNemar b/c = 159/201, p = 0,0153 | ✅ |
| N2b, sin retroceso | 2 400 | 85,4 % | 85,4 % | 0,0 pts | cota −1,514 > −1,5 | ❌ |

- **Regla P: no se cumple.** La cota de N2b queda 0,014 pts por debajo del margen. No se cambia el criterio.
- **Totales iguales en N2b.** BC5, BC5pv7 y BC6T ganan las tres 2 049 de 2 400 partidas. Se revisó partida por
  partida:
  - hay 131–173 pares discordantes por semilla;
  - los totales por semilla y por rival son distintos (BC5 679 / 681 / 689; BC5pv7 678 / 661 / 710; BC6T 689 / 684 / 676);
  - la coincidencia del total es casualidad.

| Rivales | Efecto de `pv7` | IC 95 % |
|---|---|---|
| No vistos | +3,9 | [+0,4, +7,3] |
| Nivel 4 | +1,1 | [−4,8, +7,4] |
| Interacción (nivel 4 − no vistos) | −2,8 | [−5,4, −0,1] |

- **No hay sobreajuste al nivel 4.** La interacción es negativa: `pv7` ayuda más contra los no vistos que contra el
  nivel 4. Con `pv6` era +8,6.
- **Por clase** (N2a):

| Clase | v2.1b → `pv7` | McNemar p |
|---|---|---|
| Clima | 75,6 → 81,1 % | 0,028 |
| Trick room | 68,6 → 68,9 % | 0,50 |
| Tailwind | 65,6 → 71,4 % | 0,045 |

La pérdida de `pv6` en clima (−11,4) se convierte en ganancia. Trick room no se mueve.

**Parte O: componentes de la observación (frente a BC5, vista previa v2.1b).**

| Brazo | N2a BC5 → brazo | Efecto (IC 95 %) | McNemar p | N2b (diferencia, cota) | B3 Protect con plan activo (TR + TW) | B2 daño a los demás | Resta | Mejora | Espera con Protect |
|---|---|---|---|---|---|---|---|---|---|
| BC6T (turnos) | 69,9 → 74,3 % | **+4,4 [+1,2, +7,7]** | **0,0058** | 0,0, **−1,40** | 28,8 → 35,4 % [+4,0, +9,3] | 269,5 → 277,3 [+2,2, +13,6] | ❌ | **✅** | ✅ |
| BC6P (plan) | 69,9 → 69,0 % | −0,9 [−4,5, +2,5] | 0,72 | −2,7, −4,12 | 28,8 → 36,1 % [+4,6, +10,0] | 269,5 → 263,9 [−11,6, +0,7] | ❌ | ❌ | ✅ |

| Brazo | Clima | Trick room | Tailwind |
|---|---|---|---|
| BC6T | +5,3 | +4,2 | +3,6 |
| BC6P | −2,8 | −0,6 | +0,6 |

- **BC6T mejora a BC5 según la regla O.** Es el primer brazo BC que lo hace. La cota de N2b (−1,40) queda cerca
  del margen.
- **BC6P no mejora, y es el que retrocede en N2b** (−2,7 pts contra las heurísticas y el nivel 3). Lo que restó en BC6
  fue el bloque del plan rival, no los turnos.
- **Anexo del 11-12-2026: BC6P entrenó sin simetría.** PPO aplica el término de consistencia por simetría solo a ciertos
  tamaños de observación, y el del bloque del plan no estaba entre ellos. Los registros lo confirman: BC6T y BC5 lo usan;
  BC6P y BC6 (§5.37), no. Por eso la caída de BC6P mezcla dos causas, el bloque del plan y la falta de simetría, y **no se
  puede atribuir solo al bloque**. Los demás brazos no usan ese bloque y no se ven afectados. Ninguna decisión vigente
  cambia: BC6T se comparó con BC5 y los dos tenían simetría.
- **Los dos brazos producen la espera con Protect** (B3 sube unos 7 pts en trick room + tailwind), pero BC6T gana
  más y hace más daño a los demás. **La espera con Protect no explica la caída.** El hallazgo post hoc de §5.38 queda
  como conducta asociada a los turnos visibles, no como causa de la pérdida.

**Descriptivo, no pre-registrado: frente a C5** (la referencia del tablero; C5 de §5.35, otra corrida;
`bc7/vs_c5`, informes con `L2_ARMS`):

| Brazo | N2a C5 → brazo | McNemar p | N2b cota | Por rival (C5 → brazo) | Por clase |
|---|---|---|---|---|---|
| BC6T | 69,4 → 74,3 % (+4,8) | 0,0028 | −0,55 | H 2.3 75,9 → 79,4; `htr_arq` 63,0 → 69,1 | clima +3,3, **TR +7,2 (p = 0,012)**, TW +3,9 |
| BC5pv7 | 69,4 → 73,8 % (+4,4) | 0,0090 | −0,68 | H 2.3 75,9 → 71,9; `htr_arq` 63,0 → 75,7 | clima +3,6, TR +3,3, TW +6,1 |

- BC6T cumple N2a y N2b de PPO frente a C5, que son los dos indicadores de la regla por etapas de §4.37 (DDQN solo si
  PPO cumple los dos). Falta N2c (series BO3), porque BC7 no corrió series.
- BC5pv7 también cumple los dos frente a C5, pero su mejora viene toda de `htr_arq`, y frente a H 2.3 retrocede
  −4,0 pts.
- **Advertencia:** C5 y BC5 son de otra corrida. §5.38 mostró que repetir mueve la victoria por clase unos 4 pts.

**Hipótesis de §4.39:**

| Id | Hipótesis | Expectativa | Resultado |
|---|---|---|---|
| H-P7 | `pv7` mejora a BC5 (regla P) | ~25 % | ❌ (N2b por 0,014 pts) |
| H-P7b | `pv7` no se sobreajusta (interacción con IC que incluye 0) | ~55 % | ❌ en lo formal: el IC no incluye 0, pero porque es negativo (lo contrario del sobreajuste) |
| H-OT | BC6T produce la espera con Protect | ~55 % | ✅ |
| H-OP | BC6P produce la espera con Protect | ~30 % | ✅ |
| H-O+ | Algún brazo de O mejora a BC5 | ~15 % | ✅ (BC6T) |

**Conclusión.**
- El siguiente paso fijado de antemano ("si P mejora y algún brazo de O no resta, combinar") no aplica, porque P no
  mejora. Decide el usuario.
- **BC6T** (receta BC5 + solo los turnos del campo, vista previa v2.1b) es el mejor brazo BC medido hasta ahora:
  - +4,4 frente a BC5;
  - +4,8 frente a C5;
  - es el primero que pasa N2a, el indicador que falló en §5.35.
- El tablero oficial sigue en 16 de 27, porque BC6T no tiene DDQN ni N2c.

### 5.38 Por qué falló BC6: A se confirma, B no (05-12-2026, código `df3b5ea` / `9bb3de1`)

Pre-registro: §4.38. Cola `human_bc_bc6_ab_queue.sh` (worktree bc22, salida `bc6/ab`): pruebas rc = 0; 27 trabajos
de partidas con rc = 0 (18 de B con el log de cada partida, 9 de A); informe rc = 0. Duró 32 min.
- **Corrección declarada:** la primera pasada no encontró la hoja de ningún rival. El equipo se guarda por su clave
  (URL de origen) y se buscaba por nombre, así que B usó solo el log.
- Con la búsqueda corregida (`9bb3de1`), se recalculó sin partidas nuevas. El veredicto es el mismo, y B1 en clima
  apenas cambia.
- La primera pasada queda en `bc6/ab/ab_solo_log.*`.

**A. Vista previa sobreajustada al nivel 4: se confirma.**

Efecto de la vista previa = BC6 con `pv6` − BC6 con la v2.1b:

| Rivales | Pares | Efecto | IC 95 % |
|---|---|---|---|
| No vistos (H 2.3, `htr_arq`) | 1 080 | −3,8 pts | [−7,5, −0,3] |
| Nivel 4 (su rival de entrenamiento) | 270 | +4,8 pts | [−2,2, +11,9] |
| Interacción (nivel 4 − no vistos) | | **+8,6 pts** | **[+5,3, +12,0]** |

- **Por clase** (no vistos / nivel 4):
  - clima −11,4 / +0,0;
  - trick room +1,9 / +11,1;
  - tailwind −1,9 / +3,3.
- **Por semilla** (no vistos): s0 −3,3, s1 +0,8, s2 −8,9. La semilla 0, que fue el piloto de `pv6`, no queda mejor
  que las otras, así que no hay señal de desajuste de piloto.
- **Clima:**
  - `pv6` cambia la formación en el 70 % de los pares;
  - su formación más usada (5623, 114 de 360 partidas) gana el 32 % contra los no vistos y el 58 % contra el nivel 4;
  - la más usada de la v2.1b (5624) gana el 48 y el 28 %.

**B. Contrajuego inútil en clima: no se confirma.**

BC6 con la v2.1b − BC5, partidas repetidas con log, 360 pares por clase:

| Clase | Victoria | B1 ataques tempranos al que pone el plan | B2 daño a los demás por partida | B3 Protect con el plan activo |
|---|---|---|---|---|
| Clima | 75,0 → 70,6 % | 27,9 → 30,9 % [+0,5, +5,6] | 267,6 → 271,9 [−3,3, +12,0] | 15,0 → 15,3 % [−1,7, +2,1] |
| Trick room | 70,0 → 65,6 % | 37,1 → 35,9 % [−4,7, +2,4] | 247,6 → 239,2 [−17,4, +0,6] | **31,0 → 39,2 % [+5,4, +11,0]** |
| Tailwind | 69,7 → 62,5 % | 25,9 → 24,1 % [−4,4, +0,7] | **291,3 → 279,2 [−21,4, −3,6]** | **20,9 → 32,8 % [+7,2, +17,0]** |

- En clima, B1 sube solo 3 pts (por debajo del mínimo de 5), y ni el daño ni el Protect cambian. **B se descarta.**
- **La concentración en clima no se reproduce.** En las partidas repetidas (mismas semillas, mismos checkpoints), la
  pérdida de BC6 con la v2.1b frente a BC5 se reparte entre las tres clases: clima −4,4, trick room −4,4, tailwind
  −7,2 pts.
  - En total es −5,4 pts; en §5.37 fue −3,8.
  - Las diferencias por clase de §5.37 (−8,4 en clima) estaban dentro del ruido de 360 partidas por celda. La pérdida
    general de la observación + mezcla sí se repite.
- **Hallazgo post hoc (no pre-registrado; queda como hipótesis):**
  - con el plan del rival activo, BC6 usa mucho más Protect en trick room (+8,2 pts) y en tailwind (+11,9 pts);
  - en tailwind también hace 12 pts menos de daño a los demás rivales;
  - eso parece **esperar a que se acabe el campo**, ahora que la observación trae los turnos restantes, en vez de
    jugar contra él.

**Conclusión.**
- La caída de BC6 tiene dos partes:
  - **(1) la vista previa:** confirmada como sobreajuste al nivel 4, que fue su único rival;
  - **(2) la observación + mezcla:** cuesta unos 4–5 pts repartidos entre clases. No viene de perseguir al que pone el
    clima. La conducta que se ve es más Protect y menos daño mientras el plan rival está activo, en trick room y
    tailwind.
- Hipótesis de §4.38:
  - H-A ✅;
  - H-B ❌;
  - H-B' ❌.

### 5.37 BC6, etapa 1: solo PPO (05-12-2026, código `fa32492` / `9c0cd21`)

Pre-registro: §4.37, por etapas (desvío declarado del 05-12-2026). Cola `human_bc_bc6_queue.sh` (worktrees bc20 →
bc21, salida `bc6`): pruebas y humos rc = 0; 3 entrenamientos PPO BC6 (~55 min cada uno); vista previa `pv6_ppo`
(100 actualizaciones); 39 evaluaciones con rc = 0; informes rc = 0. Terminó el 05-12 a las 05:54. Copias de la etapa
1 en `bc6/etapa1_*`.

**Regla de la etapa 1: no pasa.** PPO no cumple N2a ni N2b. **DDQN no se corre** y sus indicadores quedan como en
§5.35.

| Indicador | Pares | C5 | BC6 | Diferencia | Prueba | Cumple |
|---|---|---|---|---|---|---|
| N2a, rivales no vistos | 1 080 | 69,4 % | 62,3 % | −7,1 pts | McNemar b/c = 258/181, p = 0,9999 | ❌ |
| N2b, sin retroceso | 2 400 | 84,5 % | 82,3 % | −2,2 pts | cota 95 % −3,76 | ❌ |
| N2c, series BO3 | 360 | 69,2 % | 65,0 % | −4,2 pts | cota 95 % −9,42 | ❌ |

- **BC6 es peor que C5**, no solo "no mejor". El IC 95 % de N2a es [−10,9, −3,4] pts.
- **Tablero de la etapa 1:** 14 de 27 (`bc6/etapa1_tablero`). PPO pierde N2b y N2c, que cumplía en §5.35. El tablero
  oficial sigue siendo el de §5.35 (16 de 27).

**Por clase y por brazo** (N2a de PPO, % de victorias, 360 partidas por celda; `BC6v21` = BC6 con la vista previa
v2.1b):

| Clase | C5 | BC5 | BC6v21 | BC6 | Abridor más usado por BC6 (victoria) |
|---|---|---|---|---|---|
| Clima | 77,5 | 75,6 | 67,2 | **55,8** | 56 en el 31 % (32 %) |
| Trick room | 65,6 | 68,6 | 64,4 | 66,4 | 35 en el 40 % (71 %) |
| Tailwind | 65,3 | 65,6 | 66,7 | 64,7 | 35 en el 41 % (71 %) |

Por rival, en trick room la vista previa nueva sube contra `htr_arq` (46,7 → 66,1 %) y baja contra H 2.3 (82,2 → 66,7
%).

**Cortes descriptivos** (N2a, 1 080 pares cada uno):

| Corte | Comparación | Diferencia | b / c |
|---|---|---|---|
| Vista previa | BC6 con `pv6` frente a BC6 con v2.1b | −3,8 pts | 219 / 178 |
| Observación + mezcla | BC6 con v2.1b frente a BC5 | −3,8 pts | 192 / 151 |

- **Las dos intervenciones restan**, cada una unos 4 pts, y la caída se concentra en clima.
- **Vista previa:** en su entrenamiento subió de 82 a 96 % contra el nivel 4 con su piloto (+14 pts). En la evaluación
  BC6 gana +3,0 pts contra el nivel 4 (descriptivo), pero pierde contra los rivales no vistos. Se sobreajustó al nivel
  4, que fue su único rival.
- **Observación + mezcla:** con la misma vista previa, BC6 pierde 8,4 pts en clima frente a BC5. En trick room y
  tailwind queda igual. La observación nueva no ayudó, y en clima perjudicó.

**Recheck de diagnósticos:**

| Punto | Resultado |
|---|---|
| D6, qué ve el agente (PPO s0, 271 decisiones) | Turnos llenos con el efecto activo al 100 % (trick room, los dos tailwind, clima); terreno 89 % (objetos que alargan, limitación declarada). Bloque del rival coherente con la clase del equipo al 100 %. La intervención 1 hace lo que dice. |
| D2, contrajuego (BC6 − C5) | Hay contrajuego: el rival activa su plan menos (−4,7 pts, IC [−7,1, −2,3]) y BC6 apunta más a quien pone trick room en el turno 1 (+0,21, IC [+0,10, +0,39]). Pero con el plan activo BC6 gana el 53,7 % frente al 67,7 % de C5. Sin el plan activo, igual (71,9 frente a 71,8 %). |
| D3, vista previa | BC6 y C5 coinciden en la formación en el 28,9 % de los pares: la vista previa nueva sí cambió. |
| D5, curva contra `k_tr_arq` | BC6 final 74,8 %, igual que C5 final; los dos parten de 76,3 %. Sigue sin aprender del compañero. |

**Conclusión.**
- BC6, tal como se pre-registró, **no sirve**: PPO empeora contra los arquetipos no vistos y en lo general.
- La observación llega bien (D6), y aparece contrajuego (D2). Pero el agente juega peor cuando el plan rival está
  activo, sobre todo en clima.
- La vista previa entrenada solo contra el nivel 4 se sobreajusta a él.
- Hipótesis de §4.37:
  - H-O1 ❌ (N2a PPO);
  - H-O2 sin probar (DDQN no corrió);
  - H-O3 ❌ en PPO;
  - H-O4 ❌ (la vista previa nueva resta 3,8 pts);
  - H-O5 ✅ (hay contrajuego en PPO).
- El baseline 5 sigue sin cerrarse. El próximo paso lo decide el usuario.

### 5.36 Diagnóstico del nivel 2 (05-12-2026, código `f25dba3`)

Pre-registro: §4.36. Cola `human_bc_level2_diag_queue.sh` (worktree bc19): pruebas rc = 0; 183 trabajos de partidas
con rc = 0 (3 de D6 y 180 de D5); informe rc = 0. Sin entrenamientos nuevos. Informe completo en
`bc_nivel2/diagnostico.md`.

**D1. Dosis efectiva** (partidas de entrenamiento con el plan rival activo, por corrida). Las cotas dependen del
nivel 3, que no tiene medición propia:

| Familia | Brazo | Episodios | Clima | Trick room | Tailwind |
|---|---|---|---|---|---|
| PPO | C5 | 187 250 | 4 191–7 604 | 1 216–2 206 | 2 348–8 085 |
| PPO | BC5 | 159 509 | 10 438–12 977 | 5 325–6 062 | 10 486–14 755 |
| DDQN | C5 | 152 284 | 3 662–6 564 | 1 062–1 904 | 2 051–6 930 |
| DDQN | BC5 | 129 756 | 8 562–10 698 | 4 340–4 959 | 8 544–12 133 |

- BC5 multiplica entre 1,7 y 4,4 las partidas con el plan activo.
- El incremento es el 10–12 % de los episodios.
- El híbrido activa clima el 99 %, trick room el 93 % y tailwind el 49 %. El nivel 4 los activa el 100, 65 y 46 %.
- **La dosis no es insuficiente** en ninguna familia.

**D2. Contrajuego** (BC5 − C5 en las partidas N2a). **No hubo contrajuego en ninguna familia.**

| Familia | Métrica | Diferencia | IC 95 % |
|---|---|---|---|
| PPO | El rival activa su plan | −0,9 pts | [−2,6, +0,7] |
| PPO | Foco en quien pone trick room (turno 1) | +0,13 | [−0,27, +0,43] |
| PPO | Protect con el trick room rival | −2,3 pts | [−7,3, +3,8] |
| DDQN | El rival activa su plan | **+2,2 pts** (peor) | [+0,3, +4,2] |
| DDQN | Foco en quien pone trick room (turno 1) | −0,52 | [−0,88, +0,20] |
| DDQN | Protect con el trick room rival | −0,3 pts | [−3,2, +3,7] |

Con el plan rival activo, PPO gana el 67,7 % (C5) y el 66,0 % (BC5); sin él, el 71,8 y el 74,9 %. DDQN gana el 38,9 y el
41,4 % con el plan activo, y el 48,1 y el 43,0 % sin él.

**D3. Vista previa.**
- Las formaciones de C5 y BC5 coinciden en el 100 % de 2 160 pares: la vista previa congelada es la misma en los dos
  brazos.
- Se adapta algo a la clase (χ² p < 0,0001, información mutua 0,31 bits).
- **La elección de abridores importa mucho:**

| Familia y clase | Más usado (victoria, n) | Mejor con n ≥ 30 (victoria, n) | Brecha | p |
|---|---|---|---|---|
| PPO clima | 56 (78,5 %, 228) | 25 (100 %, 48) | +21,5 pts | < 0,0001 |
| PPO trick room | 16 (62,5 %, 288) | 56 (86,1 %, 72) | +23,6 pts | < 0,0001 |
| PPO tailwind | 16 (66,3 %, 252) | 14 (71,4 %, 168) | +5,2 pts | 0,0095 |
| DDQN clima | 56 (32,0 %, 228) | 25 (81,2 %, 48) | +49,2 pts | < 0,0001 |
| DDQN trick room | 16 (37,5 %, 288) | 56 (56,9 %, 72) | +19,4 pts | 0,0018 |
| DDQN tailwind | 16 (48,0 %, 252) | — | 0 | 0,0225 |

**La vista previa es candidata.** Es observacional: los abridores dependen del equipo rival.

**D5. Curva contra el compañero** (`k_tr_arq`, victoria por checkpoint, 270 partidas cada una):

| Familia | Brazo | Inicio | Fase 0 (50k) | ~250k | ~500k | ~750k | Final |
|---|---|---|---|---|---|---|---|
| PPO | C5 | 76,3 % | — | 75,6 % | 75,6 % | 76,7 % | 74,8 % |
| PPO | BC5 | 76,3 % | 76,3 % | 75,9 % | 76,7 % | 81,5 % | 84,1 % |
| DDQN | C5 | 51,5 % | — | 51,5 % | 51,1 % | 50,4 % | 50,7 % |
| DDQN | BC5 | 51,5 % | 38,9 % | 44,1 % | 47,0 % | 51,1 % | 46,3 % |

- **PPO aprende a ganarle al compañero:** +9,3 pts sobre C5, IC [+3,2, +15,3]. **No lo transfiere** a H 2.3 ni a
  `htr_arq` (N2a ❌).
- **El compañero es fácil para PPO:** 76 % desde el inicio.
- **DDQN no aprende de él:** −4,4 pts, IC [−11,8, +2,9]. Además se hunde en la fase 0, cuando solo juega contra el
  híbrido (38,9 %). Su `wr_human_` en el entrenamiento sube de ~0,48 a ~0,57, pero eso no se mantiene en `eval`.

**D6. Observación** (252 decisiones en vivo):
- Lo que coincide al 100 %: trick room, clima, tailwind de los dos lados y las banderas de utilidad del rival
  (`trickroom`, `tailwind`).
- **Los contadores de turnos llegan en 0 en el 100 % de las decisiones con el efecto activo** (trick room, clima,
  terreno y tailwind). `field_from_pe` no los llena; solo el simulador de MCTS los usa.
- El agente sabe que hay trick room, pero no cuántos turnos quedan.
- Tampoco recibe la clase de plan del rival ni quién lo activa (el BC sí).
- **Falta observación.**

**D7. Poder:**

| Familia | Prueba | Diferencia | IC 95 % | Efecto mínimo detectable | n para 3 pts |
|---|---|---|---|---|---|
| PPO | N2a | +0,5 pts | [−2,8, +3,7] | 4,1 pts | 2 055 |
| DDQN | N2a | −0,8 pts | [−4,6, +2,9] | 4,7 pts | 2 691 |

**Falta poder solo en PPO**: no descarta un efecto de +3 pts. En DDQN un efecto de 3 pts o más queda descartado.

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-D1, dosis insuficiente | ~55 % | ❌ |
| H-D2, hubo contrajuego | ~30 % | ❌ (DDQN deja activar más) |
| H-D3, la vista previa es candidata | ~45 % | ✅ |
| H-D5a, compañero fácil para PPO | ~85 % | ✅ |
| H-D5b, DDQN no aprende | ~70 % | ✅ |
| H-D6, falta observación | ~35 % | ✅ |
| H-D7, falta poder | ~40 % | PPO ✅, DDQN ❌ |

**Síntesis** (orden por evidencia, como pide §4.36):

| # | Causa | Evidencia | Intervención propuesta |
|---|---|---|---|
| 1 | **Observación**: turnos del campo en 0 y sin señal del plan | determinista: 0 % de 252 decisiones | llenar los turnos en `field_from_pe` (corrección de código) y evaluar el bloque de plan para PPO / DDQN; requiere ajuste fino, porque las redes se entrenaron con esas entradas en 0 |
| 2 | **Vista previa**: congelada, igual en los dos brazos, y la elección pesa 20–49 pts | p < 0,0001 en 4 de 6 cortes | entrenar o descongelar la vista previa contra arquetipos |
| 3 | **PPO aprende y no transfiere; compañero fácil** | +9,3 pts contra `k_tr_arq`, IC [3,2, 15,3]; N2a +0,5 | variedad de compañeros de arquetipo o uno más difícil |
| 4 | **DDQN no aprende del compañero** | −4,4 pts, IC [−11,8, +2,9]; cae en la fase 0 | revisar la receta de DDQN con el híbrido (sin fase 0 exclusiva) |
| 5 | Falta poder en PPO | IC de N2a hasta +3,7 | más partidas si se repite la comparación |

**Lectura.** El agente no cambió su forma de jugar contra el plan aunque vio de 2 a 4 veces más partidas con el plan
activo. Lo más probable es que no pueda: no ve cuánto dura el efecto, y la vista previa, que decide con qué abre y
pesa hasta 49 pts, no aprende. PPO solo aprendió a ganarle a su compañero.

### 5.35 Nivel 2 del baseline 5 con el híbrido `k_tr_arq` (05-12-2026, código `6c7069a`)

Pre-registro: §4.35, un desvío declarado porque el nivel 1 estaba en 14 de 20. Cola `human_bc_level2_queue.sh`:
- pruebas y humos con rc = 0 (humo contra H 2.3: 2 de 2);
- 12 entrenamientos con rc = 0 (PPO 54–59 min, DDQN 79–80 min);
- 120 evaluaciones con rc = 0;
- caché borrada 5 veces entre entrenamientos (131–154 GB); el vigía de 220 GB (`cache_watchdog.sh`, 0514295) no tuvo que actuar.

| Indicador | Familia | Pares | C5 | BC5 | Diferencia | Prueba | Cumple |
|---|---|---|---|---|---|---|---|
| N2a, rivales no vistos | PPO | 1 080 | 69,4 % | 69,9 % | +0,5 pts | McNemar b / c = 159 / 164, p = 0,41 | ❌ |
| N2b, sin retroceso | PPO | 2 400 | 84,5 % | 85,4 % | +0,9 pts | cota 95 % −0,49 > −1,5 | ✅ |
| N2c, series BO3 | PPO | 360 | 69,2 % | 72,8 % | +3,6 pts | cota 95 % −0,88 > −1,5 | ✅ |
| N2a, rivales no vistos | DDQN | 1 080 | 42,9 % | 42,0 % | −0,8 pts | McNemar b / c = 216 / 207, p = 0,69 | ❌ |
| N2b, sin retroceso | DDQN | 2 400 | 59,1 % | 58,5 % | −0,5 pts | cota 95 % −2,60 > −1,5 | ❌ |
| N2c, series BO3 | DDQN | 360 | 39,2 % | 36,1 % | −3,1 pts | cota 95 % −7,59 > −1,5 | ❌ |
| N2d, web | — | — | — | — | — | sin datos (falta el OK del usuario) | ⚪ |

**Detalle de N2a** (ningún corte es significativo):

| Familia | Corte | C5 | BC5 | b / c | p |
|---|---|---|---|---|---|
| PPO | H 2.3 | 75,9 % | 75,6 % | 74 / 72 | 0,60 |
| PPO | `htr_arq` | 63,0 % | 64,3 % | 85 / 92 | 0,33 |
| PPO | clima | 77,5 % | 75,6 % | 57 / 50 | 0,78 |
| PPO | trick room | 65,6 % | 68,6 % | 50 / 61 | 0,17 |
| PPO | tailwind | 65,3 % | 65,6 % | 52 / 53 | 0,50 |
| DDQN | H 2.3 | 47,4 % | 47,8 % | 109 / 111 | 0,47 |
| DDQN | `htr_arq` | 38,3 % | 36,3 % | 107 / 96 | 0,80 |
| DDQN | clima | 43,3 % | 41,4 % | 73 / 66 | 0,75 |
| DDQN | trick room | 48,6 % | 44,2 % | 71 / 55 | 0,94 |
| DDQN | tailwind | 36,7 % | 40,6 % | 72 / 86 | 0,15 |

**Descriptivo** (no cuenta; 270 pares por fila):

| Familia | Rival | C5 | BC5 | Diferencia |
|---|---|---|---|---|
| PPO | nivel 4 | 75,9 % | 80,4 % | +4,4 pts |
| PPO | `k_tr_arq` (el de entrenamiento) | 79,3 % | 81,9 % | +2,6 pts |
| DDQN | nivel 4 | 49,6 % | 50,7 % | +1,1 pts |
| DDQN | `k_tr_arq` | 51,9 % | 48,9 % | −3,0 pts |

**Tablero de cierre: cumplen 16 de 27 indicadores** (nivel 1: 14 de 20, sin cambios desde §5.34; nivel 2: 2 de 7,
N2b y N2c de PPO). **El baseline 5 no se cierra.**

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-N1, N2a PPO | ~40 % | ❌ +0,5 pts, p = 0,41 |
| H-N2, N2a DDQN | ~35 % | ❌ −0,8 pts |
| H-N3, N2b en las dos familias | ~70 % | ❌ solo PPO; en DDQN la cota es −2,60 |
| H-N4, N2c en las dos familias | ~50 % | ❌ solo PPO; en DDQN la cota es −7,59 |

**Lectura:**
1. **El híbrido en la mezcla no mejora a ninguna familia contra arquetipos no vistos.** Las diferencias de N2a
   (+0,5 / −0,8 pts) están dentro del ruido, con 1 080 pares por familia.
2. **En PPO es inocuo.** No retrocede contra las heurísticas, no empeora en series y le gana algo más al nivel 4
   (+4,4 pts, descriptivo). La ganancia no se transfiere a H 2.3 ni a `htr_arq`.
3. **En DDQN no se descarta un retroceso.** Las diferencias son pequeñas (−0,5 en N2b, −3,1 en series), pero las cotas
   caen bajo −1,5. Ni siquiera mejora contra el propio `k_tr_arq` (−3,0 pts, descriptivo): con 250k pasos del
   híbrido en +1M, DDQN no aprendió a jugarle.
4. **Para la tesis:** un rival de entrenamiento que juega planes al estilo humano, en el 25 % de los pasos y con +1M
   pasos de ajuste, no basta para que PPO / DDQN dejen de perder contra arquetipos que no vieron. El límite no está
   solo en el realismo del rival: ni el realismo (§5.25–5.33) ni el plan forzado (§5.34) se trasladan al agente con
   esta receta.

### 5.34 Baseline 5 híbrido: BC + regla de plan con el tablero (04-12-2026, código `f411244`)

Pre-registro: §4.34. Humo estricto: 0 excepciones y 5 decisiones forzadas por la regla.

**Selección en `val`** (540 partidas por candidato; chequeos de 6):

| Candidato | PPO v4 gana (clima + TR) | PPO v4 gana (tailwind) | Protect | Cambios | Plan clima | Plan TR | Plan tailwind | Chequeos |
|---|---|---|---|---|---|---|---|---|
| k_tr_bc | 76,7 % | 83,3 % | 15,7 % | 10,1 % | 88,9 % | 18,9 % | 25,6 % | 0 |
| **k_tr_arq** | 60,6 % | 73,9 % | 13,6 % | 10,0 % | 100 % | 83,3 % | 58,9 % | **5** (falla la banda) |
| k_plan_bc | 70,8 % | 78,3 % | 14,8 % | 11,0 % | 90,6 % | 18,3 % | 42,8 % | 2 |
| k_plan_arq | 65,6 % | 72,8 % | 11,8 % | 9,6 % | 99,4 % | 78,9 % | 91,7 % | 4 |
| htr_arq | 60,0 % | 52,2 % | 14,4 % | 10,1 % | 94,4 % | 71,1 % | 50,6 % | 3 |
| nivel 4 | 70,3 % | 82,2 % | 11,2 % | 3,4 % | 100 % | 25,0 % | 51,1 % | |

**Elegido: k_tr_arq** (M3, τ = 1, top-p 0,95, regla `tr`, vista previa `arq`). La vista previa `arq` es la que más aporta: lleva a la batalla el equipo del plan.

**Fase B en `eval`** (`fase_b_v7`; 25 435 decisiones, 0 excepciones; la regla forzó el 5,1 % de las decisiones):

| Indicador | Valor | Cumple |
|---|---|---|
| Hábitos frente a PPO v4 | Protect 11,1 %, cambios 10,5 % (banda: Protect ≥ 11,31) | ❌ por 0,2 pts |
| Hábitos frente a DDQN v3 | Protect 9,6 %, cambios 11,3 % | ❌ |
| Plan clima | 99,8 % frente a 100 % del nivel 4 | ❌ (1 partida de 402) |
| Plan trick room | 88,6 % frente a 54,7 % | ✅ |
| Plan tailwind | 51,5 % frente a 42,5 % | ✅ |
| H-BC1 PPO v4 clima | 74,9 frente a 74,4 % (−0,5 pts, p = 0,60) | ❌ |
| H-BC1 PPO v4 trick room | 69,9 frente a 80,1 % (+10,2 pts, p = 0,0005) | ✅ |
| H-BC1 PPO v4 tailwind | 70,9 frente a 76,1 % (+5,2 pts, p = 0,047) | ✅ |
| H-BC1 DDQN v3 clima | 49,3 frente a 43,5 % (−5,7 pts, p = 0,95) | ❌ |
| H-BC1 DDQN v3 trick room | 49,8 frente a 54,0 % (+4,2 pts, p = 0,12) | ❌ |

**Tablero: cumplen 14 de 27 indicadores; nivel 1, 14 de 20.** Es el mejor resultado hasta ahora (antes: 13 de 15 con el tablero viejo, 12 de 27 en el paso 3). Todos los de fase A, imitación e integridad cumplen. Fallan:
- los 2 de hábitos (Protect apenas por debajo);
- el plan de clima, por una partida;
- H-BC1 en clima (PPO v4 y DDQN v3) y en trick room de DDQN v3 (va en la dirección buscada, pero no es significativo).

El nivel 2 no se encola porque el nivel 1 no queda todo en ✅ (§4.34).

**Hipótesis:**

| Id | Resultado |
|---|---|
| H-Y1 | ❌ El elegido cumple 5 de 6 en `val` (falla la banda). |
| H-Y2 | ❌ En `eval`, Protect 11,1 / 9,6 %, por debajo de 11,31. |
| H-Y3 | ❌ Confirma 2 de 5 (PPO v4 en trick room y tailwind). |
| H-Y4 | ❌ |

**Lectura.** El híbrido cubre trick room y tailwind contra PPO v4: le gana menos que el nivel 4, y por bastante en trick room. En clima queda igual que el nivel 4, y contra DDQN v3 no hay ventaja confirmada. Clima es el arquetipo que falta: el nivel 4 ya lo activa el 100 % de las veces, así que la regla no añade nada ahí.

### 5.33 Paso 4 del BC: piKL con el nivel 4 (04-12-2026, código `b73819c`)

Pre-registro: §4.33. Humo estricto: 0 excepciones. Las 23 decisiones recibieron puntajes del nivel 4, y el 56 % de los pares del BC tuvo puntaje; los demás son cambios y pasar.

**Rejilla de λ en `val`** (M3, 540 partidas cada una):

| λ | Cobertura del núcleo | PPO v4 gana (clima + TR) | Protect | Cambios | Plan clima | Plan TR | Plan tailwind | Banda |
|---|---|---|---|---|---|---|---|---|
| 5 | 85,7 % | 70,6 % | 1,9 % | 2,1 % | 87,8 % | 22,2 % | 31,1 % | ❌ |
| 10 | 87,0 % | 66,7 % | 2,7 % | 1,8 % | 91,1 % | 23,3 % | 33,3 % | ❌ |
| **25** | 90,2 % | 67,5 % | 3,5 % | 2,0 % | 85,6 % | 22,8 % | 30,6 % | ❌ |
| 50 | 89,6 % | 67,8 % | 4,8 % | 2,2 % | 87,2 % | 27,2 % | 30,6 % | ❌ |
| nivel 4 | — | 68,9 % | 10,7 % | 3,4 % | 100 % | 25,0 % | 53,3 % | |

No hubo candidatos: ningún λ queda en la banda de hábitos. Por la regla de respaldo se eligió **λ = 25**, el único con cobertura ≥ 90 %.

**Fase B en `eval`** (`fase_b_v6`; 20 902 decisiones, 0 excepciones; las 16 159 decisiones de piKL tuvieron puntajes):
- **Cobertura del núcleo: 91,2 % ✅.**
- **Hábitos ❌:** Protect 3,3 % y cambios 2,5–3,1 %, muy por debajo de la banda.
- **Planes ❌:** clima 69,9 % (nivel 4: 100 %), trick room 38,3 % (57,7 %), tailwind 20,9 % (41,8 %).
- **H-BC1 ❌ en las 5 pruebas.** La diferencia se achica frente a M3 solo (trick room de PPO v4: −2,5 pts, antes −10,9), pero ningún rival le gana menos al BC que al nivel 4:

| Familia | Clase | Gana a nivel 4 | Gana al BC | Diferencia | p |
|---|---|---|---|---|---|
| PPO v4 | clima | 74,6 % | 82,3 % | −7,7 | 0,997 |
| PPO v4 | trick room | 76,9 % | 79,4 % | −2,5 | 0,833 |
| PPO v4 | tailwind | 76,4 % | 82,1 % | −5,7 | 0,984 |
| DDQN v3 | clima | 44,5 % | 50,0 % | −5,5 | 0,950 |
| DDQN v3 | trick room | 51,0 % | 57,5 % | −6,5 | 0,976 |

**Tablero:** cumplen 10 de 27 indicadores; nivel 1, 10 de 20. Respecto del paso 3 se pierden los 2 de hábitos.

**Hipótesis:**

| Id | Resultado |
|---|---|
| H-K1 | ❌ Ningún λ cumple cobertura y banda a la vez. |
| H-K2 | ✅ Con λ = 25, PPO v4 gana en `val` 67,5 % en clima + TR frente a 68,9 % contra el nivel 4 (descriptivo). |
| H-K3 | ❌ No confirma H-BC1 en `eval`. |
| H-K4 | ❌ No cumple el nivel 1. |

**Lectura.** piKL acerca el BC a la fuerza del nivel 4, pero a costa de lo humano. La utilidad del nivel 4 casi no valora Protect ni los cambios. Dar a los pares sin puntaje la media de Q no los deja neutrales: quedan por debajo del máximo, y exp((Q − max Q) / λ) los aplasta incluso con λ = 50. Ninguna de las cuatro líneas de §4.31 (forma de elegir, modelo, piKL) da un BC que sea a la vez humano en hábitos y más difícil que el nivel 4 en arquetipos. **El plan pre-registrado del BC queda agotado sin cerrar el nivel 1.** Cualquier ajuste de piKL a partir de estos datos (otra Q para Protect o los cambios, otra referencia que no sea el máximo) sería post hoc y tendría que pre-registrarse aparte.

### 5.32 Paso 3 del BC: bloque de plan, rating y ajuste fino (04-12-2026, código `9d5bafc`)

Pre-registro: §4.32. Una primera corrida (`14857bb`) se anuló por un error de implementación: el codificador caía a la forma plana con el bloque de plan (registro de cambios). Estos son los datos de la corrida corregida.

**Elección del modelo** (fase A + NLL de prueba ≤ 1,372; razón de Trick Room en `val` = probabilidad del BC a τ = 1 / frecuencia humana):

| Modelo | Fase A + NLL | NLL prueba | Top-1 prueba | NLL val | Razón TR (val) | Razón TR turno 1 |
|---|---|---|---|---|---|---|
| M0 (BC actual) | ✅ | 1,322 | 48,8 % | 1,352 | 0,78 | 0,65 |
| M1 (bloque de plan) | ✅ | 1,321 | 48,9 % | 1,355 | 0,76 | 0,66 |
| M2 (+ rating) | ✅ | 1,319 | 48,6 % | 1,357 | 0,78 | 0,66 |
| **M3 (M2 afinado clima / TR)** | ✅ | 1,313 | 49,3 % | 1,348 | **0,89** | **0,74** |

El bloque de plan solo (M1, M2) no cambia la calibración. El ajuste fino en clima / trick room sí la sube (0,78 → 0,89) y además mejora la NLL. **Elegido: M3.**

**Forma de elegir en `val`** (M3, 540 partidas cada una, banda de la escalera):

| Forma | PPO v4 gana (clima + TR) | Protect | Cambios | Banda |
|---|---|---|---|---|
| τ = 1 | 76,1 % | 15,4 % | 11,3 % | ✅ |
| **top-p 0,95** | 72,8 % | 14,7 % | 11,0 % | ✅ |
| nivel 4 (referencia) | 70,6 % | 10,8 % | 3,2 % | |

**Elegida: top-p 0,95.**

**Fase B en `eval`** (`fase_b_v5`; 23 707 decisiones, 0 excepciones):
- **Hábitos ✅:** frente a PPO v4, Protect 14,6 % y cambios 10,7 %; frente a DDQN v3, 12,5 / 11,7 %.
- **Planes ❌:** clima 71,1 % (nivel 4: 100 %), trick room 25,9 % (55,0 %), tailwind 27,1 % (40,5 %).
- **H-BC1 ❌ en todos los casos.** Cada rival le gana al BC más que al nivel 4:

| Familia | Clase | Gana a nivel 4 | Gana al BC | Diferencia | p |
|---|---|---|---|---|---|
| PPO v4 | clima | 74,4 % | 87,1 % | −12,7 | 1,000 |
| PPO v4 | trick room | 78,6 % | 89,6 % | −10,9 | 1,000 |
| PPO v4 | tailwind | 80,6 % | 81,3 % | −0,7 | 0,643 |
| DDQN v3 | clima | 44,0 % | 54,0 % | −10,0 | 0,998 |
| DDQN v3 | trick room | 55,5 % | 67,4 % | −11,9 | 1,000 |

**Tablero de cierre:** cumplen 12 de 27 indicadores. Nivel 1: 12 de 20. Nivel 2: 0 de 7, sin datos.
- Imitación aporta dos filas, cobertura 95,8 % y NLL 1,313: por eso el nivel 1 cuenta 20 indicadores y no 18.
- Fallan los 3 de planes y los 5 de H-BC1.

**Conclusión.** El paso 3 mejora la imitación y la calibración offline de Trick Room, pero no se traduce en juego: el BC sin reglas sigue siendo un rival más fácil que el nivel 4 en clima y trick room, para PPO v4 y para DDQN v3. Ninguna variante sin reglas pasa la fase B, y el BC no entra en la mezcla. Queda el paso 4 de §4.31 (piKL: BC regularizado hacia la búsqueda), que no está pre-registrado en detalle.

### 5.31 Calibración del BC y tableros de cierre (04-12-2026, código `f772eea`)

Pre-registro: §4.31, paso 1 (descriptivo).
- **Situaciones de trick room:** 2 935, de equipos de esa clase; 455 de jugadores no vistos (`val` + `test`).
- **Hábitos:** 39 962 huecos de jugadores no vistos.

**1. Probabilidad de elegir Trick Room en las situaciones en que se podía:**

| Grupo | Situaciones | Humanos | BC τ = 1 | τ = 0 | top-p 0,9 | p del BC cuando el humano lo usó |
|---|---|---|---|---|---|---|
| **val + test** | 455 | **26,4 %** | **19,3 %** | 19,3 % | 19,8 % | 26,3 % |
| train | 2 480 | 26,0 % | 16,7 % | 13,2 % | 16,5 % | 26,6 % |
| turno 1 (todas) | 607 | **54,5 %** | **29,5 %** | 36,2 % | 31,3 % | 34,8 % |
| turno ≥ 2 (todas) | 2 328 | 18,6 % | 13,9 % | 8,4 % | 13,3 % | 20,3 % |

**Regla de lectura:** en `val` + `test`, el BC da 19,3 / 26,4 = **0,73** × la frecuencia humana. Queda por debajo de
0,75, así que **el hueco está en el modelo → paso 3**. Queda cerca del umbral. **H-C1: no.**

**2. Hábitos esperados y cobertura** (offline, jugadores no vistos; humanos: Protect 14,6 %, cambios 11,5 %):

| Forma de elegir | Protect | Cambios | Cobertura |
|---|---|---|---|
| τ = 1 | 16,0 % | 11,5 % | 100 % |
| τ = 0 | 16,9 % | 11,2 % | 42,8 % |
| **top-p 0,95** | 16,4 % | 11,4 % | **96,6 %** |
| top-p 0,9 | 16,7 % | 11,3 % | 92,6 % |
| top-p 0,8 | 17,0 % | 11,2 % | 84,2 % |
| top-p 0,7 / 0,5 | 17,1 / 17,0 % | 11,1 / 11,2 % | 75,8 / 60,4 % |

**H-C2: sí.** top-p 0,95 tiene cobertura ≥ 90 % y hábitos esperados dentro de la banda de la escalera (Protect
11,3–16,7 %, cambios 10,2–16,5 %). top-p 0,9 queda justo por encima en Protect (16,7 %).

**3. Tableros de cierre de las fases B ya medidas** (15 indicadores):

| Variante | Cumplen | Faltan |
|---|---|---|
| BC original τ = 1 (§5.25) | 8 | hábitos ×2, planes ×3, H-BC1 ×2 |
| `t0_bc` (§5.27) | 8 | hábitos ×2, planes ×3, H-BC1 ×2 |
| **`htr_arq` (§5.29, banda original)** | **13** | hábitos frente a PPO v4 (cambios 9,5 %), plan tailwind (37 frente a 44 %) |
| `htr_arq` (banda de la escalera, §5.30) | 12 | hábitos frente a PPO v4 y DDQN v3, plan tailwind |
| `hplan_arq` (banda de la escalera, §5.30) | 12 | hábitos ×2, H-BC1 clima |

La fase A tiene los 7 indicadores en ✅ en todas.

**Lectura:**
1. **El BC aprendió poco del trick room del turno 1.** Los humanos lo usan en el 54,5 % de esas situaciones, y el BC
   le da 29,5 %. En los turnos siguientes queda más cerca (13,9 frente a 18,6 %).
2. **Cuando el humano sí lo usó, el BC le daba solo 26 %.** Lo ve posible, pero no como la jugada principal.
3. **Offline, τ = 0 no suprime trick room** (19,3 % en jugadores no vistos), mientras que en vivo cayó al 8 % (§5.28).
   En vivo los estados son distintos: los fija PPO, no un humano. Ese cambio de distribución también pesa.
4. **El sorteo recortado conserva los hábitos humanos.** top-p 0,95 cubre el 97 % de las jugadas humanas.

**Siguiente según la regla:** el paso 3 (modelo), con pre-registro aparte antes de entrenar.

### 5.30 Resultados con la banda de hábitos de la escalera (02-12-2026, código `52f6ebb`)

Pre-registro: §4.30. Es un desvío post hoc, por decisión del usuario.

**Banda de la escalera** (330 jugadores con ≥ 100 acciones, de 859; 243 503 acciones): **Protect 11,3–16,7 %,
cambios 10,2–16,5 %** (P25–P75 por jugador). Medianas: 14,1 y 12,9 %. Agregado: 15,1 y 12,2 %. La banda original
era 6–14 y 3–9 %.

| Criterio | htr_arq (repuntuado, mismas partidas de §5.29) | hplan_arq (`eval`, `fase_b_v4`) |
|---|---|---|
| 0. Integridad | ✅ | ✅ (17 077 decisiones, 0 excepciones) |
| 4. Hábitos frente a PPO v4 (Protect / cambios) | 11,7 / **9,5 %** ❌ | **9,1 / 8,4 %** ❌ |
| 4. Ídem frente a DDQN v3 | 10,6 / 8,9 % ❌ | 7,0 / 8,3 % ❌ |
| 5. Plan clima / TR / tailwind (nivel 4: 100 / 57 / 40 %) | 100 / 90 / 37 % ❌ | **100 / 91 / 91 %** ✅ |
| 6. H-BC1 clima: PPO v4 gana al nivel 4 / al BC | 76,1 / 69,4 % ✅ | 71,1 / 69,9 % (+1,2 pts, p = 0,37) ❌ |
| 6. H-BC1 trick room | 79,6 / 54,0 % ✅ | 77,1 / 58,7 % (+18,4 pts) ✅ |
| Tailwind (descriptivo) | 77,6 / 61,7 % | 75,4 / **46,8 %** (+28,6 pts) |
| Series BO3: PPO v4 gana | 60 % | 65 % |

**Conclusión: ninguna pasa la fase B.** Por la regla de §4.30 ninguna entra como baseline 5.

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-B1 (`htr_arq` cumple el criterio 4 con la banda nueva) | ~70 % | **No:** los cambios (9,5 %) quedan por debajo |
| H-B2 (`hplan_arq` activa tailwind ≥ nivel 4) | ~80 % | **Sí:** 90,5 frente a 40,0 % |
| H-B3 (`hplan_arq` cumple H-BC1 en clima y TR) | ~55 % | **No:** TR sí, clima no (+1,2 pts) |
| H-B4 (`hplan_arq` pasa la fase B) | ~45 % | **No** |

**Lectura:**
1. **La banda nueva se movió hacia arriba, y ahora el híbrido queda por debajo.** Con la banda original el BC
   cambiaba de más; con la de la escalera, el híbrido usa Protect y cambia de menos. La regla de plan ocupa turnos que
   el BC usaba para Protect y para cambiar, y τ = 0 también reduce los cambios: `t10_bc` (14,5 / 10,7 %, §5.25) sí
   entraba en esta banda.
2. **Hay una tensión entre parecerse a los humanos y ser difícil.** Lo que acerca el BC a la escalera en hábitos (τ = 1,
   sin regla) lo vuelve fácil. Lo que lo vuelve difícil (τ = 0 + regla de plan) lo aleja en hábitos.
3. **Como rival, los híbridos son los más difíciles medidos hasta ahora en arquetipos:**
   - `htr_arq`: PPO v4 le gana 54 % en trick room;
   - `hplan_arq`: PPO v4 le gana 47 % en tailwind y 59 % en trick room;
   - contra el nivel 4 gana entre el 71 y el 80 %.

Lo que siga lo decide el usuario. Cualquier uso de los híbridos fuera de la regla queda como desvío.

### 5.29 Resultados del híbrido BC + regla de plan (02-12-2026, código `df8fe11`)

Pre-registro: §4.29. La prueba de 4 partidas aplicó la regla (4 decisiones forzadas, 0 excepciones).

**1. Selección en `val`** (540 partidas por variante; "PPO v4 gana" = su tasa de victorias en clima + trick room):

| Variante | Regla | Vista previa | PPO v4 gana | Protect | Cambios | Plan clima | Plan TR | Plan tailwind |
|---|---|---|---|---|---|---|---|---|
| h0_bc (= t0_bc, referencia) | — | bc | 61,7 % | 15,3 % | 11,3 % | 86,1 % | 0,0 % | 26,7 % |
| htr_bc | tr | bc | 59,2 % | 13,4 % | 10,6 % | 83,9 % | 12,8 % | 31,7 % |
| **htr_arq (elegida)** | tr | arq | **56,4 %** | 14,6 % | 9,9 % | 98,3 % | 67,8 % | 46,7 % |
| hplan_bc | plan | bc | 65,0 % | 13,6 % | 10,6 % | 85,6 % | 11,7 % | 36,7 % |
| hplan_arq | plan | arq | 59,4 % | 12,5 % | 9,3 % | 99,4 % | 68,9 % | 95,6 % |
| nivel 4 (referencia) | — | — | 71,7 % | 10,7 % | 3,2 % | 100 % | 25,0 % | 45,6 % |

Trick room en `val` con la medida de §4.28: con `arq`, el híbrido lo intenta en el 56 % de los turnos posibles (humanos
22 %, nivel 4 13 %). Con la vista previa `bc` casi no llega a tener a quien lo pone en el campo, y la regla apenas
actúa (10 %).

**2. Fase B en `eval` de `htr_arq`** (`fase_b_v3`; 17 065 decisiones del BC, 0 excepciones):

| Criterio | t0_bc (§5.27) | **htr_arq** | Cumple |
|---|---|---|---|
| 4. Hábitos frente a PPO v4 (Protect / cambios; banda 6–14 / 3–9 %) | 14,2 / 9,7 % | 11,7 / **9,5 %** | ❌ (por 0,5 pts) |
| 4. Ídem frente a DDQN v3 | 12,2 / 9,2 % | 10,6 / 8,9 % | ✅ |
| 5. Plan clima (nivel 4: 100 %) | 72,9 % | 100 % | ✅ |
| 5. Plan trick room (nivel 4: 56,0 %) | 17,7 % | **90,3 %** | ✅ |
| 5. Plan tailwind (nivel 4: 43,5 %) | 22,6 % | 37,1 % | ❌ |
| 6. H-BC1 clima: PPO v4 gana al nivel 4 / al BC | 72,4 / 76,4 % | 76,1 / **69,4 %** (+6,7 pts, p = 0,012) | ✅ |
| 6. H-BC1 trick room | 75,1 / 86,1 % | 79,6 / **54,0 %** (+25,6 pts, p < 0,0001) | ✅ |
| Tailwind (descriptivo) | 77,4 / 65,9 % | 77,6 / 61,7 % (+15,9 pts) | — |
| Series BO3: PPO v4 gana | 85 % | **60 %** | — |

**Conclusión: no pasa la fase B.** Por la regla pre-registrada no entra en la mezcla. Falla el criterio 4 (cambios
frente a PPO v4, 9,5 % con tope 9 %) y el criterio 5 en tailwind (37 % frente a 44 %). **H-BC1 se confirma por
primera vez:** el híbrido es más difícil que el nivel 4 en clima y, sobre todo, en trick room.

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-H1 (activa TR en `val` ≥ nivel 4) | ~70 % | **Sí:** 67,8 frente a 25,0 % |
| H-H2 (≥ 3 pts más difícil que h0_bc en `val`) | ~55 % | **Sí:** 56,4 frente a 61,7 % (−5,3 pts) |
| H-H3 (cumple H-BC1 en TR en `eval`) | ~40 % | **Sí:** +25,6 pts, p < 0,0001 |
| H-H4 (pasa la fase B completa) | ~10 % | **No** (criterios 4 y 5) |

**Lectura:**
1. **El hueco de trick room se cierra con la regla y la vista previa juntas.** La regla sola no basta si el BC no abre
   con quien lo pone; la vista previa sola tampoco basta si el BC no lo usa.
2. **El híbrido es el rival más difícil para PPO v4 en arquetipos:** PPO v4 le gana 54 % en trick room, frente al
   80 % contra el nivel 4.
3. **Los dos fallos están cerca del umbral.** Los cambios (9,5 %) quedan por debajo de los humanos de la escalera
   (11,9 %, §5.27). Tailwind no lo cubre la regla `tr`. `hplan_arq` lo activaba en el 96 % en `val`, pero fue 3 pts
   más fácil y la regla eligió `htr_arq`.

**Decisiones del usuario:**
- Ninguna variante puede entrar en la mezcla sin una de estas decisiones:
  - recalibrar la banda de hábitos (post hoc);
  - medir `hplan_arq` en `eval` (elección post hoc, declarada como tal);
  - aceptar `htr_arq` por H-BC1 pese a los criterios 4 y 5.
- Lo que se decida se registra como desvío.

### 5.28 Diagnóstico de trick room del BC (02-12-2026, código `5c0d94e`)

Pre-registro: §4.28 (descriptivo). Equipos de la clase trick room. Los humanos son las perspectivas de las
repeticiones de la escalera (2 586 con equipo trick room). En vivo: `eval`, PPO v4 s0–s2, 402 partidas por rival.

| Quién | Llega al campo | Lo intenta en la partida | Por turno | En el turno 1 | Oportunidades |
|---|---|---|---|---|---|
| **Humanos (escalera)** | 59,4 % | 45,5 % | **21,6 %** | **48,9 %** | 3 810 |
| Nivel 4 | 100 % | 58,7 % | 32,1 % | 40,3 % | 863 |
| BC `t0_bc` (τ = 0) | 73,1 % | 26,5 % | **8,0 %** | **22,2 %** | 1 083 |
| BC `t10_bc` (τ = 1) | 71,1 % | 45,5 % | 14,2 % | 23,8 % | 977 |
| BC `t0_arq` | 100 % | 27,1 % | 8,1 % | 27,1 % | 1 391 |

- **Llega al campo:** partidas en que tuvo a quien lo pone en el campo con trick room sin activar.
- **Lo intenta en la partida:** de esas partidas, las que tienen al menos un intento.
- **Por turno:** se descuentan los turnos en que no pudo actuar (`|cant|`).

**Expectativa (BC por turno < mitad de los humanos): se cumple.** 8,0 % frente a 21,6 %.

**Lectura:**
1. **El hueco está en el combate, no en la vista previa.** El BC tiene a quien pone trick room en el campo más a
   menudo que los humanos (73 % frente a 59 %), pero lo usa en un tercio de los turnos posibles. Abrir con él (`arq`)
   lleva la llegada al 100 % sin cambiar la tasa de uso (8 %).
2. **Con τ = 0 empeora.** Al jugar la acción más probable, trick room casi nunca gana a un ataque: por turno baja de
   14,2 % (τ = 1) a 8,0 %. El muestreo lo rescataba en parte.
3. Por eso el siguiente paso es la regla de plan híbrida (§4.29).

La prueba del primer lanzamiento se detuvo porque el protocolo de nuestro servidor local no trae `|showteam|`. Desde
`5c0d94e` la hoja del rival sale del equipo que conoce el backend. Los humanos sí traen la hoja en el registro.

### 5.27 Resultados de las variantes del BC (02-12-2026, código `dcd01e0` / `a69c89f`)

Pre-registro: §4.27. Se usa el mismo BC (`cero_todo`); cambian la temperatura del combate y la vista previa.

**1. Selección en `val`.** PPO v4 s0–s2 jugó 540 partidas contra cada variante, con equipos de clima, trick room y
tailwind. La columna "PPO v4 gana" es su tasa de victorias en clima + trick room.

| Variante | PPO v4 gana | Protect | Cambios | Plan clima | Plan TR | Plan tailwind |
|---|---|---|---|---|---|---|
| t10_bc (§5.25) | 73,3 % | 15,0 % | 11,3 % | 88,3 % | 6,1 % | 29,4 % |
| t10_arq | 70,6 % | 15,2 % | 10,7 % | 98,9 % | 16,1 % | 49,4 % |
| t05_bc_greedy | 60,0 % | 15,4 % | 12,8 % | 92,8 % | 0,6 % | 23,9 % |
| t03_bc_greedy | 57,2 % | 14,3 % | 11,6 % | 91,7 % | 0,6 % | 25,6 % |
| t03_arq | 60,3 % | 15,7 % | 10,1 % | 97,8 % | 15,0 % | 50,6 % |
| **t0_bc (elegida)** | 60,3 % | 13,6 % | 10,9 % | 85,6 % | 1,7 % | 30,6 % |
| t0_bc_greedy | 53,9 % | 15,3 % | 12,5 % | 95,6 % | 0,0 % | 27,8 % |
| t0_arq | 63,3 % | 17,1 % | 10,9 % | 97,2 % | 3,3 % | 52,8 % |
| nivel 4 (referencia) | 71,1 % | 10,7 % | 3,3 % | 100 % | 26,1 % | 48,3 % |

La tabla completa de las 12 variantes está en `variantes_val.md`. **Ninguna variante entra en la banda de
hábitos**: los cambios quedan entre 10 y 13 % con cualquier τ. Por la regla 3 se elige la más cercana a la banda,
`t0_bc`: τ = 0 y la vista previa del BC con sorteo.

**2. Fase B en `eval` de `t0_bc`** (`fase_b_v2`; 15 919 decisiones del BC, 0 excepciones):

| Criterio | t10_bc (§5.25) | **t0_bc** |
|---|---|---|
| 4. Hábitos frente a PPO v4 (Protect / cambios) | 14,5 / 10,7 % ❌ | 14,2 / 9,7 % ❌ |
| 5. Plan clima / TR / tailwind (nivel 4: 100 / 61 / 40 %) | 71 / 29 / 26 % ❌ | 73 / 18 / 23 % ❌ |
| 6. PPO v4 gana contra el BC frente al nivel 4, en clima | 87,3 frente a 73,9 % (−13,4 pts) | **76,4 frente a 72,4 % (−4,0 pts)** ❌ |
| 6. Ídem, en trick room | 90,0 frente a 77,6 % (−12,4 pts) | 86,1 frente a 75,1 % (−10,9 pts) ❌ |
| Tailwind (descriptivo) | 82,1 frente a 76,9 % | **65,9 frente a 77,4 % (+11,4 pts, p = 0,0002)** |
| Series BO3: PPO v4 gana | 95 % | 85 % |

**Hipótesis:**

| Id | Expectativa | Resultado |
|---|---|---|
| H-V1 (alguna τ < 1 entra en la banda) | ~65 % | **No.** Los cambios no dependen de τ |
| H-V2 (`arq` activa TR como el nivel 4) | ~60 % | **No:** 13–16 % frente a 26 % en `val` |
| H-V3 (τ < 1 ≥ 5 pts más difícil) | ~60 % | **Sí:** de 73,3 a 53,9–60,3 % en `val` |
| H-V4 (la elegida pasa la fase B) | ~25 % | **No** |

**Dato descriptivo agregado después de medir, no pre-registrado.** Los humanos de las repeticiones de
entrenamiento, 19 306 perspectivas con el mismo contador (`context_diag`), usan **Protect en el 15,2 %** de sus
acciones y **cambian en el 11,9 %**. La banda de §4.26 (6–14 % y 3–9 %) salió de 25 partidas de personas jugando en
la web contra nuestro bot. Los hábitos del BC (14,2 % y 9,7 %) están cerca de los de la escalera. El criterio 4
falla por la referencia elegida, no por el BC. Cambiar la banda ahora sería un ajuste post hoc, y lo decide el
usuario.

**Conclusión:** la variante no pasa. Por la regla pre-registrada no entra en la mezcla de entrenamiento.

**Lectura:**
1. **Con τ = 0 el BC es un rival mucho más fuerte.** En tailwind es más difícil que el nivel 4 (+11,4 pts,
   significativo) y en clima casi lo iguala (−4 pts). La mayor parte de la debilidad de §5.25 venía del muestreo.
2. **Trick room es el hueco que queda.** El BC activa trick room en el 18 % de las partidas, frente al 61 % del nivel
   4, incluso cuando la regla `arq` abre con quien lo pone. El problema está en el combate, no solo en la vista previa.
3. **La banda de hábitos venía mal calibrada para esta población.**

Posibles siguientes pasos, a decisión del usuario:
- diagnosticar trick room: cuando el BC tiene al que lo pone en el campo y puede usarlo, ¿cuánto lo usa frente a los
  humanos en la misma situación?;
- una variante híbrida: el BC con τ = 0 y la regla de plan del nivel 4 en los primeros turnos;
- recalibrar la banda con la escalera (post hoc, declarado);
- usar `t0_bc` como rival extra en tailwind, con su propio pre-registro.

### 5.20b Exploración: G y H pilotando equipos según su arquetipo (29-11-2026)

Exploratorio, sin pre-registro: genera hipótesis. Detalle y tablas en
[`pilotaje_arquetipos.md`](pilotaje_arquetipos.md). Usa los datos de la confirmación §4.21 (C19), con el diseño
cruzado: cada equipo lo pilota una vez el agente y una vez joint.

| Clase del equipo propio | G pilota (vs nivel 0) | Ventaja de G sobre joint, nivel 0 | Ventaja, nivel 3 | Ganancia de joint del nivel 0 al 3 |
|---|---|---|---|---|
| sin plan (26) | 67,0 % | +38,5 | +33,9 | +0,5 |
| clima (42) | 75,1 % | +42,6 | +27,2 | **+11,0** |
| Trick Room (21) | 57,3 % | +35,4 | +30,3 | +3,9 |
| Tailwind (164) | 71,6 % | +40,0 | +38,3 | −1,2 |
| terreno (44) | 63,4 % | +36,1 | +36,4 | +1,6 |

**Lectura:**
- G y H pilotan cualquier arquetipo con una ventaja estable sobre joint.
- Conocer el plan vale +11–17 pts para un piloto de equipos de clima, y la extensión A no captura ese valor al
  pilotar (HA − H con clima: −1,4 contra el nivel 3). A sirve como modelo del rival.
- Hipótesis H-P1 (preview y cambio forzado conscientes del plan propio en G/H) y H-P2 (la memoria de serie ayuda
  más con Trick Room: GS − G +7,3). Requieren pre-registro.

## 6. Limitaciones

- Un solo formato (Reg M-C) y un solo pool de equipos.
- La relación entre agentes puede no ser transitiva, por eso cada par se mide directamente.
- Expectimax trabaja con un tope de tiempo de pared por decisión. Los resultados dependen
  de la carga del servidor; se usan siempre `--procs 28` y 2 workers.

- **Hoja abierta en ~5 % de los equipos (corregido el 15-11-2026, db6d4de).** 14 equipos del
  pool exportaban nombres de especie no oficiales (`Garchomp Mega Z`, `Kommo-O`, `Mr-Mime`,
  `Rotom Wash`); poke-env no los emparejaba al leer `|showteam|` y la hoja abierta de esas
  batallas quedaba sin procesar. Afecta por igual a ambos lados en las corridas anteriores
  (confirmación, techos, diversidad); no se espera que cambie las conclusiones.

### Limitaciones de los agentes con aprendizaje (18-11-2026)

- **Decisiones de configuración mirando `eval`** (máscara del aliado, simetría en PPO, REG): la
  cifra final contra `eval` puede estar algo inflada; desde el 17-11-2026 las elecciones se hacen con
  `val`, y la Conclusión formal usa semillas de partida nuevas (`memorizacion_equipos.md` §9).
- **Especialización en el equipo fijo:** con un equipo propio desconocido DDQN gana ~19 % y PPO
  ~31 % contra los heurísticos (§12.1).
- **Los heurísticos casi no ejecutan arquetipos de velocidad** (Trick Room 0–1 %, Tailwind 0–4 % de
  las partidas): se agrega un rival de arquetipos para medirlo (§14.2).

## Registro de cambios del protocolo

| Fecha | Cambio |
|---|---|
| 2026-11-15 | Versión inicial: exploración/confirmación, pruebas, regla de decisión, hipótesis H1–H3 y S1–S3. |
| 2026-11-15 | **Separación de equipos 200/100 (§2b):** por grupos de clones (mismas 6 especies) y estratificada por especies; RL y previews entrenan en `train`, la Conclusión se mide en `eval`, y el prior de SP y los mundos de expectimax salen de `train`. |
| 2026-11-15 | Resultados de la confirmación (§5.1): H2 y H3 confirmadas con ventaja pequeña; H1 sin diferencia demostrada. Diagnóstico exploratorio: la opción C fortalece a joint contra expectimax (+2,3 pts en C1, +0,3 en C2; +1,3 en conjunto). |
| 2026-11-15 | Se agregan los dos niveles de afirmación (umbral práctico provisional: límite inferior del IC ≥ 55 % en BO3), TOST y la sección de agentes con aprendizaje. |
| 2026-11-16 | **Validación reservada (§2b):** subgrupo `val` (30 equipos de `train`, grupos de clones) para elegir checkpoints; `fit` (170) para entrenar. Motivo: memorización medida (84 % con equipos `train` frente a 50 % con `eval`). Ver `memorizacion_equipos.md`. |
| 2026-11-17 | **Checkpoint principal = el último (§3c.2)**; `best.pt` elegido con `val`, resultado secundario. Motivo: `val` eligió en DDQN con regularización un checkpoint ~8 puntos peor contra `eval` que el final. |
| 2026-11-20 | **Hipótesis G1–G2 de MCTS+PUCT v3 (§4.1)**, fijadas antes de medir: G v3.0 contra joint y contra expectimax en bloques nuevos C3 (9401–9417) y C4 (9501–9517), preview greedy, Holm con m = 2; secundaria GS1 (pipeline G con preview Nash) en C3. |
| 2026-11-20 | Enmienda §4.1 antes de medir: se elimina la secundaria GS1 porque no existe un preview Nash entrenado (G caía al orden fijo `/team 1234`). G1–G2 sin cambios. |
| 2026-11-20 | Segunda enmienda §4.1 antes de medir (usuario): se agregan G3 (G > greedy_solo, C3 + C4; Holm pasa a m = 3) y el control G4 (G > random, C3); solo baselines, ningún agente RL. Código congelado `bb9ef00` (v3.1: combate de v3.0 + preview greedy por defecto). |
| 2026-11-20 | Resultados de la confirmación de G (§5.2): G1, G2 y G3 con superioridad práctica (G1 y G2 por poco: límite inferior 55,44 y 55,42 %); control G4 correcto. |
| 2026-11-20 | Hipótesis V1–V4 de MCTS+PUCT v4 (§4.2), fijadas antes de medir: v4 contra joint, expectimax y solo, y v4 frente a v3.1 en pareado, bloques C5 (9601–9617) y C6 (9701–9717); preview según la regla del diagnóstico §7; control V5 contra random. |
| 2026-11-21 | Resultados de la confirmación de G v4 (§5.3): V1–V4 confirmadas con superioridad práctica (62,6 % contra joint, 61,2 % contra expectimax, 64,3 % contra solo) y +5,1 pts sobre v3.1; v4 pasa a ser el valor por defecto de G. |
| 2026-11-21 | Hipótesis W1–W4 de MCTS+PUCT v5 (§4.3), fijadas antes de medir: v5 contra joint, expectimax y solo, y v5 frente a v4 en pareado, bloques C7 (9801–9817) y C8 (9901–9917); control W5 contra random. |
| 2026-11-21 | Resultados de la confirmación de G v5 (§5.4): W1–W4 confirmadas con superioridad práctica (65,5 % contra joint, 63,6 % contra expectimax, 66,8 % contra solo) y +4,5 pts sobre v4 (McNemar p = 6·10⁻¹⁹); v5 pasa a ser el valor por defecto de G. |
| 2026-11-21 | Preview por búsqueda para G v5 (§4.4), fijado antes de medir: exploración S0 greedy / S1 mean / S2 maximin en 9101–9117 con regla de selección; si pasa, X1 (contra joint) y X2 (contra expectimax) en pareado frente al greedy, bloques C9 (10001–10017) y C10 (10101–10117), Holm m = 2. |
| 2026-11-21 | Exploración pre-registrada del motor de inferencia de SP en G v5 (diagnóstico §9): inference frente a oracle_spe y meta en 9101–9117; si meta no es peor (|Δ| ≤ 1 pt o mejor), el default de G pasa a meta. |
| 2026-11-22 | Resultados de la confirmación del preview por búsqueda de G (§5.5): X1 +4,11 pts contra joint (p = 3·10⁻¹²) y X2 +4,06 pts contra expectimax (p = 1·10⁻¹¹), ambas confirmadas en C9 y C10 (Holm m = 2); G v5 + búsqueda: 69,0 % contra joint, 67,7 % contra expectimax. El preview por búsqueda (`mean`) pasa a ser el default de G. |
| 2026-11-22 | Resultado del motor de inferencia de SP en G (diagnóstico §9.1): 0 de 14 016 stats estrechados; meta frente a inference +0,02 pts (p = 1), oracle_spe +0,08 (p = 0,85); por la regla pre-registrada el default de G pasa a `meta` (−14 % de tiempo). |
| 2026-11-22 | Fase 3e (objetos) para G pre-registrada (§4.5, diagnóstico §10): exploración v7 frente a v5.2 en 9101–9117; si mejora, confirmación Z1–Z4 en C11 (10201–10217) y C12 (10301–10317), Holm m = 4. |
| 2026-11-22 | Exploración de la fase 3e (diagnóstico §10.1): v7 71,18 % frente a v5.2 69,21 % contra joint en 9101–9117, McNemar +1,90 pts (p = 0,0086); pasa a confirmación Z1–Z4 en C11/C12. |
| 2026-11-22 | Resultado de la confirmación de la fase 3e de G (§5.6): Z1–Z3 confirmadas (v7 70,9 % contra joint, 69,4 % contra expectimax, 73,2 % contra solo); Z4 v7 frente a v5.2 +0,76 pts, p Holm = 0,138 (C11 +1,55, C12 −0,04): no se confirma, G se queda en v5.2. |
| 2026-11-22 | Agente H 2.0 pre-registrado (§4.6): exploración H 2.0 frente a H 1.7 en 9101–9117; si mejora, confirmación W1–W3 contra baselines y W4 frente a G 5.2 (bilateral) en C13 (10401–10417) y C14 (10501–10517), Holm m = 4. H pasa a SP meta. |
| 2026-11-22 | Desviación en §4.6: N1 (H 1.7) cortado en 4 semillas (10,8 % frente a 62,1 % de H 2.0, ~860 s/semilla); la regla de paso se evalúa en 9101–9104 emparejadas. |
| 2026-11-22 | Exploración de H 2.0 (§4.6): N2 H 2.0 62,06 % contra joint (17/17 semillas > 50 %, 376 s/semilla, 0 errores, 0 anomalías); N1 H 1.7 10,91 % (4 semillas, 5431 fallbacks del adaptador); N2 frente a N1 +51,7 pts (p = 3·10⁻¹⁵⁸) → pasa a confirmación. Descriptivo: N2 frente a G 5.2 −7,18 pts (532 frente a 893, p = 9·10⁻²²). |
| 2026-11-23 | Resultado de la confirmación de H 2.0 (§5.7): W1–W3 confirmadas (61,6 % contra joint, 61,7 % contra expectimax, 63,3 % contra solo, 34/34 semillas cada una); W4 H 2.0 frente a G 5.2 −7,25 pts (p Holm = 6·10⁻⁴², C13 −7,37, C14 −7,13): G 5.2 es mejor. H 2.0 es el H de la Conclusión. |
| 2026-11-23 | Agente H 2.1 pre-registrado (§4.7): exploración de H1 matriz chica, H2 decisión por visitas, H3 ambas y H4 RM+ (350 sims) frente a H 2.0 (N2) en 9101–9117; el mejor que pase McNemar p < 0,05 va a confirmación V1–V4 en C15 (10601–10617) y C16 (10701–10717), Holm m = 4. |
| 2026-11-23 | Exploración de H 2.1 (§4.7, spec de H §4c): H1 +1,52 pts (p = 0,046), H2 +2,43 (p = 0,001), **H3 +3,24 (p = 1,6·10⁻⁵; 65,30 % contra joint)**, H4 RM+ −0,55 (p = 0,49) frente a H 2.0; gana H3 (matriz 8/6/4 + decisión por visitas) y pasa a confirmación V1–V4 en C15/C16. |
| 2026-11-24 | Exploración de H 2.2 pre-registrada (§4.8, spec de H §4d): B1 matriz 6/4/3 y B3 backup mixto (superioridad frente a H3, McNemar p < 0,05), B2 H3 + RM+ con 200 sims (no inferioridad: cota inferior 95 % > −1,5 pts y ≤ 85 % del tiempo de H3); 9101–9117 contra joint, espera al paso A. Sin confirmación encolada. |
| 2026-11-24 | Resultado de la confirmación de H 2.1 (§5.8): V1–V4 confirmadas (H3: 66,0 % contra joint, 65,7 % contra expectimax, 67,5 % contra solo; +4,46 pts sobre H 2.0, p Holm = 4·10⁻¹⁷, los dos bloques). H 2.1 pasa a ser el default del player y el H de la Conclusión. Paso A: H 2.1 frente a G 5.2 −3,17 (joint), −3,00 (expectimax), −4,09 (solo). |
| 2026-11-24 | Exploración de H 2.2 (§4.8, spec de H §4d): B1 matriz 6/4/3 +0,51 pts (p = 0,43) y B3 backup mixto +0,57 (p = 0,33) no pasan la superioridad; **B2 H3 + RM+ pasa la no inferioridad** (−0,04 pts, cota inferior 95 % −1,09 > −1,5; 219 s/semilla = 57 % del tiempo de H3, ≈ G 5.2). Sin brazo ganador; B2 queda como candidato de velocidad, sin confirmación encolada. |
| 2026-11-25 | Confirmación de H 2.2 = B2 pre-registrada (§4.9, spec de H §4e): U1–U3 B2 > joint, expectimax, solo; U4 B2 no inferior a H 2.1 (margen −1,5 pts, McNemar con p unilateral); Holm m = 4; tiempo ≤ 85 % del de H 2.1; descriptivo frente a G 5.2 a igual coste. C17 = 10801–10817, C18 = 10901–10917. |
| 2026-11-25 | Resultado de la confirmación de H 2.2 (§5.9): U1–U4 confirmadas (B2: 66,1 % contra joint, 65,2 % contra expectimax, 67,8 % contra solo; frente a H 2.1 +0,00 pts, cota inferior −0,76 > −1,5, p Holm = 6·10⁻⁴) y tiempo 57 % del de H 2.1. H 2.2 = H 2.1 + RM+ pasa a ser el default del player y el H de la Conclusión. Frente a G 5.2 al mismo coste: −2,37 pts. |
| 2026-11-26 | Hipótesis a priori de la familia QD 2.0 registrada (§4.10), antes de cualquier resultado: frente al control (PPO v2 + 1M) I empata (~30 % de superarlo), K algo peor (~15 %), J peor (~10 %); ranking esperado en rendimiento I > K > J y en QD-score K ≥ I > J. Es descriptiva y no cambia ninguna prueba. |
| 2026-11-26 | Exploración de la familia QD 2.0 frente a la hipótesis a priori (§4.10): I ≈ control y K algo peor coinciden; J (81,8 %) por encima del control (81,0 %) no se esperaba, pero está dentro del ruido. QD-score K > J > I. Confirmación pendiente de decidir. |
| 2026-11-26 | F1 de la familia QD 2.0 pre-registrada (§4.11): despliegue con 1000 partidas `val` (top-10 de cada archivo) y confirmación con 4000 enfrentamientos `eval` por heurístico; N_I/N_J/N_K no inferioridad frente al control (margen −1,5 pts) y S_J J > control contra expectimax, Holm m = 4. Cola `scripts/server/qd_f1.sh`. |
| 2026-11-26 | F2–F4 de la familia QD 2.0 pre-registradas como exploraciones (§4.12–§4.14), encadenadas detrás de F1: F2 selector de élite por rival (logística sobre el equipo rival, bandit con información completa); F3 réplica desde PPO v2 s4 (control, J, K) y K con N1 = N2 = 10; F4a preview QD-PGA por roles; F4b PPO con el archivo de K como pool de rivales. |
| 2026-11-26 | Resultado de F1 de la familia QD 2.0 (§5.10): **S_J confirmada** (J > control contra expectimax, +3,00 pts, p Holm = 2,2·10⁻⁴). N_J no confirmada por poco (−0,64 pts, cota −1,31, p = 0,017 > 0,0167). N_I (−2,64) y N_K (−3,14) no confirmadas: rinden menos que el control. Control 82,2 % frente a I 79,5, J 81,5 y K 79,0 % (12 000 partidas cada uno). |
| 2026-11-26 | Resultado de F2 (§5.11, exploración): el selector rinde 80,8 % frente a 82,8 % del control (−1,97 ± 1,53 pts) y +0,37 frente a la mejor élite única. Causa: en `fit` (equipos de entrenamiento, memorizados) todas las élites ganan 95–97 % y no hay señal para aprender. El oráculo (90,7 %) está inflado por ruido de selección. Mejora posible: entrenar el selector con equipos no vistos. |
| 2026-11-26 | F2b pre-registrada (§4.15, exploración): selector entrenado con 2000 enfrentamientos `val` por heurístico (equipos no vistos) y probado con la parte `eval` de F2. Cola `qd_f2b.sh`, después de F4. |
| 2026-11-27 | **PPO v3 / DDQN v2 pre-registrados (§4.16)**, código implementado y sin encolar: M1 (distribución del preview, ya medida: casi colapsado por rival, pero reacciona al rival; sesgo a Arcanine-Hisui), P1 máscara del Protect consecutivo sin reentrenar (no inferioridad −1,5 pts), S1 preview condicionado a la serie sin reentrenar (regla +1,5 pts), V1/V2 memoria de serie (brazos C y V, partidas 2–3, Holm m = 2). Por juego limpio PPO y DDQN reciben los mismos cambios (decisión del usuario). Presupuesto, semillas y orden pendientes del usuario. |
| 2026-11-27 | Resultado de F3 (§5.12): desde s4, control4 85,8 %, J4 83,8 % (−1,95), K4 82,2 % (−3,60); **la ventaja de J contra expectimax no se replica** (−1,0, p = 0,83), así que la de F1 es propia de s1. K con N = 10 rinde igual que con N = 3 (−2,47 frente a −2,48) y cubre menos mapa (54 frente a 87 celdas). |
| 2026-11-27 | §4.16 cerrada con las decisiones del usuario (+1M pasos, 3 semillas por brazo, control C frente a V, orden P1 → S1 → PPO → DDQN; ε = 0,05 en el arranque en caliente de DDQN). Cola `scripts/server/v3_queue.sh` e informe `scripts/analysis/v3_report.py` preparados, sin encolar. |
| 2026-11-27 | **F4a cortada** por decisión del usuario en la iteración 42 de 64, sin resultado: la calibración salió estrecha ([0,475; 0,525] en los dos descriptores, porque el actor inicial elige casi siempre lo mismo), la rejilla funcionaba con pocos niveles (cobertura 0,13) y aporta poco a las mejoras de PPO y DDQN. F4b y F2b siguen. |
| 2026-11-27 | §4.16: diagnósticos D1/D2 por arquetipo añadidos antes de medir (decisión del usuario), desde las evaluaciones sin máscara de P1 con `--context`; guía de decisión para proponer un rival que ejecute Trick Room / Tailwind o reentrenar el preview. Corrección: la observación ya tenía el orden de velocidad efectivo. |
| 2026-11-27 | §4.16: S1 con 3 semillas por familia (s0–s2) y evaluaciones de la cola en paralelo (`JOBS`, un puerto por evaluación; entrenamientos de uno en uno), decisión del usuario para acortar la cola de ~4–5,5 a ~1,5–2 días. Diseño y reglas sin cambios. |
| 2026-11-27 | Objetivo de equidad de cómputo entre agentes (decisión del usuario): horas de cola totales similares para E–K. Registro y desequilibrio actual en `docs/presupuesto_computo.md` (F 101 h, E 88 h, H 79 h, G 61 h, I/J/K 19 h cada uno). |
| 2026-11-27 | **PPO v3 / DDQN v2 encolados** (§4.16, visto bueno del usuario): `v3_queue.sh` con JOBS = 6 en la copia del repo `IAPSVGC2022_v3` (commit `72a42bc`, con los checkpoints de PPO v2 en `checkpoints/ppo_v2/`). Un envoltorio espera a `QD_F2B_DONE` (un método a la vez) y corre los tests de v3 antes de lanzar la cola. Salida `~/iapsvgc_runs/v3`, marca `V3_DONE`. |
| 2026-11-27 | Resultado de F4b (§5.13): el PPO entrenado con un 20 % de élites de K como rivales rinde 81,3 % frente a 82,2 % del control (−0,87 pts, cota −1,56; no inferioridad no confirmada por poco). Expectimax +1,5, joint −2,7: la diversidad cambia contra quién rinde, no cuánto. |
| 2026-11-27 | Resultado de F2b (§5.14): el selector entrenado con equipos `val` no vistos rinde 80,5 % frente a 82,8 % del control (−2,33) y −2,60 frente a la mejor élite única. Las élites difieren ~1,5 pts por rival: no hay señal que explotar. Lateral: J 4,6, elegida con 6000 partidas `val`, iguala al control (83,1 %). |
| 2026-11-27 | Cola v3 (§4.16): el primer arranque se frenó porque fallaron 6 tests por aislamiento (dos tests de `test_series_memory_v3.py` dejaban activa la memoria de serie para los siguientes). Corregido en `7dc00bf` sin tocar el código de v3. La cola arrancó a las 09:42 con JOBS = 6 (P1 primero). |
| 2026-11-27 | Cola v3: la caché de la calculadora (`IAPSVGC2022_v3/logs/calc_cache.sqlite`) creció ~30 GB/h (96 GB a las 12:54). Se activó `scripts/server/cache_watchdog.sh` (probado en el servidor con un lanzador falso), que aplica la regla de los 250 GB del usuario: si se supera, detiene la cola, borra la caché y relanza la cola reanudable. Se pierde como mucho el entrenamiento en curso. |
| 2026-11-27 | Resultados parciales de la cola v3 (§5.15): P1 máscara +1,0 (PPO) y +0,2 (DDQN); S1 preview condicionado −7,2 y −5,3, no se adopta; D1 Trick Room 0,1 % y Tailwind 1,6 %. D3 pre-registrado (§4.17): greedy_joint nivel 3 con clima, campos y núcleos clásicos de VGC (`greedy_joint_arq3`), medido contra PPO v2 y DDQN v1 después de v3; cola `arq3_queue.sh`. |
| 2026-11-27 | Expectativas actualizadas para lo pendiente (§4.18), antes de los resultados: P1 no inferior en las dos familias; memoria de serie V − C PPO +0,5 a +2 (confirmar ~25 %) y DDQN ≈ 0; nivel 3 de arquetipos activa su clima en ≥ 70 % y baja a PPO a ~72–76 % y a DDQN a ~45–50 %; siguiente mejora esperada: entrenar contra el nivel 3. |
| 2026-11-27 | G y H contra arquetipos pre-registrado (§4.19, exploración en X1 = 11001–11017): punto 1 descriptivo (G0/G3/H0/H3, hipótesis de que la brecha H − G se achica contra el nivel 3) y extensiones A arquetipos, S serie BO3 y F hoja con campo (GA/GS/GF, HA/HS/HF) frente a su base contra el nivel 3; candidata si > 0 y p < 0,05. Cola `gh_arq_queue.sh` tras D3. |
| 2026-11-27 | §2: **greedy_joint nivel 3 pasa a ser métrica secundaria fija** de la evaluación (decisión del usuario). Los agentes RL lo juegan por defecto (`policy_diag`, sección propia en `kickoff_report`); G y H suman un brazo descriptivo en sus próximas corridas. El resultado principal (3 heurísticas) no cambia. |
| 2026-11-27 | Pendiente (decisión del usuario): preview condicionado a la serie para PPO / DDQN contra el nivel 3. S1 falló porque la red recibe una entrada fuera de su distribución; las vías son (a) reentrenar el preview con enmascaramiento de 2 rivales y contexto de leads, o (b) una regla de matchup para las partidas 2–3. Se decide con GS / HS de la cola de G y H (§4.19). |
| 2026-11-28 | Resultados de v3 (§5.16): P1 máscara no inferior en las dos familias, **se adopta**; S1 no; **memoria de serie V − C no confirmada** (PPO −1,79, DDQN −2,75, p Holm = 1). D3 (§5.17): **contra el nivel 3, PPO cae de 87,7 a 63,4 % y DDQN de 69,0 a 46,8 %**; el nivel 3 activa Trick Room en el 46–64 % y lluvia / sol en el 73–78 %. G y H, parte 1 (§5.18): **G −1,4 pts y H −3,4 contra el nivel 3**; la hipótesis de que H acorta la brecha con G no se cumple (−2,4 → −4,5). |
| 2026-11-28 | Decisión del usuario sobre §5.16: **no se nombra todavía PPO v3 / DDQN v2**. Se espera a entrenar contra greedy_joint nivel 3 (reconsideración de P4, respaldada por D3 §5.17), y la versión que resulte será la oficial. |
| 2026-11-28 | Entrenamiento contra greedy_joint nivel 3 pre-registrado (§4.20, aprobado por el usuario): brazo L3 (= C de v3 con el nivel 3 en la mezcla de rivales), s0–s2 por familia, frente al C de v3 reutilizado; T (L3 > C contra el nivel 3) y N (no inferior contra las 3 heurísticas), Holm m = 4; si se confirman, L3 = PPO v3 / DDQN v2. Cola `l3_queue.sh` tras la de G y H. |
| 2026-11-28 | G y H contra arquetipos, parte 2 (§5.18): **candidatas a confirmación GS (+2,99, p = 2·10⁻⁵), HA (+2,11, p = 4·10⁻⁴) y HS (+3,49, p = 8·10⁻⁷)**; GA (+0,97), GF (+0,16) y HF (0,00) no pasan. La memoria de serie ayuda a los agentes de búsqueda aunque no a PPO. Las confirmaciones requieren pre-registro. |
| 2026-11-28 | Confirmación de G 8 / H 2.3 pre-registrada (§4.21, aprobada por el usuario con el brazo H A + S): C19 = 11101–11117; Sup (contra el nivel 3) y NI (contra el nivel 0, −1,5 pts) para GS, HA, HS y HAS, Holm m = 8; igual costo descriptivo (G con 270 sims, H con 380). Cola `gh_conf_queue.sh` tras `l3`. |
| 2026-11-29 | Entrenamiento contra el nivel 3 (§5.19): **T y N confirmados en las dos familias** (PPO +13,83 contra el nivel 3 y +3,44 contra las heurísticas; DDQN +11,83 y +3,44; p Holm ≤ 4,4·10⁻⁴). **El brazo L3 es PPO v3 / DDQN v2.** Por encima de las expectativas de §4.20. |
| 2026-11-29 | Exploración (§5.20b, `pilotaje_arquetipos.md`): G y H pilotan cualquier arquetipo con una ventaja estable sobre joint (G +35 a +43 pts contra el nivel 0). Conocer el plan vale +11–17 pts con equipos de clima y A no lo captura al pilotar. Hipótesis H-P1 / H-P2 por confirmar. |
| 2026-11-29 | Confirmación de H-P1 / H-P2 pre-registrada (§4.22, aprobada por el usuario): extensión P (`MCTS_OWN_PLAN`, preview y cambio forzado conscientes del plan propio de clima / campo) en G 8 y H 2.3; C20 = 11201–11217 (G3 y GS3 hasta 11234); P1 (con equipos de clima, contra el nivel 3), NI (contra el nivel 0) y P2 (la serie ayuda más con Trick Room), Holm m = 5. Registro por serie `ROBUST_SERIES_JSONL`. Cola `gh_plan_queue.sh` tras la elección por `val`. |
| 2026-11-29 | §4.22 (H-P1 / H-P2) en pausa por decisión del usuario, antes de medir: antes va una cola de PPO / DDQN. El pre-registro y el código congelado (`844c12c`) no cambian. |
| 2026-11-30 | Análisis de las 25 partidas contra personas y plan para PPO v4 / DDQN v3 (`analisis_web_y_plan_rl_v4.md`, diagnóstico): preview fijo (0 de 12 series cambia leads), 0 cambios voluntarios de PPO v3, Protect previsible (14 % de sus ataques al Protect), setup sin castigo; se propone el nivel 4 (no determinista, adaptación en la serie, lecturas, cambios defensivos, turnos del campo, plan B, equipos del meta) + liga, preview por búsqueda y memoria con cabeza auxiliar. Fase 0 pendiente de aprobación. |
| 2026-11-30 | Fase PPO v4 / DDQN v3 pre-registrada (§4.23): nivel 4 de greedy_joint (C no determinismo, B lecturas, F cambios defensivos, D turnos del campo, E plan B, A adaptación en la serie, G equipos del meta); fase 0 de diagnósticos (D-acts + validación con personas, D-search-preview, D-team), encolada tras la elección por `val`; fase 2 L4 frente a C4 (T4 / N4, Holm m = 4) preparada, se lanza tras la fase 0. Recompensa sin cambios; término simétrico de vida según D-acts. |
| 2026-11-29 | Confirmación de G 8 / H 2.3 (§5.20): **las 8 pruebas se confirman** (Sup / NI de GS, HA, HS y HAS; p Holm ≤ 0,03). **G 8 = G 5.2 + serie BO3; H 2.3 = H 2.2 + arquetipos + serie BO3**, default de los players. A igual costo, la ganancia es de la idea (G con más simulaciones +0,04; H +0,9). |
| 2026-11-29 | Elección de semilla por `val` de PPO v3 / DDQN v2 (decisión del usuario; media de las 3 heurísticas, desempate por el nivel 3): **PPO v3 = s2** (91,5 % en `val`), **DDQN v2 = s1** (64,7 %, empata con s2 y gana por el nivel 3: 59,0 frente a 56,0). PPO s2 es la semilla más débil contra el nivel 3 (71,0 % en `val`). Web y README de los checkpoints actualizados; la web se despliega en la próxima sesión del Lab. |
| 2026-11-30 | §4.23, nivel 4 v2 (aprobado por el usuario tras la validación del v1, antes de entrenar): menos azar (τ ∈ [0,1; 0,4]), Protect como una persona con probabilidad y lecturas fuertes; revalidación `rl4_reval_queue.sh`; criterio para lanzar la fase 2: Protect 6–14 %, cambios 3–9 % y PPO v3 ≥ 3 pts peor contra el nivel 4 v2 que contra el nivel 3. |
| 2026-11-29 | Fase 0 (§5.21): recompensa sin cambios (el agente cambia 2–9 % contra baselines); baselines casi sin Protect (0–1,4 %) frente a 9,9 % de las personas; nivel 4 v1 no más difícil (H-L4-2 no se cumple → nivel 4 v2); H-SP rechazada (preview por búsqueda −3 a −17 pts para PPO); H-TEAM rechazada (el equipo fijo rinde igual o mejor que el pool con G). |
| 2026-11-29 | Revalidación del nivel 4 v2 (§5.21): Protect 9,2 % y cambios 4,6 % (como las personas); el agente pega al Protect en el 6,0 % de sus ataques (0,3 % contra el nivel 3); pero PPO v3 no rinde peor (79,3 frente a 78,5 %): el tercer criterio no se cumple, se revisa con el usuario antes de la fase 2. |
| 2026-11-29 | §4.23: el usuario lanza la fase 2 con el nivel 4 v2 aunque no cumple el criterio de dificultad (sí los de Protect y cambios); pruebas T4 / N4 y decisión sin cambios. |
| 2026-11-30 | Fase 3 pre-registrada (§4.24, aprobada por el usuario): memoria de serie con tarea auxiliar de modelado del rival (traído / abrió por bloque, `--aux-coef 0.1`) en PPO y DDQN; brazo M frente a N desde el ganador de la fase 2; TM (series contra el nivel 4) y NM (no inferioridad en partidas), Holm m = 4. Cola `mem_queue.sh` preparada, se lanza tras la fase 2. |
| 2026-11-30 | Resultados de la fase 2 (§5.22): T4 DDQN +5,67 pts (p Holm 0,033) y N4 DDQN +2,62 se confirman, **el brazo L4 es DDQN v3**; T4 PPO +2,00 (p Holm 0,19) no se confirma, **PPO se queda en v3**; N4 PPO +2,42 se confirma. Descriptivo: DDQN v3 −4,2 contra las heurísticas frente a v2 (C4 −6,0); hábitos sin cambios (Protect 17–18 %). Fase 3: DDQN desde L4; PPO, a decidir por el usuario (propuesta: desde v3). |
| 2026-11-30 | §4.24: fase 3 lanzada (código `7839f0c`); punto de partida decidido por el usuario: DDQN desde L4 (DDQN v3), PPO desde v3 (L3). |
| 2026-11-30 | §4.24: se agrega al informe de la fase 3 una tabla descriptiva de hábitos (M frente a N, contra el nivel 4 por partida de la serie y contra el nivel 3), con la cola ya en marcha; pruebas y decisión sin cambios. El informe se regenera con el script nuevo al terminar la cola. |
| 2026-11-30 | §4.24: sonda auxiliar descriptiva para H-M1 (`policy_diag --aux`, `aux_probe_report.py`, cola `aux_probe_queue.sh` después de `MEM_DONE`): acierto de la cabeza auxiliar en la partida 1 frente a las 2–3, con la fila clave «traído, oculto, primera decisión». TM / NM sin cambios. |
| 2026-12-01 | Resultados de la fase 3 (§5.23): TM PPO +6,25 pts (p Holm 0,041) y NM PPO se confirman, **el brazo M es PPO v4**; DDQN no confirma TM (−5,0) ni NM, **DDQN se queda en v3**. Sonda: H-M1 se cumple en ambas familias (fila clave +15,7 / +14,5 pts de la partida 1 a las 2–3); H-M4 no se cumple en PPO (gana también en la partida 1); hábitos sin cambios. |
| 2026-12-01 | Fase 4 pre-registrada (§4.25, pedida por el usuario antes de publicar PPO v4 / DDQN v3): nivel 4 v3 (menos azar; lecturas más rápidas y de turno 1 en la serie) con revalidación y regla de elección; brazo A (PPO, tarea auxiliar sin memoria) frente a N y M (TA, TMA, NA; Holm m = 3); brazos R / C con el término simétrico de vida (TR, NR por familia; Holm m = 4). |
| 2026-12-01 | §4.25: fase 4 lanzada a las 09:10 (código `cab4509`), con el OK del usuario. |
| 2026-12-02 | Resultados de la fase 4 (§5.24): nivel 4 v3 no más difícil para PPO (v3a −0,7, v3b +1,5 frente al nivel 3), R / C con el v2; brazo A: TA +3,75 y TMA +2,5 no se confirman, NA se confirma; recompensa con vida propia: TR / NR no se confirman (PPO pierde −2,9 en partidas) y no cambia los hábitos. **PPO v4 = M y DDQN v3 = L4 sin cambios.** |
| 2026-12-02 | Baseline 5 (BC, imitador humano) pre-registrado (§4.26): 4 variantes (desde cero o desde PPO v4, con todas las decisiones o con la mitad superior por rating) y selección por NLL de validación; fase A fuera de línea (azar, PPO v4, por arquetipo) y fase B en vivo (hábitos, planes, H-BC1: PPO v4 contra el BC frente al nivel 4 en clima / trick room). |
| 2026-12-02 | Diseño concreto de la fase B del BC (§4.26), antes de medir: pares por semilla y equipo por arquetipo (402 por clase, PPO v4 s0–s2), hábitos frente a PPO v4 y DDQN v3 (desvío: DDQN v3 en lugar del nivel 3), integridad < 1 % de excepciones del BC y 20 series BO3 de integración; encolada con autorización del usuario. |
| 2026-12-02 | Encoladas, antes de medir: copias del BC por arquetipo para el criterio 3 (§4.26: arranque del BC elegido y fase A repetida para la copia; solo se usan las que cumplen, también en la fase B), y elección de semilla de PPO v4 / DDQN v3 por `val` (`v4_val_queue.sh`, mismo criterio que PPO v2 y v3, con el nivel 4 como dato), después de la fase B. |
| 2026-12-02 | Resultados del BC (§5.25): pasa la fase A (top-1 48,8 % frente a 22,6 % por azar; NLL 1,32 frente a 3,07 de PPO v4; todas las clases) y **no pasa la B**: hábitos fuera de banda (Protect 14,5 %, cambios 10,7 %), planes por debajo del nivel 4, y PPO v4 le gana más que al nivel 4 (−13 / −12 pts en clima / trick room). No entra en la mezcla. Semillas por `val` (§5.26): PPO v4 = s1, DDQN v3 = s2. |
| 2026-12-02 | Variantes del BC pre-registradas (§4.27, pedidas por el usuario): temperatura del combate (1 / 0,5 / 0,3 / 0) × vista previa (`bc` / `bc_greedy` / `arq`). Selección en `val` por banda de hábitos y menor tasa de victorias de PPO v4 en clima + trick room; confirmación con la fase B en `eval`. |
| 2026-12-02 | Resultados de las variantes del BC (§5.27): ninguna entra en la banda de hábitos (los cambios no dependen de τ); se elige `t0_bc` por la regla 3. En la fase B en `eval` no pasa, pero mejora mucho: clima −4,0 (antes −13,4), trick room −10,9, tailwind +11,4 pts (más difícil que el nivel 4, p = 0,0002). Trick room sigue siendo el hueco: el BC lo activa en el 18 % de las partidas. Dato post hoc: los humanos de la escalera usan Protect en el 15,2 % y cambian en el 11,9 %. |
| 2026-12-02 | Diagnóstico de trick room del BC pre-registrado (§4.28, descriptivo): oportunidades e intentos de trick room con la misma medida en humanos de la escalera y en el BC / nivel 4 en vivo (`context_diag.tr_opportunities`, cola `human_bc_tr_diag_queue.sh`). |
| 2026-12-02 | Diagnóstico de trick room (§5.28): el BC tiene a quien lo pone en el campo (73 %, humanos 59 %), pero lo usa en el 8 % de los turnos posibles, frente al 22 % de los humanos (turno 1: 22 frente a 49 %). El hueco está en el combate. Híbrido BC + regla de plan pre-registrado (§4.29): reglas `tr` / `plan` × vista previa `bc` / `arq`, elección en `val` por menor tasa de victorias de PPO v4 (los hábitos no filtran, desvío declarado), fase B en `eval`. |
| 2026-12-02 | Resultados del híbrido BC + plan (§5.29): elegida `htr_arq` (regla `tr` + vista previa `arq`). No pasa la fase B: cambios 9,5 % frente a PPO v4 (tope 9 %) y tailwind 37 frente a 44 %. H-BC1 se confirma por primera vez: clima +6,7 pts (p = 0,012) y trick room +25,6 pts (PPO v4 le gana 54 % frente a 80 % al nivel 4). Activa trick room en el 90 % de las partidas (nivel 4: 56 %). |
| 2026-12-02 | Banda de hábitos de la escalera pre-registrada (§4.30, decisión del usuario, post hoc declarado): P25–P75 por jugador (≥ 100 acciones) en las repeticiones de la escalera. Se vuelve a puntuar `htr_arq` y se corre la fase B en `eval` de `hplan_arq`. |
| 2026-12-04 | Resultados con la banda de la escalera (§5.30). La banda queda en Protect 11,3–16,7 % y cambios 10,2–16,5 %. Ninguna variante pasa la fase B: los híbridos quedan ahora por debajo en hábitos. `hplan_arq` cumple el criterio 5 (tailwind 91 frente a 40 %) y H-BC1 en trick room, pero no en clima (+1,2 pts). Tensión entre parecerse a los humanos y ser difícil. |
| 2026-12-04 | Mejorar el BC sin dejar de imitar (§4.31): diagnóstico de calibración de trick room y hábitos por forma de elegir (`tr_calib.py`), sorteo recortado (top-p) como paso 2, modelo y piKL como pasos 3 y 4. Tablero de cierre con todos los indicadores (`closure_report.py`, pedido por el usuario). |
| 2026-12-04 | Calibración del BC (§5.31). En jugadores no vistos, el BC da a Trick Room 19,3 % frente al 26,4 % de los humanos (0,73 < 0,75): el hueco está en el modelo → paso 3. En el turno 1: 29,5 frente a 54,5 %. top-p 0,95: cobertura 96,6 % y hábitos esperados en la banda. Tableros de cierre: el mejor es `htr_arq`, 13 de 15. |
| 2026-12-04 | Tablero de cierre en dos niveles (§4.32, decisión del usuario). Nivel 1, rival válido: 18 indicadores, con H-BC1 de DDQN v3 en clima / trick room y de PPO v4 en tailwind. Nivel 2, objetivo: 7 indicadores (PPO / DDQN con el BC en la mezcla frente al control: arquetipos no vistos, sin retroceso, series, web). Paso 3 del BC pre-registrado: bloque de plan en la entrada, rating, ajuste fino en clima / trick room; selección en `val` por calibración de Trick Room. |
| 2026-12-04 | Paso 3 del BC (§4.32) implementado y encolado: bloque de plan (`plan_obs.py`, `RL_OBS_PLAN`), M1–M3 (`train_bc --plan-obs --rating-cond`), top-p en el rival, selección `step3_select.py` y cola `human_bc_step3_queue.sh` (fase B en `fase_b_v5`). Detalles operativos sin cambiar criterios: el desempate de M3 usa la NLL en todo `val` (`val_todo`), porque M3 se para temprano solo con clima / trick room; la calibración de M2 / M3 usa el rating real de cada jugador. |
| 2026-12-04 | Paso 3: **primera corrida anulada por un error de implementación**, no por un resultado. Con el bloque de plan la obs mide 6412, y `combat_encoder` solo usaba el codificador estructurado con 6390 / 6401: M1–M3 se entrenaron con un codificador plano, otra arquitectura (NLL de prueba 1,420 / 1,419 / 1,407 frente a 1,322 de M0; razón de Trick Room en `val` 0,84 / 0,84 / 0,89 frente a 0,78). La elección de M0 quedó invalidada y la cola se detuvo en la rejilla de `val`. Corrección: el bloque va al segmento crudo del codificador estructurado (misma arquitectura que M0 más 11 entradas en la primera capa del torso), con prueba. Se relanza todo el paso 3 con los mismos criterios; la corrida anulada se guarda en `paso3_invalido_plano`. |
| 2026-12-04 | Resultados del paso 3 (§5.32). Elegido M3 (afinado en clima / trick room): razón de Trick Room 0,89 frente a 0,78, NLL 1,313. Forma: top-p 0,95. Fase B ❌: hábitos ✅, pero planes por debajo del nivel 4 y H-BC1 falla en las 5 pruebas (PPO v4 y DDQN v3 le ganan al BC 10–13 pts más que al nivel 4 en clima / TR). Tablero: 12 de 27. |
| 2026-12-04 | Paso 4 del BC pre-registrado (§4.33, decisión del usuario): piKL. π ∝ p_BC(M3) · exp(Q / λ), con Q del evaluador conjunto del nivel 4; λ ∈ {5, 10, 25, 50}; cobertura del núcleo 0,95 en vivo ≥ 90 % como fila de imitación; selección en `val` (banda y menor victoria de PPO v4 en clima + TR), luego fase B en `eval` (`fase_b_v6`) y el tablero. |
| 2026-12-04 | Paso 4 implementado y encolado: `joint._SCORE_SINK` (puntajes de los pares del nivel 4 sin cambiar su decisión), piKL en `foe.py` (`HUMAN_BC_PIKL_LAMBDA`), `step4_select.py` y cola `human_bc_step4_queue.sh`. Detalle operativo sin cambiar criterios: los pares del BC se casan con los del nivel 4 por (movimiento, objetivo); la mega no entra en la clave porque el nivel 4 decide la mega fuera del puntaje. |
| 2026-12-04 | Resultados del paso 4 (§5.33). Ningún λ en la banda; λ = 25 por la regla de respaldo (cobertura 91,2 %). Fase B ❌: hábitos 3 % (piKL aplasta Protect y los cambios), planes por debajo del nivel 4 y H-BC1 falla en las 5 pruebas (diferencias de −2,5 a −7,7 pts). Tablero 10 de 27. El plan pre-registrado del BC (§4.31) queda agotado sin cerrar el nivel 1. |
| 2026-12-04 | Baseline 5 híbrido pre-registrado (§4.34, decisión del usuario): BC + regla de plan. 5 candidatos (M3 con top-p 0,95 × regla `tr` / `plan` × vista previa `bc` / `arq`, más `htr_arq`). Selección en `val` por 6 chequeos alineados con el tablero; fase B en `eval` (`fase_b_v7`) y tablero de dos niveles; el nivel 2 solo si el nivel 1 queda todo en ✅. |
| 2026-12-04 | §4.34 implementado y encolado: `hybrid_board_select.py` (6 chequeos), el hueco libre de la regla con top-p, % de decisiones forzadas en el informe de la fase B, cola `human_bc_hybrid_board_queue.sh` (`fase_b_v7`). |
| 2026-12-04 | Resultados del híbrido (§5.34): elegido `k_tr_arq` (M3, top-p 0,95, regla `tr`, vista previa `arq`). Tablero 14 de 27, el mejor hasta ahora. H-BC1 confirmado en trick room (+10,2 pts) y tailwind (+5,2) contra PPO v4. Fallan hábitos (Protect 11,1 / 9,6 %), el plan de clima (99,8 frente a 100 %), H-BC1 en clima y DDQN v3 en trick room. Nivel 2 no encolado. |
| 2026-12-04 | Nivel 2 pre-registrado con `k_tr_arq` (§4.35, decisión del usuario; desvío declarado: el nivel 1 está en 14 de 20). Brazos C5 / BC5 desde PPO v4 y DDQN v3, +1M pasos, el híbrido en el 25 % de los pasos; evaluación contra H 2.3 y `htr_arq` (no vistos), no inferioridad y series; N2d pendiente del OK del usuario. |
| 2026-12-04 | §4.35 implementado y encolado: H 2.3 como rival de evaluación (`mcts_h`), `level2_report.py`, cola `human_bc_level2_queue.sh` (humos de entrenamiento con el híbrido y contra H antes de los 12 entrenamientos). |
| 2026-12-05 | Resultados del nivel 2 (§5.35). Con el híbrido `k_tr_arq` en el 25 % de los pasos, ni PPO ni DDQN mejoran contra arquetipos no vistos (N2a: +0,5 / −0,8 pts, p = 0,41 / 0,69). PPO cumple N2b y N2c (inocuo); DDQN no (cotas −2,60 y −7,59). Tablero 16 de 27: no se cierra el baseline 5. Vigía de la caché (`cache_watchdog.sh`) para la evaluación en paralelo; no tuvo que actuar. |
| 2026-12-05 | Diagnóstico del nivel 2 pre-registrado (§4.36, decisión del usuario), sin entrenamientos nuevos: D1 dosis efectiva de arquetipos (C5 y BC5), D2 contrajuego en las partidas guardadas, D3 vista previa frente a combate, D5 curva contra `k_tr_arq` con checkpoints intermedios, D6 qué ve el agente, D7 poder estadístico; síntesis con la intervención que corresponde a cada causa. |
| 2026-12-05 | §4.36 implementado y encolado: `level2_diag.py` (D1–D3, D5–D7), `obs_check.py` y `policy_diag --obs-check` (D6), cola `human_bc_level2_diag_queue.sh` (reanudable, con el vigía de la caché). Detalles operativos sin cambiar criterios: D5 son 180 trabajos y no 198, porque C5 no tiene `phase_0_human_bc`; los pasos ~250k / ~500k / ~750k son el `step_*.pt` más cercano; en D2b–D2c el bootstrap es sobre unidades (semilla, clase), porque el bloque de contexto se guarda agregado por archivo y no por partida; D6 también mira si los contadores de turnos se llenan con el efecto activo. Hallazgo previo al lanzar, al leer el código: `field_from_pe` no llena los turnos de clima, terreno, trick room ni tailwind, así que en partidas reales esas 5 entradas de la obs valen 0. |
| 2026-12-05 | Resultados del diagnóstico del nivel 2 (§5.36). La dosis no es insuficiente (BC5 multiplica entre 1,7 y 4,4 las partidas con el plan activo) y no hubo contrajuego. La vista previa es candidata: congelada e igual en los dos brazos, y los abridores pesan 20–49 pts en clima / trick room. PPO aprende contra `k_tr_arq` (+9,3 pts) pero no transfiere, y el compañero le es fácil (76 %). DDQN no aprende de él. Falta observación: los turnos del campo llegan en 0 y no hay señal del plan. Falta poder solo en PPO. |
| 2026-12-05 | BC6 pre-registrado (§4.37, decisión del usuario: intervenciones 1 y 2 juntas). Turnos del campo en campos nuevos del snapshot y bloque de plan del rival (11 rasgos), los dos por configuración del checkpoint; arranque con pesos nuevos en 0. Vista previa por familia con su propio combate como piloto, contra el nivel 4 con equipos de arquetipo, desde la v2.1b. BC6 = receta de BC5 + las dos intervenciones, frente a C5 reutilizado; N2a / N2b / N2c como §4.35; cortes descriptivos para atribuir. |
| 2026-12-05 | §4.37 implementado y encolado (`human_bc_bc6_queue.sh`, salida `bc6`). Detalles operativos sin cambiar criterios: los turnos restantes salen del turno de inicio que guarda poke-env; el bloque del rival usa la hoja abierta (la clase puede cambiar al revelarse más); el humo cubre PPO, DDQN, la vista previa y la evaluación con `--obs-check`; las partidas de C5 / BC5 de §5.35 se reutilizan por enlace (mismos índices pareados); el corte de vista previa usa `BC6v21` (BC6 con la v2.1b) en N2a; D5 de BC6 se juega con la v2.1b, como el inicio y C5; D6 se repite en las dos familias (s0, 10 partidas por clase) y agrega la coincidencia de la clase del bloque con la clase del equipo rival; el tablero de BC6 se escribe en `bc6/tablero` y el de §5.35 queda igual. |
| 2026-12-05 | **Desvío declarado de §4.37 (decisión del usuario, para ahorrar cómputo): BC6 por etapas.** Fijado antes de ver resultados. Etapa 1: solo PPO (3 entrenamientos, `pv6_ppo`, evaluación y cortes de PPO). Regla para pasar a DDQN: N2a de PPO confirmado (BC6 > C5, McNemar unilateral p < 0,05) **y** N2b de PPO no inferior (cota del 95 % > −1,5 pts). Si cumple, la cola corre DDQN con la misma receta y criterios (etapa 2). Si no, DDQN no se corre y sus indicadores quedan como en §5.35. Cada familia se prueba una vez con su α, así que el escalonamiento no infla el error. Costos: el tablero no puede cerrarse en la etapa 1, y no se observaría el caso «BC6 sirve a DDQN pero no a PPO». La etapa 1 se guarda en `bc6/etapa1_*`. Cola `FAMS` (por defecto `ppo`). |
| 2026-12-05 | Resultado de BC6, etapa 1 (§5.37). PPO no pasa la regla: BC6 queda por debajo de C5 en N2a (−7,1 pts, p = 0,9999), N2b (cota −3,76) y N2c (cota −9,42). DDQN no se corre. Los dos cortes restan unos 4 pts cada uno: la vista previa se sobreajustó al nivel 4, y la observación + mezcla cuesta 8,4 pts en clima. D6 confirma que la observación llega bien y D2 muestra contrajuego, pero BC6 gana menos con el plan rival activo. Tablero de la etapa 1: 14 de 27; el oficial sigue en 16 de 27 (§5.35). Ajuste cosmético en `level2_diag` (D6 ya no lista los turnos como señal faltante cuando solo falla terreno). |
| 2026-12-05 | Pre-registro de §4.38 (decisión del usuario): confirmar o descartar las hipótesis A (la vista previa de BC6 se sobreajustó al nivel 4) y B (en clima, el contrajuego de BC6 es inútil y le quita daño). Sin entrenar: se repite N2a de BC5 y BC6v21 guardando logs, y se juegan partidas de BC6v21 contra el nivel 4. Reglas B1/B2/B3 y A (efecto contra no vistos < 0 e interacción > 0), con IC por bootstrap. |
| 2026-12-05 | §4.38 implementado y encolado: `policy_diag --save-replays` (log de Showdown por partida, jsonl), `bc6_ab.py` (A y B), cola `human_bc_bc6_ab_queue.sh` (salida `bc6/ab`). Detalles operativos sin cambiar criterios: las partidas nuevas repiten exactamente los comandos de §5.35 / §5.37 (con `--context`; las de A con los dos rivales de las descriptivas, para conservar el pareo, y se analiza solo el nivel 4); el daño se cuenta desde las líneas `-damage` sin `[from]` que siguen a una acción nuestra; los apodos se resuelven con las líneas `switch`. |
| 2026-12-05 | Resultados de §4.38 (§5.38). A se confirma: la vista previa `pv6` resta 3,8 pts contra los no vistos y suma 4,8 contra el nivel 4 (interacción +8,6, IC [+5,3, +12,0]). B no se confirma: en clima, BC6 no persigue más al que pone el clima (B1 +3 pts) ni pierde daño. La concentración en clima de §5.37 no se reproduce: en las partidas repetidas la pérdida se reparte entre clases. Post hoc: más Protect con el plan rival activo en trick room / tailwind. Corrección declarada: la hoja del rival se buscaba por nombre y se guarda por URL (`9bb3de1`); se recalculó sin partidas nuevas y el veredicto es el mismo. |
| 2026-12-05 | Pre-registro de §4.39 (BC7, decisión del usuario, solo PPO). Parte P: vista previa `pv7` contra greedy_joint, nivel 3, nivel 4 y expectimax en partes iguales, con piloto BC5 s0; BC5 con `pv7` frente a BC5 con la v2.1b, reglas N2a + N2b. Parte O: brazos BC6T (solo turnos) y BC6P (solo bloque del plan) frente a BC5, reglas «resta», «mejora» y «produce la espera con Protect» (B3). |
| 2026-12-05 | §4.39 implementado y encolado (`human_bc_bc7_queue.sh`, salida `bc7`): `PREVIEW_FOE_PILOT` admite lista (un rival por trabajador, en rotación; con 28 trabajadores, 7 por rival) y el nivel 3 como rival del preview; `bc7_report.py`. Detalles operativos sin cambiar criterios: BC5 se reutiliza por enlace (partidas de §5.35 y logs de §5.38, mismos comandos); el descriptivo contra el nivel 4 usa las partidas `desc` (nivel 4 + `k_tr_arq`) y analiza solo el nivel 4. Limpieza previa del servidor (OK del usuario): 112 procesos `node` huérfanos de hace ~12 días (~20 GB de RAM). |
| 2026-12-05 | BC7: modo opcional `TRAIN_PAR=2` en la cola (decisión del usuario, para ahorrar tiempo si la CPU lo permite). BC6T y BC6P de la misma semilla se entrenan a la vez, con puertos base 8000 y 8200, y la limpieza de servidores se hace después de cada par. Si un entrenamiento ya está corriendo, la cola lo espera en vez de repetirlo. No cambia la receta ni los criterios (mismos pasos, semillas y fases). Se activa solo si un entrenamiento solo deja más del ~40 % de la CPU libre. |
| 2026-12-05 | Pre-registro de §4.43 (BC11, regla de plan de tailwind, solo PPO): modo `HUMAN_BC_PLAN=trtw` (Trick Room o Tailwind si es el plan del equipo), compañero `k_tw_arq` → BC6TW frente a BC6T y C5 en 6 corridas; R-W1 tailwind con Holm sobre N2a y N2tw (rival nuevo `htw_arq`), R-W2 sin retroceso, R-W3 C5 → BC6TW; cola `human_bc_bc11_queue.sh` (espera a BC10), informe `bc11_report.py`. Encolada el mismo día a las 20:59 (worktree `bc28`, decisión del usuario). |
| 2026-12-06 | Incidente de BC9 (§4.41): las 42 evaluaciones fallaron por la ruta del checkpoint (`$3`/`$4` tras `shift 7`); el informe sin datos no vale. Corrección `02a8b6b`; se repite solo la evaluación tras BC10 (worktree `bc29`, marca `BC9B_DONE`), y BC11 pasa a esperarla. |
| 2026-12-06 | Resultados de BC9 (§5.41): BC6T > C5 en la réplica independiente queda en p = 0,0514, no se confirma; efecto estable de ~+2 pts. Resultados de BC10 (§5.42): R-D1 ❌ (TR +1,7, p = 0,137), R-D2 ✅, **R-D3 ✅ (C5 → BC6TR +2,2, p = 0,005; N2b +2,8)**; Fake Out al que pone sigue en 0 %. Informe rehecho tras corregir el desborde binomial (`90ca7b6`). |
| 2026-12-06 | Nota a §5.42: el 0 % de Fake Out al que pone el TR se explica en buena parte por los bloqueadores de prioridad (Farigiraf con Armor Tail, Indeedee con Psychic Surge; 7 de 10 equipos TR de `eval`), que la observación ya marca; `tr_phase` no los descontaba. |
| 2026-12-06 | Anexo a §5.42: `tr_phase` v2 (bloqueos de prioridad). Con bloqueo (70 %) el TR es casi inevitable (victoria 53–57 %); sin bloqueo BC6TR gana 72 % (Fake Out al compañero 83 %); la vista previa trae rápidos contra TR. Implementadas y apagadas: `PREVIEW_TR_CURRICULUM` (vista previa) y `HUMAN_BC_TR_SUPPORT` (apoyo al TR en el BC); descartada la variedad de equipos TR (meta con poca variedad, usuario). |
| 2026-12-06 | Pre-registro de §4.44 (BC12, solo PPO, base BC6TR): parte T, vista previa ante TR (`pvTR` con `PREVIEW_TR_CURRICULUM=0,5` frente a v2.1b; control `pvC`), R-T1 / R-T2 / R-T3; parte S, apoyo al TR en el BC (BC6TRS), R-S1 / R-S2 / R-S3 frente a C5; cola `human_bc_bc12_queue.sh` detrás de BC11 (rehace su informe), informe `bc12_report.py`. |
| 2026-12-06 | Anexo 2 a §5.42: contra equipos de sol (Charizard-Mega-Y, Drought), la vista previa v2.1b trae a Primarina y abre con ella en el 100 % de las partidas; victoria 67 % contra `htr_arq` (85 % con lluvia). La vista previa ve la Mega y la marca de sol, pero no aplica el clima rival a los movimientos propios. |
| 2026-12-06 | Anexo 3 a §5.42: auditoría de Mega (la vista previa no aplica efectos de campo cruzados: clima, campo, Fairy Aura, velocidad por clima; el combate solo falla en el turno previo a la Mega). Reg M-D: 4 Mega nuevas, y el dex tiene desactualizadas Heatran-Mega (Water Compaction) y Tatsugiri-Mega (Special Order). Pre-registro de §4.45 (BC13): BC6TR contra equipos de sol con y sin Primarina en la vista previa (`PREVIEW_EXCLUDE`, `--foe-weather`), R-P1; cola detrás de BC12. |
| 2026-12-07 | Pre-registro de §4.48 (línea M-D v3, opción 2): `obs_field` en la vista previa (clima, campo y auras cruzados en las matrices de daño y velocidad; rl_env_spec v1.46); intercambio de vista previa sobre los checkpoints BCMD de md1 (BCMDc frente a BCMDF, 3 semillas de vista previa por brazo); R-F1 (N2a clima), R-F2 (sin retroceso), secundarias N2a 3 clases, N2sol, N2md y N2c; cola `md3_line_queue.sh` preparada sin encolar. |
| 2026-12-07 | **Desvío declarado (md1, md2, md3):** md1 se detuvo en sus pruebas (13:31). Con el pool v2, el sorteo M-D del entorno de la vista previa pisaba al currículo de TR (`test_preview_tr_curriculum`), y el snapshot del dex M-D no coincidía con la prueba que fija el commit M-C. El sorteo M-D pasa a ir antes del currículo, como en combate, y la prueba acepta el commit de cada regulación. md1 y md3 usan currículo 0 (`decision.json`), así que no cambia ninguna corrida. Las tres colas se relanzan desde el mismo commit nuevo, que solo agrega este arreglo a los de §4.46–§4.48; las marcas de la parada quedan renombradas como `*.fallido_1`. |
| 2026-12-07 | §5.45 BC13: R-P1 ❌ (sin Primarina −2,2, p = 0,91); sin ella se pierde más cuando el sol se pone (60,4 % frente a 73,1 %); efecto opuesto por rival (H 2.3 +9,2, `htr_arq` −13,6). Desvío declarado: md3 (§4.48) sigue por pedido del usuario, previo al resultado. Incidente del puerto 8765 declarado. |
| 2026-12-07 | Enmienda A a §4.48 (decisión del usuario tras §5.45, antes de medir): brazo de referencia BCMDv21 (v2.1b sin reentrenar), N2sol con 240 partidas y dentro de R-F2, R-F3 (Primarina contra sol, BCMDF ≥ BCMDc − 10 pts) y S-F5 frente a la v2.1b. **Desvío declarado (md1):** la segunda parada (13:59) vino de `pick_gpu`. Con NVML roto, `nvidia-smi` escribe el error en stdout y la cola lo usó como `CUDA_VISIBLE_DEVICES`. m1–m3 se entrenaron en CPU (resultados válidos: solo cambia el dispositivo) y la vista previa del BC falló. Se arregla aceptando solo índices numéricos y relanzando md1, md2 y md3; m1–m3 se reutilizan. |
| 2026-12-09 | §5.46 md1: **R-MD1 ❌** (C5MD → BCMD, N2a +1,3 [−0,4, +3,0], p = 0,076; N2b sin retroceso ✅); trick room +7,0, clima −2,8; S-MD3 ✅ (reentrenar en M-D +3,8 frente a transferir M-C). Decide el usuario; md2 y md3 siguen |
| 2026-12-09 | Decisión del usuario: H-P1 / H-P2 en una sola corrida en Reg M-D tras md2 y md3. §4.22 queda reemplazada sin medirse; borrador en §4.49 (no fijado). Prior de SP con el pool v2 (`META_SP_PRIOR_POOL`, apagado por defecto) |
| 2026-12-10 | §5.47 md2: R-MW1 ❌ (la regla de tailwind no mejora a BCMD: +0,7 y −0,6), R-MW2 ✅, **R-MW3 ✅ (C5MD → BCMDW, N2a +2,6 [+0,9, +4,3], p = 0,0011; N2b sin retroceso)**. BCMD sigue como base por la regla de §4.47 |
| 2026-12-10 | Borrador de §4.50 (no fijado): I, J y K en Reg M-D con la base y los rivales actuales, repertorio por arquetipo, por etapas; detrás de G y H (§4.49) |
| 2026-12-10 | §4.50: entran I, J y K (decisión del usuario). Etapa 0 implementada: base M-D, mosaico `bcmd`, elección por arquetipo, guardia M-D y corrección de los enfrentamientos fijos con series BO3. Nada encolado |
| 2026-12-11 | **§4.53 fijado:** E (DDQN, equipo A) y F (PPO, equipo B) en Reg M-D, con los equipos que dio el usuario. Cada agente tiene su vista previa; se retiran la vista previa común y R-V1 / R-V2. Reglas R-FM1, R-FM2, R-EM1 y R-EM2 sobre agentes completos. Registros por arquetipo (`showdown/rl/episode_log.py`, `policy_diag`, `showdown/human_bc/ef_report.py`) y cola `scripts/server/ef_md_queue.sh`, que espera a MDBASE_DONE |
| 2026-12-11 | Borrador de la Conclusión 2.0 (`conclusion_eval_protocol.md`, no fijado ni encolado): Reg M-D con BO3, pool común de 5 equipos (uno por arquetipo) con las 25 combinaciones por cruce, Bradley-Terry y confirmación con Holm de los puestos contiguos. Exige entrenar a E, F, I, J y K con los 5 equipos |
| 2026-12-12 | **§4.54 fijado:** corte del 20-12 (temporal). Pool común de 5 arquetipos con datos M-D (regla de selección modificada, aprobado por el usuario; fuera del repo), excluido como rival. E y F entrenan con el pool (sorteo por serie, 1,5M pasos, evaluación reducida, sin regla de adopción); cola `corte_ef_queue.sh` (reemplaza a `ef_md_queue.sh`, detenida antes de medir). FODA de A–K como hipótesis medibles y plan de mejoramiento por agente (`foda_agentes.md` v0.1) |
| 2026-12-12 | §5.48 md3: **BCMDF mejora** (R-F1 clima +6,0 [+3,1, +9,0]; R-F2 sin retroceso en N2a, N2b y N2sol; R-F3 ✅); N2sol +9,9; frente a v2.1b +5,2 en 3 clases; trick room −3,6 [−6,4, −0,8] (al FODA de F). `obs_field` queda en la vista previa M-D; el afinado conjunto lo cubre el corte §4.54 |
| 2026-12-12 | §5.49 mdbase: 1 366 partidas M-D, pool v3 de 610 equipos (`eval_md` 92) con cuotas por arquetipo cumplidas (clima en el piso, 10 %); **R-B: m3 nuevo adoptado** (NLL M-D −0,87, M-C sin retroceso, 29 jugadores de prueba); la vista previa BC sigue la de md1 (+0,003) |
| 2026-12-12 | Corte §4.54: la cola falló a las 05:40 en dos pruebas de `test_own_team_pool.py`, que no se aislaban de `PS_TEAM_EXCLUDE_DIR` (la cola lo exporta con el pool5). Se arreglaron las pruebas (deb65d6), sin cambios en el código medido, y la cola se relanzó a las 12:59 desde `_v7`. Se perdieron ~7 h 20 min |
| 2026-12-12 | Corte §4.54, segundo fallo (13:12): la comprobación de los humos leía la clave `cfg` del checkpoint, pero PPO y DDQN guardan `config`; los humos estaban bien (`combat_vocab=md2`, contadores de turnos activos). Se corrigió solo la comprobación (2666685), probada con los humos reales, y la cola se relanzó a las 13:22 desde `_v8`. Se perdieron ~25 min más |
| 2026-12-12 | **§4.49 fijado:** G y H en Reg M-D (H-P1 y H-P2 en una corrida), los dos jugadores con `eval_md`, prior de SP del pool v3 con Mega bajo la especie base, C21 = 11401–11451 (51 semillas, ~92 series cada una), P1 sobre clima **y terreno**, P2 con menos potencia (declarado). Corrige G3 (la cola de §4.22 no apagaba la serie). Cola `gh_md_queue.sh` (espera EF_DONE ok), no encolada |
| 2026-12-12 | **Enmienda A a §4.49** (usuario, antes de medir): una sola fuente de SP para los dos jugadores (modo `standard` = la conversión de repeticiones; 2 046 / 2 046 Pokémon coinciden). Resuelve los «fallos de inferencia» de Regidrago (157 / 552 Pokémon de `eval_md` con SP asumidos distintos). `META_SP_PRIOR_POOL` apagado. Ventaja de información declarada |
| 2026-12-12 | §4.49, lanzamiento: `gh_md_queue.sh` guarda el commit congelado (d743d9d) en `$OUT/FROZEN` para que los relanzamientos (reinicio del servidor, vigía de caché) no fallen por falta de `FROZEN`; no toca el código congelado. Cola lanzada desde `_v9` (espera EF_DONE ok) y registrada en `colas_activas.txt` |
| 2026-12-13 | **§5.50** (corte, fase 1, F): Fmd no cumple R-FM1 (−1,4, p = 0,876) ni R-FM2 (N2a −3,0, N2b −8,9); el entrenamiento aporta +22,4 sobre BCMD sin reentrenar; elegido pv2 + s2 por `val`. Sin regla de adopción (§4.54): F del corte entra igual. Veredictos FODA de F en `foda_agentes.md` v0.1.2 |
| 2026-12-14 | **§4.55 fijado** (usuario, antes de medir): I/J/K del corte desde el F del corte (pv2 + s2), pool de 5, mosaico `bcmd` con BC m3, 4 brazos con control, +1M pasos, 1 semilla; evaluación pareada como análisis (N2a `eval_md`/`eval`, N2b, clases descriptivas) para el FODA; sin etapa 2. Cola `ijk_corte_queue.sh` (espera EF_DONE ok y GH_MD_DONE) e informe `ijk_corte_report.py` con pruebas |
| 2026-12-14 | **Conclusión 2.0 fijada** (usuario: "Encolalo", reglas del borrador, encadenada tras I/J/K): `conclusion_eval/v2_run.py`, `v2_stats.py`, `v2_report.py` y `scripts/server/conclusion_queue.sh` (espera IJK_DONE ok). El piloto es la repetición 0 de la etapa 1; R ∈ {8, 6, 4} según el plazo 19-12 18:00. **Defecto corregido:** PPO y DDQN no llenaban la memoria de serie BO3 en vivo; `showdown/rl/live_series.py` la lleva como el entorno (solo la usa la Conclusión; las evaluaciones con `policy_diag` ya la tenían por el entorno). I/J/K juegan con el jugador PPO, porque el jugador QD antiguo arma la observación de M-C. Detalle en `docs/conclusion_eval_protocol.md` |
| 2026-12-14 | **§5.51**: fase E del corte. E con el pool de 5 no cumple R-EM1 (−2,6 [−5,2, −0,3]) ni R-EM2 (N2a −0,8, N2b −9,2); el entrenamiento aporta +7,8 (F: +22,4); elegido pv2 + s2 por `val`. Veredictos FODA de E (v0.1.4). El límite del vigía subió a 350 GB solo para pv2 (usuario); la caché no pasó de 207 GB |
| 2026-12-16 | **§4.56 borrador**: arreglo de la Mega en F (`obs_mega_live`, rl_env_spec v1.52: forma actual en el perfil y la calculadora, potencial Mega en paralelo). Dos brazos desde el F del corte (control y mega, +1M, optimizador nuevo), evaluación pareada como §4.55; R-MG1 no inferioridad (adopción), R-MG2 mejora en `eval_md`. Cola `mega_fix_queue.sh` preparada (espera CONC_DONE), sin lanzar. |
| 2026-12-16 | **§4.56 fijado** (usuario: «fija §4.56 solo con F», con la memoria de serie y todo el repositorio de equipos y partidas al terminar lo encolado): R-MG1 no inferioridad (adopción), R-MG2 mejora, **R-MG3 memoria de serie en Reg M-D** (series con memoria frente a memoria en blanco, `RL_SERIES_MEMORY_BLANK`), **paso 0b de refresco de la base** (mdbase4: descarga, robot, pool v4, BC con R-B frente al vigente). |
| 2026-12-16 | **Cola de §4.56 registrada y lanzada** (17:42) en `_v12` (2c58e58): `mega_fix_queue.sh` → `~/iapsvgc_runs/mega_fix` con vigía de caché, registrada en `colas_activas.txt`; espera CONC_DONE. Ensayo previo `mega_ensayo` (solo pruebas y humo): 102 pruebas, humo de los 2 brazos sin fallos (`obs_mega_live` en el checkpoint y en los workers; arranque en caliente `fc1` 1341 → 2223 con columnas en 0). No ensayados: el refresco de la base (paso 0b, el mismo flujo que §4.51) y las series con la memoria en blanco. |
| 2026-12-16 | **Decisión del usuario:** toda mejora futura de E y F usa como equipo propio los 5 equipos fijados de Reg M-D (pool de §4.54, `--agent-team $POOL5`), excluidos de los rivales (`PS_TEAM_EXCLUDE_DIR`), también con pools refrescados. §4.56 ya cumple. |
| 2026-12-17 | **§4.56 enmienda B** (usuario: «que se considere el arreglo de la Mega en el corte si alcanza el tiempo»): entra en el corte solo si `MEGA_DONE ok` se escribe antes del 20-12 a las 14:00; si no, queda como resultado posterior al corte; los cruces de la Conclusión no se rehacen; la cola no se cambia. |
| 2026-12-17 | **§5.52 G/H en Reg M-D** (§4.49, `GH_MD_DONE ok` 17-12 08:08): P1_G ❌ (+1,05), P1_H ❌ (+0,33), NI_G ✅, NI_H ✅, P2_G ❌ (−3,32) → G sigue en 8 y H en 2.3. Se declaran: PROCS = 16 desde el 16-12 16:00, 4 series perdidas por tiempo y las semillas trabadas. |
| 2026-12-22 | **§5.53 I/J/K del corte** (§4.55, `IJK_DONE ok` 18-12 17:28): ningún QD supera a su control (F + 1M pasos); I −6,1, J −3,6, K −5,2 en `eval`; archivo 14/35/64 celdas. FODA Q-F1 (J, K ✅; I ❌), Q-D1 validada, Q-D2 refutada, Q-O2 sin evidencia. |
| 2026-12-22 | **§5.54 Conclusión 2.0** (`CONC_DONE ok` 21-12 12:13, después del corte): I, F, J y K comparten el puesto 1; K > G, G > H, BC > D y E > A confirmados; E queda entre las heurísticas. Se declara el apagado del servidor (18-12 18:59 → 21-12 08:42) y la caída del acceso (18-12 ~20:39 → 22-12 ~07:20), el relanzamiento automático con el plan ya fijado y el atraso del corte. FODA v0.2 con los veredictos de P4 y el plan de mejoramiento. |
| 2026-12-22 | **§5.55 §4.56, posterior al corte** (enmienda B: `MEGA_DONE ok` 21-12 18:30, después del plazo de las 14:00 del 20-12): R-MG1 ❌ (cotas −2,4 y −3,0, efectos −0,5 y −0,7), R-MG2 ❌, R-MG3 ❌ → `obs_mega_live` no se adopta; F sigue igual. Base `mdbase4`: BC m3 nuevo adoptado (R-B); descarga incremental incompleta declarada. |
| 2026-12-22 | **§4.57 fijado** (usuario: «ejecuta y agrega al paper»): F, G e I de la Conclusión con el pool de 5 (`p5`) y con 5 equipos nunca vistos de `eval_md` (`n5`, regla fija `novel5.select_novel5`); 800 series por cruce y condición; R-NV1/R-NV2 (ventaja propia de F e I > 0, Holm m = 2). Cola `novel5_queue.sh`. |
| 2026-12-22 | **§4.58 fijado** (usuario: reentrenar los 3 primeros con la corrección de la Mega y +1M pasos; ladder M-D BO3 desde el laptop con el pool de 5; resultado al paper): F' = brazo `mega` de §4.56; I' y J' desde F' (+1M, cola `ijk_mega_queue.sh`, espera NOVEL5_DONE); ladder con `scripts/online/ladder_md_bo3.py` (rival anonimizado, descriptivo). Desviación declarada: `obs_mega_live` sin R-MG1. |
| 2026-12-22 | **§4.58 enmienda A** (usuario: «los 4 primeros quedan en el primero y serán los 4 que jugarán el ladder»): entra K' (QD-PPGA desde F', +1M); la cola de I'/J', todavía en espera, se detiene y se relanza con K en `_v15`. |
| 2026-12-23 | **§4.58 enmienda B** (usuario: 50 series por agente, arranca al terminar la cola, K' sin contraseña): credenciales fuera del repositorio (`--env-file`, `.env` versionado no se usa), agentes de a uno en rondas de 5 (`ladder_rotation.sh`) para que nuestras cuentas no se crucen, marca `contra_propia`, nombres de cuenta fuera del repositorio y del paper. |
| 2026-12-23 | **§4.58 enmienda C** (con el ladder en marcha): las élites del repertorio venían de la GPU y no cargaban en el laptop → I' perdió o se trabó contra trick room y clima (series 0, 2 y 4) y J' se trabó en su serie 1. Corregido (`map_location='cpu'`, ensayo sin conexión carga todo el repertorio); series afectadas excluidas y repetidas. |
| 2026-12-23 | **§4.58 enmienda D** (con el ladder en marcha): una serie BO3 decidida (J' serie 1, 0-2) no se cerraba porque `ladder(1)` de poke-env esperaba el «win» de la sala del BO3. Ahora `ladder(1)` corre en paralelo, el cierre lo decide el bucle propio y hay cancelación con vaciado del contador a los 90 s (`cierre_forzado`). La serie cuenta y se anotó desde las repeticiones locales. |
| 2026-12-23 | **§4.58 enmienda E**: la cuenta sin registrar de K' no iniciaba sesión en el servidor oficial (assertion vacía de poke-env). Ahora usa `act=getassertion`, y sin sesión en 120 s el ejecutor sale con código 3. K' no había jugado ninguna serie. |
| 2026-12-23 | **§4.59 prerregistrada**: base Reg M-D v5 solo M-D (decisión del usuario). BC con ≈ 6 000 BO3 M-D (robot + Showdown), sin M-C; pool v5 con las hojas nuevas y rivales de entrenamiento solo M-D (`PS_TEAM_MD_PROB=1`); adopción directa con comparación descriptiva contra el BC vigente; cola `md_base_v5_queue.sh`. |
| 2026-12-23 | **§4.60 y §4.61 prerregistradas, sin encolar** (usuario: primero el BC, sin autojuego todavía): BC solo M-D frente a M-C con ajuste M-D y peso 0,5 a partidas perdidas; después, F con el BC al 50 % frente al 25 %. Colas `bc_pretrain_queue.sh` y `f_bc_queue.sh`. |
| 2026-12-23 | **§4.62 a §4.66 prerregistradas, sin encolar** (usuario: escribir todo el código hasta el punto 6): BC con memoria de turnos y vista previa con contexto; F con ancla humana; G con la red de F; diagnóstico de E y H y retornos de 3 pasos; I, J y K desde el F mejorado. Sin autojuego. |
| 2026-12-23 | **§4.60 ampliada antes de medir y encolada** (usuario): curva de datos R-BC4 con el 25, 50 y 100 % de las series M-D. |
| 2026-12-24 | **§4.61 lanzada** (usuario): F con el BC al 50 % frente al 25 %, sin cambios en las reglas. |
| 2026-12-24 | **§4.63 encolada** (usuario: «deja en cola el ancla humana al terminar §4.61»), sin cambios en las reglas. |
| 2026-12-24 | **§4.68 prerregistrada, sin encolar** (usuario: «prepara el código y las reglas de la mezcla con autojuego»): 40 % copias anteriores de F, 30 % BC, 20 % baselines con planes y 10 % I'/J'/K'. |
| 2026-12-27 | **§4.73, paso 2 encolado** (OK del usuario) tras el paso 1, con vigilante de caché y reanudación automática. |
| 2026-12-27 | **§4.73, paso 2 reescrito antes de medir, sin encolar:** el rival adaptable se reemplaza por `castiga` (mejor respuesta buscada en partidas simuladas). Comprobación: F gana 57,7 % contra él y 72,9 % contra la regla de siempre (9 de 10 enfrentamientos). La regla compite ahora en la búsqueda. |
| 2026-12-31 | **§5.68 F con entradas nuevas** (`FBC_DONE ok` 08:00): −0,6 [−3,0, +1,8] tras 2 semillas → parada (§4.74), no se adopta. Sigue F' con `bcmd`; empieza §4.71 con los mismos controles. |
| 2026-12-30 | **§5.67 F con autojuego** (`FBC_DONE ok` 09:22): −0,3 [−2,8, +2,3] tras 2 semillas → parada (§4.74), no se adopta. Sigue F' con `bcmd`; empieza §4.69 con los controles de las semillas 0 y 1 copiados. |
| 2026-12-26 | **§5.63 F con el BC al 50 %** (`FBC_DONE ok` 16:15): R-FB1 ❌ (−0,9 pts, p = 0,82) y R-FB2 ❌ (cota N2a `eval` −2,7); no se adopta. Sigue F' con `bcmd`, que hereda §4.63. |
| 2026-12-26 | **§4.69 prerregistrada, sin encolar** (usuario: «prepara el código y las reglas de las entradas nuevas»): bloque táctico de 132 valores en la entrada de F (cambio, velocidad con el campo cambiado, daño sumado y hábitos del rival). |
| 2026-12-26 | **§4.63, desviación declarada antes de medir** (OK del usuario): reutiliza los tres controles de §4.61 en vez de entrenarlos otra vez (unas 25 h menos). |
| 2026-12-26 | **§4.70 prerregistrada y encolada** (usuario: «dale un entrenamiento adicional BC usando las nuevas partidas» y «agregar los nuevos equipos de la web»): BC reajustado y pool v6 tras §4.63. Diversidad (pedido del usuario): cuota por arquetipo, 3 clones y, nuevo, 3 casi iguales. |
| 2026-12-27 | **§4.73, paso 1 encolado** (usuario: «deja en cola medir el techo de la vista previa»), sin cambios en las reglas; corre tras §4.71. |
| 2026-12-27 | **§4.73 prerregistrada, sin encolar** (usuario: «prepara el código y las reglas sin lanzarlos todavía»): techo de la vista previa de F (90 formaciones por enfrentamiento) y variar la formación entre partidas (`sorteo`, `cambia`). El paso 2 queda aplazado: en la comprobación previa, el rival que se adapta no castigó repetir (−1,3 puntos, p = 0,27). |
| 2026-12-26 | **§4.72 (parte A), §4.68, §4.69 y §4.71 encoladas en cadena** (usuario: «primero el autojuego, luego las entradas nuevas, encola 4,5,6»). Cada una parte de lo que adopte la anterior; los controles idénticos se comparten. |
| 2026-12-26 | **§4.72 prerregistrada, sin encolar** (usuario: «prepara el código y las reglas de esa prueba BC por arquetipo sin lanzarla todavía»): copias del BC afinadas por clase; parte A imitación y juego, parte B entrenamiento de F. Corregido el nombre de la copia de Trick Room en el rival. |
| 2026-12-26 | **§4.71 prerregistrada, sin encolar** (usuario: «prepara el código y las reglas de esa comparación»): F con descuento 0,99 o con premios intermedios que bajan a 0; va después de §4.70. |
| 2026-12-24 | **§5.62 BC con base fija** (`BCRAMA_DONE ok` 06:25): R-RC1 ❌, R-RC2 ✅ (NLL −0,171), R-RC3 ❌; desplegada, la vista previa con contexto pierde más (F' +5,0 pts). Sigue `base_v6.env`. |
| 2026-12-24 | **§5.61 ladder M-D** (`LADDER_DONE` 06:13): 45 de 188 series decididas (23,9 %), 53 rivales, rating final 1000–1089; sin diferencia clara entre F', I', J' y K'. |
| 2026-12-24 | **§4.67 prerregistrada y encolada** (usuario): BC de §4.60 fijo y solo se entrena la rama nueva; exploratoria. |
| 2026-12-24 | **§5.60 BC avanzado** (`BCADV_DONE ok` 00:34, lanzado con el OK del usuario): R-AV1, R-AV2 y R-AV3 ❌; las ramas nuevas casi no se movieron de cero. Sigue `base_v6.env`. |
| 2026-12-23 | **§5.59 BC con M-C y ajuste M-D** (`BCPRE_DONE ok` 23:18): R-BC1 ✅ (NLL −0,068), R-BC2 ❌, R-BC3 ❌, R-BC4 «faltan datos» en las dos piezas; `base_v6.env`. |
| 2026-12-23 | **§5.58 base M-D v5** (`MDBASE5_DONE ok` 22:44): 7 599 partidas, pool v5 con 846 equipos M-D en `train`; el BC de combate solo M-D imita peor que el vigente (+0,05 a +0,07) y no se usa. |
| 2026-12-23 | **§5.57 I', J' y K' desde F'** (`IJKM_DONE ok` 13:30): ninguno se separa de F' (QD − F' en `eval`: I' +0,3, J' −1,3, K' −1,2; todos los IC incluyen 0); archivos de 14, 36 y 65 celdas. El ladder arrancó a las 13:35 desde el laptop (`ladder_rotation.sh`, F' primero). |
| 2026-12-22 | **§5.56 equipos nuevos** (`NOVEL5_DONE ok` 10:26): R-NV1 ✅ (F +28,3 pts) y R-NV2 ✅ (I +32,1 pts); con equipos nunca vistos F gana a G el 27,1 % e I el 23,9 % (IC debajo de 50 %) → con equipos nuevos G es más fuerte; F–I no cambia. Además se relanzó la descarga incremental de repeticiones M-D (`collect_md.sh`, pool v4): +1 716 BO3, +518 BO1, 13 bots en 661 jugadores. |
