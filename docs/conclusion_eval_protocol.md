# Protocolo de evaluación final (Conclusión)

| Campo | Valor |
|-------|--------|
| **Documento** | Contrato de la evaluación final de la tesis (vista previa + combate) |
| **Versión** | **2.0 (FIJADA el 14-12-2026, antes de medir; decisión del usuario: encadenar E → G/H → I/J/K → Conclusión)** |
| **Estado** | Implementada (`conclusion_eval/v2_run.py`, `v2_stats.py`, `v2_report.py`) y en cola (`scripts/server/conclusion_queue.sh`, espera IJK_DONE). Reemplaza a la 1.3 (Reg M-C, BO1, equipos sorteados), cuyo programa `run_conclusion_e2e` queda como estaba |
| **Formato** | Champions **Reg M-D**, series **BO3**, Mega sí, Tera no, hojas de equipo abiertas (OTS) para los dos lados |
| **Código** | `showdown/inference_sim/conclusion_eval/v2_*.py`, `showdown/rl/live_series.py` (ver §13) |
| **Índice de specs** | [`SPECS_INDEX.md`](SPECS_INDEX.md) |

> **Para quien aprende IA.** Hasta aquí cada agente se midió por separado, contra rivales fijos. La Conclusión responde:
> *si cada bot completo (vista previa + combate) juega contra todos los demás, con los mismos equipos, ¿quién gana, y
> con qué arquetipo?* No se entrena nada: solo se evalúa.

---

## 1. Qué cambia respecto de la 1.3, y por qué

| Punto | 1.3 | 2.0 | Motivo |
|---|---|---|---|
| Formato | Reg M-C, BO1 | **Reg M-D, BO3** | La línea final de la tesis es M-D, y los agentes se entrenaron en series con memoria de serie |
| Equipos | 78 equipos de `eval` sorteados en pares | **Pool común de 5 equipos, uno por arquetipo** | Los agentes con red se especializan en sus equipos propios (cola 19: 17–34 % con equipos al azar); sortear equipos los castigaba de antemano |
| Cruce | 100 pares de equipos × 2 lados | **Las 25 combinaciones de equipos (5 × 5)** | Cada agente usa cada equipo contra cada equipo: la ventaja de un equipo fuerte se cancela |
| Ranking | Puntos por cruce, con empate entre 95 y 105 de 200 | **Bradley-Terry con intervalo**, y confirmación con Holm de los puestos contiguos | Con 200 partidas por cruce, los puntos por mayoría no distinguen diferencias de 2–4 puntos y no corrigen por las comparaciones múltiples |
| Arquetipos | No | **Matriz por arquetipo propio y rival** | Responde qué agente maneja mejor cada plan; es el eje de la tesis (BC, niveles 3 y 4, md1–md3) |

Propuesta del usuario (11-12-2026): cada agente juega con un pool de un equipo por arquetipo y, en cada cruce, se juegan
todas las combinaciones. Esta versión la concreta con un pool **común** a todos los agentes. Con un pool propio de cada
agente, el ranking volvería a mezclar la fuerza del agente con la de sus equipos.

---

## 2. Glosario

| Término | Significado |
|---------|-------------|
| Pipeline | Bot completo = política de vista previa + política de combate (agentes A–K) |
| Pool de la Conclusión | Los 5 equipos, uno por arquetipo, que usan **todos** los agentes |
| Combinación | Par (equipo del agente *i*, equipo del agente *j*); 25 por cruce |
| Cruce | Enfrentamiento entre los agentes *i* y *j* (las 25 combinaciones) |
| Serie | Una BO3, con memoria de serie para los agentes que la usan |
| Bradley-Terry | Modelo en que cada agente tiene una fuerza θ y P(*i* gana a *j*) = 1 / (1 + e^(θⱼ − θᵢ)); da un ranking con intervalos usando todas las series a la vez |
| DQ | Descalificación por fallos sistemáticos (> 2 % de sus series) |

---

## 3. Participantes (11 agentes + la referencia BC)

| Letra | Pipeline | Vista previa | Combate | Versión a congelar |
|---|---|---|---|---|
| A | `random` | propia | aleatorio | — |
| B | `greedy_solo` | propia | heurístico | v1.8 |
| C | `greedy_joint` | `greedy_solo` | heurístico | v1.8 |
| D | `expectimax_bayesian` | propia | heurístico | v1.9 |
| E | DDQN | `team_preview_ppo` | DDQN | **la del corte (§4.54), elegida por `val`** |
| F | PPO | `team_preview_ppo` | PPO | **la del corte (§4.54, §5.50): pv2 + s2** |
| G | `mcts_puct` | por búsqueda (la de G 8) | MCTS | G 8 (G 5.2 + memoria de serie BO3), configuración de la cola de G/H |
| H | `mcts_puct_nash` | `team_preview_nash` | MCTS-Nash | H 2.3 (H 2.2 + arquetipos + serie) |
| I | QD-PPO | pv2 del F del corte | élite de QD-PPO | la de §4.55 (`best_elite.pt` + repertorio si lo tiene) |
| J | QD-PGA | pv2 del F del corte | élite de QD-PGA | la de §4.55 |
| K | QD-PPGA | pv2 del F del corte | élite de QD-PPGA | la de §4.55 |
| **BC** (referencia, fuera de A–K) | `human_bc` | vista previa BC de md1, modo por arquetipo | BC **m3** + regla de plan TR | ver abajo |

- La lista canónica (orden para asientos y semillas) y los checkpoints, con su md5, se congelan en
  `participants.json` de la corrida **antes** de jugar la primera serie. Reentrenar a mitad invalida el ranking.
- G y H corren con su presupuesto de búsqueda de siempre (simulaciones por decisión fijas, no por tiempo), para que la
  carga del servidor no cambie sus decisiones.
- **Referencia BC (decisión del usuario, 14-12-2026).** Juega el todos contra todos como un participante más y entra
  al ranking. No es un agente de la tesis: es un ancla de la escala, «un jugador humano imitado». Configuración fija:

  | Pieza | Valor |
  |---|---|
  | Combate | **m3** de mdbase (§5.49 del protocolo, `MDBASE_BC`), el compañero de entrenamiento vigente |
  | Elección de jugada | La más probable: `HUMAN_BC_TEMPERATURE=0`, `HUMAN_BC_TOP_P=1`. Reproducible y rinde más que el sorteo |
  | Regla de plan | `HUMAN_BC_PLAN=tr` (el híbrido de §5.34); el apoyo al TR como quedó en `md1/decision.json`. Se informa como «BC + regla de plan», no como BC puro |
  | Vista previa | La vista previa BC de md1 (`MDBASE_BC_PREVIEW`), `HUMAN_BC_PREVIEW_MODE=arq` |
  | Equipos | Los 5 del pool, como todos |

- Las fichas FODA (`foda_agentes.md`) siguen siendo de A–K. La referencia BC no tiene FODA propio.

---

## 4. ¿Hay entrenamiento aquí?

**No.** Pero la 2.0 exige algo antes: que los agentes con red (E, F, I, J, K) sepan jugar los 5 equipos del pool (§6).
Ese entrenamiento va en sus propias secciones del protocolo (§4.53 y §4.50) y termina antes de congelar la lista.

---

## 5. Pool de la Conclusión: 5 equipos, uno por arquetipo

| Parámetro | Valor | Propósito |
|---|---|---|
| Arquetipos | sin plan, clima, trick room, tailwind, terreno (clase de `foe_pool._plan_class`) | Las 5 clases que usa toda la tesis |
| Origen | **Fijado en protocolo §4.54 (12-12):** hojas M-D del robot y de Showdown (1227 partidas, 393 hojas, sin bots); el usuario aprobó los 5. Fuera del repositorio (`~/iapsvgc_data/pool5`) y excluidos como rivales en todos los grupos | Equipos legales y jugados por humanos |
| Regla de elección | En cada clase, la hoja **más representativa** (mayor suma de la frecuencia de sus 6 especies dentro de la clase) entre las que tienen ≥ 2 jugadores o ≥ 10 partidas, compartiendo como mucho 3 especies con otro equipo del pool (§4.54; cambia la regla del primer borrador) | Representativa, con algo de uso real y con diversidad entre los 5 |
| Tailwind | El Equipo B del usuario: coincide especie por especie con la hoja más usada de M-D (8 jugadores) | Decisión del usuario (12-12) |
| Validación | Legales en el motor M-D, sin repetir especie entre equipos si es posible, y una clase bien detectada (ver la corrección siguiente) | Que el arquetipo nombrado sea el que juega |
| Archivo | `logs/conclusion_eval/pool.json`: los 5 equipos, su clase, su regla y el commit | Congelado antes de entrenar |

**Corrección previa del detector de arquetipos: NO hace falta (comprobado el 12-12).** `archetypes.mon_info` ya resuelve la
Mega por su piedra (Charizard Y → Drought); la hoja abierta muestra Blaze, pero el detector no la usa. El Equipo B queda en
tailwind porque no tiene quién aproveche el sol. Texto original: Hoy clasifica con la habilidad base: Charizard Mega Y figura con
Blaze y no con Drought, así que un equipo de sol con Charizard Y no se ve como clima (es el caso del equipo B). Antes de
elegir el pool, el detector debe usar la habilidad de la Mega cuando el objeto es su Megapiedra. Va con pruebas y con
anotación en el changelog del spec que corresponda.

---

## 6. Requisito para los agentes con red (E, F, I, J, K)

| Pieza | Qué hace falta |
|---|---|
| Combate | Entrenar con el **equipo propio sorteado del pool de 5** en cada serie (`--agent-team` con varios equipos). El equipo propio ya entra en la observación |
| Vista previa | Una por agente, entrenada con los 5 equipos propios (el equipo propio ya es parte de su entrada) |
| Pasos | Por medir. Con 1 M de pasos hay ~200 000 por equipo; la cola 19 (200 equipos) no basta como referencia. Se mide con una corrida piloto (§12, etapa 0) |
| Regla mínima | Que con cada uno de los 5 equipos no quede por debajo de la versión de un solo equipo con su equipo (por ejemplo, F con el pool frente a F de §4.53 con B), y que juegue los 5 de forma razonable contra los heurísticos en `val` |

Los heurísticos, G y H juegan con cualquier equipo sin cambios.

---

## 7. Cruces y series

| Parámetro | Valor | Propósito |
|---|---|---|
| Cruces | C(12, 2) = 66 (11 agentes + la referencia BC) | Todos contra todos |
| Combinaciones por cruce | 25 (5 equipos de *i* × 5 de *j*, espejos incluidos) | Diseño balanceado: cada equipo aparece igual en los dos agentes |
| Series por combinación | **8** (4 con *i* como p1 y 4 con *j* como p1) | 200 series por cruce; ±6,9 puntos por cruce, pero el ranking usa las 13 200 series juntas |
| Total etapa 1 | 66 × 200 = **13 200 series BO3** (~32 000 partidas) | Ver costo en §12 |
| Semillas | Una semilla permanente fija equipos, asientos y orden; cada serie tiene su semilla derivada | Reproducible y reanudable |
| Memoria de serie | Se borra entre series; dentro de la serie, cada agente ve lo que el rival trajo | Como en el entrenamiento |
| Información | OTS de los dos lados; prior de SP en modo `standard` para todos (la misma fuente que los stat points de los equipos del pool, como en la enmienda A de §4.49); los mundos de expectimax salen de `train` | Una sola fuente de SP para todos |

---

## 8. Fallos de batalla

1. Se reintenta **una vez** la misma serie (mismos equipos, lados y semilla).
2. Si vuelve a fallar, va a `failures[]` y no se reemplaza.
3. Las tasas se calculan sobre las series válidas; los fallos se informan.
4. Un pipeline que falla en **más del 2 %** de sus series queda **descalificado (DQ)**.

---

## 9. Métricas y ranking

**Etapa 1: todos contra todos (ranking).**

| Métrica | Cómo se calcula | Uso |
|---|---|---|
| **Ranking principal** | Bradley-Terry sobre las series, con IC 95 % de θ por *cluster bootstrap* (clúster = combinación × bloque de semillas) | Tabla de posiciones final |
| Elo equivalente | 400 · log₁₀(e) · θ, con A (random) = 0 | Lectura intuitiva |
| % de victoria por cruce | 200 series, con IC de Wilson | Descriptivo: la etapa 2 confirma |
| Matriz por arquetipo | Victoria de cada agente por (su arquetipo, arquetipo rival): 5 × 5 | Qué plan maneja mejor cada agente y contra cuál sufre |
| % por arquetipo propio | Promedio sobre los 11 rivales | "Con qué equipo es más fuerte" |
| Partida 1, 2 y 3 de la serie | Victoria por partida | Si la memoria de serie ayuda en la Conclusión |
| Puntos por cruce (1 / 0,5 / 0) | Como la 1.3, empate entre 47,5 % y 52,5 % | Solo descriptivo, para continuidad |
| Tiempo por serie | Por agente | Costo de cada método |

**Etapa 2: confirmación de los puestos contiguos.** Con el ranking de la etapa 1, para cada par de agentes **contiguos**
(11 pares) se juega un bloque nuevo de **800 series** (las 25 combinaciones × 32), con semillas que no se usaron.

| Regla | Criterio |
|---|---|
| "*i* está por encima de *j*" | Binomial exacta sobre el bloque nuevo, **Holm m = 11**, IC 95 % por *cluster bootstrap* que excluye 50 %, y la misma dirección que en la etapa 1 |
| Superioridad práctica | Lo anterior y el límite inferior del IC ≥ 55 % (umbral provisional del protocolo, §3b) |
| Sin confirmar | Los dos agentes comparten puesto ("sin diferencia demostrada") |

Elegir los pares con la etapa 1 y confirmarlos con series nuevas evita el sesgo de selección: la etapa 2 no reutiliza datos.

**Desempate de la tabla final:** puesto confirmado de la etapa 2 → θ de Bradley-Terry → % de victoria global → % contra
los 4 heurísticos → orden canónico.

---

## 10. Orden de los cruces

Las 66 × 25 combinaciones se barajan con la semilla permanente y se reparten en tandas. Así, si la corrida se corta,
lo jugado está balanceado y se reanuda donde quedó (`progress.json`).

---

## 11. Registros

| Artefacto | Contenido |
|---|---|
| `pipelines.json` | Lista canónica y checkpoints (con md5) |
| `pool.json` | Los 5 equipos, su clase y la regla de elección |
| `series.jsonl` | Cada serie: agentes, equipos, arquetipos, asientos, semilla, formación elegida, resultado por partida, turnos, tiempo |
| `replays/` | Log de Showdown de cada partida (para medidas de plan, como en md1–md3) |
| `results.json` / `report.md` | Ranking, intervalos, matrices por arquetipo, etapa 2 y fallos |

---

## 12. Etapas y costo

| Etapa | Qué | Costo |
|---|---|---|
| 0. Piloto | 1 serie por combinación en los 66 cruces (1 650 series): mide el tiempo y prueba el programa de punta a punta. **Es la repetición 0 de la etapa 1 y cuenta para el ranking** (cambio del borrador, antes de medir: así no se gastan 1 650 series) | Por medir; G y H son los lentos |
| 1. Todos contra todos | 13 200 series con R = 8 | **Regla fijada:** R = la mayor de 8, 6 y 4 que deja terminar la etapa 1 y la etapa 2 completa antes del plazo (19-12 18:00). Si ninguna, R = 4 y la etapa 2 se recorta |
| 2. Confirmación | 11 × 800 = 8 800 series | Repeticiones por combinación: 32; si no entran, las que entren (pares, mínimo 8). Con menos de 8 no corre y el ranking queda solo descriptivo. Tiempo estimado de una repetición de los 11 pares = 11/66 del piloto |

Estimación previa al piloto (sin medir, extrapolada): ~23 650 series en total, unas 9,5–16 h de cómputo. La referencia
BC agrega ~15 % y decide rápido (una pasada de red, sin búsqueda).

---

## 13. Cambios de código (hechos el 14-12-2026)

| Pieza | Cambio |
|---|---|
| `archetypes` | ~~Habilidad de la Mega en la detección de clase~~: no hace falta (§5) |
| Pool | **Hecho:** `v2_run.load_pool` lee los 5 equipos de `~/iapsvgc_data/pool5` (fuera del repositorio) y su clase |
| Series | **Hecho:** `v2_run.py`: series BO3 en Reg M-D, 25 combinaciones por cruce, asientos alternados (en la repetición par manda el desafío *i*, que juega como p1), un reintento por serie, reanudación por serie (`series/w*.jsonl`), un servidor de Showdown por trabajador |
| Estadística e informe | **Hecho:** `v2_stats.py` (Bradley-Terry por MM con previo débil de 0,5 series, *cluster bootstrap*, Wilson, binomial de un lado, Holm) y `v2_report.py` (ranking, cruces, arquetipos, partidas 1–3, costo, fallos, DQ, etapa 2 y tabla final) |
| Entrenamiento de E, F, I, J, K | **Hecho (§4.54, rl_env_spec v1.51):** `--agent-team` y la vista previa aceptan una carpeta (pool de equipos propios) |
| Referencia BC | **Hecho:** jugador `human_bc` con la configuración de §3, escrita en `participants.json` (variables del proceso; ningún otro participante usa las mismas). Equipo, copia por clase y memoria de serie se fijan en cada serie |
| Memoria de serie en vivo | **Hecho (corrige un defecto):** E, F, I, J y K jugaban en vivo con la memoria de serie vacía; solo el entorno de entrenamiento y el BC la llenaban. `showdown/rl/live_series.py` la lleva igual que el entorno |
| I, J y K | **Hecho:** juegan con el jugador PPO cargando su élite (son redes PPO). El jugador QD antiguo arma la observación de M-C y con estas redes fallaría en cada decisión. El repertorio por arquetipo cambia la red según la clase del equipo rival |
| Contadores de D | **Hecho (14-12, tras el primer humo):** expectimax convertía cualquier error en la jugada por defecto sin dejar rastro. Ahora cuenta decisiones, errores y tiempos agotados; el humo falla con un error o con más de 5 % de tiempos agotados, y el informe los muestra |
| Pruebas | **Hecho:** `tests/test_conclusion_v2.py` (13) y las de la 1.3. La cola corre además un humo en vivo en que juegan los 12 y ninguno puede tener excepciones al decidir |

---

## 14. Decisiones (cerradas el 14-12-2026 con las recomendaciones; usuario)

| Decisión | Recomendación | Motivo |
|---|---|---|
| ¿Los equipos A y B entran al pool? | No: el pool sale por la regla. A y B quedan como equipos de §4.53 | Los dos son tailwind, así que solo uno podría entrar, y elegirlo a mano rompe la regla |
| ¿Qué pasa con la cola de E y F (§4.53, un equipo cada uno)? | Dejarla correr como paso intermedio y luego reentrenar con el pool | Da la base M-D de E y F y el registro por arquetipo; el reentrenamiento con el pool parte de ahí |
| ¿Cuántas series por combinación? | 8 en la etapa 1 | Decidir con el costo medido en la etapa 0 |
| Umbral de superioridad práctica | 55 % (el vigente) | Se puede subir antes de medir |

---

## 15. Limitaciones

- El resultado vale para estos 5 equipos y Reg M-D: no es una fuerza absoluta en todo VGC. Con un equipo por
  arquetipo, el arquetipo se confunde con ese equipo concreto.
- Los agentes con red se entrenaron con estos equipos; los heurísticos, G y H no necesitan hacerlo. Es lo justo para cada
  método, pero conviene decirlo.
- Las partidas espejo (mismo equipo en los dos lados) están incluidas: 5 de 25 por cruce.
- G y H corren con presupuesto fijo de búsqueda; con más tiempo podrían rendir más. Usan G 8 y H 2.3 tal cual: si §4.49 confirma
  H-P1 o H-P2, adoptarlo es otra decisión y no entra en esta corrida.
- La semilla de cada batalla no se fija: el orden de las series y los asientos sí. Repetir la corrida da otras partidas.
- La máscara del Protect consecutivo es una variable del proceso: la activan las redes que la usan y alcanza al BC (igual
  que en las evaluaciones del corte).
- **Referencia BC.** Los 5 equipos del pool salen de partidas M-D reales, y el BC aprendió de partidas humanas que pueden
  incluir esas mismas. Puede tener ventaja con esos equipos porque imitó a quienes los usaban. Separarlo exige
  reentrenar el BC sin esas partidas: queda para después del corte. Además, «BC» aquí es BC + regla de plan TR, no
  imitación pura.

## Changelog

| Versión | Notas |
|---------|--------|
| **2.0** | **14-12-2026, fijada (usuario, antes de medir):** implementada y en cola tras I/J/K; el piloto cuenta como repetición 0; regla de repeticiones con plazo 19-12 18:00; prior de SP `standard` para todos; memoria de serie en vivo para E, F, I, J y K (defecto corregido); I/J/K con el jugador PPO y repertorio; G 8 y H 2.3 con la configuración de la cola de G/H. **14-12-2026 (usuario):** entra la **referencia BC** al todos contra todos, fuera de A–K: combate m3, jugada más probable, regla de plan TR y vista previa BC de md1 (§3). Pasa a 66 cruces, 13 200 series en la etapa 1, 11 pares contiguos con Holm m = 11 y 8 800 series en la etapa 2; se declara el posible solapamiento entre sus datos y el pool (§15). **12-12-2026:** pool de 5 fijado en protocolo §4.54 (regla modificada, aprobado por el usuario); el detector no necesitaba corrección; entrenamiento con varios equipos propios implementado; los veredictos del FODA (`foda_agentes.md`) salen también de esta evaluación. **11-12-2026:** Reg M-D con series BO3; pool común de 5 equipos, uno por arquetipo (propuesta del usuario), con las 25 combinaciones en cada cruce; ranking de Bradley-Terry y confirmación con Holm de los puestos contiguos; matriz por arquetipo; requisito de entrenar a E, F, I, J y K con el pool; corrección del detector de arquetipos para las Megas. Sin implementar ni encolar. |

| Versión | Notas |
|---------|--------|
| **1.3** | **Equipos de evaluación separados** (2026-11-15): el snapshot sale de los 100 equipos de `eval` (78 tras dedup, par), que ningún agente RL ve al entrenar; el prior de SP y los mundos de expectimax salen de los 200 de `train`. Antes: 250 del pool completo. Ver `protocolo_evaluacion.md` §2b. |
| **1.2** | Preview familiar cableado en players (`frozen_preview` + `preview_checkpoint`); orden preview→combat |
| **1.1** | Redacción dual-audience; tablas propósito/influencia; entrenamiento = no; enlace SPECS_INDEX |
| **1.0** | Diseño inicial + harness |
