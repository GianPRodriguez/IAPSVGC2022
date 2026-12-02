# Por qué PPO y DDQN pierden contra los arquetipos de las personas, y qué probar (02-12-2026)

Pedido del usuario después de la fase 4 (§5.24): contra personas que juegan clima, Trick Room u otros arquetipos, PPO
y DDQN tienen la derrota casi asegurada. ¿Hay que mejorar los agentes, o los baselines contra los que entrenan?

## 1. Diagnóstico con los datos que ya hay

### 1.1 Contra los baselines, el agente sí gana a los arquetipos

Script: `scripts/analysis/archetype_gap.py`. Salida en `~/iapsvgc_runs/p4/archetype_gap.md`.

Cada celda da el % de victorias del agente y, después del punto, el % de partidas en que el rival activó su plan.

| Agente | Rival | sin plan | clima | Trick Room | Tailwind | terreno |
|---|---|---|---|---|---|---|
| PPO v4 | nivel 3 | 97 % | 74 % · plan 71 % | 64 % · plan 44 % | 77 % · plan 31 % | 81 % · plan 53 % |
| PPO v4 | nivel 4 | 90 % | 77 % · plan 49 % | 76 % · plan 32 % | 79 % · plan 18 % | 79 % · plan 46 % |
| PPO v3 | nivel 4 | 95 % | 77 % · plan 99 % | 77 % · plan 61 % | 74 % · plan 38 % | 88 % · plan 86 % |
| DDQN v3 | nivel 4 | 62 % | 43 % · plan 100 % | 55 % · plan 68 % | 61 % · plan 41 % | 70 % · plan 83 % |

En las partidas sueltas (filas de PPO v3 y DDQN v3), el clima se activa casi siempre porque lo pone la habilidad al
entrar. Contra personas, los agentes ganaron **1 de 15** partidas contra clima y Trick Room (web, 29–30-11).

### 1.2 Lo que el agente ve y elige

- **Observación:** ya incluye clima, terreno, Trick Room y Tailwind con los turnos que les quedan, y los movimientos
  clave de cada rival (Tailwind, Trick Room, Fake Out, redirección). El agente ve el plan.
- **Preview:** cambia según el arquetipo del rival. PPO v4 trae `2456` contra clima, `3456` contra terreno y
  `1246` contra Tailwind, y abre distinto en cada caso.

### 1.3 Lectura

El agente no pierde porque no vea el plan, ni porque nunca haya enfrentado clima o Trick Room: contra los baselines
los enfrenta y gana 64–79 %. Pierde porque **los baselines activan el plan pero no lo explotan**.
- Una persona protege al setter, pone el Trick Room en el turno 1 con apoyo de Fake Out o de redirección, concentra
  los ataques durante los turnos del plan y lo renueva.
- greedy_joint mira un solo turno adelante: pone el clima o el Trick Room y luego juega igual que sin plan.

La fase 4 lo confirma: tres versiones del nivel 4 con más lecturas y menos azar rinden lo mismo para PPO (§5.24).

El agente aprendió a ganarle a un plan mal ejecutado. Es una brecha entre el entrenamiento y las personas, y está
en el **rival de entrenamiento**.

Sí hay alguien que ejecuta bien los planes: **G y H**. Pilotando equipos de clima, G le saca +27 a +43 pts a joint
(§5.20b). Conocer el plan propio vale +11 a +17 pts para un piloto de clima.

## 2. Hipótesis nuevas

### Bloque V: ¿G sirve como sustituto de las personas? (diagnóstico, barato, va primero)

| Id | Hipótesis | Cómo se mide | Expectativa |
|---|---|---|---|
| **H-V1** | G 8 pilotando equipos de clima y Trick Room le gana a PPO v4 mucho más que el nivel 4 | PPO v4 / DDQN v3 contra G 8 con equipos del pool por clase, sobre `eval`, por arquetipo | PPO v4 ≤ 50 % contra G con clima / Trick Room (frente a 76–77 % contra el nivel 4) |
| H-V2 | La caída se concentra en los arquetipos, como contra personas | Igual, por clase; sin plan como referencia | Caída contra clima / Trick Room ≥ 2 × la caída contra sin plan |

**Por qué primero:** si G no reproduce la derrota que vemos contra personas, entrenar contra G no la va a arreglar.
Si la reproduce, tenemos una métrica de laboratorio para las personas, sin depender de 15 partidas web.

### Bloque S: un rival de entrenamiento que ejecute los planes (la mejora principal)

G es demasiado lento para 1M pasos de RL (búsqueda MCTS en cada decisión). Hay tres caminos, de mejor a peor
relación costo / beneficio:

| Id | Propuesta | Hipótesis | Expectativa |
|---|---|---|---|
| **H-S1** | **G destilado:** una red de política (la misma arquitectura de PPO) entrenada por imitación (BC, ya existe `load_bc_weights`) sobre decisiones de G 8 pilotando equipos de plan. Se usa como rival congelado y rápido (`PPO_FOE_CHECKPOINTS` ya existe) | El rival destilado conserva ≥ 70 % de la ventaja de G sobre joint con equipos de clima / Trick Room, a velocidad de RL | Sí con ~20–50k decisiones de G |
| **H-S2** | Entrenar PPO v4 / DDQN v3 con el G destilado en la mezcla, sobremuestreando equipos de clima y Trick Room | Contra G 8 con clima / Trick Room, el brazo S gana +8 a +15 pts más que el control (mismos pasos, mezcla actual), sin perder contra las heurísticas | Primaria por arquetipo; la secundaria es la web |
| H-S3 | Nivel 5 de greedy_joint con secuencias de plan a 2 turnos (proteger al setter, Trick Room turno 1 con apoyo, concentrar daño durante el plan). Plan B si falla H-S1 | El nivel 5 baja a PPO v4 ≥ 5 pts contra clima / Trick Room | Incierto: la fase 4 mostró que los ajustes de parámetros no bastan; esto es estructural |

### Bloque L: liga para los hábitos (cambios voluntarios y Protect)

| Id | Propuesta | Hipótesis | Expectativa |
|---|---|---|---|
| H-L1 | Liga: checkpoints propios congelados (v2 → v4) más el G destilado como rivales | Un rival que se adapta y castiga la previsibilidad sube los cambios voluntarios y baja el Protect hacia los de las personas | Cambios +2 pts, Protect −3 pts; victorias contra G con plan +3 pts |

La recompensa queda descartada para esto: el término de vida propia no cambió los hábitos (§5.24).

### Bloque E: medir lo que importa

- **Métrica secundaria fija por arquetipo** en toda prueba futura: victorias contra equipos de clima + Trick Room
  (contra el nivel 4 y, si H-V1 se cumple, contra G 8). La tasa global la dominan los equipos de Tailwind (≈ 60 % del
  pool) y esconde la brecha.
- **Web:** después de publicar PPO v4 / DDQN v3, recolectar series de personas registrando el arquetipo del rival.
  Es la validación externa de H-S2.

## 3. Orden propuesto y costo

| Paso | Qué | Servidor |
|---|---|---|
| 1 | H-V1 / H-V2: PPO v4, DDQN v3 y PPO v3 contra G 8 por arquetipo (≈ 100 partidas por clase y agente) | ~4–6 h (G es lento) |
| 2 | Si H-V1 se cumple: recolectar decisiones de G 8 pilotando equipos de plan y entrenar el G destilado; validar H-S1 contra joint y G | ~8 h |
| 3 | H-S2 pre-registrada: brazos S y control, 3 semillas, PPO y DDQN | ~15 h |
| 4 | Liga (H-L1) sobre el ganador | ~15 h |
| Si H-V1 no se cumple | Lo que falla es otra cosa (el equipo fijo, la información). Se revisa con el usuario | — |

Mientras tanto se puede elegir la semilla de PPO v4 / DDQN v3 por `val` y publicarlas en la web para juntar datos de
personas por arquetipo (bloque E).

## 4. ¿Estamos en el techo entrenando solo contra los baselines (A–D)?

Restricción actual: los agentes RL entrenan solo contra A–D, no contra E–K. Pregunta del usuario: ¿se llegó al techo?

**Hay meseta con la metodología actual:** ajustar el rival por parámetros, tocar la recompensa y sumar pasos contra
los mismos baselines ya no rinde.

| Fase | Qué se probó | Resultado |
|---|---|---|
| 2 (§5.22) | Entrenar contra el nivel 4 | DDQN +5,7; PPO +2,0, no se confirma |
| 3 (§5.23) | Memoria de serie + tarea auxiliar | PPO +6,3, la única mejora clara; DDQN empeora |
| 4 (§5.24) | Nivel 4 v3, recompensa con vida propia, tarea auxiliar sola | No se confirma nada |

**No es el techo de la restricción.** Hay dos techos distintos:
- **Contra los baselines** queda margen (PPO v4 gana ~78–80 % al nivel 4 y a expectimax), pero cada punto cuesta más y
  no significa jugar mejor.
- **Contra personas con arquetipos** está el techo real. A–D activan los planes pero no los explotan (§1), así que lo
  que se aprende contra ellos no se transfiere.

El techo lo pone la calidad del rival de entrenamiento, no la regla. Dentro de la regla todavía se puede:
- mejorar a D (expectimax consciente de los planes) o a C (nivel 5 que planifique a 2 turnos);
- usar **partidas de personas** (§5). No son ningún agente E–K, aunque sí una fuente de datos nueva.

Pendiente de definir con el usuario: si el autojuego (copias congeladas del mismo agente) y un G destilado cuentan
como «entrenar contra E–K». Con la regla actual, el G destilado queda fuera.

**Para la tesis:** con rivales heurísticos de un turno, el RL llega a ~80 % contra ellos, pero no aprende a enfrentar
planes bien ejecutados. La calidad del rival de entrenamiento acota lo que el agente puede aprender.

## 5. Partidas de personas: fuente, volumen y usos (sondeo del 02-12-2026)

**Fuente:** el archivo público de repeticiones de Pokémon Showdown.
- `https://replay.pokemonshowdown.com/search.json?format=<formato>` lista 51 por página, del más nuevo al más viejo;
  se pagina con `&before=<uploadtime>`.
- `https://replay.pokemonshowdown.com/<id>.json` da el registro completo del protocolo.
- Solo están las partidas que algún jugador subió. Aun así, el volumen es alto.

**Volumen medido** (12 páginas por formato, 02-12-2026):

| Formato | Repeticiones subidas por día | Con rating > 0 | Con rating ≥ 1300 |
|---|---|---|---|
| `gen9championsvgc2026regmcbo3` (**el nuestro**, BO3) | **~1 500** | 38 % | 3 % |
| `gen9championsvgc2026regmc` (BO1) | **~2 300** | 96 % | 56 % |

**Contenido:** ejemplo `gen9championsvgc2026regmcbo3-2722710249`.
- El registro trae `|showteam|` de **los dos jugadores** (Open Team Sheets): especie, objeto, habilidad, los 4
  movimientos, naturaleza y nivel.
- Trae también cada `|move|` y cada `|switch|` con su objetivo, turno por turno.
- Con las dos hojas completas, la acción de cada jugador en cada turno se puede reconstruir casi entera. Lo que no se
  ve es la jugada que no llegó a ejecutarse (`|cant|`, debilitado antes de actuar). Es mucho más fácil que en
  individuales, donde la información oculta obliga a inferir el equipo.

**Cuántas hacen falta:**
- Análisis de cómo ejecutan los planes las personas (turno de activación, apoyo al setter, concentración de daño):
  **cientos** bastan.
- Rival que imite a las personas (BC): una partida da ~30–40 decisiones por lado, así que 1 000 partidas son ~70 000
  decisiones. Lo razonable son **varios miles**.
- Preentrenar PPO / DDQN con datos humanos: decenas de miles. En individuales hay trabajos de RL offline con cientos
  de miles de repeticiones (por ejemplo, el proyecto Metamon); hay que verificar si existe algo así para dobles.

A ~1 500 BO3 por día, 1–2 semanas de recolección dan entre 10 000 y 20 000 partidas del formato exacto. Además hay que
mirar cuánto archivo hay hacia atrás desde que salió el formato.

**Archivo ya guardado** (medido el 02-12-2026; se recorrieron 400 páginas por formato y se llegó al tope sin agotar el
archivo):

| Formato | Repeticiones recorridas | Con rating ≥ 1300 | Periodo cubierto |
|---|---|---|---|
| BO1 `gen9championsvgc2026regmc` | 20 000 | **10 948** | 25-11 a 02-12 (solo 7 días) |
| BO3 `gen9championsvgc2026regmcbo3` | 20 000 | **1 761** | 16-11 a 02-12 |

Ya hay **más de 12 700 partidas con rating ≥ 1300**, y el archivo sigue hacia atrás. No hay que esperar a que se
suban partidas nuevas.

**Requisitos fijados por el usuario (02-12-2026):**
- rating ≥ 1300;
- Open Team Sheets obligatorio.

**Recuento por umbral de rating** (medido el 02-12-2026, 06:11–06:45; 1 500 páginas por formato, de nuevo sin agotar
el archivo):

| Formato (periodo recorrido) | Recorridas | ≥ 1300 | ≥ 1400 | ≥ 1500 | ≥ 1600 |
|---|---|---|---|---|---|
| BO1 (28-10 a 02-12, 35,5 días) | 75 000 | 33 890 (~956/día) | 24 068 | **15 410** (~435/día) | 7 398 |
| BO3 (12-10 a 02-12, 50,9 días) | 75 000 | **6 867** (~135/día) | 2 006 | 342 (~7/día) | 42 |

- La escalera BO3 tiene ratings más bajos que la BO1 (es más chica): 1300 en BO3 ya es ~9 % de sus repeticiones,
  y 1500 en BO1 es ~21 % de las suyas.
- **Elección del usuario (02-12-2026): BO3 ≥ 1300 y BO1 ≥ 1500 → ~22 300 partidas** (6 867 + 15 410) en el periodo
  recorrido, y el archivo sigue hacia atrás.
- Subir el BO3 a ≥ 1500 lo dejaría en 342 partidas, que es casi descartar el formato exacto (series BO3, partidas
  2–3). Se queda en ≥ 1300 para BO3.
- **Corrección (02-12-2026):** en BO3 el índice solo pone rating a la partida que decide la serie, así que las 6 867
  BO3 ≥ 1300 son series, ~16 000 partidas. El total queda en ~31 000 partidas (spec `human_bc_spec.md` 0.1.1).
- Todavía falta confirmar en la descarga qué fracción trae `|showteam|` (las muestras sí lo traían).
- La fuente alimenta **un solo BC general** (muestreo balanceado por arquetipo y etiqueta de arquetipo en la
  entrada), validado por arquetipo; si un arquetipo queda corto, se afina una copia solo con sus partidas.

Las dos muestras revisadas (BO3 y BO1 con rating 1497) traen `|showteam|` de los dos jugadores. La hoja **no trae los
stat points**: los campos de EVs e IVs del `showteam` vienen vacíos. Alcanza con la hoja abierta, que es el mismo nivel
de información con que juegan nuestros agentes.

**Cuántas usar:**
- Mínimo útil para un rival que imite a las personas: ~3 000 partidas, ~200 000 decisiones. Cada partida aporta
  ~60–80 decisiones, porque sirven las dos perspectivas.
- **Objetivo: ~10 000 partidas con rating ≥ 1300** (~700 000 decisiones), estratificadas para que estén bien
  representados el clima y el Trick Room.

**Tiempo real** (corrige la estimación anterior de 2–5 días, que suponía esperar partidas nuevas):

| Paso | Tiempo |
|---|---|
| Descargar ~10 000 repeticiones (con pausas para no saturar la API) | ~1–2 h |
| **Convertir cada repetición a decisiones** en la observación y las acciones de nuestros agentes, desde cada perspectiva (reconstruir la batalla en poke-env con las dos hojas abiertas; mapear movimiento, objetivo, Mega y cambio a nuestros ids) | ~1–2 días de desarrollo y validación: es el cuello de botella |
| Entrenar el rival por imitación (BC) en el servidor | ~1–2 h |
| Validarlo: ¿juega como las personas (hábitos, ejecución de planes)? ¿le gana a PPO v4 con clima / Trick Room más que el nivel 4? | ~2–3 h |

**Usos posibles, de menor a mayor costo:**
1. **Análisis de planes humanos:** estadísticas por arquetipo para validar el nivel 4 / 5 o el expectimax con planes
   contra la referencia humana real (hoy solo tenemos 25 partidas web).
2. **Rival humano destilado:** una red que imite las acciones humanas con cualquier equipo del pool, usada como rival
   congelado (`PPO_FOE_CHECKPOINTS`). Respeta la regla (no es E–K) y ataca directamente la brecha de §1.
3. **Preentrenamiento por imitación de PPO / DDQN** antes del RL (`load_bc_weights` ya existe).
4. **Validación externa:** victorias del agente contra los equipos y las aperturas reales del meta.

**Quién juega contra PPO y DDQN: el rival humano imitado** (aclaración, 02-12-2026). Las repeticiones no juegan:
son registros. Con ellas se entrena **una vez** un rival nuevo, y después ese rival juega contra los agentes:

```
repeticiones (rating ≥ 1300, OTS)
  → conversión: en cada turno, (lo que veía el jugador, lo que eligió), desde cada lado
  → entrenamiento por imitación (BC): una red aprende «en esta situación, una persona haría esto»
  → «humano imitado»: red congelada, rápida, juega con cualquier equipo
  → se agrega a la mezcla de rivales de PPO / DDQN junto a A–D (como hoy el nivel 4)
```

- **Tipo de modelo:** una red neuronal profunda entrenada por **aprendizaje supervisado** (imitación conductual,
  *behavioral cloning*). No es PPO ni DDQN: no hay recompensa, no juega mientras aprende y no estima valores Q.
  - Entrada: la observación del jugador en ese turno.
  - Salida: la probabilidad de cada acción.
  - Pérdida: entropía cruzada contra la acción que eligió la persona, sobre un conjunto fijo de datos.
  - Por comodidad puede usar la misma arquitectura que la red de política de PPO (torso + cabezas autorregresivas de
    los dos huecos, sin la cabeza de valor). Por eso existe `load_bc_weights`. Se parece a PPO en la forma, pero no en
    cómo aprende.
  - Si después se lo afinara con RL, dejaría de ser una imitación pura.
- **Qué es:** un baseline nuevo (no es ninguno de los agentes E–K). No aprende durante el entrenamiento de PPO / DDQN:
  queda fijo, como los demás baselines. La diferencia es que sus jugadas salen de personas y no de reglas.
- **Qué aporta:** la secuencia de los planes que greedy_joint no tiene, como Trick Room en el turno 1 con Fake Out de
  apoyo, proteger al setter o concentrar el daño durante los turnos del plan. También aporta cambios y Protect con
  frecuencias humanas.
- **Infraestructura:** los rivales congelados de tipo red ya existen (`PPO_FOE_CHECKPOINTS`), y la imitación también
  (`load_bc_weights`).
- **Team Preview del rival:** también se puede imitar. Las repeticiones muestran los 2 que abren y los que entran; si
  aparecen menos de 4, faltan algunos traídos. Otra opción es usar el preview que ya tenemos.
- **Límites:**
  - Un imitador suele jugar algo peor que las personas a las que imita, porque los errores se acumulan en situaciones
    que no vio.
  - No se adapta dentro de la serie, salvo que se le dé memoria.
  - Por eso hay que validarlo antes de entrenar: ¿ejecuta los planes como las personas? ¿le gana a PPO v4 con clima y
    Trick Room más que el nivel 4?
- **¿Hereda los fallos humanos?** Sí, y en parte es lo que se busca. Detalle:
  - **Fallos sistemáticos** (Protect previsible en el turno 1, leads repetidos, sobreextenderse): el imitador los
    conserva, porque aprende las tendencias comunes de miles de jugadores. Aprender a castigarlos sirve contra
    personas reales.
  - **Fallos aislados** de un jugador: en parte se diluyen al promediar miles de partidas.
  - **Fallos propios del imitador:** errores acumulados en situaciones poco vistas, y jugadas «promedio» incoherentes
    al mezclar dos estrategias. Este es el riesgo real: que PPO aprenda a explotar debilidades que las personas no
    tienen, una versión más leve del problema actual con greedy_joint.
  - **Mitigaciones:**
    - mantenerlo en la mezcla junto a A–D, no solo;
    - muestrear de su política, no tomar siempre la jugada más probable, para conservar la variedad humana;
    - filtrar por rating (≥ 1300), o dar más peso al lado ganador o al de rating más alto;
    - validarlo contra las personas de la web;
    - si hace falta, varios imitadores por banda de rating o por arquetipo.
  - **Lo que importa:** no necesita jugar perfecto. La brecha actual es la ejecución de los planes, y hasta un jugador
    de 1300 pone bien un Trick Room con apoyo, cosa que greedy_joint no hace.
- **Uso alternativo:** preentrenar al propio PPO / DDQN por imitación antes del RL, para que arranquen jugando como
  personas.

**Cuidados:**
- Las repeticiones traen nombres de usuario: guardar solo un identificador anónimo.
- Respetar la API: pausas entre pedidos y un User-Agent genérico.
- Filtrar por rating para no imitar a jugadores novatos: el BO1 tiene más partidas con rating alto.
- Usar solo el formato exacto, para que coincidan la Mega, los objetos y los Pokémon legales.

## 6. Qué NO se propone, y por qué

- **Más ajustes del nivel 4:** tres versiones rinden igual (§5.24).
- **Recompensa:** el término de vida propia no cambió los hábitos y empeoró a PPO (§5.24).
- **Preview por búsqueda de G para RL:** −3 a −17 pts (H-SP, §5.21).
- **Cambiar la observación:** ya incluye el campo, los turnos y los movimientos clave del rival.
- **Cambiar el equipo fijo:** G con el equipo fijo rinde mejor contra clima que con equipos del pool (H-TEAM, §5.21).
