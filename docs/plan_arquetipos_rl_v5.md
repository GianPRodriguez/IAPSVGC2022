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

## 4. Qué NO se propone, y por qué

- **Más ajustes del nivel 4:** tres versiones rinden igual (§5.24).
- **Recompensa:** el término de vida propia no cambió los hábitos y empeoró a PPO (§5.24).
- **Preview por búsqueda de G para RL:** −3 a −17 pts (H-SP, §5.21).
- **Cambiar la observación:** ya incluye el campo, los turnos y los movimientos clave del rival.
- **Cambiar el equipo fijo:** G con el equipo fijo rinde mejor contra clima que con equipos del pool (H-TEAM, §5.21).
