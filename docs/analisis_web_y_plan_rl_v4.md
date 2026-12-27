# Partidas contra personas y plan para PPO v4 / DDQN v3

Fecha: 30-11-2026.
- **Datos:** 25 partidas de la web BO3 contra personas. 21 son de PPO v3 / DDQN v2 (29–30-11) y 4 de PPO v2
  (27-11). Son 6 rivales distintos.
- **Herramienta:** `scripts/analysis/web_replay_analysis.py`, que lee los replays turno a turno.
- **Alcance:** es diagnóstico, no confirmatorio (protocolo §1). Con 25 partidas no hay conclusión estadística
  contra personas. Sirve para generar hipótesis que después se confirman contra baselines.
- **Integra dos pendientes:** usar la información de las partidas anteriores de la serie BO3, y baselines
  expertos en arquetipos y no deterministas.

## 1. Qué pasó

| Agente | Series | Partidas G–P | Rivales |
|---|---|---|---|
| PPO v2 (27-11) | 0–2 | 0–4 | 2 |
| PPO v3 | 2–5 | 5–10 | 5 |
| DDQN v2 | 0–3 | 0–6 | 3 |

Arquetipo que el rival **activó** en la partida, según el replay:

| Arquetipo del rival | Partidas | Gana el agente | Turno medio de activación |
|---|---|---|---|
| Solo Tailwind | 9 | 3 | 2,4 |
| Lluvia (+ Tailwind / Trick Room) | 7 | 1 | 0–1 |
| Sol (+ Tailwind) | 5 | 0 | 2,7 |
| Doble clima | 3 | 0 | 1 |
| Tailwind + terreno | 1 | 1 | 0 |

- **Las 5 victorias son de PPO v3**: 4 contra la cuenta del autor, que usó equipos sin clima o casi espejo, y 1 contra un rival
  de lluvia + tailwind. *(Corregido el 27-12-2026: decía que las 5 eran contra el mismo jugador. Tampoco son 6 rivales: son 5
  cuentas, una escrita de dos formas.)*
- **Contra clima o Trick Room, los agentes ganaron 1 de 15 partidas.**

## 2. Hallazgos

1. **El preview no cambia, ni entre rivales ni dentro de la serie.**
   - El agente abre con Gholdengo + Staraptor en 14 de 25 partidas.
   - Trae a Arcanine-Hisui en 25 de 25 y a Staraptor en 23 de 25.
   - **En 0 de 12 series cambió sus leads** en las partidas 2–3. Los humanos cambiaron los suyos en 6 de 12.
   - Es el colapso del preview v2.1b ya medido en M1 (§4.16): cerca del 93 % hacia Arcanine-H.
   - Un humano que pierde la partida 1 se adapta. El agente no.
2. **El agente no hace cambios voluntarios.**
   - PPO v3 hizo 0 cambios en 125 acciones (verificado contra el log crudo: las 28 entradas tras el turno 1 son
     todas reemplazos de debilitados).
   - DDQN v2 hizo 5 en 62 acciones.
   - Los humanos cambian en el 6,5 % de sus acciones.
   - Contra las heurísticas, cambiar casi nunca paga, y la política lo eliminó.
3. **Juego predecible, que los humanos leen.**
   - PPO v3 usa Protect en el 24 % de sus acciones (PPO v2, en el 41 %). Los humanos, en el 9 %.
   - El 14 % de los ataques de PPO v3 (17 de 125) pegó contra un Protect del rival.
4. **Setup que contra personas no paga.**
   - PPO v3 usó Nasty Plot / Calm Mind 11 veces. En 3 de ellas, un Pokémon propio caía ese mismo turno.
   - Contra heurísticas deterministas el setup se aprovecha, porque nadie lo castiga.
   - Un ejemplo de la serie de Saperoko10: turno 1, Nasty Plot con Gholdengo mientras Staraptor quedaba al 15 %.
5. **Pierde el ritmo desde el turno 1.**
   - En las derrotas, la diferencia media de Pokémon debilitados (rival − agente) es −0,20, −0,55 y −0,80 al
     final de los turnos 1, 2 y 3. En las victorias es +0,20, +1,00 y +0,60.
   - El rival hace el primer KO en 16 de las 20 derrotas, y 5 derrotas fueron 4–0.
   - El rival activa su plan entre los turnos 0 y 3. El agente no tiene una respuesta: no hace Protect para
     gastar turnos de Trick Room, no hace Tailwind para responder al Tailwind rival (PPO v3 lo usó 6 veces en 15
     partidas) y no cambia para sacar al abusador del clima.
6. **No usa lo que pasó en la partida anterior**, aunque los rivales repiten equipo dentro de la serie. Es el
   pendiente de la información de la serie: la memoria V no se confirmó (PPO −1,8, DDQN −2,8; §5.16). En cambio,
   G y H sí ganan con ella (+1,8 a +3,3 pts confirmados, §4.21). La información sirve; falta que la red aprenda a
   usarla.
7. **El equipo fijo se ve con hojas abiertas.** Los humanos saben qué va a traer el agente y se preparan. No
   sabemos aún cuánto de las derrotas es del equipo y cuánto de la política (diagnóstico D-team, §4).

**Causa común.** PPO v3 / DDQN v2 se entrenaron contra rivales deterministas que no castigan los hábitos
explotables:
- preview fijo;
- no cambiar nunca;
- Protect previsible;
- setup expuesto;
- no responder al plan de campo rival.

El nivel 3 enseñó a jugar contra planes de campo (+12–14 pts confirmados, §5.19), y contra personas mejora un poco
(PPO v3 le ganó una partida al equipo de lluvia + Trick Room que barrió a PPO v2). Pero sigue siendo un rival que
**no se adapta y no castiga**. Contra él, los hábitos explotables no cuestan nada.

### 2b. Comentarios de jugadores experimentados (30-11-2026, vía el usuario)

> Falta aprender a predecir y a cambiar, pero sacan buenos leads en los primeros turnos. Falta aprender a jugar
> mejor contra arquetipos.

**Cómo encaja con los datos:**
- **"Buenos leads":** Gholdengo + Staraptor (Intimidate, mega) es una apertura sólida, y en las derrotas el turno 1
  está casi parejo (−0,20). El problema del hallazgo 1 **no es la calidad del lead**, sino que nunca cambia cuando
  el rival se adapta en la partida 2. Por eso baja de prioridad: el preview por búsqueda queda como diagnóstico
  barato, no como pilar principal.
- **"Falta predecir y cambiar":** coincide con los hallazgos 2 (0 cambios voluntarios) y 3 (Protect previsible,
  14 % de sus ataques al Protect). El agente decide cada turno como si el rival fuera a jugar su mejor acción
  inmediata, que es lo que hacen los baselines con los que entrenó. No anticipa el Protect, el cambio ni el doble
  ataque.
- **"Jugar mejor contra arquetipos":** coincide con el hallazgo 5. Después de un buen turno 1, la diferencia de
  debilitados empeora en los turnos 2–3 (−0,55 y −0,80), justo cuando el rival activa su plan (turno medio
  0–3).

**Reordenamiento.** El pilar A pasa a priorizar las capacidades que enseñan a **predecir y cambiar** (B lecturas,
F cambios defensivos, C no determinismo) y las de **arquetipo** (D turnos del campo, E plan B, G equipos del meta).
La adaptación del preview (A) va después.

## 3. Plan para PPO v4 / DDQN v3

Tres pilares, en orden de impacto esperado. Cada uno sale de un hallazgo y se valida antes contra baselines. El
orden de las capacidades del nivel 4 sigue los comentarios de los expertos (§2b).

### Pilar A: rivales de entrenamiento que castigan (nivel 4, no determinista, liga)

El nivel 4 es el nivel 3 más capacidades humanas. Cada capacidad apunta a un hallazgo:

| Capacidad | Qué hace el baseline | Hallazgo que ataca |
|---|---|---|
| **C. No determinismo** | Por episodio, temperatura τ ∈ [0,3; 1] sobre la utilidad y ε = 0,05. El margen de selección ya existe (diversidad de baselines) | Todos: impide memorizar respuestas a un rival fijo |
| **A. Adaptación en la serie** | En las partidas 2–3 elige preview y leads contra lo que el agente trajo y abrió antes | 1 (preview fijo) |
| **B. Lecturas** | Lleva la cuenta, dentro de la serie, de con qué frecuencia el agente usa Protect con cada Pokémon y de su objetivo habitual. Si es predecible, pega al compañero o castiga el setup con un doble ataque | 3 y 4 |
| **F. Cambios defensivos** | Mete al Pokémon que resiste o absorbe el ataque esperado, con la calculadora de daño | 2: crea estados donde cambiar sí paga |
| **D. Manejo de turnos del campo** | Cuenta los turnos de Trick Room, clima y Tailwind. Gana tiempo con Protect y cambios cuando el plan rival vence, y reactiva el suyo justo cuando expira | 5 |
| **E. Plan B** | Si cae el setter, pasa a otro plan o a jugar ofensivo | 5 |
| **G. Equipos del meta humano** | Suma al pool de rivales los arquetipos vistos en la web: lluvia + Trick Room, doble clima, sol + Tailwind y arena (hoy hay 2 equipos de arena en 300) | 1–5 |

**Liga.** A la mezcla se suman checkpoints congelados de PPO v2 / v3 y DDQN v1 / v2 como rivales. Castigan
justamente los hábitos de la propia familia. P3 (§17) se descartó porque contaminaba la comparación directa; aquí
la evaluación sigue siendo **solo contra baselines**, así que no hay contaminación.

**Validación del nivel 4 antes de entrenar** (sin pre-registro, es diagnóstico):
1. **Parecido con los humanos.** Sus estadísticas deben acercarse a las de las personas en estas 25 partidas:

   | Métrica | Humanos |
   |---|---|
   | Protect | ~9 % de las acciones |
   | Cambios | ~6,5 % |
   | Activación del plan | entre los turnos 0 y 3 |
   | Cambio de leads en la partida 2 | ~50 % de las series |

2. **Reproduce el patrón:** PPO v3 debe caer más contra el nivel 4 que contra el nivel 3, y por las mismas causas
   (ataques al Protect, setup castigado, derrota en la partida 2 de la serie).

### Pilar B: información de la serie y preview

1. **Preview por búsqueda para RL (sin entrenar).** Reusar el preview por búsqueda de G, con la restricción de
   serie (GS: +1,8 confirmado), como preview de PPO y DDQN. Ataca el hallazgo 1 sin entrenar nada. Es el
   experimento más barato del plan: 2 brazos contra el nivel 3 / nivel 4.
2. **Si el preview por búsqueda no basta, re-entrenarlo condicionado a la serie** (pendiente, opción a). Durante
   el entrenamiento se ocultan al azar 2 Pokémon rivales y se agrega el contexto de los leads que el rival usó
   antes. Así deja de recibir entradas fuera de distribución, que fue la causa del fracaso de S1.
3. **Memoria de serie en el combate, con una tarea auxiliar.** El brazo V no aprendió a usar el bloque de memoria
   en 1M pasos. La propuesta es sumar una cabeza auxiliar que **prediga** los leads del rival, sus 4 traídos y su
   próximo movimiento, desde la observación más la memoria (modelado del rival). Así la red aprende a usar esa
   información. Además, la memoria solo vale si el rival cambia entre partidas: hay que entrenarla contra el nivel
   4-A, no contra el nivel 3, que repite siempre lo mismo.

### Pilar C: acciones que hoy faltan (cambios, respuesta al campo)

No son cambios a la red, sino diagnóstico y efecto esperado de los pilares A y B:
- **Medir antes** la tasa de cambios, setup y Protect de PPO v3 contra baselines (con `policy_diag --context`,
  ampliado). Si allí también es ~0 %, el problema es de entrenamiento y lo atacan las capacidades F y B. Si no, es
  un cambio de distribución propio de las personas.
- **Considerar en el reward** un término pequeño por los Pokémon debilitados en los turnos 1–3 (ritmo), solo si el
  diagnóstico lo justifica. Por defecto no se cambia el reward.

## 4. Diagnósticos previos (baratos, antes de entrenar)

| Diagnóstico | Pregunta | Costo |
|---|---|---|
| **D-team** | G pilotando el equipo fijo del agente contra los equipos de arquetipo del pool. ¿Las derrotas son del equipo o de la política? | ~2 h de servidor |
| **D-acts** | Cambios, setup y Protect de PPO v3 / DDQN v2 contra baselines | ~1 h (parte de `policy_diag`) |
| **D-search-preview** | PPO v3 con el preview por búsqueda de G contra el nivel 3: ¿mejora sin entrenar? | ~3 h |
| **D-G-web** | G 8 en la web como referencia: ¿la búsqueda transfiere mejor que la red contra personas? | Solo despliegue (G tarda unos segundos por turno, dentro del timer de 90 s) |

## 5. Secuencia propuesta

| Fase | Contenido | Duración aprox. | Requiere |
|---|---|---|---|
| 0 | Diagnósticos D-team, D-acts y D-search-preview. Más series en la web (meta: 30 por agente, ≥ 10 personas, ≤ 3 series por persona, instrucciones más visibles) | ~1 día | Aprobación de la cola |
| 1 | Implementar el nivel 4 en el orden de §2b: **C → B → F** (predecir y cambiar), **D → E → G** (arquetipos) y por último **A** (adaptar el preview). Validarlo contra los humanos | 2–3 días de desarrollo y ~0,5 día de servidor | — |
| 2 | **PPO v4 / DDQN v3:** brazo L4 (mezcla de los niveles 0–4 con C + liga) frente a un control (el brazo L3, PPO v3 / DDQN v2 + 1M en las mismas condiciones). Pruebas T (L4 > L3 contra el nivel 4) y N (no inferior contra las 3 heurísticas y el nivel 3) | ~1–1,5 días | Pre-registro |
| 3 | Sobre el ganador: memoria de serie con cabeza auxiliar (brazo M frente al anterior), entrenada contra 4-A | ~1 día | Pre-registro |
| 4 | Web contra personas con v4 / v3 (diagnóstico externo, mismo análisis) | Sesiones del Lab | — |

**Orden de la cola:** esta cola de PPO / DDQN va primero, y después H-P1 / H-P2 (en pausa, §4.22).

## 6. Expectativas a priori

| Pregunta | Expectativa |
|---|---|
| ¿El nivel 4 se parece más a las personas que el nivel 3? | Sí en Protect y cambios; la activación del plan ya es parecida |
| PPO v3 contra el nivel 4 | Cae 10–20 pts respecto del nivel 3 |
| L4 > L3 contra el nivel 4 | +8 a +15 pts (es el mismo mecanismo que funcionó con el nivel 3) |
| Contra personas | Mejora en series, sobre todo en la partida 2 (adaptación) y contra clima. Con pocas series no será concluyente |
| Preview por búsqueda en PPO | +1 a +3 pts contra el nivel 3 sin entrenar; más contra el nivel 4-A |

## 7. Decisiones para el usuario

1. **Aprobar la fase 0:** diagnósticos y cola.
2. **Equipo fijo:** mantenerlo (decisión vigente) o, si D-team muestra que el equipo pierde por sí mismo contra
   clima, considerar otro equipo o un pool.
3. **Liga con checkpoints propios como rivales:** sí o no.
4. **G 8 en la web como referencia:** sí o no.
5. **Cambio de reward por ritmo:** solo si D-acts lo justifica. Por defecto, no.

Las tablas de partida por partida, por agente, de ritmo, de leads y de adaptación están en el anexo, generado con
el script.

## Anexo: tablas del script (`web_replay_analysis.py --desde 20261127`)
25 partidas de 12 series, 6 rivales.

### Partida por partida

| Serie | P | Agente | Rival | Arquetipo observado | Gana | Turnos | Leads agente | Leads rival | Plan rival (turno) | Caídos ag./riv. | 1.er KO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adojs_20261127_042550 | 1 | PPO v2 | adojs | lluvia + trick_room | ❌ | 4 | Gholdengo + Staraptor | Basculegion + Pelipper | lluvia (t0), trick_room (t3) | 4/0 | rival |
| adojs_20261127_042550 | 2 | PPO v2 | adojs | lluvia + trick_room + tailwind | ❌ | 8 | Gholdengo + Staraptor | Basculegion + Farigiraf | trick_room (t1), lluvia (t3), tailwind (t5) | 4/2 | rival |
| adojs_20261129_231053 | 1 | PPO v3 | adojs | lluvia + tailwind | ✅ | 6 | Gholdengo + Staraptor | Basculegion + Pelipper | lluvia (t0), tailwind (t2) | 2/3 | rival |
| adojs_20261129_231053 | 2 | PPO v3 | adojs | lluvia + trick_room | ❌ | 6 | Gholdengo + Staraptor | Basculegion + Farigiraf | trick_room (t1), lluvia (t2) | 4/0 | rival |
| adojs_20261129_231053 | 3 | PPO v3 | adojs | lluvia + tailwind | ❌ | 4 | Gholdengo + Staraptor | Pelipper + Archaludon | lluvia (t0), tailwind (t1) | 4/0 | rival |
| adojs_20261129_231833 | 1 | DDQN v2 | adojs | lluvia + tailwind | ❌ | 5 | Gholdengo + Staraptor | Basculegion + Pelipper | lluvia (t0), tailwind (t2) | 4/1 | rival |
| adojs_20261129_231833 | 2 | DDQN v2 | adojs | lluvia + tailwind | ❌ | 7 | Gholdengo + Staraptor | Pelipper + Archaludon | lluvia (t0), tailwind (t3) | 4/1 | rival |
| popplioperu98_20261129 | 1 | PPO v3 | popplioperu98 | tailwind + terreno | ✅ | 5 | Gholdengo + Staraptor | Rillaboom + Salamence | campo_hierba (t0), tailwind (t1) | 1/4 | agente |
| popplioperu98_20261129 | 2 | PPO v3 | popplioperu98 | tailwind | ✅ | 8 | Gholdengo + Staraptor | Salamence + Arcanine-Hisui | tailwind (t1) | 3/4 | agente |
| popplioperu98_20261129 | 1 | PPO v3 | popplioperu98 | tailwind | ❌ | 6 | Gholdengo + Staraptor | Salamence + Kingambit | tailwind (t2) | 4/1 | rival |
| popplioperu98_20261129 | 2 | PPO v3 | popplioperu98 | tailwind | ❌ | 5 | Gholdengo + Staraptor | Salamence + Kingambit | tailwind (t1) | 4/1 | rival |
| popplioperu98_20261129 | 1 | PPO v3 | popplioperu98 | tailwind | ✅ | 8 | Raichu + Arcanine-Hisui | Salamence + Raichu | tailwind (t1) | 3/4 | agente |
| popplioperu98_20261129 | 2 | PPO v3 | popplioperu98 | tailwind | ✅ | 4 | Raichu + Arcanine-Hisui | Salamence + Primarina | tailwind (t1) | 1/4 | agente |
| ramlethalvgc_20261129_ | 1 | PPO v3 | RamlethalVGC | doble clima | ❌ | 11 | Arcanine-Hisui + Staraptor | Charizard + Venusaur | sol (t1), lluvia (t5) | 4/1 | agente |
| ramlethalvgc_20261129_ | 2 | PPO v3 | RamlethalVGC | sol | ❌ | 6 | Arcanine-Hisui + Staraptor | Charizard + Venusaur | sol (t1) | 4/0 | rival |
| ramlethalvgc_20261129_ | 1 | DDQN v2 | RamlethalVGC | doble clima | ❌ | 10 | Arcanine-Hisui + Staraptor | Charizard + Venusaur | sol (t1), lluvia (t3) | 4/3 | agente |
| ramlethalvgc_20261129_ | 2 | DDQN v2 | RamlethalVGC | doble clima + tailwind | ❌ | 9 | Arcanine-Hisui + Staraptor | Charizard + Venusaur | sol (t1), lluvia (t3), tailwind (t4) | 4/3 | agente |
| samsmithy_20261127_043 | 1 | PPO v2 | Sam smithy | sol + tailwind | ❌ | 8 | Gholdengo + Staraptor | Whimsicott + Kingambit | sol (t3), tailwind (t3) | 4/1 | rival |
| samsmithy_20261127_043 | 2 | PPO v2 | Sam smithy | sol + tailwind | ❌ | 5 | Staraptor + Primarina | Kingambit + Whimsicott | sol (t2), tailwind (t2) | 4/2 | agente |
| samsmithy_20261129_234 | 1 | PPO v3 | Sam Smithy | sol + tailwind | ❌ | 6 | Staraptor + Primarina | Whimsicott + Kingambit | tailwind (t3), sol (t4) | 4/3 | rival |
| samsmithy_20261129_234 | 2 | PPO v3 | Sam Smithy | tailwind | ❌ | 6 | Staraptor + Primarina | Whimsicott + Kingambit | tailwind (t3) | 4/0 | rival |
| saperoko10_20261130_01 | 1 | PPO v3 | Saperoko10 | tailwind | ❌ | 7 | Arcanine-Hisui + Staraptor | Gholdengo + Staraptor | tailwind (t3) | 4/1 | rival |
| saperoko10_20261130_01 | 2 | PPO v3 | Saperoko10 | tailwind | ❌ | 6 | Arcanine-Hisui + Staraptor | Gholdengo + Staraptor | tailwind (t3) | 4/1 | rival |
| saperoko10_20261130_01 | 1 | DDQN v2 | Saperoko10 | tailwind | ❌ | 7 | Gholdengo + Staraptor | Metagross + Kingambit | tailwind (t7) | 4/1 | rival |
| saperoko10_20261130_01 | 2 | DDQN v2 | Saperoko10 | sol | ❌ | 5 | Gholdengo + Staraptor | Basculegion + Whimsicott | sol (t5) | 4/1 | rival |

### Por agente

| Agente | Partidas | Gana | Acciones | Protect | Protect consecutivo | Setup | Setup mientras cae alguien | Ataques al Protect | Sin efecto / absorbidos | Cambios voluntarios | Fake Out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DDQN v2 | 6 | 0 | 62 | 19 % | 3 | 4 | 1 | 5 | 1 | 5 | 3 |
| PPO v2 | 4 | 0 | 32 | 41 % | 3 | 0 | 0 | 2 | 0 | 0 | 1 |
| PPO v3 | 15 | 5 | 125 | 24 % | 2 | 11 | 3 | 17 | 4 | 0 | 5 |

### Por arquetipo observado del rival

| Arquetipo | Partidas | Gana el agente | Turno medio en que el rival activa su plan | Turnos medios |
|---|---|---|---|---|
| tailwind | 9 | 3 | 2.4 | 6.3 |
| lluvia + tailwind | 4 | 1 | 0.0 | 5.5 |
| sol + tailwind | 3 | 0 | 2.7 | 6.3 |
| lluvia + trick_room | 2 | 0 | 0.5 | 5.0 |
| doble clima | 2 | 0 | 1.0 | 10.5 |
| sol | 2 | 0 | 3.0 | 5.5 |
| lluvia + trick_room + tailwind | 1 | 0 | 1.0 | 8.0 |
| tailwind + terreno | 1 | 1 | 0.0 | 5.0 |
| doble clima + tailwind | 1 | 0 | 1.0 | 9.0 |

### Ritmo: diferencia de caídos (rival − agente) al final de cada turno

| Resultado | Partidas | Turno 1 | Turno 2 | Turno 3 |
|---|---|---|---|---|
| gana el agente | 5 | +0.20 | +1.00 | +0.60 |
| gana el rival | 20 | -0.20 | -0.55 | -0.80 |

### Leads del agente (preview)

- Gholdengo + Staraptor: 14 partidas
- Arcanine-Hisui + Staraptor: 6 partidas
- Primarina + Staraptor: 3 partidas
- Arcanine-Hisui + Raichu: 2 partidas

Traídos por el agente: Arcanine-Hisui 25, Staraptor 23, Gholdengo 20, Rillaboom 14, Primarina 12, Raichu 4.

### Adaptación dentro de la serie (partidas 2–3 frente a la 1)

| Serie | Agente | Rival | ¿Agente cambió leads? | ¿Rival cambió leads? | Resultado P1 → P2(→P3) |
|---|---|---|---|---|---|
| adojs_20261127_042550 | PPO v2 | adojs | no | sí | P → P |
| adojs_20261129_231053 | PPO v3 | adojs | no | sí | G → P → P |
| adojs_20261129_231833 | DDQN v2 | adojs | no | sí | P → P |
| popplioperu98_20261129 | PPO v3 | popplioperu98 | no | sí | G → G |
| popplioperu98_20261129 | PPO v3 | popplioperu98 | no | no | P → P |
| popplioperu98_20261129 | PPO v3 | popplioperu98 | no | sí | G → G |
| ramlethalvgc_20261129_ | PPO v3 | RamlethalVGC | no | no | P → P |
| ramlethalvgc_20261129_ | DDQN v2 | RamlethalVGC | no | no | P → P |
| samsmithy_20261127_043 | PPO v2 | Sam smithy | sí | no | P → P |
| samsmithy_20261129_234 | PPO v3 | Sam Smithy | no | no | P → P |
| saperoko10_20261130_01 | PPO v3 | Saperoko10 | no | no | P → P |
| saperoko10_20261130_01 | DDQN v2 | Saperoko10 | no | sí | P → P |

### Movimientos más usados por el agente

- **DDQN v2:** Protect 12, Flare Blitz 7, Wood Hammer 7, Grassy Glide 5, Close Combat 5, Nasty Plot 4, Head Smash 4, Shadow Ball 3, Make It Rain 3, Fake Out 3, Moonblast 1, Tailwind 1, Brave Bird 1, Extreme Speed 1
- **PPO v2:** Protect 13, Shadow Ball 6, Moonblast 3, Brave Bird 2, Head Smash 2, Make It Rain 2, Grassy Glide 1, Hyper Voice 1, Fake Out 1, Close Combat 1
- **PPO v3:** Protect 30, Close Combat 14, Head Smash 11, Flare Blitz 9, Brave Bird 8, Tailwind 6, Calm Mind 6, Hyper Voice 6, Extreme Speed 6, Grassy Glide 6, Nasty Plot 5, Fake Out 5, Shadow Ball 3, Zap Cannon 3

## Estado (30-11-2026)

Pre-registrado en el protocolo, §4.23.
- **Nivel 4:** implementado (`greedy_joint/level4.py`, rival `greedy_joint_arq4`).
- **Fase 0:** encolada tras la elección por `val`.
- **Fase 2:** preparada (`l4_queue.sh`); se lanza tras revisar la fase 0.
- **Recompensa:** sin cambios en el primer entrenamiento. El término simétrico de vida se decide según D-acts.

