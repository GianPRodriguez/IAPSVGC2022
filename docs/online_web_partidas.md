# Partidas de la web de retos BO3 contra personas

Las series se juegan en la web pública (`scripts/online/bo3_web.py`, EC2 del Learner Lab,
https://teamofabrexuxa.duckdns.org) con la cuenta `teamofabrexuxa`. Los datos crudos (un JSON por serie y los
replays HTML) están en `logs/online_web/` y se traen con `scripts/online/aws/collect_battles.sh`. La tabla
generada es `logs/online_web/resumen.md`.

Con pocas series no hay conclusión estadística (protocolo de evaluación: la conclusión de un agente sale de la
evaluación contra el set `eval`). Sirven como diagnóstico cualitativo, para ver qué se hace mal contra personas
y contra arquetipos que no aparecen en el entrenamiento.

Equipo del agente (fijo, `showdown/rl/data/ddqn_team.txt`): Raichu-Mega-Y (Lightning Rod), Rillaboom,
Gholdengo, Arcanine-Hisui (Focus Sash), Staraptor-Mega y Primarina.

## Versiones de los agentes

La web ofrece solo la última versión de cada familia, según `scripts/online/web_agents.json`:

| Desde | PPO | DDQN | Máscara del Protect consecutivo |
|---|---|---|---|
| 2026-11-26 | PPO v2 s1 | DDQN v1 s0 | no |
| 2026-11-29 | **PPO v3** (brazo L3, protocolo §5.19) | **DDQN v2** (brazo L3) | sí, desde el checkpoint |

PPO v3 / DDQN v2 se entrenaron contra greedy_joint nivel 3. Son la respuesta a las derrotas contra Trick Room y
clima registradas abajo.

**Semilla:** provisional s0 en las dos familias, la mejor en la validación interna del entrenamiento (93,5 % y
72,5 %). Se reemplaza por la elegida con `policy_diag` sobre `val` (`l3_val_select.md`).

**Despliegue:** los checkpoints están en git, así que no hace falta scp, salvo el preview v2.1b de
`logs/online_ddqn/`. Se actualiza con push y `setup_ec2.sh` en la EC2. En la columna "Agente" del registro se
anota la versión.

**Validación local (2026-11-29, antes de encender la EC2):**
- Tests de la web: 18 pasan. `--check` pasa.
- La página ofrece solo "PPO v3" y "DDQN v2".
- Hubo una serie técnica por agente contra un jugador aleatorio en Showdown oficial. PPO v3 se probó con el bot
  retando y DDQN v2 en modo `--inbound-only`, el de la EC2. Las dos terminaron 2–0, con 0 excepciones y 0
  fallbacks.

## Registro

| Fecha (UTC) | Rival | Agente | Resultado | Nota |
|---|---|---|---|---|
| 2026-11-27 04:17 | Deep1ODDQN | PPO v2 | 2–0 | **Prueba técnica**: jugador aleatorio de poke-env, no una persona |
| 2026-11-27 04:25 | adojs | PPO v2 | 0–2 | Primera serie real (ver análisis) |
| 2026-11-27 04:36 | Sam smithy | PPO v2 | 0–2 | Sol + Tailwind (ver análisis) |
| 2026-11-29 22:20 | Deep1ODDQN | PPO v3 s0 | 2–0 | **Prueba técnica local** (aleatorio; el bot reta) |
| 2026-11-29 22:22 | Deep1ODDQN | DDQN v2 s0 | 2–0 | **Prueba técnica local** (aleatorio; modo `--inbound-only`) |
| 2026-11-29 22:44 | cuenta del autor | PPO v3 | 2–0 | Prueba de un autor (tailwind) |
| 2026-11-29 22:50 | cuenta del autor | PPO v3 | 0–2 | Prueba de un autor (tailwind) |
| 2026-11-29 22:54 | cuenta del autor | PPO v3 | 2–0 | Prueba de un autor (tailwind) |
| 2026-11-29 23:10 | persona 1 | PPO v3 | 1–2 | Lluvia + tailwind / trick room |
| 2026-11-29 23:14 | persona 3 | PPO v3 | 0–2 | Doble clima; sol |
| 2026-11-29 23:18 | persona 1 | DDQN v2 | 0–2 | Lluvia + tailwind |
| 2026-11-29 23:21 | persona 3 | DDQN v2 | 0–2 | Doble clima |
| 2026-11-29 23:46 | persona 2 | PPO v3 | 0–2 | Sol + tailwind |
| 2026-11-30 01:21 | persona 4 | PPO v3 | 0–2 | Tailwind |
| 2026-11-30 01:27 | persona 4 | DDQN v2 | 0–2 | Tailwind; sol |

*(Las 10 últimas filas se agregaron el 27-12-2026: el registro se había quedado en las dos primeras series y el paper heredó
el error. Persona 1 y persona 2 son los rivales de las dos primeras series reales.)*

### Conteo antes de la Conclusión 2.0 (27-12-2026)

| Grupo | Series G–P | Partidas G–P |
|---|---|---|
| PPO v2 y v3 contra 4 cuentas ajenas | 0–6 | 1–12 |
| DDQN v2 contra 3 de esas cuentas | 0–3 | 0–6 |
| PPO v3 contra la cuenta del autor | 2–1 | 4–2 |
| **Total de la web** | **2–10** | **5–20** |

- Son 12 series, 25 partidas y 5 cuentas, todas en Reg M-C. No cuentan las 3 series técnicas contra el jugador aleatorio.
- Contra las cuentas ajenas, el rival activó clima o trick room en 15 de 19 partidas; el agente ganó 1.
- Aparte, fuera de la web, F jugó 2 series en M-D contra la cuenta del autor el 16-12 (2–1 y 1–2).

## 2026-12-16: F del corte en Reg M-D, retado desde el laptop (2–1)

Serie de prueba pedida por el usuario contra su propia cuenta, fuera de la web. Script
`scripts/online/corte_online_bo3.py` (cuenta `PS_USERNAME`, laptop, CPU), con la misma configuración que F tiene en la
Conclusión 2.0: vista previa pv2 + combate s2 (§5.50), acción más probable, memoria de serie en vivo, Reg M-D BO3 con
hojas de equipo abiertas. Equipo del bot: el de trick room del pool del corte. Los checkpoints, el equipo y las
repeticiones quedan fuera del repositorio (`~/iapsvgc_online/corte/`).

| Partida | Ganador | Turnos |
|---|---|---|
| 1 | rival | 9 |
| 2 | bot | 4 |
| 3 | bot | 4 |

20 decisiones, 0 excepciones, 0 jugadas por defecto; la memoria de serie anotó las 3 partidas sin errores. Equipo
rival: Raichu (Raichunite Y, Lightning Rod), Rillaboom, Gholdengo, Arcanine-Hisui, Salamence y Primarina.

### Hallazgo: un Pokémon con su megapiedra se ve con la habilidad de la Mega antes de megaevolucionar

En el turno 1 el Raichu-Mega-Y del bot usó Zap Cannon contra el Raichu rival, que tenía Lightning Rod (el ataque fue
atraído y lo frenó Protect). La red tiene rasgos para esto: daño 0 contra una inmunidad por habilidad y la marca de
«movimiento atraído» (`observation._redirected`). Se reconstruyó el turno 1 desde el registro de la conexión:

| Dónde | Habilidad del Raichu rival |
|---|---|
| poke-env, después de leer la hoja de equipo (`showteam`) | `lightningrod` |
| Perfil de la observación (`team_preview_obs._profile_cached`) | **`noguard`** (la de Raichu-Mega-Y) |

**Causa.** El perfil toma la forma Mega (stats, tipos y habilidad) apenas el Pokémon lleva su piedra
(`eff_ability = habilidad de la Mega si mega_species_id(...)`). En la vista previa era una simplificación declarada; en
el combate es un error mientras el Pokémon no megaevolucionó, y para siempre si nunca lo hace (en Reg M-D solo uno por
equipo puede). `obs_calc.calc_species_name` hace lo mismo para la calculadora de daño. Con eso, contra un Raichu con
su piedra la marca de «atraído» y la inmunidad eléctrica quedan apagadas.

**Alcance.** Toca la observación de todos los agentes con red (E, F, I, J, K) en entrenamiento, evaluación, corte y
Conclusión, y a los dos lados (el Raichu propio del bot también se ve como No Guard antes de megaevolucionar). Es
sistemático, así que no sesga la comparación entre agentes, pero es un error de información. No se corrige antes del
corte: cambiar la observación obliga a reentrenar y el código del corte está congelado.

**Para después del corte (plan de mejoramiento, sin evaluar).** En el combate, usar la forma base hasta ver
`-mega`/`detailschange`, con un rasgo aparte de «puede megaevolucionar a X», y la calculadora con la forma actual.
Reentrenar y medir con una regla pre-registrada.

**Implementado el 16-12-2026, apagado por defecto** (`obs_mega_live`, rl_env_spec v1.52, decisión del usuario: «versión en
paralelo»). El perfil y la calculadora usan la forma actual. Un bloque aparte (`showdown/rl/mega_obs.py`, 882 entradas)
describe la Mega que todavía puede aparecer: habilidad, tipos y stats, y el daño y la velocidad contra las dos formas.
Hace falta porque la megaevolución ocurre antes de los ataques del mismo turno. El reentrenamiento y su regla son el
borrador §4.56 del protocolo; la cola `scripts/server/mega_fix_queue.sh` está preparada, sin lanzar.

## 2026-12-16: segunda serie del F del corte, mismo rival y mismo equipo del bot (1–2)

Misma configuración que la serie anterior (equipo de trick room del bot, vista previa pv2 + combate s2, acción más
probable, memoria de serie). El rival cambió de equipo: Salamence (Salamencite), Rillaboom, Sneasler, Arcanine-Hisui,
Kingambit y Basculegion, todos atacantes físicos salvo Basculegion.

| Partida | Ganador | Turnos |
|---|---|---|
| 1 | bot | 7 |
| 2 | rival | 5 |
| 3 | rival | 5 |

El bot trajo los mismos 4 en las 3 partidas (Primarina, Rillaboom, Farigiraf y Camerupt; Primarina + Rillaboom
delante). Incineroar y Raichu se quedaron fuera.

### Qué decidió la serie

| # | Jugada del bot | Partidas | Efecto |
|---|---|---|---|
| 1 | Rillaboom usa **Grassy Glide contra Arcanine-Hisui** (resistido, ~43 %) y Flare Blitz lo deja KO | 1 (turno 2), 2 y 3 (turno 1) | Pierde a Rillaboom gratis cada vez. En las partidas 2 y 3 tenía Fake Out contra Arcanine, y Hyper Voice de Primarina lo remataba igual |
| 2 | La vista previa no cambia entre partidas y deja fuera a Incineroar | 1–3 | Contra un equipo físico, Intimidate y Fake Out de Incineroar eran lo que faltaba |
| 3 | Farigiraf intenta Trick Room el turno en que Dire Claw + Kowtow Cleave lo dejan KO (TR va último) | 2 | Sin TR en toda la partida; el Protect de Primarina ese turno se pierde |
| 4 | Camerupt usa Protect contra Salamence-Mega, que es más rápido y deja KO de un golpe | 2 (turno 4), 3 (turno 3) | Turnos regalados; en la 3 además Primarina se queda frente a Sneasler (veneno contra hada) |

El rival no tuvo suerte a favor: el único golpe crítico fue del bot (Heat Wave en la partida 2). Lo que sí funcionó:
Camerupt-Mega con Heat Wave (doble KO en la 2, KO a Kingambit en la 3).

### ¿Falta de información o de política? Turno 1 de la partida 2, reconstruido

Se reconstruyó el estado desde el registro de la conexión (sin la memoria de la partida 1, que no se guarda) y se leyó
la observación con la calculadora real, como en partida:

| Rasgo de la observación | Valor | Realidad |
|---|---|---|
| Hyper Voice de Primarina contra Arcanine-Hisui | 150 % esperado (KO) | KO |
| Flare Blitz de Arcanine contra Rillaboom | 93 % esperado, 107 % en el máximo (KO posible) | KO |

La información estaba. La política de Rillaboom en ese estado está **indecisa**: Fake Out a Kingambit 32 %, Wood Hammer
a Arcanine 13 %, Fake Out a Arcanine 13 %, Grassy Glide a Arcanine 11 %, Grassy Glide a Kingambit 11 %. Con la
acción más probable, esa indecisión se vuelve una jugada fija; en la partida real, con la memoria de la partida 1, la
más probable fue Grassy Glide a Arcanine. El error 1 es de la **política aprendida** (entrenamiento), no de la
observación ni del error de la Mega. El Salamence rival se veía con Aerilate antes de megaevolucionar (el error de la
Mega), pero megaevolucionó en su primer turno y no cambió el resultado.

Ideas para el plan de mejoramiento de F (sin evaluar): rivales de entrenamiento que castiguen más; muestreo suave en
lugar de la acción más probable; revalidar la memoria de serie en Reg M-D (se confirmó solo en M-C, §5.23). La vista
previa condicionada a la serie no es candidata: se refutó en §5.15 y §5.16.

## 2026-11-27: PPO v2 contra adojs (0–2)

**Rival:** lluvia con Trick Room: Pelipper (Drizzle, Focus Sash), Basculegion (Swift Swim, Wave Crash,
Last Respects, Flip Turn), Farigiraf (Armor Tail, Trick Room, Psychic), Archaludon (Stamina, Electro Shot) y
Golisopod/Sneasler (no salieron). Ganó las dos partidas sin perder ningún Pokémon en la primera.

**Datos técnicos:** 25 decisiones, 0 excepciones, 0 órdenes de respaldo. El bot aceptó en 28 s y la serie
duró 5,3 min. El fallo es de juego, no de infraestructura.

**Hojas abiertas (corrección del 27-11-2026):** la serie se jugó **con hojas abiertas**, según la constancia que
envió el rival. El primer diagnóstico decía "cerradas" porque los replays no tenían `|showteam|`, pero poke-env
procesa esas líneas sin pasarlas a `parse_message` y nunca las escribe en el replay guardado. Desde ese día
`bo3_web.py` las añade al replay y marca `hojas_abiertas` en el JSON de cada partida.

### Partida 1 (4 turnos, 0–4 en Pokémon)

Preview: Gholdengo + Staraptor delante, Rillaboom + Arcanine detrás.

1. Staraptor megaevoluciona y usa **Protect**. Gholdengo no protege y cae de un golpe antes de moverse:
   Helping Hand + Wave Crash de Basculegion, que con Swift Swim es más rápido que Gholdengo (aun con el
   −1 de Intimidate).
2. Rillaboom elige Grassy Glide contra **Basculegion** (68 %), pero el rival **cambia a Farigiraf** en ese
   hueco y su Armor Tail bloquea la prioridad. Fue una buena lectura del humano, no un error de información:
   al decidir, Farigiraf no estaba en el campo.
   Pelipper le hace KO con Hurricane, que en lluvia no falla. Staraptor usa Brave Bird contra Farigiraf
   (53 %, que se cura con la Sitrus Berry).
3. Arcanine rompe el Focus Sash de Pelipper con Head Smash y Staraptor repite Brave Bird contra Farigiraf.
   Pelipper le hace KO a Staraptor con Hurricane y Farigiraf activa Trick Room.
4. Arcanine cae con Psychic + Weather Ball.

### Partida 2 (8 turnos, 0–4 en Pokémon)

Preview: Gholdengo + Staraptor delante otra vez, Arcanine + Primarina detrás.

1. Otra vez Mega Staraptor + **Protect**. Flip Turn de Basculegion mete a Archaludon, Gholdengo usa
   Shadow Ball contra él y Farigiraf activa **Trick Room** sin oposición.
2. Con Trick Room, Staraptor cae ante Psychic + Dragon Pulse antes de moverse.
3. Doble Protect (Gholdengo y Arcanine). Farigiraf pone lluvia y el Electro Shot de Archaludon choca con
   Protect.
4. Arcanine cae sin haber atacado en toda la partida. Gholdengo le hace KO a Archaludon.
5. Primarina protege (bien leído: Psychic iba a por ella). Pelipper pone Tailwind.
6. Termina Trick Room. Weather Ball le hace KO a Gholdengo y Hyper Voice de Primarina le hace KO a Pelipper.
7. Primarina protege frente a Last Respects (200 de potencia con 3 caídos): bien.
8. Primarina **vuelve a usar Protect**, falla (Protect consecutivo) y cae con Last Respects.

### Patrones

1. **Preview: Raichu se queda fuera las dos veces.** Raichu-Mega-Y con Lightning Rod absorbe Electro Shot y
   Zap Cannon castiga a Pelipper, Basculegion y Golisopod. Contra lluvia era la pieza clave. El preview juega
   con sorteo T = 1 contra personas y las dos veces salió la misma formación sin Raichu.
2. **Mega Staraptor + Protect en el turno 1, las dos veces.** Megaevolucionar protegido es habitual, pero aquí
   regala el turno: el compañero queda solo frente a la amenaza (partida 1) o el rival activa Trick Room
   libremente (partida 2). Tailwind no se usó nunca.
3. **No se reconoce la velocidad bajo lluvia y Trick Room.** Gholdengo no protege frente a Basculegion con
   Swift Swim y Helping Hand. Bajo Trick Room, Staraptor y Arcanine caen sin moverse. *Corrección (27-11-2026):*
   la observación **sí** tiene el orden de velocidad efectivo (matrices de velocidad con Tailwind, Swift Swim,
   Chlorophyll y similares, e inversión por Trick Room; `observation.effective_speed` / `speed_relation`) y marca
   los movimientos rivales de Trick Room y Tailwind. La información estaba; falla la respuesta de la política.
4. ~~Habilidades del rival que bloquean~~ (retirado): el Grassy Glide contra Armor Tail fue un cambio del rival,
   y con hojas abiertas la habilidad se conoce (la observación marca la prioridad bloqueada por Armor Tail).
5. **Protect consecutivo** (partida 2, turno 8): es legal en Showdown, pero falla casi siempre. Con el combate
   muestreado a T = 0,5 puede ser el sorteo. Las máscaras no lo penalizan.
6. **Arquetipo fuera de la distribución de entrenamiento.** Lluvia + Trick Room + Last Respects no es el estilo
   de los heurísticos ni del pool. Es el mismo diagnóstico que el 0–2 de PPO v1 contra una persona
   (memorizacion_equipos §16).

## 2026-11-27: PPO v2 contra Sam smithy (0–2)

**Rival:** sol con Tailwind: Whimsicott (Prankster, Tailwind, Moonblast, Focus Sash), Kingambit (Defiant, Sucker
Punch, Kowtow Cleave), Charizard-Mega-Y (Drought, Heat Wave, Weather Ball) y Garchomp (Rough Skin, Earthquake,
Dragon Claw, Sitrus Berry). Floette-Eternal y Basculegion no salieron. Abrió con Whimsicott + Kingambit en las
dos partidas.

**Datos técnicos:** 42 decisiones, 0 excepciones, 0 órdenes de respaldo. Tardó 273 s en retar al bot y la serie
duró 6,2 min. No consta si hubo hojas abiertas: la serie es anterior al registro de `|showteam|`.

### Partida 1 (8 turnos, 2–4 en Pokémon)

Preview: Gholdengo + Staraptor delante, Rillaboom + Arcanine detrás.

1. **Intimidate de Staraptor contra Kingambit con Defiant**: Kingambit queda con +1 neto. Gholdengo usa
   Protect y Staraptor (Mega) cae ante Sucker Punch + Moonblast antes de moverse.
2. Rillaboom usa Fake Out contra Charizard (bien) y Gholdengo Make It Rain (Whimsicott protege).
3. Charizard-Mega-Y pone sol y Heat Wave le hace KO a Rillaboom. Make It Rain rompe el Focus Sash de
   Whimsicott (1 %).
4. Arcanine usa **Head Smash contra Garchomp**, que resiste Roca (64 %) y recibe Rough Skin, con lo que Arcanine
   pierde el Focus Sash. Gholdengo usa Shadow Ball contra Whimsicott, que protege. Extreme Speed contra
   Whimsicott (12 %) no se podía usar ese turno por el Protect, pero en el turno 5 sí.
5. Earthquake de Garchomp: KO a Arcanine (Fuego/Roca, débil ×4) y a su propio Whimsicott.
6–8. Gholdengo, solo contra Garchomp + Kingambit: **Protect tres turnos seguidos**. El primero tiene sentido
   (agota el último turno de Tailwind), el segundo sale por suerte (1/3) y el tercero falla. Cae con
   Kowtow Cleave.

### Partida 2 (5 turnos, 2–4 en Pokémon)

Preview: Staraptor + Primarina delante, Arcanine + Gholdengo detrás.

1. El mejor turno de la serie: **Close Combat de Staraptor le hace KO a Kingambit** (Defiant le había subido el
   ataque, pero Close Combat es ×4) y Moonblast de Primarina (crítico) deja a Whimsicott al 1 %.
2. Heat Wave en sol le hace KO a Staraptor (2/185). Whimsicott pone Tailwind y Primarina lo remata.
3. Earthquake: **KO a Arcanine** (×4) sin que actúe, por ir más lento bajo Tailwind. Moonblast deja a
   Garchomp al 18 %, que se cura con la Sitrus Berry.
4. Doble Protect (Gholdengo, recién entrado, y Primarina): agota un turno de Tailwind, pero no progresa.
5. Weather Ball en sol le hace KO a Gholdengo y Earthquake a Primarina.

## Patrones en las 4 partidas contra personas (2 series, 0–4)

| Partida | Trae | Abre |
|---|---|---|
| adojs 1 | Gholdengo, Staraptor, Rillaboom, Arcanine | Gholdengo + Staraptor |
| adojs 2 | Gholdengo, Staraptor, Primarina, Arcanine | Gholdengo + Staraptor |
| Sam smithy 1 | Gholdengo, Staraptor, Rillaboom, Arcanine | Gholdengo + Staraptor |
| Sam smithy 2 | Gholdengo, Staraptor, Primarina, Arcanine | Staraptor + Primarina |

1. **El preview casi no depende del rival.** Raichu no entró en ninguna de las 4 partidas, y Gholdengo,
   Staraptor y Arcanine-Hisui entraron en las 4. Las 4 elecciones son casi iguales aun con sorteo T = 1,
   contra lluvia y contra sol con Garchomp. Arcanine-Hisui (débil ×4 a Agua y Tierra) murió pronto en las 4:
   dos veces por Earthquake, una por Weather Ball en lluvia y otra por Psychic + Weather Ball. **Es el hallazgo
   más fuerte:** conviene medir la distribución del preview v2.1b (¿está casi colapsada?, ¿cambia con el equipo
   rival?) antes de pensar en memoria entre partidas.
2. **Protect consecutivo, de nuevo:** Gholdengo tres seguidos (`protect_counter` ya está en la observación). Con
   dos casos en dos series pasa de anécdota a patrón. Se arregla en la máscara.
3. **El control de velocidad del rival decide las dos series** (Trick Room y Tailwind) y el agente no responde:
   Staraptor no ha usado Tailwind en ninguna de las 4 partidas.
4. **Interacciones de habilidades rivales:** Intimidate contra Defiant (Kingambit) en las dos partidas contra Sam
   smithy. Con hojas abiertas el agente conocía Defiant.
5. **Elección de objetivos:** Head Smash contra un Garchomp que resiste Roca y tiene Rough Skin, con lo que
   Arcanine pierde su Focus Sash.

### Memoria entre partidas del Bo3 (idea del usuario, 27-11-2026)

Las dos partidas son contra el mismo equipo, y el agente empezó la segunda igual que la primera (misma
formación, Mega Staraptor + Protect). Con hojas abiertas, lo que la partida 1 aporta de verdad es **qué 4 trajo
el rival, quién abrió y cómo jugó** (aquí: lluvia con Basculegion delante y luego Trick Room). Lo que no aporta
mucho son los SP: el oráculo de SP exactos solo da unos +1 punto a los agentes greedy (sp-information, 14-11-2026),
y el motor de inferencia actual no acota nada dentro de una partida. Prioridad propuesta: preview condicionado
a lo que el rival trajo en la partida 1, luego patrones de juego (probabilísticos, porque el humano también se
adapta: adojs cambió el compañero de apertura). Pendiente de pre-registro.

**Seguimiento (27-11-2026):** el usuario decidió llevar estas ideas a PPO v3 y DDQN v2 (los dos con los mismos
cambios): máscara del Protect consecutivo, memoria de serie BO3, entrenamiento en series y preview condicionado
como prueba aparte. Pre-registro y medición del preview (M1) en `protocolo_evaluacion.md` §4.16. Lo que se pudo
comprobar con los replays: con `protect_counter` en 1 y 2 en la observación, Gholdengo volvió a usar Protect, así
que no faltaba información, sino que la política no aprendió a evitarlo.

### Ideas que salen de aquí (sin evaluar)

- Penalizar o enmascarar el Protect consecutivo cuando la probabilidad de éxito es ≤ 1/3.
- ~~Añadir a la observación el orden de velocidad efectivo~~ (retirada: ya está en la observación).
- ~~Incluir arquetipos de lluvia y Trick Room en el pool~~: ya están entre los equipos (`train`: Trick Room 24 %,
  Tailwind 68 %, lluvia 17 %, sol 12 %, Defiant/Competitive 38 %). Lo que falta medir es si los rivales
  heurísticos *ejecutan* esos planes.
- Medir la distribución del preview v2.1b contra estos equipos: entropía, frecuencia de cada Pokémon y si la
  elección cambia con el rival (Raichu 0/4, Arcanine 4/4).
