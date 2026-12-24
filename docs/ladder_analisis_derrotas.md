# Por qué pierden F', I', J' y K' en el ladder de Reg M-D (24-12-2026)

Análisis **posterior y descriptivo** de §4.58 parte B (resultados en §5.61). Compara lo que hacen el agente y su rival en las
mismas 446 partidas, leídas de las repeticiones locales (2 sin final quedan fuera). Informe:
`scripts/online/ladder_losses.py`. Solo cifras agregadas.

## Hallazgos

| # | Hallazgo | Agente | Rival |
|---|---|---|---|
| 1 | **Casi nunca cambia de Pokémon por decisión propia** (cambios por partida) | 0,11 | 0,95 |
| 2 | Ataca más veces a un Protect (% de sus movimientos) | 16,4 | 10,1 |
| 3 | Golpea menos con ventaja de tipo (golpes supereficaces por partida) | 1,63 | 2,46 |
| 4 | Golpea a rivales inmunes (por partida) | 0,23 | 0,06 |
| 5 | Pierde más turnos sin actuar, sobre todo por retroceso (por partida) | 0,53 | 0,28 |
| 6 | Con el equipo de Trick Room, lo usa muy poco (usos por partida) | 0,15 | — |

- La diferencia se ve en los cuatro agentes (cambios: F' 0,05; I' 0,12; J' 0,15; K' 0,12) y se mantiene sin los 3 rivales más
  repetidos (0,12 frente a 0,95).
- El agente ya va por detrás en vida al empezar el turno 2 (−0,12 Pokémon) y la distancia crece. Con el primer KO a favor gana el
  44 % de las partidas; con el primer KO en contra, el 20 %.
- No todo es peor: pone Tailwind más veces que el rival (0,42 frente a 0,26) y usa Protect en la misma proporción.
- El hallazgo 1 no es nuevo: las primeras partidas de la web ya mostraban 0 cambios voluntarios
  (`analisis_web_y_plan_rl_v4.md`). Sigue sin resolverse.

## Lectura

No cambiar encaja con los hallazgos 3 a 5: el agente se queda en emparejamientos malos, mientras el rival los corrige. Es una
**hipótesis**, no una causa demostrada: quien va ganando también tiene más ocasiones de golpear con ventaja.

Subir el peso del BC no ataca esto por sí solo: cambia al rival de entrenamiento, no el incentivo a cambiar.

**Continuación:** `ladder_analisis_cambios.md` mide si en esos turnos había un cambio claramente mejor.

## Cifras completas

| Por partida | Agente | Rival | Diferencia [IC 95 %] |
|---|---|---|---|
| Daño hecho por partida (en Pokémon enteros) | 2.82 | 3.52 | -0.70 [-0.85, -0.55] |
| Daño hecho en el turno 1 | 0.63 | 0.75 | -0.12 [-0.19, -0.05] |
| Pokémon propios caídos | 3.36 | 2.15 | +1.20 [+1.00, +1.40] |
| Protect, % de los movimientos | 14.03 | 13.89 | +0.14 [-1.78, +2.07] |
| Protect repetido en turnos seguidos | 0.06 | 0.05 | +0.01 [-0.04, +0.06] |
| Ataques que chocan con Protect, % de los movimientos | 16.35 | 10.10 | +6.25 [+4.29, +8.29] |
| Golpes a un rival inmune | 0.23 | 0.06 | +0.17 [+0.11, +0.23] |
| Movimientos que fallan por regla | 0.13 | 0.13 | +0.00 [-0.06, +0.06] |
| Fallos de puntería | 0.20 | 0.13 | +0.07 [+0.01, +0.13] |
| Golpes críticos hechos | 0.24 | 0.30 | -0.06 [-0.13, +0.01] |
| Golpes resistidos | 1.53 | 1.13 | +0.40 [+0.21, +0.59] |
| Golpes supereficaces | 1.63 | 2.46 | -0.83 [-1.02, -0.63] |
| Daño por golpe | 0.46 | 0.51 | -0.05 [-0.07, -0.03] |
| Cambios voluntarios | 0.11 | 0.95 | -0.83 [-0.93, -0.74] |
| Fake Out usados | 0.38 | 0.52 | -0.14 [-0.24, -0.04] |
| Turnos perdidos por retroceso | 0.45 | 0.19 | +0.26 [+0.18, +0.35] |
| Turnos sin actuar (total) | 0.53 | 0.28 | +0.25 [+0.15, +0.36] |
| Tailwind puestos | 0.42 | 0.26 | +0.17 [+0.10, +0.24] |
| Turnos con Tailwind propio | 1.01 | 0.66 | +0.35 [+0.18, +0.53] |
| Trick Room usados | 0.03 | 0.08 | -0.05 [-0.09, -0.02] |
| Turnos con Trick Room propio | 0.11 | 0.27 | -0.16 [-0.28, -0.04] |

| Situación | Partidas ganadas |
|---|---|
| Todas | 128/446 = 29 % |
| El primer KO es del agente | 71/162 = 44 % |
| El primer KO es del rival | 56/283 = 20 % |
| Ventaja de vida al empezar el turno 2 (agente − rival, en Pokémon): media -0.12; va por delante 37 % | por delante 60/166 = 36 %; por detrás 49/221 = 22 % |
| Ventaja de vida al empezar el turno 3 (agente − rival, en Pokémon): media -0.20; va por delante 38 % | por delante 84/169 = 50 %; por detrás 28/248 = 11 % |
| Ventaja de vida al empezar el turno 4 (agente − rival, en Pokémon): media -0.26; va por delante 38 % | por delante 79/161 = 49 %; por detrás 26/242 = 11 % |
| El rival puso Tailwind y el agente no | 10/55 = 18 % |
| El agente puso Tailwind y el rival no | 34/111 = 31 % |
| Los dos pusieron Tailwind | 8/43 = 19 % |
| El agente usó Trick Room | 1/14 = 7 % |
| El rival usó Trick Room | 10/30 = 33 % |
| El rival se rindió | 27/27 = 100 % |

**Sin los 3 rivales más repetidos** (264 partidas; ganadas 83/264 = 31 %):

| Por partida | Agente | Rival |
|---|---|---|
| Daño hecho por partida (en Pokémon enteros) | 2.87 | 3.43 |
| Cambios voluntarios | 0.12 | 0.95 |
| Ataques que chocan con Protect, % de los movimientos | 16.91 | 8.79 |
| Golpes a un rival inmune | 0.20 | 0.03 |
| Golpes supereficaces | 1.75 | 2.32 |
| Golpes resistidos | 1.42 | 1.19 |
| Turnos sin actuar (total) | 0.48 | 0.23 |

- Mega: el agente la usa en el 94 % de las partidas y el rival en el 86 %; en el turno 1, 77 % y 46 %.

| Agente | Partidas ganadas | Primer KO del agente | Daño − daño recibido | Protect % |
|---|---|---|---|---|
| F' | 40/114 = 35 % | 32 % | -0.43 | 11.6 |
| I' | 28/113 = 25 % | 36 % | -0.91 | 17.7 |
| J' | 27/107 = 25 % | 39 % | -0.92 | 11.2 |
| K' | 33/112 = 29 % | 38 % | -0.57 | 15.4 |
