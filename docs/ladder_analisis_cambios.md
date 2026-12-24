# ¿Pierde el agente por no cambiar de Pokémon? Ladder de Reg M-D (24-12-2026)

Análisis **posterior y descriptivo** de §4.58 parte B (§5.61). Sigue a `ladder_analisis_derrotas.md`, que encontró 0,11 cambios
voluntarios por partida en el agente y 0,95 en su rival. Aquí se mira si en esos turnos había un cambio claramente mejor.

## Respuesta

1. **Las oportunidades existen y el agente casi nunca las usa.** Tiene un cambio claramente mejor 1,02 veces por partida (en el 47 % de
   las partidas) y cambia el 2,4 % de esas veces. Sus rivales cambian el 28,9 % y los humanos del conjunto del BC, el 24,4 %.
2. **No hay prueba de que usarlas gane partidas.** Entre los humanos, cambiar en esa situación se asocia a +1,8 puntos de victoria
   [−1,5, +4,7] frente a quedarse, con la ventaja y el turno ajustados. El intervalo incluye 0.
3. **La red ya distingue en parte la situación.** F' da 7,8 % de probabilidad a cambiar cuando hay un cambio claro y 2,6 % cuando no hay
   peligro. K' también sube (2,7 → 12,1 %); I' (4,1 → 7,0 %) y J' (1,8 → 2,5 %) reaccionan menos. Casi nunca llega a ser la jugada elegida.

**Lectura.** El problema es más de hábito aprendido que de falta de entradas. Un bloque «valor de cambiar» daría hecho un cálculo
que la red ya puede hacer en parte, y su beneficio esperado es pequeño: si el +1,8 fuera causal y el agente cambiara tanto como
un humano, serían unos 0,4 puntos de victoria por partida; con el extremo alto del intervalo, cerca de 1.

## Criterio

Por cada Pokémon activo con un cambio legal, con las mismas matrices de daño y velocidad que recibe la red:

| Nombre | Condición |
|---|---|
| En peligro | Un rival activo lo debilitaría este turno con el daño esperado, y él no puede debilitarlo antes |
| Cambio claramente mejor | Está en peligro y un Pokémon de la banca recibe como máximo la mitad de su vida de cada rival activo y le quita al menos un cuarto a uno |
| Criterio amplio | Un Pokémon de la banca recibe al menos 0,4 menos (en vida actual) y pega al menos igual |

Los umbrales de esta tabla se fijaron antes de ver los resultados; la fila del daño de los dos rivales juntos se añadió después.

## Cifras

| Situación (por Pokémon activo y turno) | Agente: por partida | Rival del ladder: por partida | Humanos M-D del BC: por partida |
|---|---|---|---|
| Cualquier turno en que podía cambiar | 7.28 | 8.81 | 9.64 |
| Sin peligro de caer | 4.64 | 5.49 | 4.87 |
| En peligro, sin cambio claro | 1.61 | 2.69 | 4.13 |
| **Cambio claramente mejor** | 1.02 | 0.63 | 0.64 |
| Cambio mejor, criterio amplio | 2.25 | 1.78 | 2.55 |
| Partidas | 445 | 445 | 10358 |
| Partidas con al menos un cambio claro | 47 % | 37 % | 32 % |

| Cambió, % de las veces | Agente | Rival del ladder | Humanos M-D del BC |
|---|---|---|---|
| Cualquier turno en que podía cambiar | 1.5 [1.1, 2.1] | 10.7 [8.0, 13.1] | 12.6 [11.4, 13.5] |
| Sin peligro de caer | 1.2 [0.7, 1.9] | 7.1 [5.6, 8.7] | 8.7 [7.8, 9.5] |
| En peligro, sin cambio claro | 2.0 [1.0, 2.9] | 13.8 [9.2, 18.0] | 15.4 [13.7, 16.7] |
| **Cambio claramente mejor** | 2.4 [1.3, 4.2] | 28.9 [16.6, 40.4] | 24.4 [21.7, 26.5] |
| Cambio mejor, criterio amplio | 2.4 [1.7, 3.8] | 19.8 [12.8, 26.4] | 18.7 [16.6, 20.5] |

| Con un cambio claramente mejor, hizo | Agente | Rival del ladder | Humanos M-D del BC |
|---|---|---|---|
| Cambiar | 2.4 [1.3, 4.2] | 28.9 [16.6, 40.4] | 24.4 [21.7, 26.5] |
| Protect | 13.8 [8.3, 17.9] | 14.3 [9.0, 19.4] | 14.3 [12.9, 15.9] |
| Atacar u otro movimiento | 52.0 [46.9, 57.6] | 41.8 [30.9, 59.7] | 49.0 [47.1, 50.5] |
| No llegó a actuar | 31.8 [27.6, 37.7] | 15.0 [6.5, 24.9] | 12.3 [10.9, 13.9] |

| El activo cayó ese turno, % | Agente | Rival del ladder |
|---|---|---|
| En peligro con cambio claro, y se quedó | 41.1 [36.9, 48.1] | 37.2 [25.8, 48.6] |
| Lo mismo, sin contar Protect | 47.9 [44.8, 53.6] | 46.5 [32.0, 63.8] |
| En peligro sin cambio claro, y se quedó | 45.6 [42.9, 48.1] | 36.6 [33.2, 40.4] |
| Sin peligro de uno solo, pero sí de los dos juntos, y se quedó | 22.6 [19.5, 26.4] | 12.0 [8.7, 15.7] |
| Sin ningún peligro, y se quedó | 17.4 [15.0, 20.3] | 7.0 [5.1, 9.9] |
| Con cambio claro, y cambió (cae el que entra) | 9.1 [0.0, 33.3] | 1.2 [0.0, 6.2] |
| Caídas por partida en ese caso de los dos juntos | 0.26 | 0.23 |
| Caídas por partida con cambio claro ignorado | 0.41 | 0.17 |

| Ganar tras cambiar frente a quedarse, puntos ajustados por ventaja | Agente | Rival del ladder | Humanos M-D del BC |
|---|---|---|---|
| En peligro, sin cambio claro | +4.6 [-15.4, +18.4] | +6.2 [+0.4, +11.5] | -1.5 [-3.6, +0.8] |
| **Cambio claramente mejor** | -0.9 [-28.9, +25.4] | -13.6 [-25.3, +6.7] | +1.8 [-1.5, +4.7] |
| Cambio mejor, criterio amplio | -5.0 [-19.3, +9.7] | +0.5 [-4.9, +8.6] | -0.0 [-2.4, +2.7] |

Sin los 3 rivales más repetidos (264 partidas), con cambio claro cambió: agente 3.4 [1.6, 5.4], rival 21.6 [15.2, 30.2].

Las cifras por partida cuentan un solo lado. Los intervalos remuestrean jugadores rivales (o jugadores humanos).

Con la observación de la red del agente (§4.56, forma Mega en vivo) el resultado es el mismo: 1,22 cambios claros por partida, el
agente cambia el 2,0 % y su rival el 30,6 %. Con esa observación, la probabilidad de cada red:

| Probabilidad de cambiar que da la red, % | F' | I' | J' | K' |
|---|---|---|---|---|
| Cualquier turno en que podía cambiar | 3.5 | 4.4 | 2.1 | 4.7 |
| Sin peligro de caer | 2.6 | 4.1 | 1.8 | 2.7 |
| En peligro, sin cambio claro | 2.8 | 3.1 | 2.5 | 6.1 |
| **Cambio claramente mejor** | 7.8 | 7.0 | 2.5 | 12.1 |
| Cambio mejor, criterio amplio | 6.0 | 6.8 | 3.8 | 11.2 |

## Limitaciones

- **La hoja del rival está reconstruida.** Las repeticiones guardadas no traen la hoja abierta. Se usó lo que mostró en toda la serie
  (43 % de los movimientos) y el resto se completó con el set público más parecido. Desde el lado del agente el peligro puede
  quedar mal medido; eso ayuda a explicar que caiga «sin peligro» más que su rival (17,4 frente a 7,0 %).
- El conjunto humano sí tiene la hoja completa y da la misma tasa de cambio que los rivales del ladder.
- La comparación de victorias es observacional: quien cambia puede estar en una situación peor que no se ve en la vida ni en el turno.
- El criterio mira un turno. No ve Protect, la lectura del rival, a quién apuntará ni la condición de victoria.
- Los cambios claros del agente que sí usó son muy pocos (unos 11), así que su efecto no se puede estimar.

**Código:** `showdown/human_bc/switch_value.py`, `scripts/online/ladder_switches.py`, `scripts/online/ladder_switches_report.py`,
`tests/test_ladder_switches.py`.
