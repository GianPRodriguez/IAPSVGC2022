# Examen del ladder y diagnóstico del inicio de la partida (27-12-2026)

Análisis **posterior y descriptivo** de §4.58 parte B (§5.61): 445 partidas y 188 series de F', I', J' y K' en Reg M-D. Solo agregados.
Sigue a `ladder_analisis_derrotas.md` y `ladder_analisis_cambios.md`. No cambia veredictos ni las colas en curso.

## Respuesta

1. **Los agentes son predecibles.** Después de perder repiten la misma pareja inicial el 98 % de las veces; sus rivales, el 38 %.
2. **La vista previa de F está muy concentrada.** De 90 formaciones usa en la práctica entre 2 y 3 por rival, y no recibe lo que pasó en la serie.
3. **El equipo de Trick Room juega sin su plan.** Lleva al Pokémon que pone Trick Room en 22 de 102 partidas y abre con él en 2. Llevarlo
   no se asoció a ganar más (27 % frente a 24 %): falta el plan en la vista previa y tampoco se ve que el combate lo aproveche.
4. **El inicio importa mucho, pero no toda la desventaja viene de la selección.** Con el estado del turno 1 ya se separa bien quién gana.
   En promedio el agente empieza parejo según esa medida y se atrasa en los turnos 1 y 2.
5. **Casi no cambia de Pokémon y ataca más a quien se protege**, y F' haría lo mismo hoy.

## 1. Examen de hábitos

Se pone a la red en las 2 947 decisiones de turno guardadas y se mira qué jugaría (la jugada más probable, que es como jugó).

| Medida, % [IC 95 %] | Rivales humanos | Los 4 agentes, jugado | F', jugaría |
|---|---|---|---|
| Cambia, en cualquier turno en que puede | 12,1 [9,3, 14,7] | 1,9 [1,4, 2,7] | 2,5 [1,8, 3,4] |
| Cambia, con un cambio claramente mejor | 37,2 [21,3, 48,5] | 3,0 [1,6, 6,4] | 6,8 [4,8, 10,8] |
| Usa Protect, si lo tiene | 16,4 [13,7, 18,8] | 21,8 [18,9, 25,0] | 19,7 [16,2, 23,2] |
| Ataca a un hueco que usa Protect ese turno | 28,9 [22,6, 34,1] | 38,9 [35,7, 42,6] | 37,4 [34,1, 41,5] |
| Ataca a un hueco que no usa Protect | 27,4 [24,4, 29,2] | 26,3 [25,1, 28,1] | 30,4 [29,0, 32,4] |
| Ataque que ya se veía sin efecto, % de los ataques | 0,5 [0,1, 0,9] | 1,1 [0,4, 1,9] | 0,6 [0,3, 1,2] |
| Pone Trick Room si puede (39 casos del agente) | 34,3 | 45,2 | 17,9 |
| Fake Out en el turno 1, si puede (215 casos) | 38,4 [28,0, 52,6] | 29,2 [15,7, 43,3] | 33,0 [21,6, 45,6] |
| Fake Out al que puede poner Trick Room (6 casos) | 0 | 0 | 0 |

Los porcentajes de los rivales salen solo de las jugadas visibles en la repetición, por eso no coinciden exactamente con los de
`ladder_analisis_cambios.md`, que usa otro denominador.

- **Protect.** El agente ataca más al hueco que se protege que al que no; los humanos, casi igual. Es decir, el rival adivina a quién va a atacar.
- **Golpes a inmunes.** Casi ninguno se veía de antemano. La diferencia de 0,23 frente a 0,06 por partida sale sobre todo de cambios del
  rival o de lo que aún no se conoce: también es un problema de ser predecible, no de no saber la tabla de tipos.
- **F-D2** (no corta al que pone Trick Room). En el ladder solo hay 6 casos medibles, sin conclusión posible.

**Fidelidad.** F' repite solo el 66,7 % de sus propias jugadas en estas posiciones; con su reparto real de puntos en vez del estándar,
igual. En un control local de 9 partidas y 63 decisiones, con las entradas guardadas en vivo repite el 100 %, y con las reconstruidas
desde la repetición, el 82,5 %. El agente no sorteó sus jugadas: la pérdida viene de reconstruir la hoja rival, que la repetición no trae
completa. La distancia entre 82,5 % y 66,7 % no está del todo explicada. El examen sirve para hábitos agregados, no jugada por jugada.
**Para la próxima vuelta al ladder hay que guardar las entradas y la hoja abierta en vivo.**

## 2. Aperturas

| Lado | Repite la pareja tras perder | Tras ganar |
|---|---|---|
| Agente | 98 % de 170 | 99 % de 77 |
| Rival | 38 % de 77 | 64 % de 170 |

| Equipo | Partidas | Ganó | Partidas con su pareja más usada | Gana con ella |
|---|---|---|---|---|
| Tailwind | 136 | 32 % | 103 | 32 % |
| Clima | 104 | 25 % | 42 | 17 % |
| Trick Room | 102 | 25 % | 43 | 28 % |
| Terreno | 55 | 36 % | 21 | 48 % |
| Sin plan | 51 | 31 % | 35 | 29 % |

(Las 448 partidas de esta tabla incluyen 3 sin decisiones de turno utilizables en el examen.)

- La vista previa juega siempre su opción más probable y recibe lo mismo en las tres partidas, así que repite por construcción.
- Tras perder la partida 1 repitiendo la pareja ganó la 2 el 20,6 % (141 casos). Cambió solo 3 veces: **no hay datos para saber si cambiar ayuda.**
- En clima, la pareja más usada es de las que menos ganan (17 % de 42), sin ajustar por rival.

## 3. Concentración de la vista previa

Distribución de la vista previa de F sobre los rivales del ladder, con la hoja rival completada (201 series; repite la pareja jugada el 62 %).

| Equipo | Formación más probable | Pareja más probable | Formaciones efectivas (de 90) |
|---|---|---|---|
| Sin plan | 0,81 | 0,82 | 1,9 |
| Terreno | 0,64 | 0,81 | 2,4 |
| Trick Room | 0,70 | 0,72 | 2,5 |
| Tailwind | 0,73 | 0,73 | 2,5 |
| Clima | 0,63 | 0,71 | 2,7 |

En Trick Room da 46 % a llevar al que lo pone y 3 % a abrir con él.

## 4. ¿Cuánto pesa el inicio?

Una red pequeña aprende, en partidas entre humanos de M-D (30 784 posiciones de los turnos 1 a 3), la probabilidad de ganar según daño,
velocidad, campo y vida. Se aplica al ladder con los dos lados y se resta uno del otro.

| Al empezar el turno | Probabilidad de ganar del agente, según humanos [IC 95 %] | Separación (AUC) | Ganó, en el tercio peor / medio / mejor |
|---|---|---|---|
| 1 | 53,6 % [49,8, 60,0] | 0,68 | 19 % / 21 % / 46 % |
| 2 | 49,9 % [43,0, 57,1] | 0,73 | 10 % / 27 % / 49 % |
| 3 | 45,3 % [39,6, 51,6] | 0,83 | 4 % / 24 % / 55 % |

- **El emparejamiento con que se empieza pesa mucho:** 19 % frente a 46 % entre el tercio peor y el mejor. Incluye equipo y rival, no solo la elección.
- **Pero el agente gana el 29 %, muy por debajo del 54 % que ganaría un humano desde el mismo turno 1.** Arreglar solo la vista previa no alcanza.
- Entre las 6 parejas posibles con los 4 que llevó, la elegida queda en el puesto medio 3,72 [3,46, 3,94]; al azar sería 3,5 y los humanos
  quedan en 2,88. Es un indicio, no una prueba: en el ladder ese puesto no se asoció a ganar (20 %, 22 % y 23 % del mejor al peor), y el
  puesto humano se midió con los mismos datos con que se ajustó la red.
- Límites: hoja rival reconstruida, medida gruesa que no ve si el equipo puede ejecutar su plan, y jugadores distintos de los del entrenamiento.

## 5. Qué se sabía de la vista previa

| Evidencia | Resultado | Qué implica |
|---|---|---|
| §5.36 | La elección de la pareja mueve 20–49 puntos | El margen posible es grande |
| §5.38 | Entrenada contra un solo rival: +4,8 contra él y −3,8 contra no vistos | No repetir con un solo rival |
| §5.48 | Con efectos de campo: clima +6,0, Trick Room −3,6 | Falta un arreglo propio para Trick Room |
| §5.44 | Practicar más contra Trick Room no mejoró (−2,9) | No basta con más rivales de Trick Room |
| §5.50 | Con el pool, el equipo Trick Room propio subió de 41 a 72 % en pv1 | Entrenar con estos equipos sí mueve el resultado |
| §5.62 | El contexto de la serie predice mejor lo que trae un humano, pero elegir como él pierde (+5 puntos para F') | Usarlo para prever al rival, no para elegir |
| §5.52 | Plan propio en la vista previa de G y H: sin mejora | No imponer el plan por regla |
| §5.61 | Partida 1: 25 % ganadas | La primera partida depende solo de la vista previa y el combate, sin adaptación |

## 6. Propuesta para la vista previa de F

Los pasos 1 y 2 están en el protocolo §4.73: el 1, encolado; el 2, listo pero sin encolar: el rival que castiga repetir le quita a F 15 puntos de media en 10 enfrentamientos de prueba. Los pasos 3 y 4 no tienen código ni reglas.

| Paso | Qué se hace | Qué debilidad ataca | Condición para seguir |
|---|---|---|---|
| 1. Techo | Con el combate fijo, forzar formaciones en partidas simuladas por equipo propio y tipo de rival, contra BC y rivales variados; confirmar la mejor en partidas nuevas | Dice cuánto se pierde hoy por elegir mal | Si la mejor formación no supera a la actual, el problema es el combate |
| 2. Variar sin entrenar | Sortear entre las formaciones con más probabilidad, o cambiar de pareja tras perder. No se usa lo que trajo el rival: ocultarle el resto a la red ya se midió y pierde 7–8 puntos (§5.16); responder a eso queda para el paso 4 | Repetir el 98 % | No perder contra rivales que no se adaptan y ganar contra uno que sí |
| 3. Reentrenar | Vista previa nueva con el F final, pool v6, rivales variados y datos de la serie; premio solo por ganar | Vista previa congelada, Trick Room y clima | Prueba pareada en los 5 equipos y rivales no vistos |
| 4. Responder al rival | El BC con contexto predice qué traerá el rival y se elige la mejor respuesta con la tabla del paso 1 | Partidas 2 y 3 | Solo si 2 y 3 dejan margen |

Orden: el paso 1 mide si vale la pena y da los datos de los demás. El 3 va al final de la cola actual, porque la vista previa debe aprender con el
combate que la va a usar. Indicadores fijos: repite la pareja tras perder, lleva al que pone Trick Room, y victorias por equipo y por partida de la serie.
El rival del paso 2 debe adaptarse entre partidas; contra uno que no lo hace, repetir no se castiga y la prueba saldría sesgada.

## Cómo repetirlo

```
python scripts/online/ladder_switches.py --root <ladder> --sets <hojas M-D> --net-obs --out pos.npz
python scripts/online/ladder_exam.py --root <ladder> --pos pos.npz --red "F'=<final.pt>"
python scripts/online/ladder_openings.py --root <ladder> --sets <hojas M-D> --preview <vista previa>
```

El modelo de §4 fue exploratorio: su código no está en el repositorio. Pruebas: `tests/test_ladder_exam.py`, `tests/test_ladder_switches.py`.
