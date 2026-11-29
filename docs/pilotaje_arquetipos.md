# G y H pilotando equipos según su arquetipo (exploratorio, 29-11-2026)

**Pregunta del usuario:** G y H no entrenan con equipos. ¿Pueden jugar *correctamente* cualquier equipo?

**Diseño.** Es exploratorio (protocolo §1) y sin pre-registro: sirve para generar hipótesis.
- **Datos:** la confirmación de G 8 / H 2.3 (§4.21), bloque C19 = 11101–11117, 300 BO3 por semilla y brazo.
- **Comparación justa:** el diseño cruzado hace que, en cada semilla, cada equipo del pool A lo pilote una vez el
  agente y una vez joint, con el mismo rival.
- **Ventaja:** "agente − joint" con el mismo equipo controla la fuerza del equipo.
- **Clase:** cada equipo recibe el plan de mayor puntaje de `greedy_joint/archetypes.detect_plans`.
- **Herramientas:** script `scripts/analysis/pilot_archetype.py`, con las líneas por serie archivadas en
  `logs/gh_conf/series_C19.tgz`.
- **Descartes:** ~1,8 % de las series, porque el log trunca la línea y no se pudo resolver el nombre del equipo.
- **Reproducción:** extraer el tgz en una carpeta y correr el script sobre ella.

**Limitaciones.**
- **Clasificación gruesa:** la clase `tailwind` (164 equipos) junta a casi cualquier equipo con un usuario de
  Tailwind. Hay pocos equipos de sol (9) y de arena (2).
- **Comparaciones múltiples:** son ~40 intervalos, así que se esperan 1–2 "significativos" por azar. Un efecto
  aislado en una sola clase es solo una hipótesis.
- **Lado A:** solo se usan los equipos que caen del lado A de cada par, que es ~la mitad de las series por brazo.

Pool de 300 equipos por clase (plan principal de `detect_plans`): sin plan 26, clima 42, trick_room 21, tailwind 164, terreno 45.
Planes: tailwind 164, lluvia 31, campo_hierba 30, - 26, trick_room 21, campo_psiquico 15, sol 9, arena 2.

## Agente frente a joint pilotando el mismo equipo

Porcentaje de series ganadas por quien pilota el equipo, con IC 95 % por bootstrap de equipos.

| Brazo | Clase | Equipos | Series | Agente pilota (% gana) | Joint pilota (% gana) | Ventaja agente − joint |
|---|---|---|---|---|---|---|
| G0 | sin plan | 26 | 218 | 67.0 [59.9, 73.8] | 28.4 [21.0, 35.7] | 38.5 [29.9, 46.5] |
| G0 | clima | 42 | 350 | 75.1 [70.4, 79.8] | 32.6 [27.4, 38.0] | 42.6 [35.7, 49.0] |
| G0 | trick_room | 21 | 178 | 57.3 [50.5, 63.6] | 21.9 [16.7, 26.9] | 35.4 [28.9, 42.0] |
| G0 | tailwind | 164 | 1407 | 71.6 [68.9, 74.3] | 31.6 [29.1, 34.3] | 40.0 [36.7, 42.9] |
| G0 | terreno | 44 | 374 | 63.4 [58.8, 67.8] | 27.3 [22.1, 32.9] | 36.1 [29.8, 42.3] |
| G0 | descartadas por nombre | | 43 | | | |
| G3 | sin plan | 26 | 218 | 62.8 [55.3, 70.4] | 28.9 [21.7, 36.2] | 33.9 [25.8, 41.6] |
| G3 | clima | 42 | 349 | 70.8 [65.1, 76.1] | 43.6 [36.1, 51.3] | 27.2 [17.2, 36.9] |
| G3 | trick_room | 21 | 178 | 56.2 [47.4, 63.6] | 25.8 [20.0, 32.1] | 30.3 [19.4, 40.6] |
| G3 | tailwind | 164 | 1405 | 68.7 [66.0, 71.2] | 30.4 [27.5, 33.4] | 38.3 [34.3, 42.2] |
| G3 | terreno | 44 | 374 | 65.2 [60.1, 70.6] | 28.9 [23.3, 34.7] | 36.4 [30.0, 42.9] |
| G3 | descartadas por nombre | | 47 | | | |
| H0 | sin plan | 26 | 218 | 60.1 [52.5, 67.3] | 33.9 [25.6, 41.6] | 26.1 [17.5, 34.7] |
| H0 | clima | 42 | 350 | 72.0 [67.2, 76.8] | 32.6 [26.4, 39.0] | 39.4 [32.1, 46.4] |
| H0 | trick_room | 21 | 178 | 59.0 [49.4, 68.1] | 28.7 [20.4, 38.0] | 30.3 [18.9, 40.9] |
| H0 | tailwind | 164 | 1406 | 67.7 [65.0, 70.4] | 37.5 [34.8, 40.4] | 30.2 [26.8, 33.8] |
| H0 | terreno | 44 | 370 | 59.5 [53.8, 64.8] | 33.0 [27.7, 38.5] | 26.5 [19.9, 33.2] |
| H0 | descartadas por nombre | | 49 | | | |
| H3 | sin plan | 26 | 216 | 58.8 [51.6, 66.0] | 33.8 [25.1, 42.2] | 25.0 [16.4, 33.5] |
| H3 | clima | 42 | 349 | 68.5 [63.7, 72.9] | 49.9 [43.2, 56.6] | 18.6 [11.1, 26.0] |
| H3 | trick_room | 21 | 178 | 61.2 [54.1, 68.1] | 25.3 [18.3, 32.4] | 36.0 [25.4, 45.7] |
| H3 | tailwind | 164 | 1407 | 61.5 [58.7, 64.3] | 35.2 [32.0, 38.3] | 26.3 [22.3, 30.4] |
| H3 | terreno | 44 | 373 | 60.6 [55.6, 65.6] | 33.8 [28.5, 39.3] | 26.8 [20.2, 32.9] |
| H3 | descartadas por nombre | | 48 | | | |

## Efecto de las extensiones según el arquetipo del equipo propio

Diferencia pareada por (semilla, equipo) en las series donde el agente pilota el equipo, en pts.

| Extensión − base | Clase del equipo propio | Pares (semilla, equipo) | Diferencia al pilotar (pts) |
|---|---|---|---|
| HA3 − H3 | sin plan | 216 | 0.9 [-2.9, 4.7] |
| HA3 − H3 | clima | 349 | -1.4 [-6.9, 3.7] |
| HA3 − H3 | trick_room | 178 | 0.6 [-5.0, 5.8] |
| HA3 − H3 | tailwind | 1405 | 3.1 [1.1, 5.2] |
| HA3 − H3 | terreno | 372 | -3.5 [-7.7, 0.5] |
| HA3 − H3 | **todas** | 2520 | 1.2 [-0.5, 2.7] |
| HA0 − H0 | sin plan | 218 | 5.0 [0.5, 9.5] |
| HA0 − H0 | clima | 348 | 1.7 [-2.8, 6.3] |
| HA0 − H0 | trick_room | 178 | 0.6 [-5.0, 5.8] |
| HA0 − H0 | tailwind | 1403 | -0.2 [-2.3, 1.9] |
| HA0 − H0 | terreno | 370 | 1.1 [-2.4, 4.5] |
| HA0 − H0 | **todas** | 2517 | 0.8 [-0.8, 2.3] |
| HAS3 − HS3 | sin plan | 216 | -3.2 [-8.1, 1.4] |
| HAS3 − HS3 | clima | 349 | 0.3 [-4.6, 5.5] |
| HAS3 − HS3 | trick_room | 176 | -0.6 [-7.3, 6.7] |
| HAS3 − HS3 | tailwind | 1402 | 0.9 [-1.3, 3.0] |
| HAS3 − HS3 | terreno | 373 | 1.3 [-2.0, 5.1] |
| HAS3 − HS3 | **todas** | 2516 | 0.4 [-1.4, 2.1] |
| HAS0 − HS0 | sin plan | 218 | -1.8 [-5.6, 1.9] |
| HAS0 − HS0 | clima | 348 | 0.9 [-3.2, 5.1] |
| HAS0 − HS0 | trick_room | 178 | 5.1 [1.1, 9.8] |
| HAS0 − HS0 | tailwind | 1400 | 0.1 [-1.8, 2.1] |
| HAS0 − HS0 | terreno | 370 | -3.5 [-6.9, -0.3] |
| HAS0 − HS0 | **todas** | 2514 | -0.1 [-1.6, 1.3] |
| GS3 − G3 | sin plan | 216 | -1.4 [-7.7, 5.4] |
| GS3 − G3 | clima | 348 | 2.0 [-2.0, 6.3] |
| GS3 − G3 | trick_room | 178 | 7.3 [1.1, 13.3] |
| GS3 − G3 | tailwind | 1403 | 2.6 [-0.1, 5.2] |
| GS3 − G3 | terreno | 374 | 0.0 [-5.2, 4.8] |
| GS3 − G3 | **todas** | 2519 | 2.1 [0.2, 4.0] |
| HS3 − H3 | sin plan | 215 | 4.2 [-2.4, 10.8] |
| HS3 − H3 | clima | 348 | -1.1 [-5.4, 3.0] |
| HS3 − H3 | trick_room | 177 | 1.7 [-2.9, 6.4] |
| HS3 − H3 | tailwind | 1404 | 3.4 [0.7, 6.0] |
| HS3 − H3 | terreno | 372 | -0.3 [-6.2, 5.8] |
| HS3 − H3 | **todas** | 2516 | 2.2 [0.2, 4.1] |

## Lectura

1. **G y H pilotan cualquier arquetipo con una ventaja parecida sobre joint.**
   - Contra joint nivel 0, G pilotando un equipo gana entre 35 y 43 pts más que joint con ese mismo equipo, en
     todas las clases: sin plan +38,5, clima +42,6, Trick Room +35,4, Tailwind +40,0 y terreno +36,1. No hay
     colapso con los equipos de plan.
   - H muestra el mismo patrón, en un nivel más bajo: entre +26 y +39.
2. **En absoluto, los equipos de Trick Room y de terreno son los que peor rinden:** G gana 57 % y 63 %, frente a
   67–75 % en las otras clases.
   - Joint también rinde menos con esos equipos (22 % y 27 %). Eso indica que son equipos más difíciles o peores
     dentro de este pool, no una falla propia de G.
3. **Conocer el plan vale mucho para pilotar equipos de clima,** según lo que gana joint al pasar del nivel 0 al
   nivel 3 con esos mismos equipos:
   - **Clima:** +11 pts (de 32,6 a 43,6 %) frente a G y +17 pts (de 32,6 a 49,9 %) frente a H.
   - **Trick Room:** +4 pts.
   - **Resto de las clases:** ~0.
   - Por eso la ventaja de G con equipos de clima baja de +42,6 (nivel 0) a +27,2 (nivel 3), y la de H de +39,4
     a +18,6.
4. **La extensión A no captura ese valor al pilotar.**
   - HA − H con equipo propio de clima da −1,4 [−6,9; 3,7] contra el nivel 3 y +1,7 [−2,8; 6,3] contra el nivel 0.
   - La ganancia confirmada de HA (+1,13, §5.20) aparece sobre todo con equipos Tailwind contra el nivel 3 (+3,1).
   - Coherencia: A sirve más como **modelo del rival** (predecir a un rival que juega planes) que para pilotar el
     plan propio.
   - Explicación probable: casi todos los climas del pool se ponen solos con la habilidad (Drizzle, Drought).
     Lo que gana joint en el nivel 3 viene del preview (setter + abusador) y de volver a meter al setter, no del
     bono por mover. La búsqueda de G y H ya simula el preview.
5. **La memoria de serie ayuda sobre todo al pilotar Trick Room:** GS − G con equipo propio de Trick Room da
   +7,3 [1,1; 13,3]. Es plausible, porque Trick Room depende de saber qué trae el rival, pero es un resultado
   aislado (punto de las limitaciones).

**Respuesta a la pregunta.** Sí: G y H pilotan cualquier equipo del pool sin reentrenar, y su ventaja sobre la
heurística es estable entre arquetipos. Lo que **no** capturan del todo es el valor extra de pilotar un equipo de
clima "sabiendo el plan". Contra un rival que sí lo sabe (nivel 3), su ventaja con esos equipos se reduce
~15–20 pts.

**Hipótesis para confirmar en otro bloque** (si se aprueba):
- **H-P1:** un preview y un cambio forzado conscientes del plan propio en G/H (setter + abusador; volver a meter
  al setter) mejoran a G/H pilotando equipos de clima contra el nivel 3.
- **H-P2:** la memoria de serie ayuda más con equipos de Trick Room que con el resto.
