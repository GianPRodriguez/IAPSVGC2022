# FODA de los agentes A–K: hipótesis, validación en el corte del 20-12 y plan de mejoramiento

**Versión 0.2 (22-12-2026): veredictos del corte y plan de mejoramiento. Hipótesis pre-registradas en la v0.1 (12-12-2026), antes de medir.** Acompaña al protocolo §4.54 (corte del 20-12) y a
`conclusion_eval_protocol.md` v2.0.

## 1. Para qué sirve

El corte del 20-12 es **temporal**: después se sigue mejorando cada agente. Por eso el corte no solo ordena a los
agentes. También tiene que decir, con datos, **qué es cierto del FODA de cada uno** y **qué conviene mejorar después**.

- Cada punto del FODA se escribe como una **hipótesis que se puede medir**, con su indicador y su criterio.
- Cada fase del corte llena los indicadores que le tocan y, al documentarla (§5.x del protocolo), deja el veredicto de
  esos puntos en la tabla de §4.
- Al cerrar el corte, §5 junta los veredictos en un **plan de mejoramiento por agente**.

## 2. Veredictos

| Veredicto | Cuándo |
|---|---|
| **Validada** | El indicador va en la dirección de la hipótesis y su IC 95 % (bootstrap por grupos, el de cada informe) excluye 0, o la prueba confirmatoria asociada pasa |
| **Refutada** | El indicador va en la dirección contraria con IC 95 % que excluye 0 |
| **Sin evidencia** | IC que incluye 0, o muestra menor que la mínima del indicador |
| **No medida** | La fase que la mide no corrió (se dice por qué) |

- Las hipótesis de este documento son **descriptivas**: no llevan corrección múltiple y no deciden nada por sí solas.
  Solo las que remiten a una prueba confirmatoria (Holm en su protocolo) cuentan como confirmación.
- Muestra mínima por celda: 60 partidas. Por debajo, «sin evidencia».
- No se agregan ni se quitan hipótesis después de ver datos. Lo que aparezca nuevo va a §6 como observación post hoc.

## 3. Dónde se mide (fases del corte)

| Fase | Qué da para el FODA |
|---|---|
| **P1. F y E con el pool de 5** (§4.54, `corte_ef_queue.sh`) | Por arquetipo rival y propio, hábitos, mecanismo del plan rival, curvas de aprendizaje por clase propia, comparación con el agente anterior |
| **P2. I/J/K etapa 1** (desde el F del corte) | I/J/K frente a su control (mismo F + mismos pasos), por rival y por arquetipo |
| **P3. G/H §4.49** | H-P1 (plan propio en vista previa y cambios) y H-P2 (memoria de serie con TR), en M-D |
| **P4. Conclusión 2.0** | Bradley-Terry de los 11, matrices por arquetipo propio × rival, pares contiguos (etapa 2), tiempo por decisión |

Abreviaturas: **BT** = puntaje Bradley-Terry de la Conclusión; **fila propia** = victoria del agente con cada uno de los 5
equipos del pool frente a todos los rivales; **dispersión propia** = mejor fila propia − peor fila propia.

## 4. FODA por agente

Cada fila es una hipótesis. Las columnas **Veredicto** y **Fase** se llenan al documentar la fase.

### A. Aleatorio

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| A-F1 | Fortaleza | Es el piso de la escala: costo nulo y comportamiento conocido | BT de A el más bajo de los 11 | P4 | **Validada** (§5.54): θ de A = 0, el más bajo; el siguiente es E con +4,96 |
| A-D1 | Debilidad | Pierde casi siempre | Victoria de A frente a cada agente < 5 % | P4 | **Validada** (§5.54): a lo sumo 1 % (contra E); 0 % contra los otros 10 |
| A-A1 | Amenaza | Con BO3 y Mega, algún rival débil le cede partidas por errores propios (ruido en la escala) | Victoria de A frente a B ≥ 2 % | P4 | **Refutada** (§5.54): 0 de 200 series contra B (cota superior ≈ 1,5 %) |

### B. Greedy solo

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| B-F1 | Fortaleza | Rápido y determinista: buena línea base | Tiempo por decisión < 0,1 s | P4 | **No medida**: la Conclusión no cuenta decisiones ni tiempo por decisión de las heurísticas. Su serie dura 3 s, igual que la de A (el piso del simulador) |
| B-D1 | Debilidad | No coordina con el aliado ni juega planes: rinde peor con equipos de plan (clima, TR) que con el de «sin plan» | Fila propia «sin plan» − media de filas clima y TR > 0 | P4 | **Validada** (§5.54): «sin plan» 38,0 % − media de clima y TR 29,6 % = +8,4 [+3,0, +13,8] |
| B-D2 | Debilidad | Queda debajo de C | BT B < BT C (par contiguo si lo es) | P4 | **Sin evidencia** (§5.54): BT 5,02 frente a 5,12 (IC solapados); en el par contiguo B gana a C 54,0 % [47,9, 60,6], sin confirmar |

### C. Greedy joint

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| C-F1 | Fortaleza | Coordina al par: mejor que B | BT C > BT B | P4 | **Sin evidencia** (§5.54): BT C 5,12 frente a B 5,02 (IC solapados); C > B en la etapa 2: 46,0 % [39,4, 52,1], p 0,99 |
| C-D1 | Debilidad | Sin conocimiento del plan (nivel 0) pilota mal los equipos de clima | Fila propia clima < fila propia «sin plan» | P4 | **Sin evidencia** (§5.54): clima 35,0 % − «sin plan» 40,2 % = −5,2 [−11,6, +1,3] |
| C-O1 | Oportunidad | El nivel 3 (sabe el plan) es la versión a llevar a la Conclusión siguiente | Se informa C nivel 3 frente a C nivel 0 si la Conclusión lo incluye como métrica secundaria; si no, «no medida» | P4 | **No medida**: la Conclusión 2.0 no incluyó C de nivel 3 |

### D. Expectimax bayesiano

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| D-F1 | Fortaleza | El mejor combate heurístico (+2,8 sobre C en M-C) se mantiene en M-D | BT D > BT C | P4 | **Sin evidencia** (§5.54): BT 5,20 frente a 5,12 (IC solapados); D > C 53,8 %, p 0,019, no pasa Holm |
| D-D1 | Debilidad | Su techo es la valoración a 1 jugada hecha a mano: no se acerca a la búsqueda | BT D < BT G y BT D < BT H | P4 | **Validada** (§5.54): BT D 5,20 [4,82, 5,59] frente a H 6,08 [5,67, 6,46] y G 6,31; BC > D confirmado entre medio |
| D-A1 | Amenaza | Los planes de M-D (TR, clima) le quitan la ventaja sobre C | D − C contra rivales con equipo TR o clima ≤ 0 | P4 | **Sin evidencia** (§5.54): D − C contra rivales con equipo TR o clima +0,3 [−4,7, +5,0] (800 series cada uno); contra el resto +2,1 [−1,7, +6,0] |

### E. Vista previa PPO + DDQN

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| E-F1 | Fortaleza | Aprende rápido y reutiliza experiencia: mejora con el pool frente al E anterior | E del corte − E anterior en `eval_md` (n2amd) > 0 | P1 | **Refutada** (§5.51): −2,6 [−5,2, −0,3]. El entrenamiento aporta +7,8 sobre L4 sin reentrenar, frente a +22,4 en F |
| E-D1 | Debilidad | Generaliza mal a equipos propios nuevos: gran dispersión entre los 5 | Dispersión propia de E > dispersión propia de F | P1 y P4 | **Validada en P1** (§5.51): E 18,8 pts (tailwind 43,5 % − trick room 24,7 %) frente a F 12,4; +6,4 [≈ +1,4, +11,4]*. **Sin evidencia en P4** (§5.54): dispersión E 23,6 frente a F 19,1, +4,5 [−3,2, +12,9] |
| E-D2 | Debilidad | Queda debajo de F | BT E < BT F | P4 | **Validada** (§5.54): BT E 4,96 [4,56, 5,33] frente a F 6,73 [6,34, 7,11]; F gana a E 83 % en su cruce |
| E-D3 | Debilidad | Abusa de Protect sin plan (stalling) | Protect de E > Protect de F en la misma clase rival | P1 | **Validada, efecto pequeño** (§5.51): más alto que F en las 8 celdas (+0,2 a +2,3 pts; 8,1–9,4 % frente a 6,7–8,9 %). No es abuso: E usa menos Protect que el E anterior (9,9–11,4 %) |
| E-O1 | Oportunidad | La vista previa aporta más a E que a F (cola 20: +23 frente a +11) | pv2 elegida por `val` y mejora a pv1 en `val` | P1 | **Sin evidencia** (§5.51): pv2 fue elegida y gana a pv1 en la media de las 3 semillas (+2,1 heurísticas, +1,8 nivel 3), pero dentro del ruido y mezclado por semilla (s0: −3,5 en nivel 3). En el entrenamiento, pv2 aporta +27,1 a E y +20,3 a F |
| E-A1 | Amenaza | Con 5 equipos propios el aprendizaje por equipo se diluye | Curva de E por clase propia: alguna clase sin subir entre el tramo 1 y el 5 | P1 | **Sin evidencia** (§5.51): las 5 clases bajan en las 3 semillas, pero el tramo 1 es casi todo contra random (mismo problema que F-O1). El equipo TR baja más (−24 frente a −16 a −18) |

### F. Vista previa PPO + PPO

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| F-F1 | Fortaleza | El mejor agente de RL y el que mejor generaliza | BT F > BT E, I, J, K (descriptivo) | P4 | **Sin evidencia** (§5.54): F supera a E con claridad (83 %), pero no a I (I > F 51,9 %, sin confirmar); con J y K los IC se solapan (F > J 51,9 %, sin confirmar) |
| F-F2 | Fortaleza | Con el pool sigue siendo bueno con su equipo anterior de arquetipo tailwind | Fila propia tailwind ≥ media de las otras filas | P1 | **Sin evidencia** (§5.50): tailwind 66,1 % frente a 67,9 % de media de las otras 4 filas, −1,8 [≈ −4,6, +1,0]* |
| F-D1 | Debilidad | La brecha de arquetipo: pierde más contra TR que contra el resto | Victoria contra rivales TR < victoria contra «sin plan» (n2amd + descmd) | P1 | **Refutada** (§5.50): en `eval_md` gana 68,3 % contra TR y 61,2 % contra «sin plan», +7,1 [≈ +1,8, +12,4]*. La brecha de TR está en su **propio** equipo TR (60,1 %), no en el rival |
| F-D2 | Debilidad | No corta el plan del rival (Fake Out al que pone TR bajo) | Fake Out en t1 al que pone el plan < 35 % (§5.43 llegó a 35 %) | P1 | **Validada** (§5.50): 0 % contra TR en las 3 celdas medibles; 13–31 % contra clima y tailwind (las 8 celdas < 35 %) |
| F-O1 | Oportunidad | Pilotar equipos de plan propios (TR, clima) se aprende con el pool | Curva por clase propia: TR y clima suben ≥ 5 pts entre tramo 1 y tramo 5 | P1 | **Sin evidencia** (§5.50): no llega a +5 en ninguna semilla de combate (clima +1 a +3, TR −4 a 0), pero la curva mezcla rivales que se endurecen; la vista previa sí sube (TR propio 41 → 72 % en pv1) |
| F-A1 | Amenaza | Cambiar a 5 equipos le cuesta frente al F anterior en `eval` | F del corte − F anterior en n2b (heurísticos, `eval`) < −1,5 | P1 | **Validada** (§5.50): −8,9 (cota −10,5); también N2a −3,0 y `eval_md` −1,4 (ns) |

### G. MCTS-PUCT

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| G-F1 | Fortaleza | El agente más fuerte | BT G el más alto; par contiguo con el segundo confirmado (Holm, etapa 2) | P4 | **Refutada** (§5.54): G queda 5.º; K > G confirmado (57,6 % [53,1, 62,5], Holm) |
| G-F2 | Fortaleza | Pilota cualquier arquetipo (sin depender de entrenamiento) | Dispersión propia de G < dispersión propia de F | P4 | **Sin evidencia** (§5.54): dispersión G 20,7 frente a F 19,1, +1,6 [−6,6, +10,5] |
| G-D1 | Debilidad | Sus equipos más débiles son TR y terreno | Peores dos filas propias de G = TR y terreno | P4 | **Refutada** (§5.54): las dos peores son clima (50,2 %) y TR (57,0 %); terreno es la tercera (66,8 %), unos 17 pts sobre clima |
| G-D2 | Debilidad | Costo: el agente más lento después de H | Tiempo por decisión de G > todos menos H | P4 | **Validada** (§5.54, por serie): G 24 s por serie, solo H tarda más (29 s); el resto ≤ 9 s |
| G-O1 | Oportunidad | El plan propio en la vista previa y en los cambios forzados ayuda con clima (H-P1) | Prueba P1_G de §4.49 | P3 | **Sin evidencia** (§5.52: +1,05 pts, p Holm 0,231; con clima +0,4 descriptivo) |
| G-A1 | Amenaza | Fuera del laboratorio el reloj del ladder limita las simulaciones | Fracción de decisiones que tocan el plazo > 1 % | P4 | **No medida**: G y H jugaron sin reloj de escalera y la Conclusión no cuenta las decisiones que tocan el plazo de G |

### H. MCTS-PUCT con equilibrio de Nash

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| H-F1 | Fortaleza | Segundo agente de búsqueda, por encima de todo el RL | BT H > BT F | P4 | **Refutada** (§5.54): BT H 6,08 frente a F 6,73; F gana a H 64 % en su cruce (200 series); puesto IC 6–6 frente a 1–4 |
| H-D1 | Debilidad | Queda debajo de G a mayor costo | BT H < BT G y tiempo H > tiempo G | P4 | **Validada** (§5.54): G > H confirmado (58,0 % [53,6, 62,5], Holm) y H cuesta más (29 s frente a 24 s por serie) |
| H-O1 | Oportunidad | La memoria de serie ayuda más con TR (H-P2) | Prueba P2 de §4.49 | P3 | **Sin evidencia** (§5.52: P2 se midió en G, P2_G −3,32, p 0,971; la memoria ayuda más **sin** TR, +3,9 frente a +0,6; no hay P2 para H) |
| H-O2 | Oportunidad | El plan propio ayuda con clima (H-P1) | Prueba P1_H de §4.49 | P3 | **Sin evidencia** (§5.52: +0,33 pts, p Holm 0,604) |
| H-A1 | Amenaza | La matriz de celdas queda rala en M-D (más opciones con Mega) | Celdas sin visitar en la raíz > 16 % (H 2.1 en M-C) | P3 | **No medida** (la cola de §4.49 solo registra anomalías, no la cobertura de la raíz) |

### I, J y K. Familia QD (desde el F del corte)

| Id | Tipo | Hipótesis | Indicador y criterio | Fase | Veredicto |
|---|---|---|---|---|---|
| Q-F1 | Fortaleza | El archivo da diversidad de comportamiento | Celdas ocupadas del archivo > 20 en I, J y K | P2 | **Validada en J y K, refutada en I** (§5.53): I 14, J 35, K 64 celdas |
| Q-D1 | Debilidad | Ninguno supera a su control (mismo F + mismos pasos) | I, J, K − control ≤ 0 en `eval` (como en F1–F4 de M-C) | P2 | **Validada en los tres** (§5.53): I −6,1 [−8,2, −4,0], J −3,6 [−5,8, −1,6], K −5,2 [−7,3, −3,0] |
| Q-D2 | Debilidad | La élite desplegada pierde lo que ganó en `val` (maldición del ganador) | Victoria en `val` del desplegado − victoria en `eval` > 5 pts | P2 | **Refutada en los tres** (§5.53): I −0,5, J −0,4, K −3,2 (`val` frente a N2b de `eval`); con IC aproximado ±4,7*, la cota superior queda debajo de 5 |
| Q-O1 | Oportunidad | Partir de un F mejor sube a los tres por igual | I, J, K del corte − I, J, K anteriores > 0 en `eval` | P2 | **No medida** (§4.55: los I/J/K de M-C se midieron en otra regulación y con otros equipos) |
| Q-O2 | Oportunidad | Alguna élite es mejor contra un arquetipo rival (repertorio por rival) | Mejor élite por clase rival − élite desplegada > 3 pts en alguna clase | P2 | **Sin evidencia** (§5.53): solo J pasa los 3 pts (clima +7,0; TR +2,0, tailwind +4,0), con 200 partidas por clase (IC aproximado ±9*); I máx. +3,0, K máx. +2,5 |
| Q-A1 | Amenaza | El orden entre I, J y K es ruido | Ningún par contiguo entre I, J y K confirmado en la etapa 2 | P4 | **Validada** (§5.54): el único par contiguo entre ellos, J > K, no se confirma (52,4 %, p 0,095); I > F y F > J tampoco |

\* IC aproximado binomial (partidas independientes). Los informes no traen IC por grupos para estas celdas: es más
angosto que el bootstrap por grupos de §2, así que un veredicto cerca del borde se lee con cuidado.

## 5. Plan de mejoramiento por agente (se llena al cerrar el corte)

Para cada agente, con los veredictos de §4:

1. **Qué se confirma que funciona** (fortalezas validadas): no se toca sin una razón medida.
2. **Qué hay que arreglar** (debilidades y amenazas validadas), ordenado por tamaño del efecto.
3. **Qué probar** (oportunidades validadas o sin evidencia con dirección favorable).
4. **Qué se descarta** (hipótesis refutadas).

Formato por agente:

| Prioridad | Acción | Punto del FODA que la respalda | Efecto esperado | Costo estimado (horas de cola) | Cómo se valida (pre-registro) |
|---|---|---|---|---|---|
| 1 | … | … | … | … | … |

Reglas del plan:

- Cada acción remite a un punto de §4 con veredicto. Si una acción nace de una observación post hoc (§6), se marca así y
  pide una exploración antes de una confirmación.
- El costo se cuenta en el registro `docs/presupuesto_computo.md`, para mantener presupuestos parecidos entre agentes.
- El plan no se ejecuta sin el OK del usuario.

### A–K

*(llenado el 22-12-2026 al cerrar el corte, con los veredictos de P1–P4; nada corre sin el OK del usuario. Los costos
son estimaciones con las colas de §5.50–§5.55 y se anotan en `presupuesto_computo.md` al aprobarse.)*

**Resumen del corte.**

| Grupo | Puesto final (§5.54) | Lo más claro del FODA |
|---|---|---|
| I, F, J, K | 1 (compartido) | Q-D1 validada: el archivo QD no supera a F + 1M pasos. F-A1 validada (retrocede en `eval` frente al F anterior) |
| G, H | 5 y 6 | G-F1 y H-F1 refutadas: la búsqueda ya no es la más fuerte en M-D. H-D1 validada |
| BC | 6 (compartido, fuera de A–K) | Referencia; BC m3 nuevo desde `mdbase4` |
| D, C, B, E | 8 (compartido) | E-D2 validada; E no se separa de las heurísticas |
| A | 12 | Piso validado |

**F (base de I/J/K y del arreglo de la Mega)**

| Prioridad | Acción | Punto del FODA que la respalda | Efecto esperado | Costo estimado (horas de cola) | Cómo se valida (pre-registro) |
|---|---|---|---|---|---|
| 1 | Más pasos sobre el F del corte (+1M, como el control de §4.55/§4.56), con la Conclusión de pares contra el F del corte | Q-D1 validada (el control supera a I/J/K por 3,6–6,1 en `eval`); post hoc §5.54 (I = F + 1M + QD lidera) | +2 a +6 pts en `eval` | 3–6 h de entrenamiento + 2 h de evaluación | Regla de mejora pareada en N2a/N2b como §4.56, más el par contra F en series BO3 |
| 2 | Equipo propio de clima (peor fila: 60,7 %; 28 % contra tailwind rival): currículo o ajuste fino con el equipo de clima | §5.54 (fila propia clima la peor de F); F-O1 sin evidencia | +5 a +10 pts en la fila de clima | 6–8 h | Fila propia clima, con no retroceso en las otras 4 |
| 3 | Especialista TR frente a ajuste fino TR (aprobada el 13-12) | F-A1 validada; curva TR plana (§5.50). En la Conclusión, TR propio ya es 73,2 % | Por medir; prioridad más baja que clima | 6–8 h | Ya aprobada; se pre-registra antes de medir |
| 4 | Cortar el plan rival (Fake Out al que pone TR) | F-D2 validada (0 % contra TR) | Chico en total, grande en las partidas TR | 4–6 h | Antes, revisar la medición (§6, nota de §5.50) |
| — | Se descarta por ahora: `obs_mega_live` (R-MG1 ❌ por falta de precisión, efecto ≈ 0) y la memoria de serie como mejora en M-D (R-MG3 ❌, sin evidencia). Se pueden repetir con el doble de pares si la acción 1 deja tiempo | §5.55 | ≈ 0 | — | — |

**E (DDQN)**

| Prioridad | Acción | Punto del FODA | Efecto esperado | Costo | Cómo se valida |
|---|---|---|---|---|---|
| 1 | Exploración: por qué E no se separa de B, C y D (curvas por clase, valores Q, acciones repetidas) antes de entrenar más | E-D2 validada; E-F1 refutada; post hoc §5.54 (34,0 %, cruces contra B/C/D 38–48 %) | Diagnóstico | 2–3 h | Exploración, sin confirmación |
| 2 | Según el diagnóstico: +1M pasos o cambio de objetivo (p. ej. DDQN con n pasos), con el pool de 5 | E-F1 refutada (+7,8 frente a +22,4 de F) | Llegar a D/BC | 4–8 h | Pareada frente al E del corte, como R-EM1 |
| — | Se mantiene sin probar: E-D1 (dispersión), validada en P1 y sin evidencia en P4 | E-D1 | — | — | — |

**G y H (búsqueda)**

| Prioridad | Acción | Punto del FODA | Efecto esperado | Costo | Cómo se valida |
|---|---|---|---|---|---|
| 1 | Valorar hojas con la red de F (o I) en lugar del rollout heurístico | G-F1 y H-F1 refutadas (el RL ya está arriba) | Grande si la red transfiere | 8–12 h + implementación | Pareada G con red frente a G 8, como §4.49 |
| 2 | Equipos propios de clima y TR contra «sin plan» y tailwind (13,6–43,2 %) | G-D1 (TR sí, terreno no); §5.54 | +5 pts en esas filas | 6–10 h | Fila propia por clase, pareada |
| 3 | Plazo por semilla en las colas de G/H (infraestructura) | §5.52 (semillas trabadas) | Menos horas perdidas | < 1 h | Prueba de la cola |
| 4 | Medir H-A1 (celdas sin visitar en la raíz) antes de tocar H | H-A1 no medida; H-D1 validada | Diagnóstico | 1–2 h | Exploración |
| — | Se descarta: el plan propio en la vista previa (P1_G, P1_H ❌) y la memoria específica para TR (P2_G ❌) | G-O1, H-O1, H-O2 | — | — | — |

**I, J y K (QD)**

| Prioridad | Acción | Punto del FODA | Efecto esperado | Costo | Cómo se valida |
|---|---|---|---|---|---|
| 1 | No invertir más en el archivo QD mientras no supere a su control. Si se sigue, primero la réplica con 2 semillas (etapa 2 de §4.50) solo con J (el único sin retroceso en `eval_md`) | Q-D1 validada; Q-A1 validada (orden entre ellos = ruido) | Saber si J ≥ control | ~16 h | Pareada J frente a control, 3 semillas |
| 2 | Repertorio por arquetipo solo con prueba nueva (J clima +7,0) | Q-O2 sin evidencia | ≤ +3 pts en clima | 2–3 h | Partidas nuevas de clima, pareadas |
| — | Se descarta: la «maldición del ganador» como causa del retroceso (Q-D2 refutada) | Q-D2 | — | — | — |

**B, C y D (heurísticas)**

| Prioridad | Acción | Punto del FODA | Efecto esperado | Costo | Cómo se valida |
|---|---|---|---|---|---|
| 1 | Incluir C nivel 3 como métrica secundaria en la próxima Conclusión | C-O1 no medida | Medir | ~1 h | Métrica secundaria fija |
| 2 | Registrar el tiempo por decisión de las heurísticas | B-F1 no medida | Medir | < 1 h | Registro de la Conclusión |
| — | Sin acción de mejora: son líneas base. B-D2, C-F1, C-D1, D-F1 y D-A1 quedan sin evidencia; D-D1 y B-D1 validadas | — | — | — | — |

**A.** Sin acción (A-F1 y A-D1 validadas; A-A1 refutada: A no gana series contra B).

**Acción ya aprobada por el usuario (13-12-2026), para después del corte.** Para F se pondrá a prueba, con el mismo
cómputo por equipo, si conviene especializar. Se comparan contra el F del corte, en la fila de su equipo propio de trick
room: (a) un especialista de TR entrenado desde cero con 300k pasos, el presupuesto por equipo que tuvo F; (b) el F del
corte con un ajuste fino de ~100k pasos con el equipo TR. Respaldo: F-A1 validada y la curva plana del equipo propio TR
(§5.50). Costo estimado: 6–8 h de cola. Se pre-registra (reglas y semillas) antes de medir y no corre antes del 20-12.

### Orden acordado después del corte (23-12-2026)

Meta del usuario: ganar a humanos reales. Primero el BC, luego F; el autojuego va después del ancla humana (§4.68).

| Orden | Agente | Punto débil | Acción | Estado |
|---|---|---|---|---|
| 1 | BC | Pocos datos M-D; vista previa débil; sin memoria de turnos | §4.60; después, §4.62 | §4.60 terminada: combate mejor con M-C + ajuste M-D, y faltan datos (§5.59); §4.62 terminada: memoria y contexto no mejoran con esa receta (§5.60); §4.67 con el BC fijo: el contexto predice mejor la vista previa, pero no juega mejor (§5.62). Sigue el BC de §4.60 |
| 2 | F | Entrena poco contra juego humano (BC 25 %); equipos nuevos −28 pts (§5.56) | §4.61 (BC 50 %) y §4.63 (ancla humana), con rivales del pool v5 | §4.61 terminada el 26-12: subir el BC al 50 % no mejora (−0,9 pts [−3,0, +1,0], §5.63); sigue el 25 %. §4.63 terminada el 28-12: el ancla humana tampoco mejora (−0,4 pts [−2,4, +1,4], §5.64) |
| 3 | F | Primera partida de la serie, Trick Room y clima (escalera en curso) | Diagnóstico al cerrar la escalera (§4.58) | Espera datos |
| 4 | E | No se separa de las heurísticas | §4.65: revisar valores Q; si fallan, retornos de 3 pasos | Cola preparada, sin encolar |
| 5 | G | Valora las hojas con un rollout heurístico | §4.64: red de F como prior de la raíz (el valor en las hojas queda fuera por costo) | Cola preparada, sin encolar |
| 6 | H | Debajo de G; H-A1 sin medir | §4.65: medir las celdas sin visitar en la raíz | Cola preparada, sin encolar |
| 7 | I, J, K | El archivo no supera a F + 1M pasos | §4.66: heredan el F mejorado | Cola preparada; corre solo si F cambia |
| 8 | F (luego I, J, K) | Solo entrena contra heurísticas y el BC | §4.68: 40 % copias anteriores de F, 30 % BC, 20 % baselines con planes, 10 % I'/J'/K' | Medida el 30-12: −0,3 pts tras 2 semillas, parada y no adoptada (protocolo §5.67) |
| 9 | F | Casi no cambia de Pokémon (0,11 frente a 0,95 por partida en el ladder) | §4.69: entradas nuevas con el valor de cambiar, la velocidad si se activa Trick Room o Tailwind, el daño sumado de los dos activos y los hábitos del rival en la partida. Comprobado en el ladder (`ladder_analisis_cambios.md`): hay un cambio claramente mejor 1,02 veces por partida y lo usa el 2,4 % (humanos, 24,4 %), pero entre humanos cambiar ahí no gana de forma demostrada (+1,8 puntos, IC de −1,5 a +4,7) | Medida el 31-12: −0,6 pts tras 2 semillas, parada y no adoptada (protocolo §5.68) |
| 10 | BC (y rivales de todos) | Faltan partidas M-D (§5.59) y el pool tenía 53 equipos de la web de más de 2 600 | §4.70: BC reajustado y pool v6, con tope de casi iguales para mantener la diversidad | **Hecha el 28-12 (§5.65):** combate nuevo y pool v6 adoptados; vista previa sin cambio |
| 11 | F | La recompensa descuenta mucho el futuro (0,95) y premia el margen, no solo ganar | §4.71: descuento 0,99, o premios intermedios que bajan a 0 | Encolada el 26-12, tras §4.69 |
| 12 | BC y F | Un solo BC global juega todos los arquetipos; nunca se midió si copias especializadas entrenan mejor a F | §4.72: una copia afinada por arquetipo; se usa solo si imita mejor y no juega peor, y después se prueba en el entrenamiento de F | **Parte A hecha el 28-12 (§5.66):** ninguna copia adoptada, sigue el BC global; la parte B no corre |
| 13 | F | La vista previa repite la pareja y sigue congelada | §4.73: medir cuánto se gana con la mejor formación y probar a variar entre partidas | Medir: encolado el 27-12, tras §4.71. Variar: rival que castiga repetir listo (F pierde 15 puntos en 10 enfrentamientos de prueba); encolado el 27-12, tras medir el techo |

**Medida contra rivales reales (§5.61, 24-12):** F', I', J' y K' ganaron 45 de 188 series del ladder M-D (23,9 %). Ganarle al BC
(≈ 71 %) no anticipa el resultado contra el ladder; esta es la cifra de partida para las mejoras de esta tabla.

### F: ¿alcanza la cola del 26-12 para sus debilidades y amenazas?

*(revisión del 26-12-2026, antes de tener resultados; no cambia los veredictos de §4)*

**No alcanza.** La cola (§4.63 → §4.70 → §4.72 A → §4.68 → §4.69 → §4.71) ataca las causas generales y deja sin tratar varias concretas. De la
FODA formal solo están validadas F-D2 y F-A1; lo demás sale del ladder (§5.61, `ladder_analisis_derrotas.md`) y de §5.56.

| Debilidad o amenaza | Evidencia | ¿La cubre la cola? |
|---|---|---|
| Rinde mal contra personas | F' ganó 15 de 48 series (31 %) | §4.63 no mejoró a F (§5.64); queda §4.70, de forma indirecta |
| Casi nunca cambia de Pokémon | F' 0,05 por partida; rivales de los cuatro agentes, 0,95 | Con el ancla (§5.64), 0,43 por partida frente a 0,34, pero no se adoptó. Las entradas nuevas tampoco lo cambiaron (§5.68: 0,36 frente a 0,41). El autojuego (§5.67) lo reforzó: 0,23 frente a 0,39 por partida, y no se adoptó |
| Ataca más a un Protect * | 16,4 % de sus movimientos frente a 10,1 % | No: las entradas de §4.69 incluían los hábitos de Protect del rival, pero no se adoptaron (§5.68) |
| Premia el margen y no solo ganar | Definición de la recompensa | Sí: §4.71 |
| F-A1, perdió nivel al pasar a 5 equipos | −8,9 en N2b (§5.50) | En parte: más entrenamiento, sin medida directa contra aquel F |
| Rivales poco variados | Mosaico `bcmd` | En parte: pool v6. El autojuego (§4.68) no mejoró a F (§5.67) |
| F-D2, no corta el plan del rival | 0 % de Fake Out al que pone Trick Room (§5.50); en el ladder solo hay 6 casos, sin conclusión | **No** |
| Usa mal su equipo de Trick Room * | 0,15 usos por partida; 19 % de series ganadas; lleva al que lo pone en 22 de 102 partidas y abre con él en 2 | **No** |
| Empieza mal la partida * | −0,12 Pokémon de vida al empezar el turno 2; F' gana el 25 % de las primeras partidas | **No**: la vista previa sigue congelada |
| Es predecible * | Repite la pareja inicial el 98 % de las veces tras perder (rivales, 38 %); 2 a 3 formaciones efectivas de 90 | **No** |
| Pega a rivales inmunes * | 0,23 por partida frente a 0,06; casi ninguno se veía de antemano | **No** |
| Cae con equipos propios nuevos | −28,3 puntos (§5.56) | No se trata: los equipos propios son siempre los 5 del pool |

\* Cifras de F', I', J' y K' juntos, salvo donde dice F'.

**Hueco principal.** Ninguna corrida de la cola mide si F mejora contra personas. Ganarle al BC (≈ 71 %) no anticipó el ladder (31 %).

**Propuesta.** Los puntos 1 y 2 están hechos (27-12, `ladder_examen_y_vista_previa.md`); 3 y 4 siguen sin OK. El 3 se concreta ahí: primero
medir el techo de la vista previa y variar entre partidas (protocolo §4.73, sin encolar) y, con el F final, reentrenarla.

1. Examen con las partidas guardadas del ladder: poner a cada F nuevo en esas posiciones y medir cambios, ataques a Protect y a inmunes, y
   uso de Trick Room. Mide hábitos, no victorias.
2. Diagnóstico del inicio: cuánto se pierde por la elección de Pokémon y cuánto por el turno 1; revisar la medición de Fake Out.
3. Según el punto 2, reentrenar la vista previa o practicar más Trick Room y cómo cortarlo.
4. Volver al ladder con el mejor F, cuando los bots estén registrados.

## 6. Observaciones post hoc

*(lo que aparezca en los datos fuera de las hipótesis de §4; no cuenta como validación)*

- **F, antes del corte (md3, protocolo §5.48).** La vista previa con efectos de campo, que el corte usa, gana +6,0 pts
  contra clima y +9,9 contra sol. Contra trick room pierde 3,6 pts (IC −6,4 a −0,8), y le va peor cuando cambia de
  formación. Es un antecedente de F-D1 medido con otro equipo propio y otro combate: no la valida. Al cerrar el corte se
  mira si la fila «rival TR» de F repite esa pérdida.
- **BC compañero de F (mdbase, §5.49).** El m3 nuevo imita mucho mejor a jugadores M-D nuevos (NLL −0,87). Si F mejora
  contra arquetipos humanos en el corte, el cambio de BC es una de las causas posibles, junto con el pool y los pasos
  (límite ya declarado en §4.54).

- **F del corte (§5.50).** El entrenamiento aporta +22,4 pts sobre BCMD sin reentrenar con el mismo equipo y vista
  previa, pero Fmd queda debajo del F anterior sobre todo contra heurísticas con equipos «sin plan» (−19,9). Su peor
  equipo propio es el de trick room (60,1 %; 43,8 % contra «sin plan»). Fake Out al que pone TR queda en 0 % también en
  BCMD: puede ser que ningún equipo traiga Fake Out en esas partidas o un problema de medición; se revisa antes de
  usarlo en el plan.

- **E del corte (§5.51).** DDQN aprovecha el pool mucho peor que PPO (+7,8 frente a +22,4 con los mismos pasos). Su
  peor equipo propio también es el de trick room (24,7 %). Contra arena y sol (Tyranitar y Excadrill) cae a 5,6–11,7 %,
  igual que F. La vista previa pv2 aporta más a E que a F en el entrenamiento (+27,1 frente a +20,3).

- **Megapiedra en la observación (partida online del 16-12, `docs/online_web_partidas.md`).** Un Pokémon que lleva su
  megapiedra se ve con la habilidad, tipos y stats de la Mega antes de megaevolucionar (Raichu con Lightning Rod se ve
  como No Guard). Afecta a E, F, I, J y K por igual. Entra al plan de mejoramiento como corrección de la observación,
  con reentrenamiento.

- **G/H en M-D (§5.52, fase P3, post hoc).** La memoria de serie de G 8 da +3,4 pts sobre G 5.2 en M-D (GS3 − G3; en M-C
  fue +1,78). H queda −2,9 pts debajo de G contra el nivel 3 y −2,4 contra el nivel 0, lo que adelanta H-D1. Trick Room es
  la peor clase propia de G 8 y H 2.3 en todos sus brazos, lo que adelanta parte de G-D1 (terreno no es de las peores).
  Las semillas que quedan colgadas en salas cerradas (hasta ~3 h) piden un plazo por semilla en las colas de G/H.

- **I/J/K y la Conclusión (§5.53–§5.54, P2 y P4, post hoc).** I lidera la Conclusión aunque queda −6,1 debajo de su
  control. El control (F + 1M pasos) no jugó la Conclusión, así que lo más probable es que el millón de pasos extra explique
  el lugar de I, y no el archivo QD. El equipo propio de clima es la peor fila de I, F, J, K, G y H (pierde sobre todo
  contra el tailwind rival). La partida 3 de la serie es la peor de todos los agentes fuertes.
- **Mega y memoria de serie de F (§5.55, posterior al corte por la enmienda B).** `obs_mega_live` no pasa la no
  inferioridad: los efectos son ≈ 0, pero las cotas son anchas. La memoria de serie no muestra efecto en Reg M-D (−1,2 pts
  en series). Ninguna cambia a F. El BC vigente pasa a ser el m3 de `mdbase4`.
- **Apagado del servidor (18-12 18:59 → 21-12 08:42) y caída del acceso hasta el 22-12.** La Conclusión y la Mega
  terminaron después del corte. El plan de la Conclusión (R = 8) ya estaba fijado antes del apagado.

## 7. Historial

| Versión | Fecha | Cambio |
|---|---|---|
| 0.1 | 2026-12-12 | Primera versión: hipótesis FODA de A–K, indicadores, criterios y formato del plan de mejoramiento. Pre-registrada antes de medir el corte (protocolo §4.54). |
| 0.1.1 | 2026-12-12 | §6: observaciones post hoc de md3 (§5.48) y mdbase (§5.49) sobre F. Sin cambios en las hipótesis. |
| 0.1.2 | 2026-12-13 | §4: veredictos de F de la fase P1 (§5.50 del protocolo), con nota sobre el IC aproximado; §6: observaciones post hoc de F. Sin cambios en las hipótesis. |
| 0.1.3 | 2026-12-13 | §5: acción aprobada después del corte (especialista TR frente a ajuste fino de F). Sin cambios en las hipótesis. |
| 0.1.4 | 2026-12-14 | §4: veredictos de E de la fase P1 (§5.51 del protocolo); §6: observación post hoc de E. Sin cambios en las hipótesis. |
| 0.1.5 | 2026-12-16 | §6: observación post hoc de la megapiedra en la observación (partida online). Sin cambios en las hipótesis. |
| 0.1.6 | 2026-12-17 | §4: veredictos de G y H de la fase P3 (§5.52 del protocolo); §6: observación post hoc de G/H en M-D. Sin cambios en las hipótesis. |
| 0.2 | 2026-12-22 | Cierre del corte: §4 con los veredictos de P2 (§5.53, I/J/K) y P4 (§5.54, Conclusión 2.0; bootstrap por series sobre `series/*.jsonl`, 1 000 réplicas); §5 con el plan de mejoramiento por agente (sin ejecutar: necesita el OK del usuario); §6 con observaciones post hoc de I/J/K, la Conclusión y §4.56 (§5.55, posterior al corte). Sin cambios en las hipótesis. |
| 0.3 | 2026-12-23 | §5: orden acordado después del corte (primero BC, luego F, autojuego aplazado). Sin cambios en las hipótesis. |
| 0.4 | 2026-12-24 | §5: autojuego preparado (§4.68) y propuesta de entradas nuevas a partir del ladder. Sin cambios en las hipótesis. |
| 0.5 | 2026-12-26 | §5: entradas nuevas de F preparadas (§4.69), sin encolar. Sin cambios en las hipótesis. |
| 0.6 | 2026-12-26 | §5: BC reajustado y pool v6 (§4.70, encolada) y recompensa de F (§4.71, sin encolar). Sin cambios en las hipótesis. |
| 0.7 | 2026-12-26 | §5: BC por arquetipo (§4.72, sin encolar). Sin cambios en las hipótesis. |
| 0.8 | 2026-12-26 | §5: §4.68, §4.69 y §4.71 encoladas en cadena; revisión de qué debilidades de F cubre la cola y cuáles no. Sin cambios en las hipótesis. |
| 0.9 | 2026-12-27 | §5: examen del ladder y diagnóstico del inicio; plan para la vista previa de F, sin OK. Sin cambios en las hipótesis. |
| 0.10 | 2026-12-27 | §5: §4.73 (vista previa de F) preparada, sin encolar. Sin cambios en las hipótesis. |
| 0.11 | 2026-12-30 | §5: resultado del autojuego (protocolo §5.67): sin mejora, no adoptado; F cambia menos de Pokémon. Sin cambios en las hipótesis. |
| 0.12 | 2026-12-31 | §5: resultado de las entradas nuevas (protocolo §5.68): sin mejora, no adoptadas. Sin cambios en las hipótesis. |
