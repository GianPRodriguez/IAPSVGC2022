# Baseline 5: BC (imitador humano)

| **Versión** | **0.63** (§4.70 medida: combate nuevo y pool v6, protocolo §5.65; copias por arquetipo medidas y no adoptadas, protocolo §5.66; reajuste con partidas nuevas y pool v6 encolado, §31 y protocolo §4.70; BC avanzado medido y no adoptado, §30 y protocolo §5.60 y §5.62; punto de partida: BC de §29, protocolo §5.59) |
|---|---|
| Rol | Baseline 5: rival de entrenamiento de PPO / DDQN y rival de evaluación (métrica secundaria fija) |
| Rival interno | `human_bc` |
| Plan | [`plan_arquetipos_rl_v5.md`](plan_arquetipos_rl_v5.md) §5 |

## 1. Qué es

Una red neuronal profunda entrenada por **aprendizaje supervisado** (*behavioral cloning*) con decisiones humanas
de repeticiones públicas de Showdown del formato Reg M-C.

- **Entrada:** la observación del jugador, la misma que usan nuestros agentes, incluida la memoria de serie BO3.
- **Salida:** la probabilidad de cada acción para los dos activos, más una cabeza de vista previa (qué 4 lleva y
  con cuáles abre).
- **Pérdida:** entropía cruzada contra la acción humana.
- No usa recompensa, no juega mientras aprende y no es PPO ni DDQN. Puede reutilizar la arquitectura del actor de
  PPO sin la cabeza de valor (`load_bc_weights`).

## 2. Datos (decisiones del usuario, 02-12-2026)

| Decisión | Valor |
|---|---|
| Formatos y rating | BO3 `gen9championsvgc2026regmcbo3` con rating ≥ 1300; BO1 `gen9championsvgc2026regmc` con rating ≥ 1500 (se guarda el rating para comparar después ≥ 1500 con ≥ 1600 sin volver a descargar) |
| Volumen | BO3: 8 167 series con rating ≥ 1300 en todo el archivo (136 323 repeticiones); se baja la mitad superior (≥ 1357, 4 091 series, ~9 900 partidas). BO1: cortado por el usuario (87 % sin hoja abierta), 55 partidas |
| Hoja abierta | Obligatoria: deben venir los dos `\|showteam\|`; si falta uno, la partida se descarta |
| Stat points | La hoja no trae EVs / IVs. Se usa un **reparto estándar por set** (de nuestro pool o, si no está, el más común), marcado como aproximación |
| Perspectivas | Las dos, con peso por rating del jugador |
| Privacidad | Solo ids anónimos `anon_<hmac-sha256(sal, toid(nombre))[:12]>`. La sal queda local en el servidor y nunca se sube. Se borran chat, entradas y salidas, html, raw, inactividad, avatar y mensajes de abandono (que antes se registran como `fin`). User-Agent genérico y pausas entre pedidos. Los datos viven en el servidor (`~/iapsvgc_data/human_replays/`), no en el repo |

**Recolector** (`showdown/human_bc/collect.py`):
1. **Índice:** recorre `search.json?format=…&before=<uploadtime>` hasta agotar el archivo y guarda id, fecha y
   rating de las que pasan el umbral.
2. **Descarga:** baja `/<id>.json`, exige la hoja abierta, anonimiza y guarda en `replays.jsonl.gz` con los
   metadatos: serie, número de partida, largo de la serie, ratings, ganador, turnos y `fin` (normal, abandono o
   tiempo). Las descartadas van a `skipped.jsonl` con su motivo: `sin_ots`, `residuo` (quedó un nombre) o
   `no_existe`.
- Es reanudable (`index_state.json`, `done_ids.txt`).
- Las partidas de una serie BO3 se enlazan por `|uhtml|bestof|` (`/game-bestof3-<formato>-<id de serie>`).
- **Rating en BO3** (medido el 02-12-2026 con 250 repeticiones recientes, 110 series): el índice de Showdown solo
  pone rating a la partida que **decide** la serie (partida 1: 1 de 102 con rating; partida 3: 45 de 46). Las líneas
  `|player|` sí traen el rating de cada jugador en todas las partidas. Por eso en BO3 el recolector indexa todas las
  filas, con un hash anónimo de la pareja, y por cada partida decisiva con rating ≥ 1300 baja también las partidas
  anteriores de esa serie: misma pareja, id entre el de la serie y el de la decisiva, y el id de serie se comprueba
  en el log. Todas llevan `rating_serie`.
- Consecuencia: las ~6 867 «BO3 ≥ 1300» del recuento son **series**, no partidas. Con ~2,4 partidas por serie
  serían ~16 000 partidas BO3, unas 2,4 veces lo estimado.
- **Mitad superior** (decisión del usuario, 02-12-2026): de las elegibles se baja solo la mitad con rating más alto
  (`--top-frac 0.5`), de mayor a menor; el corte efectivo queda en `collect_summary.json`. Motivo: empezó Reg M-D y
  no conviene invertir mucho tiempo en Reg M-C.
- La sal es una sola para BO1 y BO3, así que un jugador tiene el mismo id en los dos formatos y la división por
  jugador vale entre formatos.

### 2.1 Auditoría de prueba (02-12-2026, 2 049 partidas BO3 descargadas a esa hora)

| Medida | Valor |
|---|---|
| Rating de la serie | mín. 1452 / mediana 1488 / p90 1564 (las primeras bajadas son las de rating más alto) |
| Turnos | mediana 7, p10 4; 2,2 % con menos de 3 turnos |
| Fin | 21,7 % por abandono, 0,2 % por tiempo |
| Series | 850; el 98,1 % tiene la partida 1; partidas por serie: 1 → 20, 2 → 461, 3 → 369 |
| Jugadores anónimos | 242. El más frecuente está en el 10,8 % de las apariciones y los 6 primeros suman ~35 %. Uno de los 12 primeros se declara bot en el nombre (2,5 %) |
| Arquetipos (equipo-partida) | tailwind 42,5 %, clima 25,3 %, terreno 12,2 %, trick room 11,2 %, sin plan 8,9 % |
| Vocabulario | 62,7 % de las partidas tienen los dos equipos dentro del vocabulario de la vista previa. Lo que queda fuera es sobre todo habilidades (Trace, Snow Cloak, Weak Armor, Solar Power…) y algunas especies o Megas (Ceruledge, Dragapult, Talonflame, Scizorite…) |
| Legalidad Reg M-C | 464 de 465 equipos únicos son legales (99,8 %) |

**Decisiones derivadas** (aprobadas por el usuario el 02-12-2026):
1. **Fuera de vocabulario:** no descartar esas partidas, porque se perdería el 37 %. La observación ya mapea lo
   desconocido al índice 0 y conserva del dex los tipos, las estadísticas y los movimientos. Solo se descarta si
   un token no existe en el dex. Esto cambia la decisión técnica «descartar fuera de vocabulario» de §3.
2. **Bots:** se descarta solo la perspectiva del jugador marcado como bot (`bots.json`); la del humano que jugó
   contra él se conserva.
3. **Concentración:** se limita el peso de cada jugador en el entrenamiento (por ejemplo, ningún jugador por encima
   del 3 % del peso total), para que el BC no imite a unas pocas personas.

## 3. Conversor (implementado: `showdown/human_bc/convert.py`, `build_dataset.py`)

**Reconstrucción.** Por cada partida y cada perspectiva se arma un `DoubleBattle` de poke-env con el mismo flujo del
entorno en vivo:
- las líneas del log entran por `parse_message`, y `|showteam|` se aplica como lo hace `Player`;
- en cada decisión se aplica un `|request|` **sintético** con lo que el jugador sabía de su equipo: hoja abierta,
  reparto estándar de stat points, PS reales a partir del porcentaje, PP gastados, bloqueos (objeto elección, Mofa,
  Otra Vez, Anulación, Chaleco Asalto, Gigatón / Luna Sangrienta seguidos) y Mega disponible;
- las posiciones a / b ocupan los índices 0 / 1 del lado aunque el Pokémon esté debilitado, como en Showdown;
- sin apodo en la hoja, el nombre en batalla es la especie base (Indeedee-F → «Indeedee»).

La observación sale de `snapshot_from_battle` → `build_observation` y las máscaras de `pe_autoregressive_masks`.
Es la observación de PPO v4: 6 401 dimensiones, con memoria de serie y corrección de habilidades. El daño sale de la
calculadora real (en la prueba, 1 414 de 1 414 observaciones, 0 de respaldo).

**Etiquetas**, leídas de los eventos del turno siguiente, **como conjunto de acciones compatibles** (multi-hot dentro
de la máscara; la pérdida será −log Σ p(a) sobre el conjunto):

| Caso | Etiqueta |
|---|---|
| Cambio antes del primer movimiento del turno | Ese cambio (índice por identidad en `available_switches`) |
| Movimiento sin `[from]` (se excluyen Danza, Instrucción y rebotes) | Movimiento + objetivo; con `\|-mega\|` en el turno, variante Mega |
| Movimiento con objetivo no visible (p. ej. Sucker Punch que falla) | Ese movimiento con cualquier objetivo legal |
| `\|cant\|`, cayó o lo sacaron antes de actuar | Desconocida (no entra en la pérdida) |
| Cambio forzado (tras KO, pivote, Botón Escape) | Decisión aparte con `forceSwitch` |

**Sin fuga de información:** la observación usa solo los eventos anteriores a la decisión.

**Validación con datos reales** (200 series, 481 partidas, 918 perspectivas, 7 697 decisiones):
- **legalidad de las etiquetas: 99,9 % en el slot 0 y 100 % en el slot 1**;
- 0,17 s por perspectiva y proceso, así que el conjunto completo tarda unos minutos con 24 procesos;
- casos residuales «no disponible»: 34 movimientos y 8 cambios (apodos raros, casos sueltos).

**Salida** (`~/iapsvgc_data/human_bc_dataset/`):
- `turnos_NNN.npz`: obs float16, máscaras empaquetadas, etiquetas, jugador, rating, split, tipo, turno, clase de
  arquetipo, partida de la serie y fecha;
- `preview.jsonl.gz`: hojas, abridores y llevados;
- `convert_report.md`.

**Política de datos:**
- Se excluyen las partidas de menos de 3 turnos. En un abandono se descarta el último turno.
- Se excluye la perspectiva de los bots.
- División 80 / 10 / 10 por jugador anónimo (hash estable).

**Cola:** `scripts/server/human_bc_queue.sh` (descarga → auditoría → bots → conversión).

### 3.1 Diseño previo (referencia)


Reconstruye cada turno **solo con lo que veía ese jugador**: su hoja, la hoja abierta del rival y los eventos
públicos. Nunca usa la acción del rival en el mismo turno.

- Las partidas fuera de vocabulario **no** se descartan: lo desconocido va al índice 0 y conserva las features del dex
  (decisión 1 de §2.1). Solo se descarta un token que no exista en el dex. Se reporta la cobertura.
- Se descarta la perspectiva de los jugadores marcados como bot (`bots.json`); la del rival humano se conserva.
- El peso de cada jugador en el entrenamiento se limita a ~3 % del total.
- Se excluyen las de menos de 3 turnos. En un abandono se descarta el último turno.
- Memoria de serie: se enlazan las partidas 1–3 de cada serie BO3.
- División en entrenamiento, validación y prueba por jugador anonimizado y por fecha.

## 4. Modelo y uso

**Entrenamiento** (implementado: `showdown/human_bc/train_bc.py`, `bc_report.py`, cola
`scripts/server/human_bc_train_queue.sh`):
- **Red:** la `ActorCritic` de PPO con la observación de PPO v4. Se guarda con `PPOAgent.save`, así que el checkpoint
  se carga como uno de PPO.
- **Pérdida:** −log Σ p(a) sobre el conjunto etiquetado. El slot 2 se condiciona en la acción del slot 1 (forzado del
  maestro).
- **Pesos por muestra:** rating en [1, 2], tope del 3 % por jugador, balance de arquetipos (inverso de la raíz de la
  frecuencia). Se aplican con muestreo ponderado.
- **Variantes y selección:** 4 variantes (desde cero o desde PPO v4; todas las decisiones o la mitad superior por
  rating) y selección por menor NLL de validación. Criterios de aceptación en el protocolo §4.26.
- **Sin etiqueta de arquetipo en la entrada:** desvío del diseño inicial, explicado en §4.26.

**Vista previa** (implementado: `showdown/human_bc/preview_bc.py`, cola `scripts/server/human_bc_preview_queue.sh`):
- **Red:** la de la vista previa de PPO (`PreviewActorCritic`, obs v2.1 con habilidades, máscara canónica de 90
  formaciones). Se guarda con `PreviewPPOAgent.save`, así que carga como cualquier vista previa congelada.
- **Entrada:** hoja propia completa, con el reparto estándar de stat points, y hoja rival pública, ambas de
  `preview.jsonl.gz`. El orden de la hoja propia es el del equipo, el que indexa `/team`.
- **Etiqueta = conjunto:** formaciones cuyo par de abridores es el observado y cuya reserva contiene a los llevados
  vistos. Si la partida terminó antes de que entraran los 4, la reserva queda abierta. Pérdida −log Σ p(a) y los
  mismos pesos que en combate.
- **Variantes:** `cero` y `v21b` (arranque desde la vista previa de PPO v4). Se elige la de menor NLL de validación.
  Métricas: NLL, top-1, top-1 de abridores, azar y por clase. Referencia: la vista previa de PPO v4 sobre la misma
  prueba.
- **Sin condicionar a la serie:** la fila no guarda qué trajo el rival en partidas previas. Es lo mismo que hace
  PPO por defecto (`PREVIEW_SERIES_CONDITION` apagado).

**Copias por arquetipo** (criterio 3 de §4.26; implementado: `class_finetune.py`, `train_bc.py --only-class`,
cola `scripts/server/human_bc_class_queue.sh` tras `BC_DONE`):
- se afina solo para las clases con ≥ 300 slots en prueba que queden bajo 0,8 × el top-1 global;
- la copia arranca del BC elegido y se entrena solo con esa clase (lr 1e-4, hasta 20 épocas, paciencia 3);
- la copia que cumple el criterio en su clase va a `elegido/clases/<clase>/bc.pt`;
- informe en `clases_report.md`.

**Rival vivo `human_bc`** (implementado: `showdown/human_bc/foe.py`, `teams.py`; registrado en
`pokeenv_backend.LIVE_OPPONENTS` y en las listas de rivales de PPO / DDQN):
- **Combate:** `HUMAN_BC_CHECKPOINT`, por defecto `~/iapsvgc_runs/human_bc/elegido/bc.pt`, cargado como checkpoint
  de PPO. **Muestrea** a τ = `HUMAN_BC_TEMPERATURE` (1,0) con la máscara de acciones ilegales.
- **Vista previa:** `HUMAN_BC_PREVIEW`, con sorteo a τ = 1. Sin ella, la vista previa de PPO por defecto, también
  con sorteo.
- **Equipos (no es espejo):** con probabilidad `HUMAN_BC_HUMAN_TEAMS` (0,5) usa un equipo humano legal de
  `human_teams.json` (`HUMAN_BC_TEAMS`), con nombres del dex y reparto estándar. Si no, usa el del pool. Esto vale
  solo en los grupos de entrenamiento: en validación y evaluación usa el pool, para comparar con los demás rivales
  sobre los mismos equipos (fase B, H-BC1).
- **Memoria de serie propia:** en modo BO3 el entorno le pasa cada partida terminada vista desde su lado (protocolo
  idéntico, rol y resultado invertidos) y la reinicia al empezar otra serie. La copia de la memoria se toma al
  empezar cada partida.
- **Recursos:** CPU y un hilo de torch, como el rival PPO congelado.
- **Copias por arquetipo:** si existe `<HUMAN_BC_CLASS_DIR>/<clase>/bc.pt` (por defecto `clases/` junto al
  checkpoint), el rival usa esa copia cuando su equipo es de esa clase. El entorno le pasa el equipo con
  `set_team_meta`. `policy_diag` registra cuántas partidas jugó con cada modelo.
- **Prueba de entrenamiento** (02-12-2026, en el servidor, con un BC sin entrenar y 200 equipos humanos de 100
  repeticiones): PPO v4 entrenó 40 000 pasos con 8 entornos, 20 000 contra `human_bc` (equipos humanos con
  probabilidad 0,5) y 20 000 contra el nivel 4.
  - Resultado: rc 0, 0 reinicios, 0 discrepancias de estado del rival y 0 caídas de la calculadora.
  - Velocidad: ~77 pasos/s contra el BC y ~79 contra el nivel 4. El BC en CPU no frena el entrenamiento, así que la
    mezcla está lista para cuando se apruebe.
- **Comprobación sin servidor:** la cola de vista previa construye el rival con el BC elegido, la vista previa y los
  equipos humanos. Las partidas en vivo (fase B) esperan el OK del usuario.

**Diseño de uso** (decidido antes de implementar; lo de arriba lo concreta):


- **Un BC general**, con muestreo balanceado por arquetipo y una etiqueta de arquetipo en la entrada. Si un
  arquetipo queda corto en la validación, se afina una copia solo con sus partidas.
- **Cómo elige al jugar:** muestrea su distribución (τ = 1) con máscara de acciones ilegales.
- **Equipos como rival:** nuestro pool (separación 200 / 100) y equipos humanos de las repeticiones que superen la
  validación de legalidad.
- **Validación antes de usarlo** (se pre-registra en el protocolo):
  - acierto top-1 / top-3 en el conjunto de prueba, general y por arquetipo;
  - hábitos dentro del rango humano;
  - frecuencia de activación del plan frente a las personas;
  - PPO v4 contra el BC y contra el nivel 4, por arquetipo;
  - BO1 ≥ 1500 frente a ≥ 1600.

## 5. Variantes (protocolo §4.27)

Mismo BC (`cero_todo`); solo cambian cómo elige al jugar y la vista previa. Implementado en `foe.py`:
- `HUMAN_BC_TEMPERATURE`: temperatura del combate. 0 = determinista (la acción más probable).
- `HUMAN_BC_PREVIEW_MODE`:
  - `bc`: la cabeza del BC con sorteo;
  - `bc_greedy`: su formación más probable;
  - `arq`: la regla de arquetipos del nivel 3 (`greedy_joint.archetypes.preview_order` sobre el orden de daño). Si
    falla, cuenta el error y cae a la cabeza del BC.

La rejilla tiene 12 variantes (4 temperaturas × 3 vistas previas). Se elige en `val` con `variant_select.py` y se
confirma con la fase B en `eval` (cola `human_bc_variant_queue.sh`; `human_bc_phase_b_queue.sh` acepta `BC_TAU`,
`BC_PREVIEW_MODE`, `OUT`, `MARK`, `WAIT`, `REPORT_COPY` y `LABEL`).

## 6. Híbrido BC + regla de plan (protocolo §4.29)

`HUMAN_BC_PLAN` en `foe.py`:
- `tr`: si el plan del equipo (`archetypes.choose_plan`) es trick room, no está activo y un activo puede usarlo, ese
  hueco usa Trick Room;
- `plan`: lo mismo con el movimiento que pone cualquier plan (Trick Room, Tailwind, clima o campo).

El otro hueco lo elige la red, condicionada a esa acción (máscara reducida a la acción forzada en `agent.act`). Las
decisiones forzadas se cuentan en `plan_counts` (`policy_diag`: `rival_decisiones.human_bc.plan`). Los errores se
cuentan y el BC juega sin la regla.

Elección en `val` con `hybrid_select.py` y fase B en `eval` (cola `human_bc_hybrid_queue.sh`; la fase B acepta
`BC_PLAN`). El diagnóstico de trick room (`tr_diag.py`, `context_diag.tr_opportunities`) mide oportunidades e intentos
con la misma función en humanos y en vivo.

## 7. Banda de hábitos (protocolo §4.30)

`habit_band.py`. Por defecto rige la banda de §4.26 (personas en la web). Con `HUMAN_BC_HABIT_BAND=<json>` rige la de
la escalera: P25–P75 de las tasas por jugador (≥ 100 acciones), con el mismo contador. La usan `phase_b_report.py`
(criterio 4) y `variant_select.band_distance`. Cola: `human_bc_band2_queue.sh`.

## 8. Calibración, forma de elegir y tablero de cierre (protocolo §4.31)

- `tr_calib.py`: reconstruye las situaciones humanas con el gancho `convert_perspective(on_turn=...)`. Calcula por
  forma de elegir (τ, top-p) la probabilidad de Trick Room en las situaciones en que se podía poner, Protect y cambios
  esperados, y la cobertura de las jugadas humanas.
- `closure_report.py`: tablero de cierre con los indicadores de la fase A, la imitación conservada y la fase B. Si todos
  cumplen, lo dice; si no, lista lo que falta.

## 9. Tablero en dos niveles y paso 3 (protocolo §4.32)

- `closure_report.py`: el nivel 1 suma la sección 6b de `phase_b_report.py` (H-BC1 de DDQN v3 en clima / trick room y
  de PPO v4 en tailwind; la cola de la fase B corre `cls_ddqn_*` con `EXTENDED=1`). El nivel 2 se lee de `--nivel2`; sin
  ese JSON sus 7 indicadores salen sin datos y el tablero no cierra.
- Paso 3 (implementado, 0.17):
  - `plan_obs.py`: bloque de 11 rasgos al final de la obs (clase de plan propia, campo del plan activo, por hueco si
    puede poner el plan, turno 1 / 2, rating). El conversor lo añade con `RL_OBS_PLAN=1`; el rival lo añade si el
    checkpoint tiene `plan_obs`. PPO y DDQN no cambian (`PPOConfig.plan_obs = False`).
  - `train_bc.py`: `--plan-obs`, `--rating-cond` (rating normalizado con el mínimo y máximo de entrenamiento; juega con
    el P90 de entrenamiento) y `--only-class` con varias clases. El ajuste fino guarda `val_todo`, la NLL en todo `val`,
    para el desempate.
  - `foe.py`: sorteo recortado `HUMAN_BC_TOP_P` (solo con τ > 0).
  - `tr_calib.py --split val`: con el rating real de cada jugador si el modelo se condiciona.
  - `step3_select.py`: `modelos` aplica la fase A con NLL ≤ 1,372 y elige por la razón de Trick Room en `val`; `forma`
    elige entre τ = 1 y top-p 0,95 en vivo en `val`.
  - `closure_report.py`: fila de NLL de prueba en Imitación y `--bc-result` del modelo elegido.
  - Cola `human_bc_step3_queue.sh`: conjunto → M1 / M2 / M3 → calibración → elección → humo → forma en `val` → fase B
    en `eval` (`fase_b_v5`) → tablero. Marca `STEP3_DONE`.

## 10. Paso 4: piKL (protocolo §4.33)

- `foe.py`, con `HUMAN_BC_PIKL_LAMBDA = λ`: en cada turno sin cambio forzado, π ∝ p_BC(a₁, a₂) · exp((Q − max Q) / λ).
  - p_BC es el BC a τ = 1, autorregresivo, sobre los pares legales.
  - Q sale de un evaluador interno del nivel 4 (`GreedyJointPlayer` sin conexión) mediante `joint._SCORE_SINK`, que
    copia los puntajes de todos los pares sin cambiar la decisión del nivel 4.
  - Los pares se casan por (movimiento, objetivo normalizado); la mega no entra. Los pares sin puntaje reciben la media
    ponderada por p_BC.
  - Contadores en `pikl_counts`: decisiones, con puntajes, en el núcleo 0,95 del BC, sin puntajes, errores. Salen en
    `rival_decisiones.human_bc.pikl` y en la sección 0 del informe de la fase B.
- `step4_select.py`: elige λ en `val` (cobertura ≥ 90 %, banda, menor victoria de PPO v4 en clima + TR).
- Cola `human_bc_step4_queue.sh`: humo estricto → rejilla de λ en `val` → fase B en `eval` (`fase_b_v6`) → tablero.
  Marca `STEP4_DONE`.

## 11. Baseline 5 híbrido (protocolo §4.34)

Decisión del usuario: el baseline 5 puede ser un híbrido BC + regla de plan, y se cierra solo con el tablero de dos
niveles completo.
- `hybrid_board_select.py`: 5 candidatos (M3 con top-p 0,95 × regla `tr` / `plan` × vista previa `bc` / `arq`, más
  `htr_arq`), elegidos en `val` por 6 chequeos alineados con el tablero.
- `foe.py`: con la regla activa, el hueco libre usa la forma de elegir del BC, top-p incluido.
- `phase_b_report.py`: % de decisiones forzadas por la regla (descriptivo).
- Cola `human_bc_hybrid_board_queue.sh`: humo → `val` → fase B en `eval` (`fase_b_v7`) → tablero. Marca
  `HYBRID_BOARD_DONE`.

## 12. Nivel 2 con el híbrido (protocolo §4.35)

- Brazos C5 / BC5 desde PPO v4 y DDQN v3, +1M pasos, s0–s2. En BC5 el híbrido `k_tr_arq` se desbloquea primero, con
  peso 0,892 (25 % de los pasos).
- Rivales de evaluación no vistos: H 2.3 (`mcts_h`, nuevo rival de evaluación en `pokeenv_backend`, validado como los
  heurísticos; no entra al entrenamiento) y `htr_arq`.
- `level2_report.py`: pares por semilla, clase, rival e índice; McNemar para N2a; cota pareada del 95 % para N2b y
  N2c. Escribe `nivel2.json` para `closure_report --nivel2`.
- Cola `human_bc_level2_queue.sh` (salida `~/iapsvgc_runs/bc_nivel2`, marca `LEVEL2_DONE`).
- **Resultado (§5.35, 05-12-2026):** N2a ❌ en las dos familias (PPO +0,5 pts, DDQN −0,8). PPO cumple N2b / N2c;
  DDQN no (cotas −2,60 / −7,59). Tablero 16 de 27: el baseline 5 no se cierra.

## 13. Diagnóstico del nivel 2 (protocolo §4.36)

- Sin entrenamientos nuevos. `level2_diag.py` lee `bc_nivel2`:
  - D1: dosis de partidas con el plan rival activo en C5 / BC5;
  - D2: contrajuego;
  - D3: vista previa;
  - D5: curva contra `k_tr_arq` con checkpoints intermedios;
  - D6: observación;
  - D7: poder.
- Escribe `diagnostico.md` / `diagnostico.json`.
- `obs_check.py` (`policy_diag --obs-check`) compara el bloque de campo con el estado crudo de poke-env, los contadores de
  turnos y las banderas de utilidad del rival.
- Cola `human_bc_level2_diag_queue.sh`: reanudable, marca `DIAG_DONE`.
- **Resultado (§5.36):**
  - la dosis alcanza;
  - no hubo contrajuego;
  - causas, por evidencia: observación (turnos del campo en 0, sin señal del plan), vista previa congelada (los
    abridores pesan 20–49 pts), PPO aprende contra el compañero (+9,3) sin transferir, DDQN no aprende.

## 14. BC6: observación del plan rival + vista previa contra arquetipos (protocolo §4.37)

- Intervención 1 en PPO / DDQN (rl_env_spec v1.39 §3.g): turnos restantes del campo y bloque de plan del rival
  (11 rasgos), por configuración del checkpoint, con arranque que no cambia la función.
- Intervención 2: una vista previa por familia (`pv6_ppo`, `pv6_ddqn`), piloto = BC6 s0 de esa familia, rival nivel 4
  con equipos por `arq4_weights`, desde la v2.1b, 100 actualizaciones en `fit`.
- Cola `human_bc_bc6_queue.sh` (salida `~/iapsvgc_runs/bc6`, reanudable, marca `BC6_DONE`): reutiliza C5 / BC5 de
  `bc_nivel2` con enlaces; informes con `L2_ARMS` (principal C5,BC6; cortes BC6v21,BC6 y BC5,BC6v21);
  `level2_diag` para D2 / D5 / D6 de BC6; tablero en `bc6/tablero` (`closure_report --out`), sin tocar el de §5.35.
- Por etapas (desvío declarado): primero solo PPO; DDQN solo si PPO cumple N2a y N2b.
- **Resultado (§5.37):** PPO no pasa. BC6 queda por debajo de C5 (N2a −7,1 pts; N2b cota −3,76; N2c cota −9,42), y
  DDQN no se corre. La vista previa se sobreajustó al nivel 4, y la observación + mezcla cuesta 8,4 pts en clima.
  Tablero de la etapa 1: 14 de 27; el oficial sigue en 16 de 27.
- **Por qué (§4.38 / §5.38):** la vista previa `pv6` se sobreajustó al nivel 4 (A ✅; interacción +8,6 pts). En clima no
  hay contrajuego inútil (B ❌), y la pérdida de la observación + mezcla se reparte entre clases. Post hoc: más Protect
  con el plan rival activo en trick room y tailwind. Analizador `bc6_ab.py`, logs con `policy_diag --save-replays`.

## 15. BC7: vista previa contra rivales variados y separación de la observación (protocolo §4.39)

- Parte P: vista previa `pv7` (piloto BC5 s0; rivales greedy_joint, nivel 3, nivel 4 y expectimax bayesiano en
  rotación con `PREVIEW_FOE_PILOT` en forma de lista), comparada con BC5 con la v2.1b.
- Parte O: BC6T (solo `--obs-field-turns 1`) y BC6P (solo `--obs-foe-plan 1`), con la receta de BC5 y la vista previa
  v2.1b, frente a BC5. Solo PPO.
- Cola `human_bc_bc7_queue.sh` (salida `~/iapsvgc_runs/bc7`, marca `BC7_DONE`; modo `TRAIN_PAR=2` disponible, no
  usado por CPU), informe `bc7_report.py`.
- **Resultado (§5.39):**
  - `pv7` no pasa la regla P: N2a +3,9 (p = 0,015), pero la cota de N2b es −1,514 > −1,5 ❌. Tampoco hay
    sobreajuste: la interacción es −2,8.
  - **BC6T mejora a BC5** (N2a +4,4, p = 0,006; N2b cota −1,40). Descriptivo: también supera a C5 (N2a +4,8,
    p = 0,003; N2b cota −0,55).
  - BC6P no mejora y retrocede en N2b (−2,7): el bloque del plan rival es lo que restó en BC6.
  - Los dos brazos producen la espera con Protect, así que esa conducta no explica la caída.
  - Tablero oficial: sigue 16 de 27 (BC6T sin DDQN ni N2c).

## 16. BC8: BC6T + `pv7`, réplica concurrente y series (protocolo §4.40)

- Antecedentes A1–A3 (`bc7_followup.py`):
  - BC6T s2 no mejora por trick room contra `htr_arq` (67 → 42 %), con el mayor aumento de Protect;
  - `pv7` intercambia H 2.3 por `htr_arq`, porque la mejor formación depende del piloto rival;
  - contra `htr_arq`, TR se activa en el 92 % de las partidas, y la derrota se asocia a poco daño a los demás.
- Sin entrenar, solo PPO. C5, BC5, BC6T y BC6Tpv7 se juegan de nuevo en una sola corrida (semillas de partida
  s + 1000): N2a con log y N2b para los 4; N2c para C5 y BC6T.
- Reglas: Q1 (BC6Tpv7 > BC6T), Q2 (BC6T > C5), Q3 (N2c de BC6T sin retroceso); Q2b secundaria (BC6T > BC5).
- Cola `human_bc_bc8_queue.sh` (salida `~/iapsvgc_runs/bc8`, puertos 8720–8725, marca `BC8_DONE`), informe
  `bc8_report.py`, prueba `tests/test_bc8.py`.
- **Resultado (§5.40):**
  - Q1 ❌: `pv7` resta sobre BC6T (−2,5; −16,7 contra H 2.3 en trick room).
  - Q2 ❌: BC6T frente a C5 da +2,2 (p = 0,10). BC6T es estable entre corridas (74,2 %); C5 subió de 69,4 a 71,9 %.
  - Q2b ✅: BC6T > BC5 se replica (+3,7, p = 0,012).
  - Q3 ✅: series +3,1, cota −1,25.
  - Tablero: sigue 16 de 27.

## 17. BC9: BC6T frente a C5 con corridas nuevas (protocolo §4.41)

- C5 y BC6T con semillas de entrenamiento 10–12, arrancando desde PPO v4 s0–s2 (no hay bases s3 / s4); +1M pasos con
  las recetas de §4.35 y §4.39.
- Evaluación con partidas nuevas: N2a con 120 partidas por celda, N2b, N2c.
- Regla R1 (réplica independiente): N2a p < 0,05 y N2b cota > −1,5. R2: N2c cota > −1,5. Las 6 corridas agrupadas son
  descriptivo. Es la última mirada de BC6T frente a C5.
- Cola `human_bc_bc9_queue.sh` (salida `~/iapsvgc_runs/bc9`, puertos 8730–8735, marca `BC9_DONE`), informe
  `bc9_report.py`, prueba `tests/test_bc9.py`.

## 18. BC10, opción D: currículo de trick room (protocolo §4.42)

- BC6TR = BC6T + `RL_TR_CURRICULUM=0.6` y `RL_TR_CURRICULUM_FOES=human_bc`: solo en las partidas contra el BC, el
  equipo rival es de clase trick room con probabilidad 0,6 (solo en entrenamiento; ~15 % de los pasos). Así la mejora
  es atribuible al BC. Correcciones declaradas antes de medir: la primera versión incluía también el nivel 3 / 4, con
  p = 0,4, y no comparaba con C5.
- 6 corridas (semillas 0, 1, 2, 10, 11, 12) frente a BC6T y C5 de las mismas semillas; los 18 checkpoints se evalúan
  de nuevo (N2a con 120 partidas por celda, N2b, N2c).
- Reglas:
  - R-D1: N2a trick room, p < 0,05;
  - R-D2: sin retroceso en N2a de 3 clases y en N2b;
  - **R-D3: C5 → BC6TR** (¿entrenar con el BC mejora a PPO ante arquetipos?).
  - El mecanismo se mide con `tr_phase`.
- Cola `human_bc_bc10_queue.sh` (espera a BC9; salida `~/iapsvgc_runs/bc10`, puertos 8740–8745, marca `BC10_DONE`),
  informe `bc10_report.py`, pruebas `test_tr_curriculum.py` / `test_bc10.py`.

## 19. BC11: regla de plan de tailwind en el compañero (protocolo §4.43)

- Nuevo modo `HUMAN_BC_PLAN=trtw`: fuerza Trick Room o Tailwind si es el plan del equipo; clima y campo quedan al BC.
  Con `tr` o sin variable, nada cambia.
- BC6TW = receta BC6T con el compañero `k_tw_arq` (`k_tr_arq` con `trtw`), sin currículo de TR.
- 6 corridas (semillas 0, 1, 2, 10, 11, 12) frente a BC6T y C5 de las mismas semillas, los 18 checkpoints evaluados de
  nuevo. Nuevo rival de evaluación `htw_arq` (`htr_arq` con `trtw`) en la clase tailwind (N2tw).
- Reglas:
  - R-W1: tailwind en N2a o en N2tw, con Holm;
  - R-W2: sin retroceso en N2a de 3 clases y en N2b;
  - R-W3: C5 → BC6TW.
  - Comprobación de la regla: tailwind rival activado ≥ 60 % contra `htw_arq`. El mecanismo se mide con `plan_phase`.
- Cola `human_bc_bc11_queue.sh` (espera a BC10; salida `~/iapsvgc_runs/bc11`, marca `BC11_DONE`; encolada el 05-12-2026, 20:59),
  informe `bc11_report.py`, pruebas `test_bc11.py` y `test_human_bc_hybrid.py`.
- **Resultado (§5.43, 06-12-2026):**
  - BC6TW no mejora a BC6T: R-W1 ❌ (tailwind +2,8, p = 0,030, Holm pedía < 0,025; contra `htw_arq` +3,5,
    p = 0,079). R-W2 ✅.
  - **R-W3 ✅: BC6TW > C5** (N2a +2,6, p = 0,0012; N2b cota 0,0).
  - Mecanismo: el Fake Out al que pone el tailwind casi se duplica (19 → 35–37 %).

## 20. Regla de apoyo al TR (anexo de §5.42)

- `HUMAN_BC_TR_SUPPORT=1` (apagada por defecto; solo con `HUMAN_BC_PLAN` tr / trtw / plan): mientras un hueco pone Trick
  Room, el otro hace Fake Out (primer turno en el campo) al rival más ofensivo que no sea Fantasma, o Follow Me /
  Rage Powder. Contadores `apoyo` / `apoyo_no_legal` en `plan_counts`.
- Motivo: 11 de 13 equipos TR de entrenamiento llevan Fake Out para proteger al que pone el TR, y la regla actual
  deja ese hueco al BC. Sin medir aún.

## 21. BC12: vista previa ante TR y apoyo al TR (protocolo §4.44)

- Base BC6TR (6 corridas de BC10).
- Parte T: vistas previas `pvC` / `pvTR` (`PREVIEW_TR_CURRICULUM` 0 / 0,5) desde v2.1b con el piloto BC6TR s0.
  Reglas: R-T1 (trick room), R-T2 (sin retroceso), R-T3 (atribución).
- Parte S: BC6TRS = BC6TR con el compañero `k_tr_arq` + `HUMAN_BC_TR_SUPPORT=1`. Reglas: R-S1, R-S2 y R-S3 (frente a C5).
- Cola `human_bc_bc12_queue.sh` (espera a BC11; salida `~/iapsvgc_runs/bc12`, marca `BC12_DONE`), informe
  `bc12_report.py`, prueba `test_bc12.py`.
- **Resultado (§5.44, 07-12-2026):** ninguna parte mejora.
  - Parte T: `pvTR` empeora trick room (−2,9) y todas las clases (N2a −4,2); la pérdida es del currículo (R-T3).
  - Parte S: BC6TRS empeora trick room (−2,8) y no supera a C5 (R-S3 +0,3).
  - md1 usa BC6TR sin apoyo y `pvMD` sin currículo.

## 22. Línea Reg M-D (protocolo §4.46)

Decisiones del usuario del 06-12-2026: entrenar en Reg M-D apenas termine la cola actual, sin quitar los equipos ni
las partidas de M-C, pero con más peso para M-D.

**Recolección M-D (segunda pasada, `run_collect_md2.sh`).**
- Umbrales: BO3 ≥ 1200 y BO1 ≥ 1400, **sin** el filtro de la mitad superior, con hoja abierta obligatoria y sin
  jugadores bot (mismo esquema que M-C, `audit_md/bots.json`: 2 bots entre 52 jugadores).
- Resultado: BO3 42 partidas decisivas nuevas + 54 previas de serie; BO1 20 nuevas (553 sin hoja abierta).
- Conversión con el conversor M-D (`CHAMPIONS_DEX=md` en el motor M-D, prueba en seco del 06-12): 119 partidas,
  226 perspectivas, **1 965 muestras** de 50 jugadores, legalidad de etiquetas 99,9 / 100 %, sin errores. Clases:
  tailwind 993, clima 441, sin plan 245, terreno 173, trick room 113 muestras.

**Pool de equipos v2** (`pool_v2.py`, `PS_TEAM_POOL=v2`).
- 300 equipos: 213 de M-C v1 (tope de 3 por grupo de clones), **47 de M-D** y **40 del regional de Las Vegas 2027**
  (M-C, candidatos agregados por decisión del usuario). 242 grupos de clones, 142 especies.
- Cuotas por grupos: ningún arquetipo pasa el 40 %; trick room y clima, al menos 15 % si hay candidatos. Grupos:
  tailwind 90, clima 49, trick room 37, terreno 36, sin plan 30.
- Separación: `train` 200 (31 M-D), `eval` 100 (16 M-D), `val` 30 (4 M-D), `fit` 170. Cada grupo de M-C conserva su
  lado de v1.
- El raspador de MetaVGC (`scrape_metavgc --reg md`) exige que el título o el slug nombre la regulación: MetaVGC
  etiqueta como `regd` a regionales que siguen siendo M-C (Las Vegas, Stuttgart, Frankfurt). De 534 equipos de Las
  Vegas, 533 validan en M-C (el otro es válido en el motor M-D).
- Ningún equipo del pool trae Heatran, Latias, Latios ni Tatsugiri: sus páginas no tenían los stat points completos.
  28 equipos M-D llevan Choice Band / Specs o Assault Vest.
- Las semanas siguientes, con más equipos M-D, se arma un v3 con las mismas reglas que reemplaza gradualmente M-C sin
  perder arquetipos ni especies.

**Pesos y rival.**
- Rival de entrenamiento con equipo M-D: probabilidad **0,3** (`PS_TEAM_MD_PROB`, solo `train` / `fit`).
- BC: M-D suma el **25 %** del peso de entrenamiento (`HUMAN_BC_MD_SHARE=0.25`). El peso por rating se normaliza dentro
  de cada regulación, con el tope de 3 % por jugador. Con 1 965 muestras (1,1 % del conjunto), cada muestra M-D pesa
  ~30 veces más que una M-C.
- **Rating M-D por percentil** (decisión del usuario, `HUMAN_BC_MD_RATING=percentil`, `train_bc.map_md_ratings`).
  Cada rating M-D se reemplaza por el cuantil de los ratings M-C de entrenamiento en su percentil dentro de M-D. Solo
  el split de entrenamiento sirve de referencia. Afecta al rating como entrada (`--rating-cond`) y a `--min-rating`;
  el original queda en `rating_crudo`. En los datos reales, la mediana M-D pasa de 1 298 a 1 444 (M-C: 1 440).

**Conjunto unido** (`merge_datasets.py`).
- Enlaces simbólicos a los fragmentos M-C (`human_bc_dataset_plan`) y M-D (`human_bc_dataset_plan_md`), renumerados.
- `preview.jsonl.gz` concatenado. Total: 177 686 muestras de combate (1 965 M-D) y 18 816 filas de vista previa
  (226 M-D).

**Vocabulario M-D en las vistas previas.**
- Para seguir entrenando una vista previa M-C con `PREVIEW_VOCAB=md`, los pesos se **ensanchan**
  (`team_preview_obs.widen_state_dict`, `load(..., widen=True)`, usado por `--init-from` y por `preview_bc --init`).
- Cada entrada nueva (especie, objeto o habilidad) recibe la columna del índice desconocido. Al arrancar, la red decide
  igual que con el adaptador (diferencia máxima de logits 4·10⁻⁶ sobre v2.1b con equipos M-D), pero las entradas
  nuevas tienen columnas propias que aprenden.
- Para jugar (cargar sin `widen`) se sigue usando el adaptador.
- La observación de combate queda en el formato M-C: PPO y el BC de combate ven las especies nuevas como desconocidas,
  aunque sí ven sus efectos.

**Validación del motor M-D** (06-12, equipo sintético con Heatran-Mega, Tatsugiri-Mega + Dondozo, Latias con Choice
Specs, Garchomp con Choice Band e Incineroar con Assault Vest; válido en `regmdbo3`).
- 24 partidas contra rivales M-D (`greedy_joint`, `mcts_h`, `human_bc`, `expectimax_bayesian`): sin errores.
- Se vieron 16 Heatran-Mega con 12 activaciones de Water Compaction, 4 Tatsugiri-Mega con 4 de Special Order,
  Commander con Dondozo y Order Up 17 veces. Los bloqueos de los objetos Choice los aplica el simulador.
- La capa `showdown/regulation.py` corrige `moves.json` y poke-env (parche de diciembre, Order Up, Doodle) y la
  habilidad de las Mega nuevas para las heurísticas.

**Cola preparada:** `md_line_queue.sh` (carpeta M-D; espera `BC13_DONE`; salida `~/iapsvgc_runs/md1`, marca `MD_DONE`,
puertos 8770–8775, calculadora en el puerto 8799 con caché propia). Informe `md_report.py`; reglas condicionales
`md_report --decide`. Pruebas: `test_md_dataset.py`, `test_preview_vocab_adapter.py`, `test_pool_v2.py`.

## 23. Línea Reg M-D, versión 2: BCMDW (protocolo §4.47)

- Pedido del usuario tras §5.43. **Preparada, no encolada.**
- BCMDW = receta BCMD de md1 con el compañero BC en `HUMAN_BC_PLAN=trtw` (el resto, incluida la configuración de
  `md1/decision.json`, igual).
- 6 corridas (semillas 0, 1, 2, 10, 11, 12) frente a BCMD y C5MD de md1, los 18 checkpoints evaluados de nuevo
  (semilla 35000 + 1000·índice).
- Nuevo rival de evaluación `htw_md` (`htr_md` con `trtw`) en la clase tailwind (N2tw).
- Reglas como en BC11: R-MW1 (tailwind, Holm), R-MW2 (sin retroceso), R-MW3 (frente a C5MD). Secundarias propias de
  v2: trick room sin retroceso y N2md.
- Cola `md2_line_queue.sh` (espera `MD_DONE ok` de md1; salida `~/iapsvgc_runs/md2`, marca `MD2_DONE`, puertos
  8780–8785), informe `md2_report.py` (reutiliza `bc11_report` con los brazos M-D), prueba `test_md2_report.py`.

## 24. Línea Reg M-D, versión 3: vista previa con efectos de campo (protocolo §4.48)

- Pedido del usuario tras el anexo a §5.44 ("opción 2"). **Preparada, no encolada.**
- `obs_field` (rl_env_spec v1.46): las matrices de daño y velocidad de la vista previa aplican el clima, el campo y
  las auras que pone cualquiera de los 12 Pokémon (Mega incluidas), ponderados por quién los pone.
- Intercambio de vista previa sobre los 6 checkpoints BCMD de md1: BCMDc (control sin efectos de campo; semilla 0 =
  `pvMD`) frente a BCMDF (`pvMDF`), 3 semillas de vista previa por brazo (corrida k → semilla k mód 10).
- Reglas: R-F1 (N2a clima), R-F2 (sin retroceso en N2a de las 3 clases y en N2b); secundarias: N2a de las 3 clases,
  N2sol (equipos que ponen sol), N2md y N2c. Mecanismo: formaciones y especies traídas.
- **Enmienda A** (tras §5.45, antes de medir): brazo de referencia BCMDv21 (v2.1b sin reentrenar), N2sol con 240
  partidas y dentro de R-F2, R-F3 (Primarina contra sol) y S-F5 frente a la v2.1b.
- Cola `md3_line_queue.sh` (espera `MD2_DONE`; salida `~/iapsvgc_runs/md3`, marca `MD3_DONE`, puertos libres en
  8790–8798), informe `md3_report.py`, pruebas `test_preview_field.py` y `test_md3_report.py`.

## 25. Robot espectador Reg M-D: sonda (09-12-2026)

Pedido del usuario: un robot sin Claude que mire partidas M-D en vivo y guarde las que cumplan los requisitos, para
sumar partidas al BC aunque los jugadores no suban la repetición. Decisiones del usuario:
- uso anonimizado y sin republicar;
- umbral sobre el mínimo de los dos jugadores;
- **OTS desde el inicio** (`showteam` de ambos antes del turno 1);
- correr indefinidamente con tope de disco;
- primero una sonda de solo lectura.

Sonda `live_probe.py` (invitado, sin cuenta, sin guardar nombres ni partidas), 31 min en el servidor, 09-12 a las
~03:30 (Lima):

| Formato | Batallas nuevas por hora | Cumplen el umbral, por hora | OTS antes del turno 1 (salas vistas) |
|---|---|---|---|
| BO3 (`…regmdbo3`, ≥ 1200: los dos en el ranking público, 500 jugadores ≥ 1228) | 207 | **8,3** | 1 de 1 (y 2 de 2 en la prueba local) |
| BO1 (`…regmd`, ≥ 1400 por `minElo`) | 1 329 | 55,9 | **0 de 3** (la recolección descartó el 97 % de BO1 M-D por no tener OTS) |

- Solo el BO3 da partidas útiles. En BO1, el filtro de OTS deja casi nada.
- A 8,3 por hora son unas 200 partidas BO3 por día, aunque la tasa variará según la hora. La recolección M-D completa
  juntó 99 partidas BO3 (unas 16 muestras por partida).
- La lista de salas BO3 no trae rating, así que el filtro usa el ranking público. Quedan fuera los jugadores entre 1200
  y 1228 y las batallas ocultas por sus jugadores.
- El espectador recibe el registro completo al entrar (incluido `showteam`) y lo sigue hasta `win`. Es el mismo
  registro que una repetición, compatible con el conversor.

## 26. Robot espectador Reg M-D: implementación (09-12-2026)

Pedido del usuario: "impleméntalo y déjalo listo para lanzar, solo considerar BO3, ya no BO1. Que el tope sea 10 GB".
La implementación no usa Claude ni red de pago. Es un proceso Python en el servidor que entra como invitado.

| Pieza | Qué hace |
|---|---|
| `showdown/human_bc/live_spectator.py` | Pide `roomlist` de `gen9championsvgc2026regmdbo3` cada 60 s, entra a las salas de jugadores del ranking público con ≥ 1200 (como mucho 20 a la vez, una cada 2 s) y sigue cada una hasta `win`. Al terminar la partida la filtra y la guarda |
| Filtros (`build_record`) | Rechaza la partida si: no terminó (`sin_fin`); no hay `showteam` de **ambos** antes del primer `|turn|` (`sin_ots_inicio`); faltan jugadores; queda algún nombre sin anonimizar (`residuo`); el mínimo de los dos ratings es menor que 1200 (`bajo_umbral`). El rating sale de `|player|` y, si falta, del ranking público (se refresca cada 10 min) |
| Anonimización | Usa la misma sal que la recolección (`human_replays/.salt`) y `anonymize` de `collect`, así que los ids `anon_…` coinciden con `md_bo3`. Descarta el chat; no se guardan nombres. `bots.json` marca cuentas con aspecto de robot por id anónimo |
| Salida (`--out`, por defecto `~/iapsvgc_data/human_replays/md_live`) | `replays.jsonl.gz` (un miembro gzip por partida, el mismo formato que la recolección, con `fuente: espectador`); `skipped.jsonl` con el motivo; `done_ids.txt` (deduplica, también contra `md_bo3`); `stats.json` por día; `live.log` |
| Tope de disco | Cuando la carpeta llega a **10 GB** escribe `CAP_REACHED` y se detiene. Al ritmo medido (unas 200 partidas por día) el tope tarda años en llenarse |
| `scripts/server/live_spectator_run.sh` | Usa `flock`, así que corre una sola copia. Reinicia el robot 60 s después de una caída; se reconecta con espera de 10 a 600 s. Corre con `nice 10`. Para con `touch <out>/STOP`. El comentario del script trae una línea `@reboot` de crontab, opcional |

Pruebas:

| Prueba | Resultado |
|---|---|
| `tests/test_live_spectator.py` (3) | ✅: anonimización sin nombres ni chat, filtros, respaldo con el ranking, guardado, deduplicación, bots, tope |
| Local, 15 min con umbral 1200 (de noche) | 9–20 salas en la lista, 0 que cumplan (pocos jugadores del ranking a esa hora). No es un fallo: la sonda midió 8,3 por hora de promedio |
| Local, 9 min con `--min-rating 0` (solo prueba) | 39 partidas guardadas, todas con `showteam` ×2 antes del turno 1, serie y partida completas, sin nombres |
| Conversor `build_dataset` sobre esas 39 | Sin errores: 70 perspectivas, 579 muestras; etiquetas legales 100 % (slot 0) y 99,8 % (slot 1) |

- Para usar estas partidas en un BC futuro: sumar `md_live` como carpeta de entrada, deduplicada por id contra
  `md_bo3`. Esto no cambia md1–md3 ni sus pre-registros.
- **Lanzado el 09-12-2026 a las 03:27** con el OK del usuario, desde la copia fija `~/iapsvgc_scratch/live/IAPSVGC2022` en 1f9026b, junto con una línea `@reboot` en el crontab del servidor para que vuelva solo tras un reinicio. El robot no publica nada, solo lee como espectador.

## 27. Más datos M-D, pool v3 y BC reentrenado (10-12-2026)

Pre-registro completo en el protocolo §4.51. Piezas:

| Pieza | Qué hace |
|---|---|
| `scripts/server/collect_md.sh` | Descarga incremental de BO3 ≥ 1200 y BO1 ≥ 1400 y de equipos M-D de MetaVGC; solo red |
| `human_bc/md_snapshot.py` | Foto congelada de robot + Showdown, sin repetidas, con bots unidos y hojas únicas sin datos de jugadores |
| `inference_sim/pool_v3.py` | Pool v3 con cuota por arquetipo (10–35 %) y grupo `eval_md`; vive fuera del repositorio |
| `train_bc` con `HUMAN_BC_CLASS_BALANCE=por_reg` | Balance por arquetipo dentro de cada regulación, piso de 15 % |
| `HUMAN_BC_VAL=cuota` | Parada temprana con la validación M-D ponderada por su cuota (el BC de md1 memorizó sus datos M-D) |
| `human_bc/bc_compare.py` | BC de md1 frente al nuevo en jugadores no vistos y regla R-B |
| `scripts/server/md_base_v3_queue.sh` | La cola completa |

Situación al 10-12-2026, antes de la descarga grande: 569 partidas M-D distintas (450 del robot) y 207 combinaciones de
especies: tailwind 89, sin plan 44, terreno 31, trick room 24, clima 19. Sin cuota, tailwind sería el 43 %.

**Cambios de movimientos en M-D (verificado el 10-12-2026).** El dex M-D coincide con el motor (PS `7aa073fb2`) en los 851
movimientos (potencia, precisión, tipo, categoría, prioridad, objetivo y efectos secundarios) y en tipos, estadísticas y
habilidades de las 424 especies legales. `showdown/regulation.py` lleva esos cambios a las heurísticas y a poke-env.

## 28. Base Reg M-D v5: BC solo M-D (23-12-2026, protocolo §4.59)

- **Datos:** solo Reg M-D, sin unión con M-C. La foto es `md_snapshot_v5`, con robot, `md_bo3` y `md_bo1`, sin
  repetidas y sin bots.
- **Receta:** la de §27 (m1 `--plan-obs`, m2 `--rating-cond`, m3 ajuste a clima/trick room, y vista previa desde
  v2.1b), con peso natural. No aplican `HUMAN_BC_MD_SHARE`, `HUMAN_BC_VAL=cuota` ni `HUMAN_BC_MD_RATING`: con
  `map_md_ratings`, sin filas M-C no cambia nada.
- **Equipos:** pool v5 con el armador `pool_v3` y rivales de entrenamiento solo M-D (`PS_TEAM_MD_PROB=1`).
  `showdown/rl/md_only_pool.py` informa los M-D por grupo.
- **Adopción:** directa, por decisión del usuario. `bc_compare` contra el vigente es descriptivo.
- **Pruebas:** `tests/test_md_base_v5.py` (4).

## 29. BC con M-C y ajuste M-D, y mejoras siguientes (23-12-2026, protocolo §4.60)

- **Conjunto:** `build_dataset.py` guarda `gano` (1 ganada, 0 perdida, −1 sin resultado) por decisión y por vista previa.
- **Peso:** `HUMAN_BC_LOSS_WEIGHT` en (0, 1], 1 por defecto. Con un valor menor que 1 y un conjunto sin la columna, falla.
- **Curva de datos:** `serie_u` (número estable por serie) y `HUMAN_BC_DATA_FRAC` en (0, 1] recortan solo el entrenamiento.
- **Brazos, reglas y salida:** protocolo §4.60.

Los diseños que quedaban aquí ya tienen código: §30 (memoria de turnos y vista previa), protocolo §4.63 (ancla) y §4.64 (G).

## 30. BC avanzado y ancla humana (23-12-2026, protocolo §4.62 y §4.63; §4.62 medida el 24-12, no se adopta)

- **Memoria de turnos** (`train_bc --turn-memory K`): la red recibe las últimas K decisiones de la partida, con la actual al final y
  ceros de relleno. Una atención pequeña (2 capas, 128) resume las anteriores y suma a la rama común; su salida empieza en cero.
- **Vista previa con contexto** (`preview_bc --ctx`, `preview_ctx.py`): 52 entradas con lo que trajo cada lado en las partidas previas,
  el marcador y el plan de cada equipo. En juego se usa con `HUMAN_BC_PREVIEW_MODE=bc`.
- **Base fija** (`--freeze-base`, protocolo §4.67): solo se entrena la rama nueva y la época 0 también compite.
- **En vivo:** `foe.py` apila el historial de la partida y toma el de la serie. Los BC anteriores siguen igual.
- **Imitador para el ancla:** `train_bc --like <F>` entrena una red con la forma y las entradas de F. `build_dataset` guarda
  `obs_flags.json` y el entrenamiento falla si las entradas del conjunto y de la red no coinciden.

## 31. BC reajustado con las partidas nuevas y pool v6 (26-12-2026, protocolo §4.70)

- **Partidas:** foto `md_snapshot_v6` = robot espectador + BO3 + BO1 descargadas hasta que termine §4.63. Misma receta que §29.
- **Equipos de la web:** `scrape_metavgc.append_from_sitemap` lee el índice completo de MetaVGC. El recorrido por enlaces veía unos 50
  equipos M-D de más de 2 600. Los repartos que la ficha no trae se completan con el estándar y quedan marcados (`sp_estimado`).
- **Diversidad:** `pool_v3 --near-cap 3`. Los grupos del pool v5 conservan su lado (`--prev`).
- **Salida:** `~/iapsvgc_runs/bc_ref/base_v7.env`; informe `bc_refresh_report.py`.
- **Resultado (28-12, §5.65):** entra el combate nuevo (NLL 1,395 → 1,382, p Holm = 0,0016); la vista previa nueva imita peor y sigue la
  anterior. `base_v7.env` lleva el pool v6 (1 998 equipos M-D).

## Historial

| Versión | Fecha | Cambio |
|---|---|---|
| **0.63** | 2026-12-28 | Resultado de §4.72, parte A (protocolo §5.66): ninguna copia por arquetipo adoptada; sigue el BC global. |
| **0.62** | 2026-12-28 | §31: resultado de §4.70 (protocolo §5.65): combate nuevo adoptado, vista previa sin cambio, pool v6. |
| **0.61** | 2026-12-26 | Copias por arquetipo (§4.26) con prueba propia (protocolo §4.72), sin encolar: `bc_class_queue.sh`, `bc_class_report.py`. Corregido: el rival no encontraba la copia de `trick_room`. Nunca hubo copias, así que no cambia ningún resultado. |
| **0.60** | 2026-12-26 | §31: BC reajustado con partidas nuevas y pool v6 (protocolo §4.70), encolado. |
| **0.59** | 2026-12-24 | §4.67 terminada (§5.62): la memoria de turnos no aporta; el contexto de la serie imita mejor la vista previa, pero pierde más series que la regla `arq`. Sigue el BC de §4.60 |
| **0.58** | 2026-12-24 | `--freeze-base` y cola de §4.67: solo se entrena la memoria de turnos o el contexto de la serie |
| **0.57** | 2026-12-24 | §4.62 terminada (§5.60): memoria de turnos y contexto de la serie no mejoran; las ramas casi no se entrenan al ajustar toda la red. Sigue el BC de §4.60 |
| **0.56** | 2026-12-24 | §4.60 terminada (§5.59): el combate pasa a M-C + ajuste M-D, la vista previa sigue solo M-D, y más partidas M-D ayudan. §4.62 encolada |
| **0.55** | 2026-12-23 | BC con memoria de turnos, vista previa con contexto de la serie e imitador con las entradas de F (§30, protocolo §4.62 y §4.63): código y colas, sin encolar |
| **0.54** | 2026-12-23 | Columna `gano`, `HUMAN_BC_LOSS_WEIGHT` y comparación solo M-D frente a M-C con ajuste M-D (§29, protocolo §4.60): prerregistro y cola, sin encolar |
| **0.53** | 2026-12-23 | Base M-D v5 solo M-D (§28, protocolo §4.59) |
| **0.52** | 2026-12-10 | Más datos M-D, pool v3 representativo por arquetipo y BC reentrenado con balance por regulación (§27, protocolo §4.51): pre-registro y cola |
| **0.51** | 2026-12-10 | Resultado de md2 (§23, protocolo §5.47): la regla de tailwind no mejora a BCMD (R-MW1 ❌); BCMDW supera a C5MD (R-MW3 ✅, +2,6, p = 0,0011). BCMD sigue como base |
| **0.50** | 2026-12-09 | Resultado de md1 (§22, protocolo §5.46): R-MD1 ❌ (N2a +1,3, p = 0,076); trick room +7,0, clima −2,8; reentrenar en M-D suma +3,8 frente a transferir (S-MD3 ✅) |
| **0.49** | 2026-12-09 | Robot espectador M-D implementado (§26): solo BO3, ≥ 1200 por el mínimo, OTS desde el inicio, tope de 10 GB; listo para lanzar |
| **0.48** | 2026-12-09 | Robot espectador M-D, sonda (§25): BO3 8,3 partidas por hora que cumplen ≥ 1200 con OTS desde el inicio; BO1 sin OTS |
| **0.47** | 2026-12-07 | Línea Reg M-D v3 (§24, protocolo §4.48): vista previa con efectos de campo (`obs_field`), intercambio de vista previa BCMDc → BCMDF sobre los checkpoints BCMD de md1, R-F1 / R-F2; cola `md3_line_queue.sh` preparada sin encolar |
| **0.46** | 2026-12-07 | Resultado de BC12 (§21, protocolo §5.44): R-T1 ❌ (`pvTR` −2,9 en trick room, −4,2 en las 3 clases), R-S1 ❌ (BC6TRS −2,8), R-S3 ❌. Las reglas condicionales de §4.46 dejan BC6TR y currículo 0 en md1 |
| **0.45** | 2026-12-06 | Línea Reg M-D v2 (§23, protocolo §4.47): BCMDW = receta BCMD + regla `trtw` en el compañero; rival `htw_md`; reglas R-MW1–R-MW3 y secundarias de trick room y N2md; cola `md2_line_queue.sh` preparada sin encolar |
| **0.44** | 2026-12-06 | Resultado de BC11 (§19, protocolo §5.43): R-W1 ❌ (tailwind +2,8, p = 0,030 con Holm), R-W2 ✅, **R-W3 ✅ BC6TW > C5** (+2,6, p = 0,0012). Fake Out al que pone el tailwind 19 → 35–37 % |
| **0.43** | 2026-12-06 | Línea Reg M-D (§22, protocolo §4.46): segunda recolección M-D con umbrales BO3 ≥ 1200 / BO1 ≥ 1400 sin mitad superior; pool v2 (213 M-C + 47 M-D + 40 Las Vegas); rival M-D al 30 %, cuota M-D 25 % en el BC, rating M-D por percentil; conjunto unido (1 965 muestras M-D); vista previa con pesos ensanchados al vocabulario M-D; validación del motor M-D; cola `md_line_queue.sh` con reglas condicionales sobre BC11 / BC12 |
| **0.42** | 2026-12-06 | **Reg M-D, primera pasada (terminó el 06-12 a las 14:42).** M-D empezó el 02-12, así que la escalera tiene 4 días. BO3: el índice trae 3.677 partidas, 1.297 con rating, repartidas así: 1.033 en 1000–1099, 224 en 1100–1199, 37 en 1200–1299 y solo **3 en ≥ 1300**. Con el corte de la mitad superior (1327) se baja **1 serie nueva**. BO1: 119 partidas con rating ≥ 1500; de las 60 de la mitad superior, las **60 son `sin_ots`** (en BO1 la hoja abierta es opcional), así que entran **0**. El cuello de botella no es la velocidad de descarga (la pasada tardó minutos) sino que la escalera todavía no madura. La pasada es acumulativa (`done_ids`), así que conviene repetirla periódicamente con los mismos filtros. **Arquetipo:** al indexar no se guarda ninguna etiqueta (el índice solo tiene id, rating y fecha). La clase se calcula después desde la hoja del equipo (`audit.plan_class` → `foe_pool._plan_class`, que usa `team_preview_obs._dex`). Para M-D hay que correrlo con `CHAMPIONS_DEX=md`, para que las Megas nuevas tengan su habilidad real (rl_env_spec v1.44). Validar los equipos M-D (`validate_regmc_teams`) necesita el Showdown actualizado (`7aa073fb2`), porque el fijado no tiene los formatos M-D (el nuevo sí conserva los de M-C, pero con la mecánica de M-D) |
| **0.41** | 2026-12-06 | Decisión del usuario: se lanza la recolección de **Reg M-D** con los mismos filtros que M-C. BO3 `gen9championsvgc2026regmdbo3` con rating ≥ 1300 y BO1 `gen9championsvgc2026regmd` con rating ≥ 1500, ambos con `--top-frac 0.5`. Se exige hoja abierta (`\|showteam\|`) de los dos jugadores; si no, se descarta como `sin_ots`. Salida `human_replays/md_bo3` y `md_bo1`, con la misma sal que M-C (mismo id anónimo por jugador en las dos regulaciones). Todavía no se usa para el BC (faltan el dex y los equipos M-D) |
| **0.40** | 2026-12-06 | BC12 pre-registrado (protocolo §4.44): vista previa ante TR y apoyo al TR |
| **0.39** | 2026-12-06 | Regla de apoyo al TR `HUMAN_BC_TR_SUPPORT` (apagada; anexo de protocolo §5.42) |
| **0.38** | 2026-12-06 | Resultados: BC9 (protocolo §5.41) BC6T > C5 en la réplica, p = 0,0514, no se confirma; BC10 (§5.42) currículo de TR no mejora a BC6T (R-D1 ❌), pero BC6TR > C5 (R-D3 ✅, +2,2, p = 0,005) |
| **0.37** | 2026-12-05 | Regla de plan de tailwind pre-registrada (protocolo §4.43): modo `trtw`, BC6TW, rival `htw_arq` |
| **0.36** | 2026-12-05 | Opción D pre-registrada (protocolo §4.42): currículo de trick room (BC6TR) |
| **0.35** | 2026-12-05 | BC9 pre-registrado (protocolo §4.41): corridas nuevas de C5 y BC6T, réplica independiente |
| **0.34** | 2026-12-05 | Resultado de BC8 (protocolo §5.40): BC6T > C5 no se confirma (+2,2, p = 0,10); BC6T > BC5 se replica; `pv7` resta; series sin retroceso |
| **0.33** | 2026-12-05 | BC8 pre-registrado y encolable (protocolo §4.40): análisis A1–A3, Q1–Q3 sin entrenar |
| **0.32** | 2026-12-05 | Resultado de BC7 (protocolo §5.39): `pv7` no pasa la regla P (N2b por 0,014 pts); BC6T mejora a BC5 y, en lo descriptivo, a C5; BC6P resta |
| **0.31** | 2026-12-05 | BC7 (protocolo §4.39): vista previa `pv7` contra rivales variados y brazos BC6T / BC6P; cola `human_bc_bc7_queue.sh`, informe `bc7_report.py` |
| **0.30** | 2026-12-05 | Por qué falló BC6 (protocolo §5.38): vista previa sobreajustada (A ✅), sin contrajuego inútil en clima (B ❌) |
| **0.29** | 2026-12-05 | Resultado de BC6, etapa 1 (protocolo §5.37): PPO no pasa la regla, DDQN no se corre |
| **0.28** | 2026-12-05 | BC6 implementado y encolado (§14, protocolo §4.37) |
| **0.27** | 2026-12-05 | Resultado del diagnóstico (protocolo §5.36): observación (turnos del campo en 0), vista previa congelada y decisiva, PPO aprende sin transferir, DDQN no aprende; la dosis no es el problema |
| **0.26** | 2026-12-05 | Diagnóstico del nivel 2 (§13, protocolo §4.36): `level2_diag.py`, `obs_check.py`, `policy_diag --obs-check`, cola `human_bc_level2_diag_queue.sh` |
| **0.25** | 2026-12-05 | Resultado del nivel 2 (protocolo §5.35): el híbrido en la mezcla no mejora a PPO ni a DDQN contra arquetipos no vistos (N2a ❌ en las dos); PPO cumple N2b / N2c, DDQN no. Tablero 16 de 27 |
| **0.24** | 2026-12-04 | Nivel 2 con `k_tr_arq` (§12, protocolo §4.35): implementado y encolado |
| **0.23** | 2026-12-04 | Resultados del híbrido (protocolo §5.34): `k_tr_arq`, tablero 14 de 27; falta clima, Protect y DDQN v3 en trick room |
| **0.22** | 2026-12-04 | Baseline 5 híbrido (§11, protocolo §4.34): implementado y encolado |
| **0.21** | 2026-12-04 | Resultados del paso 4 (protocolo §5.33): piKL λ = 25; hábitos fuera de la banda (3 %), planes y H-BC1 fallan; tablero 10 de 27. Plan pre-registrado agotado |
| **0.20** | 2026-12-04 | Paso 4, piKL (§10, protocolo §4.33): implementado y encolado |
| **0.19** | 2026-12-04 | Resultados del paso 3 (protocolo §5.32): M3 + top-p 0,95; imitación y calibración mejoran, pero la fase B falla (planes y H-BC1). Tablero 12 de 27 |
| **0.18** | 2026-12-04 | Primera corrida del paso 3 anulada: con el bloque de plan, `combat_encoder` caía al codificador plano. Corregido (el bloque va al segmento crudo) y relanzado |
| **0.17** | 2026-12-04 | Paso 3 implementado (§9) y encolado en el servidor (`human_bc_step3_queue.sh`) |
| **0.16** | 2026-12-04 | Tablero en dos niveles (§9, protocolo §4.32): 25 indicadores en total. Paso 3 pre-registrado |
| **0.15** | 2026-12-04 | Calibración (protocolo §5.31): Trick Room 0,73 × la frecuencia humana; turno 1: 29,5 frente a 54,5 %. top-p 0,95 conserva los hábitos. El mejor tablero es `htr_arq`, 13 de 15 |
| **0.14** | 2026-12-04 | Calibración y formas de elegir (§8, protocolo §4.31) y tablero de cierre con todos los indicadores |
| **0.13** | 2026-12-04 | Resultados con la banda de la escalera (protocolo §5.30): Protect 11,3–16,7 %, cambios 10,2–16,5 %. `htr_arq` y `hplan_arq` quedan por debajo en hábitos; `hplan_arq` falla H-BC1 en clima |
| **0.12** | 2026-12-02 | Banda de hábitos configurable (§7, protocolo §4.30): la de la escalera, P25–P75 por jugador, por decisión del usuario |
| **0.11** | 2026-12-02 | Resultados del híbrido (protocolo §5.29). `htr_arq` cumple H-BC1 (trick room +25,6 pts) pero falla el criterio 4 (cambios 9,5 %) y el criterio 5 en tailwind; no entra sin decisión del usuario |
| **0.10** | 2026-12-02 | Diagnóstico de trick room (protocolo §5.28: el BC lo usa en el 8 % de los turnos posibles, los humanos en el 22 %) e híbrido BC + regla de plan (§6, protocolo §4.29) |
| **0.9** | 2026-12-02 | Resultados de las variantes (protocolo §5.27). Elegida `t0_bc` por la regla 3; no pasa la fase B. Clima −4,0, trick room −10,9 y tailwind +11,4 pts frente al nivel 4; activa trick room en el 18 %. Los humanos de la escalera usan Protect en el 15,2 % y cambian en el 11,9 % (dato post hoc) |
| **0.8** | 2026-12-02 | Variantes (§5 y protocolo §4.27): temperatura 0 = determinista, vista previa `bc` / `bc_greedy` / `arq`, selección en `val` (`variant_select.py`) y fase B en `eval` (cola `human_bc_variant_queue.sh`) |
| **0.7** | 2026-12-02 | Resultados (protocolo §5.25). Fase A ✅: BC elegido `cero_todo`, top-1 48,8 % frente a 22,6 % por azar, NLL 1,32 frente a 3,07 de PPO v4, todas las clases ≥ 44 %. Vista previa: top-1 5,6 %. Fase B ❌: Protect 14,5 %, cambios 10,7 %, planes por debajo del nivel 4, PPO v4 le gana 87–90 % en clima / trick room (más que al nivel 4). No entra en la mezcla de entrenamiento |
| **0.6** | 2026-12-02 | Copias por arquetipo del criterio 3 (`class_finetune.py`, `--only-class`, cola `human_bc_class_queue.sh`); el rival elige la copia según la clase de su equipo; la fase B espera `CLASS_DONE` |
| **0.5** | 2026-12-02 | Fase B en vivo encolada (`human_bc_phase_b_queue.sh` tras `PREVIEW_DONE`; informe `phase_b_report.py`; `policy_diag --foe-class --paired` para pares por semilla y equipo; registra excepciones del rival). Diseño en el protocolo §4.26 |
| **0.4** | 2026-12-02 | Vista previa del BC (`preview_bc.py`: red de la vista previa de PPO, etiqueta por conjunto, variantes `cero` / `v21b`, selección por NLL de validación) y rival vivo `human_bc` (`foe.py`: muestreo a τ = 1, equipos humanos legales con probabilidad 0,5 solo en entrenamiento, memoria de serie propia, CPU); cola `human_bc_preview_queue.sh` tras `BC_DONE` |
| **0.3** | 2026-12-02 | Entrenamiento (`train_bc.py`): actor de PPO, pérdida por conjunto, pesos (rating, tope 3 % por jugador, balance de arquetipos), 4 variantes y selección por NLL de validación (`bc_report.py`); cola `human_bc_train_queue.sh`; pre-registro en el protocolo §4.26. Sin etiqueta de arquetipo en la entrada (ver §4.26, limitaciones) |
| **0.2** | 2026-12-02 | Conversor implementado y validado con datos reales (legalidad de etiquetas 99,9 / 100 %, obs de PPO v4 con calculadora real), etiquetas por conjunto, cola descarga → auditoría → bots → conversión |
| **0.1.4** | 2026-12-02 | El usuario aprueba las decisiones de §2.1: no descartar fuera de vocabulario (índice 0 + dex), descartar solo la perspectiva del bot, peso por jugador ≤ ~3 % |
| **0.1.3** | 2026-12-02 | BO1: el 87 % de las repeticiones no trae la hoja abierta (217 de 250); el usuario corta la descarga BO1 (quedan 55 partidas). La fuente es BO3: mitad superior, corte de rating 1357, 4 091 series, ~9 900 partidas, 100 % con hoja abierta. Auditoría de prueba (2 049 partidas BO3) y cola `human_bc_queue.sh` (auditoría y marca de bots al terminar la descarga). Hallazgos y propuestas en §2.1 |
| **0.1.2** | 2026-12-02 | Decisión del usuario: se baja solo la **mitad superior por rating** de las elegibles de cada formato (`--top-frac 0.5`: series BO3 con rating ≥ 1300 y partidas BO1 con rating ≥ 1500), en orden de rating descendente, para no invertir mucho tiempo en Reg M-C ahora que empezó Reg M-D. El corte efectivo se registra en `collect_summary.json` |
| **0.1.1** | 2026-12-02 | En BO3 el índice solo trae rating en la partida decisiva: el recolector indexa todo con un hash anónimo de la pareja y baja las partidas previas de cada serie con rating ≥ 1300 (id de serie comprobado). Sal compartida entre BO1 y BO3. Descarga completa lanzada en el servidor |
| **0.1** | 2026-12-02 | Decisiones del usuario (umbrales, hoja abierta, vista previa imitada, reparto estándar de stat points, equipos pool + humanos, rival de evaluación, las dos perspectivas con peso por rating, nombre BC) y recolector anonimizado reanudable con tests |
