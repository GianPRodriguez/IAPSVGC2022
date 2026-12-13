"""Textos educativos v2 (español): los 11 agentes A–K como pipelines preview → combate (Reg M-D).

Solo información básica para usuarios que quieren entender cómo funciona cada
agente. No cambia qué agentes se pueden ejecutar en Jugar / Laboratorio (eso
sigue en ``agents_es.AGENTS_V1``).

Fuente de verdad de los pares: ``showdown/inference_sim/conclusion_eval/pipelines.py``
y ``docs/SPECS_INDEX.md`` («Pipelines familiares»). Detalle técnico: specs en ``docs/``.
"""
from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# Familias
# ---------------------------------------------------------------------------

FAMILIES: Dict[str, Dict[str, str]] = {
    'heuristica': {
        'nombre': 'Heurísticos',
        'resumen': (
            'Reglas diseñadas a mano. No entrenan: su calidad depende de lo bien '
            'pensadas que estén las reglas. Cada uno trae su propio Team Preview.'
        ),
    },
    'aprendizaje': {
        'nombre': 'Aprendizaje por refuerzo',
        'resumen': (
            'Redes neuronales que aprenden jugando miles de partidas. Lo aprendido '
            'queda guardado en pesos; al jugar, deciden rápido.'
        ),
    },
    'planificacion': {
        'nombre': 'Planificación',
        'resumen': (
            'No guardan experiencia en pesos de combate: en cada turno imaginan '
            'muchas continuaciones y eligen la que mejor resiste. Piensan más por turno.'
        ),
    },
    'diversidad': {
        'nombre': 'Calidad–Diversidad (QD)',
        'resumen': (
            'En vez de un único campeón, entrenan un «museo» de estilos distintos y '
            'guardan el mejor de cada estilo. Al jugar se usa el mejor del museo.'
        ),
    },
}

# ---------------------------------------------------------------------------
# Team Preview (elegir 4 de 6 y los 2 que salen primero)
# ---------------------------------------------------------------------------

PREVIEWS: Dict[str, Dict[str, str]] = {
    'random': {
        'nombre': 'Preview aleatorio',
        'como': 'Elige 4 de los 6 Pokémon al azar, sin mirar tipos ni roles.',
        'entrena': 'No',
    },
    'greedy_solo': {
        'nombre': 'Preview por tipos (greedy)',
        'como': (
            'Prueba cada combinación de 4 y cada pareja de leads, y se queda con la '
            'que mejor cubre al rival en la tabla de tipos y mejor resiste sus '
            'ataques (con un pequeño desempate por estadísticas base).'
        ),
        'entrena': 'No',
    },
    'expectimax_bayesian': {
        # Histórico (≤ v1.6). Desde v1.7 Expectimax usa el preview por tipos (greedy_solo).
        'nombre': 'Preview por tipos + roles (descartado)',
        'como': (
            'Versión anterior del preview de Expectimax: además de los tipos premiaba '
            'roles de campo (Tailwind, Trick Room, Fake Out, redirección) y la calidad '
            'de los leads. Se descartó porque en las pruebas elegía peores equipos '
            '(−3,8 puntos frente al preview por tipos).'
        ),
        'entrena': 'No',
    },
    'team_preview_ppo': {
        'nombre': 'Preview Masked PPO',
        'como': (
            'Una red mira las dos hojas de equipo abiertas (OTS) y elige una de las '
            '360 formaciones posibles (qué 4 llevar y cuáles 2 salen primero). En Reg M-D '
            'también ve qué efectos de campo arma cada formación (clima, terreno, Trick Room, '
            'Tailwind). Aprende por refuerzo: si la partida se gana, esa elección se vuelve '
            'más probable. E y F comparten este preview.'
        ),
        'entrena': 'Sí (refuerzo, PPO)',
    },
    'team_preview_nash': {
        'nombre': 'Preview Payoff Nash',
        'como': (
            'Una red estima, para cada formación nuestra contra cada formación '
            'rival, qué tan favorable es el cruce. Luego un solver busca una mezcla '
            'de formaciones difícil de explotar (equilibrio de Nash), en vez de '
            'repetir siempre la misma.'
        ),
        'entrena': 'Sí (red supervisada + solver)',
    },
    'search': {
        'nombre': 'Preview por búsqueda',
        'como': (
            'Toma las mejores combinaciones de 4 según tipos y, para cada pareja de líderes, '
            'juega mentalmente unos turnos contra las formaciones más probables del rival '
            '(con el mismo simulador del combate). Se queda con la formación que mejor sale '
            'en promedio. G y H comparten este preview.'
        ),
        'entrena': 'No (simula en el momento)',
    },
    'team_preview_qd_pga': {
        'nombre': 'Preview QD-PGA',
        'como': (
            'Entrena un archivo de 100 «salas», cada una con la mejor política de '
            'preview para un estilo distinto. Las nuevas variantes salen de mutar '
            'una política o de mejorarla con PPO.'
        ),
        'entrena': 'Sí (calidad–diversidad)',
    },
}

# ---------------------------------------------------------------------------
# Los 11 agentes (letra → pipeline)
# ---------------------------------------------------------------------------

AGENT_LETTERS: List[str] = list('ABCDEFGHIJK')
# Agentes que hoy se pueden invitar a jugar en Reg M-D (E–K esperan sus versiones del corte del 20-12-2026).
PLAYABLE_LETTERS: List[str] = list('ABCD')

AGENTS_V2: Dict[str, Dict[str, object]] = {
    'A': {
        'id': 'random',
        'nombre': 'Aleatorio',
        'familia': 'heuristica',
        'preview': 'random',
        'preview_nombre': 'Selección aleatoria',
        'preview_como': 'Elige 4 de los 6 Pokémon y a los 2 titulares completamente al azar, sin evaluar tipos ni roles.',
        'combate': 'Aleatorio',
        'subtitulo': 'Tirar un dado entre todas las jugadas legales',
        'analogia': (
            'En ajedrez: listas los movimientos permitidos y eliges uno al azar, sin mirar si ganas piezas o dejas al '
            'rey expuesto.'
        ),
        'como_juega': (
            'En cada turno consulta qué movimientos y cambios permite Showdown y sortea uno de forma uniforme. No '
            'aprende ni mejora con el tiempo.'
        ),
        'entrena': 'No',
        'velocidad': 'Instantáneo',
        'fuerte': 'Sirve como línea base mínima: si un agente no le gana con claridad, hay un fallo en el sistema.',
        'debil': 'Carece por completo de estrategia o criterio.',
        'nota_tesis': 'Línea base uniforme sobre acciones legales; sin modelo de rival.',
        'spec': 'docs/random_spec.md',
    },
    'B': {
        'id': 'greedy_solo',
        'nombre': 'Greedy por Pokémon',
        'familia': 'heuristica',
        'preview': 'greedy_solo',
        'preview_nombre': 'Selección por tipos (greedy)',
        'preview_como': (
            'Evalúa todas las combinaciones posibles de 4 Pokémon y sus parejas de líderes, eligiendo la que mejor '
            'cobertura ofensiva y resistencia defensiva ofrece ante el equipo rival (con desempate por estadísticas '
            'base).'
        ),
        'combate': 'Greedy individual',
        'subtitulo': 'Maximizar el daño inmediato mirando una sola pieza',
        'analogia': (
            'En ajedrez: con cada pieza por separado, capturas lo que más puntos dé en este turno, ignorando el resto '
            'del tablero.'
        ),
        'como_juega': (
            'Cada Pokémon activo elige por separado el ataque que, según un cálculo rápido de daño, más castiga al '
            'rival en ese turno.'
        ),
        'entrena': 'No',
        'velocidad': 'Muy rápido',
        'fuerte': 'Directo, agresivo y determinista; castiga de inmediato los errores obvios del rival.',
        'debil': 'No coordina a sus dos Pokémon ni proyecta turnos futuros.',
        'nota_tesis': 'Heurística de daño por slot (factored); greedy T=1.',
        'spec': 'docs/greedy_solo_spec.md',
    },
    'C': {
        'id': 'greedy_joint',
        'nombre': 'Greedy en pareja',
        'familia': 'heuristica',
        'preview': 'greedy_solo',
        'preview_nombre': 'Selección por tipos (greedy)',
        'preview_como': (
            'Comparte el selector basado en tabla de tipos del agente B, eligiendo el cuarteto y los líderes con mejor '
            'cobertura y resistencia frente al equipo rival.'
        ),
        'combate': 'Greedy conjunto',
        'subtitulo': 'La mejor combinación de dos piezas en el turno actual',
        'analogia': (
            'En ajedrez: evalúas el alfil y el caballo en conjunto y eliges la pareja de jugadas que más puntos suma '
            'ahora.'
        ),
        'como_juega': (
            'Evalúa las combinaciones posibles de acciones entre sus dos Pokémon activos y se queda con la pareja que '
            'más daño y utilidad suma en el turno actual.'
        ),
        'entrena': 'No',
        'velocidad': 'Rápido',
        'fuerte': 'Coordina a ambos Pokémon: concentra el foco en un objetivo y evita el fuego amigo.',
        'debil': 'Sigue siendo «corto de vista»: solo optimiza el turno presente.',
        'nota_tesis': 'Argmax sobre pares de acciones legales (sinergia 2v2).',
        'spec': 'docs/greedy_joint_spec.md',
    },
    'D': {
        'id': 'expectimax_bayesian',
        'nombre': 'Expectimax',
        'familia': 'heuristica',
        'preview': 'greedy_solo',
        'preview_nombre': 'Selección por tipos (greedy)',
        'preview_como': (
            'Utiliza el mismo selector basado en tabla de tipos que B y C, por lo que toda su mejora proviene '
            'exclusivamente de su toma de decisiones en combate.'
        ),
        'combate': 'Expectimax bayesiano',
        'subtitulo': 'Evaluar las mejores ideas bajo incertidumbre',
        'analogia': (
            'En ajedrez: un asistente propone las mejores jugadas y tú verificas cuál sigue funcionando bien ante las '
            'distintas respuestas posibles del rival.'
        ),
        'como_juega': (
            'Toma las mejores parejas de jugadas filtradas por el greedy conjunto y las reevalúa promediando el azar '
            '(rangos de daño, precisión), los sets ocultos del rival y sus respuestas más probables.'
        ),
        'entrena': 'No (solo ajuste de parámetros)',
        'velocidad': 'Lento',
        'fuerte': 'Mucho más prudente: pondera protecciones, orden de velocidad y riesgo probabilístico.',
        'debil': 'Mantiene un horizonte de un solo turno y exige mayor tiempo de cómputo.',
        'nota_tesis': 'Expectimax 1-ply anclado a Top-K de Joint + creencias sobre sets.',
        'spec': 'docs/expectimax_bayesian_spec.md',
    },
    'E': {
        'id': 'ddqn',
        'nombre': 'DDQN',
        'familia': 'aprendizaje',
        'preview': 'team_preview_ppo',
        'preview_nombre': 'Masked PPO',
        'preview_como': (
            'Una red neuronal analiza ambas hojas de equipo abiertas (OTS) y selecciona una de las 360 formaciones '
            'posibles (qué 4 llevar y qué 2 salen primero). En Reg M-D incorpora además los efectos de campo que '
            'habilita cada formación (clima, terreno, Trick Room, Tailwind). Aprende por refuerzo premiando las '
            'elecciones que llevan a la victoria. Módulo compartido con F.'
        ),
        'combate': 'Double DQN',
        'subtitulo': 'Una tabla de valores aprendida jugando',
        'analogia': (
            'En ajedrez: un jugador que, tras miles de partidas, intuye cuánto vale cada jugada en cada posición y '
            'elige la más alta.'
        ),
        'como_juega': (
            'Una red estima cuánto conviene cada orden conjunta de los dos Pokémon (576 combinaciones) y ejecuta la '
            'mejor acción legal. Aprende reutilizando partidas almacenadas en memoria, estabilizada por una segunda red'
            ' «lenta» que evita sobreestimaciones.'
        ),
        'entrena': 'Sí (refuerzo basado en valor)',
        'velocidad': 'Rápido',
        'fuerte': 'Aprovecha grandes volúmenes de experiencia pasada y decide al instante en partida.',
        'debil': 'Depende de lo visto durante el entrenamiento; puede fallar en situaciones poco frecuentes.',
        'nota_tesis': 'Q-learning off-policy con replay, red online/target, salida joint 576.',
        'spec': 'docs/ddqn_spec.md',
    },
    'F': {
        'id': 'ppo',
        'nombre': 'PPO',
        'familia': 'aprendizaje',
        'preview': 'team_preview_ppo',
        'preview_nombre': 'Masked PPO',
        'preview_como': (
            'Comparte la misma red de selección entrenada por refuerzo que el agente E, eligiendo entre las 360 '
            'formaciones posibles a partir de las hojas de equipo abiertas y las sinergias de campo.'
        ),
        'combate': 'Masked PPO',
        'subtitulo': 'Una política que aprende qué jugar directamente',
        'analogia': (
            'En ajedrez: en lugar de puntuar cada jugada, el jugador desarrolla un estilo propio —«en esta posición '
            'suelo jugar esto»— y lo refina poco a poco.'
        ),
        'como_juega': (
            'La red decide primero la orden del Pokémon 1 y luego la del Pokémon 2 teniendo en cuenta la primera, '
            'ocultando las jugadas ilegales antes de elegir. Aprende de partidas recientes limitando cuánto cambia su '
            'política en cada paso.'
        ),
        'entrena': 'Sí (refuerzo basado en política)',
        'velocidad': 'Rápido',
        'fuerte': 'Aprendizaje estable y coordinación natural entre las dos órdenes del turno.',
        'debil': 'Necesita generar muchas partidas nuevas, ya que no reutiliza experiencia antigua.',
        'nota_tesis': 'PPO on-policy auto-regresivo slot1→slot2 con IAM y GAE.',
        'spec': 'docs/ppo_spec.md',
    },
    'G': {
        'id': 'mcts_puct',
        'nombre': 'MCTS + PUCT',
        'familia': 'planificacion',
        'preview': 'search',
        'preview_nombre': 'Selección por búsqueda',
        'preview_como': (
            'Filtra las mejores combinaciones de 4 según tabla de tipos y simula los primeros turnos de combate de cada'
            ' pareja de líderes frente a las formaciones rivales más probables, eligiendo la de mejor rendimiento '
            'promedio. Módulo compartido con H.'
        ),
        'combate': 'MCTS + PUCT',
        'subtitulo': 'Calcular múltiples variantes con el reloj en marcha',
        'analogia': (
            'En ajedrez: antes de mover calculas mentalmente muchas variantes; cuando se acaba el tiempo, eliges la '
            'línea que más veces salió bien en tu análisis.'
        ),
        'como_juega': (
            'En cada turno simula muchas continuaciones hacia adelante, equilibra explorar jugadas nuevas con '
            'profundizar en las prometedoras y ejecuta la más visitada. Al rival lo modela priorizando sus ataques más '
            'dañinos.'
        ),
        'entrena': 'No (presupuesto fijo de simulaciones)',
        'velocidad': 'Lento (según simulaciones)',
        'fuerte': 'Mira varios turnos adelante sin entrenamiento previo y con decisiones fáciles de interpretar.',
        'debil': 'Más simulaciones implican más tiempo; su modelo del rival es simple y no anticipa planes complejos.',
        'nota_tesis': 'MCTS open-loop con selección PUCT; sin gradientes en combate.',
        'spec': 'docs/mcts_puct_spec.md',
    },
    'H': {
        'id': 'mcts_puct_nash',
        'nombre': 'MCTS–Nash',
        'familia': 'planificacion',
        'preview': 'search',
        'preview_nombre': 'Selección por búsqueda',
        'preview_como': 'Comparte el selector basado en simulaciones de primeros turnos del agente G.',
        'combate': 'MCTS simultáneo + Nash',
        'subtitulo': 'Calcular variantes sabiendo que ambos mueven a la vez',
        'analogia': (
            'En piedra, papel o tijera: no basta con decidir «qué hago yo»; preguntas «si mezclo A y B y el rival '
            'responde bien, ¿quedo cubierto?».'
        ),
        'como_juega': (
            'Durante la búsqueda mantiene una tabla «mi jugada × jugada rival» con las mejores opciones de cada bando, '
            'la rellena mediante simulaciones y la resuelve buscando un equilibrio aproximado, reflejando que en VGC '
            'ambos eligen a la vez.'
        ),
        'entrena': 'No (presupuesto fijo de simulaciones)',
        'velocidad': 'Lento',
        'fuerte': 'Modela al oponente como un agente racional que también piensa y responde.',
        'debil': 'Mayor costo computacional por simulación y restricción a las mejores opciones candidatas.',
        'nota_tesis': 'SM-MCTS con matrices Top-K por nodo y backup del valor de Nash/FP.',
        'spec': 'docs/mcts_puct_nash_spec.md',
    },
    'I': {
        'id': 'qd_ppo',
        'nombre': 'QD-PPO',
        'familia': 'diversidad',
        'preview': 'team_preview_qd_pga',
        'preview_nombre': 'QD-PGA',
        'preview_como': (
            'Entrena un archivo de 100 «salas», cada una con la mejor política de selección inicial para un estilo '
            'distinto. Las nuevas variantes surgen de mutar una política o mejorarla con PPO. Módulo compartido por I, '
            'J y K.'
        ),
        'combate': 'QD-PPO',
        'subtitulo': 'Un museo de estilos optimizados con PPO',
        'analogia': (
            'En ajedrez: un club que conserva al mejor especialista de cada estilo (agresivo, posicional, defensivo…) y'
            ' entrena copias para superarlos.'
        ),
        'como_juega': (
            'Mantiene 100 casillas de estilo. En cada ciclo toma un campeón, entrena una copia con PPO y la guarda si '
            'supera al ocupante de su casilla. Al jugar despliega el mejor campeón de todo el archivo.'
        ),
        'entrena': 'Sí (calidad–diversidad + PPO)',
        'velocidad': 'Rápido',
        'fuerte': 'Explora múltiples formas de ganar en lugar de converger a un único estilo.',
        'debil': 'Entrenar todo el archivo es costoso, aunque al final solo se despliegue un campeón.',
        'nota_tesis': 'MAP-Elites 10×10 con PPO como operador de mejora.',
        'spec': 'docs/qd_ppo_spec.md',
    },
    'J': {
        'id': 'qd_pga',
        'nombre': 'QD-PGA',
        'familia': 'diversidad',
        'preview': 'team_preview_qd_pga',
        'preview_nombre': 'QD-PGA',
        'preview_como': 'Comparte el archivo de 100 estilos de selección inicial entrenado con QD-PGA junto con I y K.',
        'combate': 'QD-PGA',
        'subtitulo': 'Museo de estilos: saltos al azar más mejora dirigida',
        'analogia': (
            'En ajedrez: a veces pruebas una apertura rara por curiosidad y otras pules mediante estudio la línea que '
            'ya dominas.'
        ),
        'como_juega': (
            'Opera igual que QD-PPO, pero cada copia nueva surge, mitad y mitad, de una mutación aleatoria '
            '(exploración) o de una mejora con PPO (explotación), evaluadas por un «crítico» compartido.'
        ),
        'entrena': 'Sí (calidad–diversidad híbrida)',
        'velocidad': 'Rápido',
        'fuerte': 'Las mutaciones permiten descubrir estilos de juego que el gradiente por sí solo no alcanza.',
        'debil': 'Las mutaciones aleatorias desperdician parte del presupuesto de entrenamiento.',
        'nota_tesis': 'PGA-MAP-Elites: mutación gaussiana / PPO, crítico compartido.',
        'spec': 'docs/qd_pga_map_elites_spec.md',
    },
    'K': {
        'id': 'qd_ppga',
        'nombre': 'QD-PPGA',
        'familia': 'diversidad',
        'preview': 'team_preview_qd_pga',
        'preview_nombre': 'QD-PGA',
        'preview_como': 'Comparte el archivo de 100 estilos de selección inicial entrenado con QD-PGA junto con I y J.',
        'combate': 'QD-PPGA',
        'subtitulo': 'Museo de estilos orientado a cubrir huecos',
        'analogia': (
            'En ajedrez: el club detecta qué estilos le faltan en su plantilla y pone a entrenar al jugador más '
            'parecido para cubrir ese vacío.'
        ),
        'como_juega': (
            'Prescinde de mutaciones: todas las copias se mejoran con PPO, pero la mitad de las veces elige como padre '
            'al campeón más cercano a una casilla vacía o débil para cubrir los estilos faltantes.'
        ),
        'entrena': 'Sí (calidad–diversidad dirigida por PPO)',
        'velocidad': 'Rápido',
        'fuerte': 'Combina mejora estable con presión explícita para cubrir estilos inexplorados.',
        'debil': 'Sin saltos aleatorios, su capacidad de exploración puede llegar menos lejos.',
        'nota_tesis': 'PPGA: emits solo PPO, padres por arborescencia hacia la frontera.',
        'spec': 'docs/qd_ppga_spec.md',
    },
}


def agent_title(letter: str) -> str:
    """Etiqueta corta, p. ej. «E · DDQN»."""
    return f'{letter} · {AGENTS_V2[letter]["nombre"]}'


def letters_by_family(family: str | None = None) -> List[str]:
    """Letras en orden A–K, filtradas por familia si se indica."""
    if not family:
        return list(AGENT_LETTERS)
    return [k for k in AGENT_LETTERS if AGENTS_V2[k]['familia'] == family]


# ---------------------------------------------------------------------------
# Cómo se juega una partida (explicación general de las dos decisiones)
# ---------------------------------------------------------------------------

PARTIDA: Dict[str, str] = {
    'preview': (
        'Antes de empezar, cada jugador ve los **6 Pokémon del rival** con su hoja abierta (Open Team '
        'Sheets: objetos, habilidades y movimientos, sin los Stat Points). Tiene unos segundos para '
        'elegir **qué 4 lleva** y **cuáles 2 salen primero** (los líderes): hay 360 formaciones posibles. '
        'Aquí se decide el plan: armar Trick Room, poner clima o Tailwind, o contrarrestar el plan del '
        'rival. En un BO3 se repite antes de cada juego, y se puede cambiar según lo visto.'
    ),
    'combate': (
        'Es VGC dobles: hay **2 Pokémon por lado** en el campo y **los dos jugadores eligen a la vez**, '
        'sin ver lo que hace el otro. Cada turno, cada uno de tus 2 Pokémon elige un movimiento y su '
        'objetivo, o cambiarse por uno de la banca; un Pokémon por partida puede Mega evolucionar. '
        'Luego se resuelve todo por velocidad y prioridad. Gana quien deja al rival sin Pokémon; la '
        'serie BO3 la gana quien gana 2 juegos.'
    ),
}

# ---------------------------------------------------------------------------
# Nota de tesis: cómo funciona por dentro (entradas, salidas y qué optimiza)
# ---------------------------------------------------------------------------

POR_DENTRO: Dict[str, str] = {
    'A': (
        'Entrada: lista de acciones legales que envía Showdown en cada turno. Salida: una acción por Pokémon sorteada '
        'con probabilidad uniforme. No optimiza ningún objetivo: movimientos clave como Protect o la Megaevolución solo'
        ' ocurren por puro azar. En el Team Preview sortea tanto el cuarteto como los líderes.'
    ),
    'B': (
        'Para cada Pokémon activo, la calculadora estima el daño esperado de cada ataque contra cada rival y selecciona'
        ' el de mayor impacto; los movimientos de estado reciben una puntuación fija. Las decisiones del Pokémon 1 y '
        'del Pokémon 2 son independientes entre sí. En el Team Preview evalúa las 15 combinaciones de 4 según cobertura'
        ' de tipos y resistencia frente a los 6 rivales.'
    ),
    'C': (
        'Evalúa los pares de acciones (Pokémon 1 × Pokémon 2), sumando daño esperado, KOs y utilidad táctica (Protect '
        'bajo amenaza, movimientos de apoyo), mientras penaliza el fuego amigo y el sobreataque a un rival que ya cae. '
        'Ejecuta el par de mayor puntaje del turno actual. Su «nivel» define cuánto conoce el plan de su propio equipo '
        '(clima, Trick Room); en la tesis se emplea como rival de referencia fijo.'
    ),
    'D': (
        'Toma los mejores pares candidatos del greedy conjunto y calcula su valor esperado promediando tres fuentes de '
        'incertidumbre: rangos de daño y precisión, los sets posibles del rival (creencias inferidas de la hoja abierta'
        ' y uso del metajuego) y sus respuestas probables. Ejecuta el par con mayor valor esperado tras un turno '
        '(búsqueda a profundidad 1).'
    ),
    'E': (
        'Observación: vector con ambos equipos (hojas abiertas), estado del campo, HP, contadores de turnos (Trick '
        'Room, Tailwind, clima) y daño calculado de cada movimiento. Salida: un valor estimado para cada una de las 576'
        ' órdenes conjuntas, ejecutando la legal de mayor valor. Entrena con Double DQN (memoria de repeticiones y red '
        'objetivo) frente a un currículo de rivales (imitación de humanos, aleatorio, greedy y expectimax), usando el '
        'Team Preview Masked PPO compartido con F en modo congelado.'
    ),
    'F': (
        'Comparte la misma observación que E. La red elige la orden del Pokémon 1 y, condicionada a ella, la del '
        'Pokémon 2; las acciones ilegales se enmascaran antes de muestrear. Entrena con PPO (on-policy, ventaja GAE y '
        'recorte del cambio) contra el mismo currículo de rivales que E, y conserva memoria de lo ocurrido en los '
        'juegos previos de la serie BO3.'
    ),
    'G': (
        'Ejecuta alrededor de 200 simulaciones por turno con su propio modelo del combate (daño real de calculadora, '
        'orden por velocidad y prioridad, Protect, Fake Out, Tailwind, Trick Room y estados). PUCT reparte las '
        'simulaciones entre jugadas prometedoras (con un prior por daño) y poco exploradas, ejecutando al final la más '
        'visitada. El rival se simula con una política suave ponderada por daño, manteniendo memoria de la serie BO3.'
    ),
    'H': (
        'Reutiliza el modelo del turno y el Team Preview de G. En la raíz construye una tabla con las mejores jugadas '
        'conjuntas de ambos bandos, la puebla con simulaciones y la resuelve mediante regret matching (equilibrio '
        'aproximado) para capturar la simultaneidad del turno. Integra además detección del arquetipo rival (Trick '
        'Room, clima) y memoria de la serie BO3.'
    ),
    'I': (
        'Parte de la arquitectura de combate de F. Mantiene un archivo MAP-Elites de 10 × 10 celdas indexado por dos '
        'rasgos de estilo (agresividad y concentración de foco). En cada iteración toma una élite, la mejora con PPO y '
        'la guarda si supera a la ocupante de su celda destino. En evaluación se despliega la élite seleccionada en '
        'validación.'
    ),
    'J': (
        'Como I, pero cada variante nueva se genera al 50 % mediante una mutación gaussiana de los pesos (exploración) '
        'y al 50 % mediante un paso de actualización PPO (mejora dirigida). Una red crítico compartida evalúa a todas '
        'las variantes.'
    ),
    'K': (
        'Como I, sin mutaciones: todas las variantes salen de PPO, seleccionando en el 50 % de las iteraciones como '
        'padre a la élite más cercana a una celda vacía o débil para cubrir los estilos que faltan en el archivo.'
    ),
}

# ---------------------------------------------------------------------------
# FODA resumido (hipótesis pre-registradas en docs/foda_agentes.md; se validan en el corte del 20-12)
# ---------------------------------------------------------------------------

_FODA_QD: Dict[str, str] = {
    'F': 'El archivo aporta diversidad conductual: múltiples estilos de juego en lugar de uno solo.',
    'O': (
        'Partir de un agente F más fuerte eleva a los tres; ciertas élites pueden rendir mejor ante arquetipos '
        'específicos.'
    ),
    'D': (
        'En M-C ninguno superó a su control (F con los mismos pasos); la élite elegida puede rendir menos en evaluación'
        ' que en validación.'
    ),
    'A': 'Las diferencias de orden entre I, J y K pueden deberse a ruido estadístico.',
}

FODA: Dict[str, Dict[str, str]] = {
    'A': {
        'F': 'Es el piso de la escala: tiene costo nulo y un comportamiento completamente conocido.',
        'O': '—',
        'D': 'Pierde la gran mayoría de las partidas.',
        'A': (
            'En formato BO3 y con Megaevoluciones, un rival débil puede regalarle partidas e introducir ruido en la '
            'escala.'
        ),
    },
    'B': {
        'F': 'Rápido y determinista: ofrece una línea base sólida y reproducible.',
        'O': '—',
        'D': (
            'No coordina acciones ni ejecuta planes: rinde peor con equipos de clima o Trick Room, quedando por debajo '
            'de C.'
        ),
        'A': '—',
    },
    'C': {
        'F': 'Coordina a sus dos Pokémon activos, superando claramente al agente B.',
        'O': (
            'Su versión consciente del plan de equipo (nivel 3) es la principal candidata para la siguiente etapa '
            'experimental.'
        ),
        'D': 'Sin conocer el plan del equipo, pilota de forma deficiente las estrategias de clima.',
        'A': '—',
    },
    'D': {
        'F': 'El mejor agente heurístico en combate (+2,8 puntos sobre C en M-C).',
        'O': '—',
        'D': 'Su techo está limitado por una evaluación manual a un turno: no alcanza a los agentes de búsqueda.',
        'A': 'Los planes complejos de M-D (Trick Room, clima) pueden reducir su ventaja frente a C.',
    },
    'E': {
        'F': 'Aprende rápido y reutiliza experiencia acumulada de partidas anteriores.',
        'O': 'El módulo de Team Preview aprendido le aporta mayor ganancia marginal que a F.',
        'D': 'Generaliza peor a equipos propios nuevos, abusa de Protect sin plan y queda por debajo de F.',
        'A': 'Al entrenar con 5 equipos propios distintos, el conocimiento aprendido por equipo se diluye.',
    },
    'F': {
        'F': 'El mejor agente de aprendizaje por refuerzo y el que mejor generaliza.',
        'O': 'Aprender a pilotar equipos propios con planes específicos (Trick Room, clima) usando el pool de 5 equipos.',
        'D': 'Pierde más contra Trick Room y rara vez interrumpe el plan rival (p. ej., con Fake Out al invocador).',
        'A': 'Escalar a 5 equipos puede penalizar su rendimiento frente a su versión entrenada en un solo equipo.',
    },
    'G': {
        'F': 'El agente más fuerte del conjunto; pilota cualquier arquetipo sin entrenamiento.',
        'O': 'Incorporar el plan propio en el Team Preview y en los cambios forzados (clima, terreno).',
        'D': 'Sus arquetipos más débiles son Trick Room y terreno; es lento (solo H tarda más).',
        'A': 'Fuera del laboratorio, el reloj del ladder limita el presupuesto de simulaciones.',
    },
    'H': {
        'F': 'Segundo mejor agente de búsqueda, superando a todos los de aprendizaje por refuerzo.',
        'O': 'Aprovechar la memoria de serie contra Trick Room y el plan propio en equipos de clima.',
        'D': 'Queda por debajo de G y requiere mayor tiempo de cómputo.',
        'A': 'Con las Megaevoluciones crece el árbol de acciones y la tabla de la raíz queda rala.',
    },
    'I': _FODA_QD,
    'J': _FODA_QD,
    'K': _FODA_QD,
}
