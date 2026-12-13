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
        'combate': 'Aleatorio',
        'subtitulo': 'Como tirar un dado entre jugadas legales',
        'analogia': (
            'En ajedrez: listas solo las jugadas permitidas y eliges una al azar. '
            'No miras si ganas material ni si dejas al rey expuesto.'
        ),
        'como_juega': (
            'Cada turno consulta qué movimientos y cambios permite Showdown y sortea '
            'uno. No aprende ni mejora con el tiempo.'
        ),
        'entrena': 'No',
        'velocidad': 'Instantáneo',
        'fuerte': 'Sirve de piso: si un agente no le gana con claridad, algo falla.',
        'debil': 'No tiene ningún plan.',
        'nota_tesis': 'Línea base uniforme sobre acciones legales; sin modelo de rival.',
        'spec': 'docs/random_spec.md',
    },
    'B': {
        'id': 'greedy_solo',
        'nombre': 'Greedy por Pokémon',
        'familia': 'heuristica',
        'preview': 'greedy_solo',
        'combate': 'Greedy solo',
        'subtitulo': 'Capturar lo más valioso… mirando una sola pieza',
        'analogia': (
            'En ajedrez: con la pieza que estás mirando, capturas lo que más puntos '
            'dé ahora, sin pensar en el resto del tablero.'
        ),
        'como_juega': (
            'Cada Pokémon activo elige por separado el ataque que, según un cálculo '
            'rápido de daño, más perjudica al rival en ese turno.'
        ),
        'entrena': 'No',
        'velocidad': 'Muy rápido',
        'fuerte': 'Agresivo y simple; castiga errores obvios.',
        'debil': 'No coordina a sus dos Pokémon ni piensa en turnos futuros.',
        'nota_tesis': 'Heurística de daño por slot (factored); greedy T=1.',
        'spec': 'docs/greedy_solo_spec.md',
    },
    'C': {
        'id': 'greedy_joint',
        'nombre': 'Greedy en pareja',
        'familia': 'heuristica',
        'preview': 'greedy_solo',
        'combate': 'Greedy joint',
        'subtitulo': 'La mejor jugada de dos piezas a la vez',
        'analogia': (
            'En ajedrez: miras el alfil y el caballo juntos y eliges la pareja de '
            'jugadas que más puntos da ahora.'
        ),
        'como_juega': (
            'Prueba combinaciones de lo que hacen sus dos Pokémon activos y se queda '
            'con la que más daño y utilidad suma en este turno. Comparte el preview '
            'por tipos del agente B.'
        ),
        'entrena': 'No',
        'velocidad': 'Rápido',
        'fuerte': 'Coordina mejor que B: foco en un objetivo, menos fuego amigo.',
        'debil': 'Sigue siendo «corto de vista»: solo mira el turno actual.',
        'nota_tesis': 'Argmax sobre pares de acciones legales (sinergia 2v2).',
        'spec': 'docs/greedy_joint_spec.md',
    },
    'D': {
        'id': 'expectimax_bayesian',
        'nombre': 'Expectimax',
        'familia': 'heuristica',
        'preview': 'greedy_solo',
        'combate': 'Expectimax bayesiano',
        'subtitulo': 'Revisar las mejores ideas bajo incertidumbre',
        'analogia': (
            'En ajedrez: un compañero propone sus mejores jugadas y tú compruebas '
            'cuál sigue siendo buena si el rival responde de una u otra forma.'
        ),
        'como_juega': (
            'Toma las mejores parejas de jugadas del greedy en pareja y las '
            're-evalúa promediando el azar (rangos de daño, precisión), los sets '
            'posibles del rival y cómo podría responder. Comparte el preview por '
            'tipos de los agentes B y C, así que su diferencia está solo en el combate.'
        ),
        'entrena': 'No (solo se ajustan sus parámetros)',
        'velocidad': 'Lento',
        'fuerte': 'Más prudente: considera protecciones, velocidad y la suerte.',
        'debil': 'Sigue mirando un solo turno; cuesta más tiempo de cálculo.',
        'nota_tesis': 'Expectimax 1-ply anclado a Top-K de Joint + creencias sobre sets.',
        'spec': 'docs/expectimax_bayesian_spec.md',
    },
    'E': {
        'id': 'ddqn',
        'nombre': 'DDQN',
        'familia': 'aprendizaje',
        'preview': 'team_preview_ppo',
        'combate': 'Double DQN',
        'subtitulo': 'Una tabla de valores aprendida jugando',
        'analogia': (
            'En ajedrez: un jugador que, tras miles de partidas, tiene una '
            'intuición de cuánto vale cada jugada en cada posición, y elige la de '
            'mayor valor.'
        ),
        'como_juega': (
            'Una red estima cuánto conviene cada orden conjunta de los dos Pokémon '
            '(576 combinaciones) y elige la mejor legal. Aprende reutilizando '
            'partidas pasadas guardadas en memoria; una segunda red «lenta» evita '
            'que sobrevalore jugadas.'
        ),
        'entrena': 'Sí (refuerzo, basado en valor)',
        'velocidad': 'Rápido al jugar',
        'fuerte': 'Aprovecha mucha experiencia vieja; decide al instante.',
        'debil': 'Depende de lo que vio entrenando; puede fallar en situaciones raras.',
        'nota_tesis': 'Q-learning off-policy con replay, red online/target, salida joint 576.',
        'spec': 'docs/ddqn_spec.md',
    },
    'F': {
        'id': 'ppo',
        'nombre': 'PPO',
        'familia': 'aprendizaje',
        'preview': 'team_preview_ppo',
        'combate': 'Masked PPO',
        'subtitulo': 'Una política que aprende qué jugar directamente',
        'analogia': (
            'En ajedrez: en vez de puntuar cada jugada, el jugador desarrolla un '
            'estilo — «en esta posición suelo jugar esto» — y lo corrige poco a poco.'
        ),
        'como_juega': (
            'La red decide primero la orden del Pokémon 1 y luego la del Pokémon 2 '
            'teniendo en cuenta la primera. Las jugadas ilegales se tapan antes de '
            'elegir. Aprende de partidas recientes y limita cuánto cambia en cada paso.'
        ),
        'entrena': 'Sí (refuerzo, basado en política)',
        'velocidad': 'Rápido al jugar',
        'fuerte': 'Aprendizaje estable; coordina las dos órdenes.',
        'debil': 'Necesita muchas partidas nuevas (no reutiliza las antiguas).',
        'nota_tesis': 'PPO on-policy auto-regresivo slot1→slot2 con IAM y GAE.',
        'spec': 'docs/ppo_spec.md',
    },
    'G': {
        'id': 'mcts_puct',
        'nombre': 'MCTS + PUCT',
        'familia': 'planificacion',
        'preview': 'search',
        'combate': 'MCTS + PUCT',
        'subtitulo': 'Calcular muchas variantes con el reloj en marcha',
        'analogia': (
            'En ajedrez: antes de mover juegas mentalmente muchas variantes; cuando '
            'se acaba el tiempo, eliges la línea que más veces salió bien en tu análisis.'
        ),
        'como_juega': (
            'En cada turno simula muchas continuaciones, reparte la búsqueda entre '
            'probar jugadas nuevas y profundizar en las prometedoras, y juega la más '
            'visitada. Al rival lo imagina eligiendo sobre todo sus ataques más dañinos.'
        ),
        'entrena': 'No (se fija el presupuesto de simulaciones)',
        'velocidad': 'Lento (depende del número de simulaciones)',
        'fuerte': 'Mira varios turnos adelante; fácil de interpretar.',
        'debil': 'Más simulaciones = más tiempo; su modelo del rival es simple (no anticipa planes).',
        'nota_tesis': 'MCTS open-loop con selección PUCT; sin gradientes en combate.',
        'spec': 'docs/mcts_puct_spec.md',
    },
    'H': {
        'id': 'mcts_puct_nash',
        'nombre': 'MCTS–Nash',
        'familia': 'planificacion',
        'preview': 'search',
        'combate': 'MCTS simultáneo + Nash',
        'subtitulo': 'Calcular variantes sabiendo que ambos mueven a la vez',
        'analogia': (
            'Como piedra-papel-tijera: no basta con «qué hago yo»; preguntas «si '
            'mezclo A y B y él responde bien, ¿quedo cubierto?».'
        ),
        'como_juega': (
            'Durante la búsqueda mantiene una tabla «mi jugada × su jugada» con '
            'las mejores opciones de cada lado, la rellena con simulaciones y la '
            'resume con un equilibrio aproximado, porque en VGC ambos eligen a la vez.'
        ),
        'entrena': 'No (se fija el presupuesto de simulaciones)',
        'velocidad': 'Lento',
        'fuerte': 'Modela al rival como alguien que también piensa.',
        'debil': 'Aún más costoso por simulación; solo considera las mejores opciones.',
        'nota_tesis': 'SM-MCTS con matrices Top-K por nodo y backup del valor de Nash/FP.',
        'spec': 'docs/mcts_puct_nash_spec.md',
    },
    'I': {
        'id': 'qd_ppo',
        'nombre': 'QD-PPO',
        'familia': 'diversidad',
        'preview': 'team_preview_qd_pga',
        'combate': 'QD-PPO',
        'subtitulo': 'Un museo de estilos, mejorados con PPO',
        'analogia': (
            'En ajedrez: un club que guarda al mejor jugador de cada estilo '
            '(agresivo, posicional, defensivo…) y entrena copias de ellos.'
        ),
        'como_juega': (
            'Mantiene 100 casillas de estilo. Toma un campeón, entrena una copia con '
            'PPO y la guarda si es mejor que el ocupante de su casilla. Al jugar usa '
            'el mejor de todo el archivo.'
        ),
        'entrena': 'Sí (calidad–diversidad + PPO)',
        'velocidad': 'Rápido al jugar',
        'fuerte': 'Explora muchas formas de ganar, no solo una.',
        'debil': 'Entrenar es costoso; al final solo despliega un campeón.',
        'nota_tesis': 'MAP-Elites 10×10 con PPO como operador de mejora.',
        'spec': 'docs/qd_ppo_spec.md',
    },
    'J': {
        'id': 'qd_pga',
        'nombre': 'QD-PGA',
        'familia': 'diversidad',
        'preview': 'team_preview_qd_pga',
        'combate': 'QD-PGA',
        'subtitulo': 'Museo de estilos: saltos al azar + mejora dirigida',
        'analogia': (
            'En ajedrez: a veces pruebas una apertura rara por curiosidad; otras, '
            'pules con estudio la que ya juegas.'
        ),
        'como_juega': (
            'Igual que QD-PPO, pero cada copia nueva sale, mitad y mitad, de una '
            'mutación aleatoria (exploración) o de una mejora con PPO. Todas '
            'comparten un mismo «crítico» que evalúa posiciones.'
        ),
        'entrena': 'Sí (calidad–diversidad híbrida)',
        'velocidad': 'Rápido al jugar',
        'fuerte': 'La mutación encuentra estilos que el gradiente no alcanza.',
        'debil': 'Las mutaciones a veces desperdician entrenamiento.',
        'nota_tesis': 'PGA-MAP-Elites: mutación gaussiana / PPO, crítico compartido.',
        'spec': 'docs/qd_pga_map_elites_spec.md',
    },
    'K': {
        'id': 'qd_ppga',
        'nombre': 'QD-PPGA',
        'familia': 'diversidad',
        'preview': 'team_preview_qd_pga',
        'combate': 'QD-PPGA',
        'subtitulo': 'Museo de estilos que busca llenar huecos',
        'analogia': (
            'En ajedrez: el club detecta qué estilos le faltan y pone a entrenar al '
            'jugador más parecido para cubrirlos.'
        ),
        'como_juega': (
            'Sin mutaciones: todas las copias se mejoran con PPO. La mitad de las '
            'veces elige como padre al campeón más cercano a una casilla vacía o '
            'débil, para cubrir estilos que faltan.'
        ),
        'entrena': 'Sí (calidad–diversidad, solo PPO)',
        'velocidad': 'Rápido al jugar',
        'fuerte': 'Mejora estable con presión explícita por cubrir estilos.',
        'debil': 'Sin saltos aleatorios, puede explorar menos lejos.',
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
        'Entrada: la lista de acciones legales que envía Showdown en cada turno. Salida: una acción por '
        'Pokémon, sorteada con la misma probabilidad. No optimiza nada: Protect o Mega solo ocurren si '
        'salen en el sorteo. En el preview sortea los 4 y los líderes.'
    ),
    'B': (
        'Para cada Pokémon activo, la calculadora de daño estima el daño de cada ataque contra cada '
        'rival, y el agente elige el mayor; los movimientos de estado reciben un puntaje fijo. Decide '
        'el Pokémon 1 y el Pokémon 2 por separado, sin mirar lo que hace el otro. En el preview prueba '
        'las 15 combinaciones de 4 y las puntúa por cobertura de tipos y resistencia a los 6 rivales.'
    ),
    'C': (
        'Evalúa los pares de acciones (Pokémon 1 × Pokémon 2) y suma daño esperado, KOs y utilidad '
        '(Protect si está amenazado, apoyo), y penaliza el fuego amigo y el ataque doble a un rival que '
        'ya cae. Juega el par de mayor puntaje del turno actual. Su «nivel» indica cuánto sabe del plan '
        'de su propio equipo (clima, Trick Room); en la tesis se usa como rival fijo.'
    ),
    'D': (
        'Toma los mejores pares del greedy en pareja y, para cada uno, promedia lo que puede pasar: '
        'rangos de daño y precisión, los sets posibles del rival (creencias a partir de la hoja abierta '
        'y del uso en el meta) y sus respuestas probables. Juega el par con mejor valor esperado tras '
        'un turno (búsqueda de una jugada).'
    ),
    'E': (
        'Observación: un vector con los dos equipos (hojas abiertas), el campo, los HP, los contadores '
        'de turnos (Trick Room, Tailwind, clima) y el daño calculado de cada movimiento. Salida: un '
        'valor para cada una de las 576 órdenes conjuntas; juega la legal de mayor valor. Entrena con '
        'Double DQN (memoria de repeticiones y red objetivo) contra un currículo de rivales: imitación '
        'de humanos, aleatorio, greedy y expectimax. Preview: el Masked PPO compartido con F, congelado.'
    ),
    'F': (
        'Misma observación que E. La red elige la orden del Pokémon 1 y luego, sabiendo esa, la del '
        'Pokémon 2; las acciones ilegales se tapan antes de elegir. Entrena con PPO (on-policy, ventaja '
        'GAE y recorte del cambio) contra el mismo currículo de rivales que E, y recuerda lo pasado en '
        'los juegos anteriores de la serie BO3.'
    ),
    'G': (
        'En cada turno corre unas 200 simulaciones con su propio modelo del turno (daño real de la '
        'calculadora, orden por velocidad y prioridad, Protect, Fake Out, Tailwind, Trick Room, estados). '
        'PUCT reparte las simulaciones entre las jugadas prometedoras (con un prior por daño) y las poco '
        'exploradas, y al final juega la más visitada. El rival se simula con una política suave por '
        'daño. Recuerda lo visto en los juegos anteriores de la serie BO3. No entrena redes.'
    ),
    'H': (
        'Usa el modelo del turno y el preview de G. En la raíz arma una tabla «mis mejores jugadas × las '
        'del rival», la llena con simulaciones y la resuelve con regret matching (un equilibrio '
        'aproximado), porque en VGC ambos eligen a la vez. Además usa el arquetipo del rival (Trick '
        'Room, clima…) y la memoria de la serie BO3.'
    ),
    'I': (
        'Parte del combate de F. Mantiene un archivo MAP-Elites de 10 × 10 celdas según dos rasgos de '
        'estilo (agresividad y foco). Cada iteración toma una élite, la mejora con PPO y la guarda si '
        'supera a la que ocupa su celda. Al jugar se despliega la élite elegida en validación.'
    ),
    'J': (
        'Como I, pero cada variante nueva sale, mitad y mitad, de una mutación gaussiana de los pesos '
        '(exploración) o de un paso de PPO (mejora dirigida). Un crítico compartido evalúa a todas.'
    ),
    'K': (
        'Como I, sin mutaciones: todas las variantes salen de PPO, y la mitad de las veces el padre es '
        'la élite más cercana a una celda vacía o débil, para cubrir los estilos que faltan.'
    ),
}

# ---------------------------------------------------------------------------
# FODA resumido (hipótesis pre-registradas en docs/foda_agentes.md; se validan en el corte del 20-12)
# ---------------------------------------------------------------------------

_FODA_QD: Dict[str, str] = {
    'F': 'El archivo da diversidad de comportamiento: muchas formas de jugar, no una.',
    'O': 'Partir de un F mejor sube a los tres; alguna élite puede rendir más contra un arquetipo rival.',
    'D': 'En M-C ninguno superó a su control (el mismo F con los mismos pasos); la élite elegida puede '
         'rendir menos en evaluación que en validación.',
    'A': 'El orden entre I, J y K puede ser ruido.',
}

FODA: Dict[str, Dict[str, str]] = {
    'A': {
        'F': 'Es el piso de la escala: no cuesta nada y su comportamiento se conoce.',
        'O': '—',
        'D': 'Pierde casi siempre.',
        'A': 'Con BO3 y Mega, un rival débil puede regalarle partidas y meter ruido en la escala.',
    },
    'B': {
        'F': 'Rápido y determinista: buena línea base.',
        'O': '—',
        'D': 'No coordina ni juega planes: rinde peor con equipos de clima o Trick Room, y queda debajo de C.',
        'A': '—',
    },
    'C': {
        'F': 'Coordina a sus dos Pokémon: mejor que B.',
        'O': 'Su versión que conoce el plan del equipo (nivel 3) es la candidata para la siguiente Conclusión.',
        'D': 'Sin conocer el plan, pilota mal los equipos de clima.',
        'A': '—',
    },
    'D': {
        'F': 'El mejor combate heurístico (+2,8 puntos sobre C en M-C).',
        'O': '—',
        'D': 'Su techo es una valoración a una jugada hecha a mano: no llega a los agentes de búsqueda.',
        'A': 'Los planes de M-D (Trick Room, clima) pueden quitarle la ventaja sobre C.',
    },
    'E': {
        'F': 'Aprende rápido y reutiliza experiencia vieja.',
        'O': 'La vista previa le aporta más que a F.',
        'D': 'Generaliza peor a equipos propios nuevos, abusa de Protect sin plan y queda debajo de F.',
        'A': 'Con 5 equipos propios, lo aprendido por equipo se diluye.',
    },
    'F': {
        'F': 'El mejor agente de aprendizaje por refuerzo y el que mejor generaliza.',
        'O': 'Aprender a pilotar equipos de plan propios (Trick Room, clima) con el pool de 5 equipos.',
        'D': 'Pierde más contra Trick Room y casi no corta el plan rival (Fake Out al que pone Trick Room).',
        'A': 'Pasar a 5 equipos puede costarle frente a su versión anterior.',
    },
    'G': {
        'F': 'El agente más fuerte, y pilota cualquier arquetipo sin entrenar.',
        'O': 'Usar el plan propio en la vista previa y en los cambios forzados (clima, terreno).',
        'D': 'Sus equipos más débiles son Trick Room y terreno; es lento (solo H tarda más).',
        'A': 'Fuera del laboratorio, el reloj del ladder limita las simulaciones.',
    },
    'H': {
        'F': 'Segundo agente de búsqueda, por encima del aprendizaje por refuerzo.',
        'O': 'La memoria de serie con Trick Room y el plan propio con clima.',
        'D': 'Queda debajo de G y cuesta más tiempo.',
        'A': 'Con las Megas hay más opciones y la tabla de la raíz queda rala.',
    },
    'I': _FODA_QD,
    'J': _FODA_QD,
    'K': _FODA_QD,
}
