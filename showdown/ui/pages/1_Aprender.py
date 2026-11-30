"""Vista educativa v2: los 11 agentes (A–K) como pipelines preview → combate."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui.content.agents_v2_es import (  # noqa: E402
    AGENT_LETTERS,
    AGENTS_V2,
    FAMILIES,
    PREVIEWS,
    agent_title,
    letters_by_family,
)
from showdown.ui.style import apply_global_style  # noqa: E402

st.set_page_config(page_title='Aprender · IAPSVGC', page_icon='📚', layout='wide')
apply_global_style()

st.title('Aprender: ¿cómo piensa cada agente?')
st.markdown(
    'Hay **11 agentes**, nombrados de la **A** a la **K**. Cada uno toma dos '
    'decisiones distintas en una partida de VGC:'
)
c_prev, c_comb = st.columns(2)
with c_prev:
    st.info(
        '**1. Team Preview** — antes de empezar, ve los 6 Pokémon de cada lado y '
        'elige qué 4 lleva y cuáles 2 salen primero.'
    )
with c_comb:
    st.info(
        '**2. Combate** — en cada turno decide qué hacen sus dos Pokémon activos '
        '(atacar, protegerse, cambiar…).'
    )
st.caption(
    'Las fichas usan analogías con el ajedrez: no hace falta saber de '
    'inteligencia artificial.'
)

modo = st.radio(
    '¿Para quién es esta lectura?',
    ['Jugador de VGC (simple)', 'Estudiante / tesis (un poco más de detalle)'],
    horizontal=True,
)
es_tesis = 'Estudiante' in modo

# ---------------------------------------------------------------------------
# Vista general
# ---------------------------------------------------------------------------
st.subheader('Los 11 de un vistazo')
filas = []
for k in AGENT_LETTERS:
    a = AGENTS_V2[k]
    filas.append(
        {
            'Agente': k,
            'Nombre': a['nombre'],
            'Familia': FAMILIES[a['familia']]['nombre'],
            'Team Preview': PREVIEWS[a['preview']]['nombre'],
            'Combate': a['combate'],
            '¿Entrena?': a['entrena'],
            'Velocidad al jugar': a['velocidad'],
        }
    )

# Pantallas grandes: tabla sin barra de acciones y con anchos acotados (el CSS común oculta la barra).
with st.container(key='vistazo_tabla'):
    st.dataframe(
        filas,
        hide_index=True,
        width='stretch',
        column_config={
            'Agente': st.column_config.TextColumn('Agente', width='small'),
            'Nombre': st.column_config.TextColumn('Nombre', width='medium'),
            'Familia': st.column_config.TextColumn('Familia', width='medium'),
            'Team Preview': st.column_config.TextColumn('Team Preview', width='medium'),
            'Combate': st.column_config.TextColumn('Combate', width='medium'),
            '¿Entrena?': st.column_config.TextColumn('¿Entrena?', width='small'),
            'Velocidad al jugar': st.column_config.TextColumn('Velocidad al jugar', width='small'),
        },
    )

# Pantallas < 640 px: tarjetas compactas en vez de la tabla (sin scroll horizontal).
with st.container(key='vistazo_tarjetas'):
    for f in filas:
        with st.container(border=True):
            st.markdown(
                f"**{f['Agente']} · {f['Nombre']}**  \n"
                f"{f['Familia']}  \n"
                f"**Preview:** {f['Team Preview']} · **Combate:** {f['Combate']}  \n"
                f"**¿Entrena?** {f['¿Entrena?']} · **Velocidad:** {f['Velocidad al jugar']}"
            )

# ---------------------------------------------------------------------------
# Fichas por familia
# ---------------------------------------------------------------------------
st.divider()
st.subheader('Ficha de cada agente')

fam_keys = list(FAMILIES)


def _ficha(letter: str) -> None:
    a = AGENTS_V2[letter]
    prev = PREVIEWS[a['preview']]
    st.caption(a['subtitulo'])
    st.write(a['analogia'])

    col_p, col_c = st.columns(2)
    with col_p:
        st.markdown(f'**Team Preview — {prev["nombre"]}**')
        st.write(prev['como'])
    with col_c:
        st.markdown(f'**Combate — {a["combate"]}**')
        st.write(a['como_juega'])

    m1, m2 = st.columns(2)
    m1.metric('¿Entrena?', a['entrena'])
    m2.metric('Velocidad al jugar', a['velocidad'])

    st.success('**Punto fuerte:** ' + a['fuerte'])
    st.warning('**Límite:** ' + a['debil'])

    if es_tesis:
        st.markdown('**Nota de tesis**')
        st.code(
            f'pipeline: {a["id"]}  (preview={a["preview"]}, combate={a["id"]})\n'
            f'{a["nota_tesis"]}\n'
            f'Preview entrena: {prev["entrena"]}\n'
            f'Spec: {a["spec"]}',
            language=None,
        )


# Una sola elección de familia (sin pestañas anidadas) y una tarjeta desplegable por agente.
fam = st.segmented_control(
    'Familia',
    fam_keys,
    format_func=lambda f: FAMILIES[f]['nombre'],
    default=fam_keys[0],
    key='familia_ficha',
)
fam = fam or fam_keys[0]
st.markdown(FAMILIES[fam]['resumen'])
for i, k in enumerate(letters_by_family(fam)):
    with st.expander(agent_title(k), expanded=(i == 0)):
        _ficha(k)

# ---------------------------------------------------------------------------
# Comparar
# ---------------------------------------------------------------------------
st.divider()
st.subheader('Comparar dos agentes')
c1, c2 = st.columns(2)
with c1:
    x = st.selectbox('Agente 1', AGENT_LETTERS, format_func=agent_title, key='cmp_a')
with c2:
    y = st.selectbox(
        'Agente 2', AGENT_LETTERS, index=4, format_func=agent_title, key='cmp_b'
    )


def _celda(texto: str) -> str:
    """Texto seguro para una celda de tabla Markdown."""
    return str(texto).replace('|', '\\|').replace('\n', ' ')


if x != y:
    ax, ay = AGENTS_V2[x], AGENTS_V2[y]
    criterios = [
        ('Familia', FAMILIES[ax['familia']]['nombre'], FAMILIES[ay['familia']]['nombre']),
        ('Team Preview', PREVIEWS[ax['preview']]['nombre'], PREVIEWS[ay['preview']]['nombre']),
        ('Combate', ax['combate'], ay['combate']),
        ('Cómo juega', ax['como_juega'], ay['como_juega']),
        ('¿Entrena?', ax['entrena'], ay['entrena']),
        ('Velocidad al jugar', ax['velocidad'], ay['velocidad']),
        ('Punto fuerte', ax['fuerte'], ay['fuerte']),
        ('Límite', ax['debil'], ay['debil']),
    ]
    tabla = [f'| Criterio | {_celda(agent_title(x))} | {_celda(agent_title(y))} |', '|---|---|---|']
    tabla += [f'| **{c}** | {_celda(vx)} | {_celda(vy)} |' for c, vx, vy in criterios]
    st.markdown('\n'.join(tabla))
    if ax['preview'] == ay['preview']:
        st.info(
            'Ambos usan el **mismo Team Preview**: la diferencia entre ellos está '
            'solo en cómo juegan los turnos.'
        )
else:
    st.warning('Elige dos agentes distintos para comparar.')

# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------
st.divider()
with st.expander('¿Por qué varios agentes comparten el mismo Team Preview?', expanded=False):
    st.markdown(
        """
En las familias de tesis, el Team Preview se **entrena primero y luego se congela**.
Después se entrenan o ajustan los agentes de combate con ese preview fijo. Así,
si un agente gana más, se sabe que es por su forma de combatir y no por el preview.

| Team Preview | Agentes que lo usan |
|---|---|
| Aleatorio | A |
| Por tipos (greedy) | B, C |
| Tipos + roles | D |
| Masked PPO | E, F |
| Payoff Nash | G, H |
| QD-PGA | I, J, K |
"""
    )
