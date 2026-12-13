"""Fichas de los agentes (antes, la página Aprender), para mostrarlas en Jugar junto al agente elegido."""
from __future__ import annotations

import streamlit as st

from showdown.ui.content.agents_v2_es import (
    AGENT_LETTERS,
    AGENTS_V2,
    FAMILIES,
    FODA,
    PARTIDA,
    POR_DENTRO,
    PREVIEWS,
    agent_title,
)


def ficha(letter: str, *, es_tesis: bool = False, version: str = '') -> None:
    """Ficha de un agente (A–K): analogía, preview, combate, entrena, velocidad, punto fuerte y límite."""
    a = AGENTS_V2[letter]
    prev = PREVIEWS[a['preview']]
    st.caption(a['subtitulo'] + (f' · **Versión en juego:** {version}' if version else ''))
    st.write(a['analogia'])

    col_p, col_c = st.columns(2)
    with col_p:
        st.markdown(f'**Team Preview: cómo elige su equipo** · {prev["nombre"]}')
        st.write(prev['como'])
    with col_c:
        st.markdown(f'**Combate: cómo decide cada turno** · {a["combate"]}')
        st.write(a['como_juega'])

    st.caption(f'**¿Entrena?** {a["entrena"]} · **Velocidad al jugar:** {a["velocidad"]}')
    f_col, l_col = st.columns(2)
    f_col.markdown(f'✅ **Punto fuerte:** {a["fuerte"]}')
    l_col.markdown(f'⚠️ **Límite:** {a["debil"]}')

    if es_tesis:
        nota_tesis(letter)


def partida() -> None:
    """Las dos decisiones de una partida de VGC: Team Preview y combate."""
    col_p, col_c = st.columns(2)
    with col_p:
        st.markdown('**1. Team Preview: elegir el equipo**')
        st.write(PARTIDA['preview'])
    with col_c:
        st.markdown('**2. Combate: los turnos**')
        st.write(PARTIDA['combate'])


def nota_tesis(letter: str) -> None:
    """Nota de tesis: cómo funciona por dentro y FODA resumido (hipótesis del corte)."""
    a = AGENTS_V2[letter]
    prev = PREVIEWS[a['preview']]
    st.markdown('#### Nota de tesis')
    st.markdown('**Cómo funciona por dentro**')
    st.write(POR_DENTRO[letter])
    st.caption(f'Preview: {prev["nombre"]} (entrena: {prev["entrena"]}) · Combate: {a["combate"]} · '
               f'Especificación: `{a["spec"]}`')

    st.markdown('**FODA resumido**')
    f = FODA[letter]
    c1, c2 = st.columns(2)
    with c1:
        st.success('**Fortalezas**  \n' + f['F'])
        st.error('**Debilidades**  \n' + f['D'])
    with c2:
        st.info('**Oportunidades**  \n' + f['O'])
        st.warning('**Amenazas**  \n' + f['A'])
    st.caption('Son hipótesis pre-registradas (docs/foda_agentes.md): el corte del 20-12-2026 dirá cuáles se '
               'validan en Reg M-D.')

def overview() -> None:
    """Los 11 de un vistazo: tabla en pantallas grandes, tarjetas en móvil (CSS común)."""
    filas = []
    for k in AGENT_LETTERS:
        a = AGENTS_V2[k]
        filas.append({
            'Agente': k,
            'Nombre': a['nombre'],
            'Familia': FAMILIES[a['familia']]['nombre'],
            'Team Preview': PREVIEWS[a['preview']]['nombre'],
            'Combate': a['combate'],
            '¿Entrena?': a['entrena'],
            'Velocidad al jugar': a['velocidad'],
        })
    with st.container(key='vistazo_tabla'):
        st.dataframe(
            filas, hide_index=True, width='stretch',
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
    with st.container(key='vistazo_tarjetas'):
        for f in filas:
            with st.container(border=True):
                st.markdown(
                    f"**{f['Agente']} · {f['Nombre']}**  \n"
                    f"{f['Familia']}  \n"
                    f"**Preview:** {f['Team Preview']} · **Combate:** {f['Combate']}  \n"
                    f"**¿Entrena?** {f['¿Entrena?']} · **Velocidad:** {f['Velocidad al jugar']}"
                )


def _celda(texto: str) -> str:
    return str(texto).replace('|', '\\|').replace('\n', ' ')


def compare() -> None:
    """Comparar dos agentes: dos selectores y una tabla Criterio | Agente 1 | Agente 2."""
    c1, c2 = st.columns(2)
    with c1:
        x = st.selectbox('Agente 1', AGENT_LETTERS, format_func=agent_title, key='cmp_a')
    with c2:
        y = st.selectbox('Agente 2', AGENT_LETTERS, index=4, format_func=agent_title, key='cmp_b')
    if x == y:
        st.warning('Elige dos agentes distintos para comparar.')
        return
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
        st.info('Ambos usan el **mismo Team Preview**: la diferencia entre ellos está solo en cómo juegan los turnos.')


def shared_previews_note() -> None:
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
