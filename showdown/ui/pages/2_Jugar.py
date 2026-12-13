"""Vista Jugar: eliges uno de los 11 agentes, ves su ficha y el bot te invita a un BO3 Reg M-D en el servidor oficial.

Dos zonas: a la izquierda la preparación (agente, ficha, equipo, invitación); a la derecha el monitor de la partida
(estado y recompensa en vivo), siempre a la vista. En pantallas chicas las columnas se apilan.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui import agent_info  # noqa: E402
from showdown.ui.battle_bridge import (  # noqa: E402
    load_bot_credentials,
    poll_session,
    reward_series,
    start_challenge,
)
from showdown.ui.content.agents_v2_es import (  # noqa: E402
    AGENT_LETTERS,
    AGENTS_V2,
    FAMILIES,
    PLAYABLE_LETTERS,
    agent_title,
)
from showdown.ui.style import apply_global_style  # noqa: E402
from showdown.ui.team_view import parse_export, render_team, render_team_strip  # noqa: E402

st.set_page_config(page_title='Jugar · IAPSVGC', page_icon='⚔️', layout='wide')
apply_global_style()

# Equipos de muestra: los equipos A y B que el usuario eligió para E y F en Reg M-D (showdown/rl/data/).
SAMPLE_TEAMS = {
    'Equipo A': _ROOT / 'showdown' / 'rl' / 'data' / 'md_team_a.txt',
    'Equipo B': _ROOT / 'showdown' / 'rl' / 'data' / 'md_team_b.txt',
}
PLAYABLE = set(PLAYABLE_LETTERS)

# ---------------------------------------------------------------------------
# Encabezado: título y guía rápida en un popover
# ---------------------------------------------------------------------------
h1, h2 = st.columns([4, 1], vertical_alignment='center')
with h1:
    st.title('Jugar contra el agente')
with h2, st.popover('❓ Guía rápida VGC', width='stretch'):
    agent_info.partida()

bot_user, bot_pass, _ = load_bot_credentials()
if not bot_user or not bot_pass:
    st.error('Falta la cuenta del bot: agrega `PS_USERNAME` y `PS_PASSWORD` al `.env` del proyecto.')
    st.stop()

if 'battle_session' not in st.session_state:
    st.session_state.battle_session = None
    st.session_state.battle_agent = ''

left, right = st.columns([1.15, 1], gap='large')

# ---------------------------------------------------------------------------
# Izquierda: preparación
# ---------------------------------------------------------------------------
with left:
    def _label(k: str) -> str:
        fam = FAMILIES[AGENTS_V2[k]['familia']]['nombre']
        extra = '' if k in PLAYABLE else ' · en entrenamiento'
        return f'{agent_title(k)} ({fam}){extra}'

    st.subheader('1. Agente')
    letter = st.selectbox('Agente', AGENT_LETTERS, format_func=_label, label_visibility='collapsed')
    playable = letter in PLAYABLE

    with st.container(border=True):
        nivel = st.segmented_control('Lectura', ['Jugador de VGC', 'Estudiante / tesis'],
                                     default='Jugador de VGC', label_visibility='collapsed', key='nivel')
        agent_info.ficha(letter, es_tesis=(nivel == 'Estudiante / tesis'))

    team_text = ''
    human = ''
    if not playable:
        st.info(f'**{agent_title(letter)} está en entrenamiento:** su versión de Reg M-D sale del corte del '
                '20-12-2026. Por ahora puedes leer su ficha, pero no invitarlo a jugar.')
    else:
        st.subheader('2. Equipo del agente')
        t_paste, t_file, t_sample = st.tabs(['Pegar export', 'Subir .txt', 'Equipo de muestra'])
        with t_paste:
            pasted = st.text_area('Export de Showdown', height=140, label_visibility='collapsed',
                                  placeholder='Pokémon @ Objeto\nAbility: …\n- Movimiento\n…')
        with t_file:
            uploaded = st.file_uploader('Archivo .txt con el export', type=['txt'], label_visibility='collapsed')
        with t_sample:
            sample = st.radio('Equipo de muestra', ['Ninguno', *SAMPLE_TEAMS], horizontal=True,
                              label_visibility='collapsed')
            st.caption('Los equipos A y B son los que usan E y F en Reg M-D.')
        if pasted.strip():
            team_text = pasted
        elif uploaded is not None:
            team_text = uploaded.read().decode('utf-8', errors='replace')
        elif sample != 'Ninguno':
            team_text = SAMPLE_TEAMS[sample].read_text(encoding='utf-8')

        if team_text.strip():
            mons = parse_export(team_text)
            if len(mons) == 6:
                st.success('Equipo listo: ' + ', '.join(str(m['species']) for m in mons))
            else:
                st.warning(f'El equipo tiene {len(mons)} Pokémon; un equipo de VGC lleva 6.')
            render_team_strip(team_text)
            with st.expander('Ver detalle del equipo'):
                render_team(team_text)

        st.subheader('3. Invitación')
        u_col, b_col = st.columns([2, 1], vertical_alignment='bottom')
        with u_col:
            human = st.text_input('Tu usuario de Showdown', placeholder='MiUsuario')
        with b_col:
            invite = st.button('Invitar a BO3', type='primary', width='stretch')
        if invite:
            try:
                session = start_challenge(
                    human_username=human,
                    team_export=team_text,
                    battle_bot=AGENTS_V2[letter]['id'],
                    server_choice='oficial',
                )
                st.session_state.battle_session = session
                st.session_state.battle_agent = agent_title(letter)
                st.success('Invitación enviada: ábrela en Showdown y acepta el BO3.')
            except Exception as exc:
                st.error(str(exc))

# ---------------------------------------------------------------------------
# Derecha: monitor de la partida (se actualiza solo cada segundo)
# ---------------------------------------------------------------------------
with right:
    st.subheader('Monitor de la partida')
    show_reward = st.toggle('Mostrar la recompensa en tiempo real', value=True, key='show_reward')

    @st.fragment(run_every=1.0)
    def _live() -> None:
        session = st.session_state.get('battle_session')
        if session is None:
            with st.container(border=True):
                st.caption('Sin partida todavía. Prepara el agente y el equipo a la izquierda y pulsa '
                           '**Invitar a BO3**; luego acepta el reto en Showdown.')
            return
        if not session.finished:
            poll_session(session)

        m1, m2, m3 = st.columns(3)
        m1.metric('Estado', session.status)
        m2.metric('Rival', session.opponent or '—')
        if session.finished and session.won is not None:
            m3.metric('Serie BO3', 'Ganó el bot' if session.won else '¡Ganaste!')
        else:
            m3.metric('Serie BO3', 'En curso')
        st.caption(f'Agente: **{st.session_state.get("battle_agent", "")}**')
        if session.error:
            st.error(session.error)

        if st.session_state.get('show_reward', True):
            _labels, totals = reward_series(session)
            if totals:
                st.line_chart({'Recompensa acumulada': totals}, height=220)
                last = session.rewards[-1]
                trend = 'mejoró' if last.delta > 0 else 'empeoró' if last.delta < 0 else 'sin cambio'
                st.caption(f'Último turno: **{trend}** ({last.delta:+.1f}) · total {last.total:.1f}. '
                           'Escala interna ×100 (no es Elo): sube con daño, KOs y victorias; baja con pérdidas.')
            else:
                st.caption('Aún no hay turnos con recompensa: espera a que empiece el combate.')

        with st.expander('Registro'):
            for line in session.log_lines[-40:]:
                st.text(line)

    _live()
