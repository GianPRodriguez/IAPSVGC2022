"""Vista Jugar: eliges uno de los 11 agentes, ves su ficha y el bot te invita a un BO3 Reg M-D en el servidor oficial."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui import agent_info  # noqa: E402
from showdown.ui.battle_bridge import (  # noqa: E402
    FORMAT_FIXED,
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
from showdown.ui.team_view import render_team  # noqa: E402

st.set_page_config(page_title='Jugar · IAPSVGC', page_icon='⚔️', layout='wide')
apply_global_style()

st.title('Jugar contra el agente')
st.markdown(
    """
1. Elige el **agente** y lee cómo piensa.
2. Sube o pega el **equipo que usará el agente** (export de Showdown).
3. Escribe **tu** usuario de Showdown y pulsa **Invitar**: acepta el desafío en el cliente de Showdown.
4. Mientras juegas, verás si la **recompensa interna** del bot sube o baja.
"""
)

bot_user, bot_pass, _ = load_bot_credentials()
if not bot_user or not bot_pass:
    st.error(
        'Configura `PS_USERNAME` y `PS_PASSWORD` en el `.env` del proyecto '
        '(cuenta del bot). Sin eso no se puede enviar la invitación.'
    )
    st.stop()

st.caption(f'Cuenta del bot (desde .env): **{bot_user}** · Formato: `{FORMAT_FIXED}`')

with st.expander('¿Cómo se juega una partida de VGC? (Team Preview y combate)', expanded=False):
    agent_info.partida()

# ---------------------------------------------------------------------------
# Agente: los 11 (A–K). Hoy se juega contra los heurísticos A–D; E–K esperan sus versiones de Reg M-D, que salen
# de las colas del corte del 20-12 (se muestran con su ficha, sin invitar).
# ---------------------------------------------------------------------------
PLAYABLE = set(PLAYABLE_LETTERS)


def _label(k: str) -> str:
    fam = FAMILIES[AGENTS_V2[k]['familia']]['nombre']
    extra = '' if k in PLAYABLE else ' · en entrenamiento'
    return f'{agent_title(k)} ({fam}){extra}'


letter = st.selectbox('Agente', AGENT_LETTERS, format_func=_label)
playable = letter in PLAYABLE
if not playable:
    st.info(f'**{agent_title(letter)} está en entrenamiento:** su versión de Reg M-D sale del corte del '
            '20-12-2026. Por ahora puedes leer su ficha, pero no invitarlo a jugar.')

with st.expander(f'¿Cómo piensa {agent_title(letter)}?', expanded=True):
    modo = st.radio(
        '¿Para quién es esta lectura?',
        ['Jugador de VGC (simple)', 'Estudiante / tesis (un poco más de detalle)'],
        horizontal=True,
    )
    agent_info.ficha(letter, es_tesis='Estudiante' in modo)

# ---------------------------------------------------------------------------
# Equipo del agente (solo para los que se pueden invitar)
# ---------------------------------------------------------------------------
team_text = ''
human = ''
if playable:
    st.subheader('Equipo del agente')
    team_file = st.file_uploader('Archivo .txt con el export de Showdown', type=['txt'])
    team_paste = st.text_area(
        '…o pega aquí el export del equipo',
        height=160,
        placeholder='Pokémon1 @ Item\nAbility: …\n…',
    )
    if team_file is not None:
        team_text = team_file.read().decode('utf-8', errors='replace')
    elif team_paste.strip():
        team_text = team_paste
    if team_text.strip():
        render_team(team_text)
    human = st.text_input('Tu usuario de Showdown (te enviarán la invitación)', placeholder='MiUsuario')

if 'battle_session' not in st.session_state:
    st.session_state.battle_session = None
    st.session_state.battle_agent = ''

if st.button('Invitar a BO3', type='primary', width='stretch', disabled=not playable):
    try:
        session = start_challenge(
            human_username=human,
            team_export=team_text,
            battle_bot=AGENTS_V2[letter]['id'],
            server_choice='oficial',
        )
        st.session_state.battle_session = session
        st.session_state.battle_agent = agent_title(letter)
        st.success('Invitación enviada. Ábrela en Showdown y acepta el BO3.')
    except Exception as exc:
        st.error(str(exc))

# ---------------------------------------------------------------------------
# Estado y recompensa en tiempo real (se actualiza sola cada segundo; se puede ocultar)
# ---------------------------------------------------------------------------
show_reward = st.toggle('Mostrar la recompensa en tiempo real', value=True, key='show_reward')


@st.fragment(run_every=1.0)
def _live() -> None:
    session = st.session_state.get('battle_session')
    if session is None:
        st.info('Configura los campos y pulsa **Invitar a BO3**.')
        return
    if not session.finished:
        poll_session(session)
    st.subheader('Estado')
    st.write(f'**{session.status}** · vs `{session.opponent}` · agente **{st.session_state.get("battle_agent", "")}**')
    if session.error:
        st.error(session.error)
    if session.finished and session.won is not None:
        if session.won:
            st.warning('El agente ganó la serie BO3.')
        else:
            st.success('¡Ganaste la serie BO3!')

    if st.session_state.get('show_reward', True):
        st.subheader('Recompensa del agente (sube = le va mejor)')
        _labels, totals = reward_series(session)
        if totals:
            st.line_chart({'recompensa_acumulada': totals})
            last = session.rewards[-1]
            if last.delta > 0:
                st.caption(f'Último cambio: **mejoró** ({last.delta:+.1f}). Total: {last.total:.1f}')
            elif last.delta < 0:
                st.caption(f'Último cambio: **empeoró** ({last.delta:+.1f}). Total: {last.total:.1f}')
            else:
                st.caption(f'Último cambio: sin variación. Total: {last.total:.1f}')
            st.caption(
                'Escala interna Spec C2 ×100 (no es Elo). Sube si el agente hace daño/KO '
                'o gana el juego; baja si pierde Pokémon o la partida.'
            )
        else:
            st.caption('Aún no hay turnos con recompensa (espera a que empiece el combate).')

    with st.expander('Registro'):
        for line in session.log_lines[-40:]:
            st.text(line)


_live()
