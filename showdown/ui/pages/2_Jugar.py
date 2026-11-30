"""Vista Jugar (con la antigua Aprender): eliges el agente, ves su ficha y el bot te invita a un BO3 Reg M-C."""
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
    SERVER_LOCAL_DEFAULT,
    load_bot_credentials,
    poll_session,
    reward_series,
    start_challenge,
)
from showdown.ui.content.agents_es import AGENT_LABELS, agent_options  # noqa: E402
from showdown.ui.rl_bridge import RL_TEAMS, rl_agents, start_rl_challenge, team_export  # noqa: E402
from showdown.ui.style import apply_global_style  # noqa: E402

st.set_page_config(page_title='Jugar · IAPSVGC', page_icon='⚔️', layout='wide')
apply_global_style()

st.title('Jugar contra el agente')
st.markdown(
    """
1. Pega **tu** usuario de Showdown.
2. Elige o sube el **equipo que usará el agente** (export Showdown).
3. Pulsa **Invitar** — acepta el desafío en el cliente de Showdown.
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

# ---------------------------------------------------------------------------
# Agente: los 4 baselines (motor clásico) y la última versión estable de DDQN y PPO (poke-env)
# ---------------------------------------------------------------------------
RL = rl_agents()                                  # {'ppo': {'nombre': 'PPO v3', ...}, 'ddqn': {...}}
LETTER = {'random': 'A', 'greedy_solo': 'B', 'greedy_joint': 'C', 'expectimax_bayesian': 'D',
          'ddqn': 'E', 'ppo': 'F'}
labels = dict(AGENT_LABELS)
labels['ddqn'] = f"{RL['ddqn']['nombre']} (aprendizaje por refuerzo)"
labels['ppo'] = f"{RL['ppo']['nombre']} (aprendizaje por refuerzo)"
keys = [k for k, _ in agent_options()] + ['ddqn', 'ppo']

agent_key = st.selectbox('Agente', keys, format_func=lambda k: labels[k])
is_rl = agent_key in RL

# Ficha del agente elegido (antes, en la página Aprender)
with st.expander(f'¿Cómo piensa {labels[agent_key]}?', expanded=True):
    modo = st.radio(
        '¿Para quién es esta lectura?',
        ['Jugador de VGC (simple)', 'Estudiante / tesis (un poco más de detalle)'],
        horizontal=True,
    )
    version = ''
    if is_rl:
        version = f"{RL[agent_key]['nombre']} ({Path(RL[agent_key]['checkpoint']).parent.name})"
    agent_info.ficha(LETTER[agent_key], es_tesis='Estudiante' in modo, version=version)

server = st.radio(
    'Servidor Showdown',
    ['Oficial (sim.smogon.com)', 'Local (localhost)'],
    horizontal=True,
)
local_uri = SERVER_LOCAL_DEFAULT
if 'Local' in server:
    local_uri = st.text_input('URI WebSocket local', value=SERVER_LOCAL_DEFAULT)
    st.info(
        'Asegúrate de tener Pokémon Showdown local en marcha con '
        '`node pokemon-showdown start --no-security`.'
    )

human = st.text_input('Tu usuario de Showdown (te enviarán la invitación)', placeholder='MiUsuario')

# ---------------------------------------------------------------------------
# Equipo: los agentes entrenados juegan con el equipo con que se entrenaron; los baselines, con el que subas
# ---------------------------------------------------------------------------
team_text = ''
team_key = ''
if is_rl:
    team_key = st.selectbox(
        'Equipo del agente',
        list(RL_TEAMS),
        format_func=lambda k: RL_TEAMS[k][0],
        help='Los agentes entrenados juegan con el equipo con que se entrenaron.',
    )
    team_text = team_export(team_key)
    st.code(team_text, language=None)
else:
    team_file = st.file_uploader('Equipo del agente (archivo .txt export Showdown)', type=['txt'])
    team_paste = st.text_area(
        '…o pega aquí el export del equipo',
        height=160,
        placeholder='Pokémon1 @ Item\nAbility: …\n…',
    )
    if team_file is not None:
        team_text = team_file.read().decode('utf-8', errors='replace')
    elif team_paste.strip():
        team_text = team_paste

if 'battle_session' not in st.session_state:
    st.session_state.battle_session = None
    st.session_state.battle_agent = ''

if st.button('Invitar a BO3', type='primary', width='stretch'):
    try:
        choice = 'local' if 'Local' in server else 'oficial'
        if is_rl:
            session = start_rl_challenge(human_username=human, family=agent_key, team_key=team_key,
                                         server_choice=choice)
        else:
            session = start_challenge(
                human_username=human,
                team_export=team_text,
                battle_bot=agent_key,
                server_choice=choice,
                local_uri=local_uri,
            )
        st.session_state.battle_session = session
        st.session_state.battle_agent = labels[agent_key]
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

# ---------------------------------------------------------------------------
# Conocer a todos los agentes (antes, en la página Aprender)
# ---------------------------------------------------------------------------
st.divider()
with st.expander('Conocer a los 11 agentes (A–K)', expanded=False):
    st.markdown(
        'Hay **11 agentes**, nombrados de la **A** a la **K**. Cada uno toma dos decisiones distintas en una '
        'partida de VGC: el **Team Preview** (qué 4 lleva y cuáles 2 salen primero) y el **combate** (qué hacen '
        'sus dos Pokémon activos en cada turno). Las fichas usan analogías con el ajedrez.'
    )
    st.markdown('**Los 11 de un vistazo**')
    agent_info.overview()
    st.markdown('**Comparar dos agentes**')
    agent_info.compare()
    st.markdown('**¿Por qué varios agentes comparten el mismo Team Preview?**')
    agent_info.shared_previews_note()
