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
    status_label,
)
from showdown.ui.i18n import content, lang, t  # noqa: E402
from showdown.ui.style import apply_global_style  # noqa: E402
from showdown.ui.team_view import parse_export, render_team, render_team_strip  # noqa: E402

st.set_page_config(page_title=t('Jugar · IAPSVGC', 'Play · IAPSVGC'), page_icon='⚔️', layout='wide')
apply_global_style()

# Equipos de muestra: los equipos A y B que el usuario eligió para E y F en Reg M-D (showdown/rl/data/).
SAMPLE_TEAMS = {
    t('Equipo A', 'Team A'): _ROOT / 'showdown' / 'rl' / 'data' / 'md_team_a.txt',
    t('Equipo B', 'Team B'): _ROOT / 'showdown' / 'rl' / 'data' / 'md_team_b.txt',
}
_c = content()
AGENT_LETTERS, AGENTS_V2, FAMILIES = _c.AGENT_LETTERS, _c.AGENTS_V2, _c.FAMILIES
PLAYABLE_LETTERS, agent_title = _c.PLAYABLE_LETTERS, _c.agent_title
PLAYABLE = set(PLAYABLE_LETTERS)

# ---------------------------------------------------------------------------
# Encabezado: título y guía rápida en un popover
# ---------------------------------------------------------------------------
h1, h2 = st.columns([3, 1], vertical_alignment='center')
with h1:
    st.title(t('Jugar contra el agente', 'Play against the agent'))
with h2, st.popover(t('❓ Guía rápida VGC', '❓ Quick VGC guide'), width='stretch'):
    agent_info.partida()

bot_user, bot_pass, _ = load_bot_credentials()
if not bot_user or not bot_pass:
    st.error(t('Falta la cuenta del bot: agrega `PS_USERNAME` y `PS_PASSWORD` al `.env` del proyecto.',
               'The bot account is missing: add `PS_USERNAME` and `PS_PASSWORD` to the project `.env`.'))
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
        extra = '' if k in PLAYABLE else t(' · solo ficha', ' · card only')
        return f'{agent_title(k)} ({fam}){extra}'

    st.subheader(t('1. Agente', '1. Agent'))
    wanted = st.query_params.get('agent')                    # enlace directo: ?agent=F
    letter = st.selectbox(t('Agente', 'Agent'), AGENT_LETTERS, format_func=_label, label_visibility='collapsed',
                          index=AGENT_LETTERS.index(wanted) if wanted in AGENT_LETTERS else 0)
    playable = letter in PLAYABLE

    with st.container(border=True):
        niveles = {'vgc': t('Jugador de VGC', 'VGC player'), 'tesis': t('Estudiante / tesis', 'Student / thesis')}
        nivel = st.segmented_control(t('Lectura', 'Reading level'), list(niveles), format_func=niveles.get,
                                     default='vgc', label_visibility='collapsed', key='nivel')
        agent_info.ficha(letter, es_tesis=(nivel == 'tesis'))

    team_text = ''
    human = ''
    if not playable:
        st.info(t(f'**{agent_title(letter)} todavía no se puede invitar desde esta página.** Puedes leer su ficha y ver '
                  'sus partidas guardadas en **Partidas**.',
                  f'**{agent_title(letter)} cannot be invited from this page yet.** You can read its card and see its '
                  'saved games in **Game review**.'))
    else:
        st.subheader(t('2. Equipo del agente', '2. Team of the agent'))
        t_paste, t_file, t_sample = st.tabs([t('Pegar export', 'Paste export'), t('Subir .txt', 'Upload .txt'),
                                            t('Equipo de muestra', 'Sample team')])
        with t_paste:
            pasted = st.text_area(t('Export de Showdown', 'Showdown export'), height=140, label_visibility='collapsed',
                                  placeholder=t('Pokémon @ Objeto\nAbility: …\n- Movimiento\n…',
                                                'Pokémon @ Item\nAbility: …\n- Move\n…'))
        with t_file:
            uploaded = st.file_uploader(t('Archivo .txt con el export', '.txt file with the export'), type=['txt'], label_visibility='collapsed')
        with t_sample:
            sample = st.radio(t('Equipo de muestra', 'Sample team'), [t('Ninguno', 'None'), *SAMPLE_TEAMS], horizontal=True,
                              label_visibility='collapsed')
            st.caption(t('Los equipos A y B son los que usan E y F en Reg M-D.', 'E and F use teams A and B in Reg M-D.'))
        if pasted.strip():
            team_text = pasted
        elif uploaded is not None:
            team_text = uploaded.read().decode('utf-8', errors='replace')
        elif sample in SAMPLE_TEAMS:
            team_text = SAMPLE_TEAMS[sample].read_text(encoding='utf-8')

        if team_text.strip():
            mons = parse_export(team_text)
            if len(mons) == 6:
                st.success(t('Equipo listo: ', 'Team ready: ') + ', '.join(str(m['species']) for m in mons))
            else:
                st.warning(t(f'El equipo tiene {len(mons)} Pokémon; un equipo de VGC lleva 6.',
                             f'The team has {len(mons)} Pokémon; a VGC team has 6.'))
            render_team_strip(team_text)
            with st.expander(t('Ver detalle del equipo', 'Show team details')):
                render_team(team_text)

        st.subheader(t('3. Invitación', '3. Invitation'))
        u_col, b_col = st.columns([2, 1], vertical_alignment='bottom')
        with u_col:
            human = st.text_input(t('Tu usuario de Showdown', 'Your Showdown username'),
                                  placeholder=t('MiUsuario', 'MyUsername'))
        with b_col:
            invite = st.button(t('Invitar a BO3', 'Invite to BO3'), type='primary', width='stretch')
        if invite:
            try:
                session = start_challenge(
                    human_username=human,
                    team_export=team_text,
                    battle_bot=AGENTS_V2[letter]['id'],
                    server_choice='oficial',
                    lang=lang(),
                )
                st.session_state.battle_session = session
                st.session_state.battle_agent = agent_title(letter)
                st.success(t('Invitación enviada: ábrela en Showdown y acepta el BO3.',
                             'Invitation sent: open it in Showdown and accept the BO3.'))
            except Exception as exc:
                st.error(str(exc))

# ---------------------------------------------------------------------------
# Derecha: monitor de la partida (se actualiza solo cada segundo)
# ---------------------------------------------------------------------------
with right:
    st.subheader(t('Monitor de la partida', 'Game monitor'))
    show_reward = st.toggle(t('Mostrar la recompensa en tiempo real', 'Show the reward in real time'), value=True, key='show_reward')

    @st.fragment(run_every=1.0)
    def _live() -> None:
        session = st.session_state.get('battle_session')
        if session is None:
            with st.container(border=True):
                st.caption(t('Sin partida todavía. Prepara el agente y el equipo a la izquierda y pulsa '
                             '**Invitar a BO3**; luego acepta el reto en Showdown.',
                             'No game yet. Set up the agent and the team on the left and press **Invite to BO3**; '
                             'then accept the challenge in Showdown.'))
            return
        if not session.finished:
            poll_session(session)

        m1, m2, m3 = st.columns(3)
        m1.metric(t('Estado', 'Status'), status_label(session.status, lang()))
        m2.metric(t('Rival', 'Opponent'), session.opponent or '—')
        if session.finished and session.won is not None:
            m3.metric(t('Serie BO3', 'BO3 series'),
                      t('Ganó el bot', 'Bot won') if session.won else t('¡Ganaste!', 'You won!'))
        else:
            m3.metric(t('Serie BO3', 'BO3 series'), t('En curso', 'In progress'))
        st.caption(f'{t("Agente", "Agent")}: **{st.session_state.get("battle_agent", "")}**')
        if session.error:
            st.error(session.error)

        if st.session_state.get('show_reward', True):
            _labels, totals = reward_series(session)
            if totals:
                st.line_chart({t('Recompensa acumulada', 'Cumulative reward'): totals}, height=220)
                last = session.rewards[-1]
                trend = (t('mejoró', 'better') if last.delta > 0 else t('empeoró', 'worse') if last.delta < 0
                         else t('sin cambio', 'no change'))
                st.caption(f'{t("Último turno", "Last turn")}: **{trend}** ({last.delta:+.1f}) · total {last.total:.1f}. '
                           + t('Escala interna ×100 (no es Elo): sube con daño, KOs y victorias; baja con pérdidas.',
                               'Internal scale ×100 (not Elo): goes up with damage, KOs and wins; down with losses.'))
            else:
                st.caption(t('Aún no hay turnos con recompensa: espera a que empiece el combate.',
                             'No turns with reward yet: wait for the battle to start.'))

        with st.expander(t('Registro', 'Log')):
            for line in session.log_lines[-40:]:
                st.text(line)

    _live()
