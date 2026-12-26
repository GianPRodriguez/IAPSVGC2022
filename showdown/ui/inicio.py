"""Página de inicio de IAPSVGC Lab: estado del entorno, accesos directos a Jugar y Laboratorio, y glosario."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui.battle_bridge import load_bot_credentials  # noqa: E402
from showdown.ui.content.agents_v2_es import AGENT_LETTERS, PLAYABLE_LETTERS  # noqa: E402
from showdown.ui.i18n import t  # noqa: E402
from showdown.ui.style import apply_global_style  # noqa: E402

st.set_page_config(page_title='IAPSVGC Lab', page_icon='🎮', layout='centered')
apply_global_style()

st.title('🎮 IAPSVGC Lab')
st.markdown(
    t('Laboratorio local para **jugar** un BO3 contra agentes de VGC en Pokémon Showdown (**Reglamento M-D**), '
      '**entender** cómo decide cada uno y **practicar** contra bots.',
      'Local lab to **play** a BO3 against VGC agents on Pokémon Showdown (**Regulation M-D**), **understand** how '
      'each one decides and **practice** against bots.')
)

# Estado del entorno (sin borde: es información, no se hace clic).
bot_user, bot_pass, _ = load_bot_credentials()
n_ok, n_all = len(PLAYABLE_LETTERS), len(AGENT_LETTERS)
c1, c2, c3 = st.columns(3)
with c1:
    st.metric(t('Formato', 'Format'), 'Reg M-D')
    st.caption('BO3 · Open Team Sheets')
with c2:
    st.metric(t('Agentes listos', 'Agents ready'), f'{n_ok} / {n_all}')
    st.caption(f'{PLAYABLE_LETTERS[0]}–{PLAYABLE_LETTERS[-1]} {t("listos", "ready")} · '
               f'{AGENT_LETTERS[n_ok]}–{AGENT_LETTERS[-1]} {t("solo ficha", "card only")}')
with c3:
    if bot_user and bot_pass:
        st.metric('Bot', bot_user)
    else:
        st.metric('Bot', '—')
        st.caption(t('Falta PS_USERNAME / PS_PASSWORD en el .env', 'PS_USERNAME / PS_PASSWORD missing in .env'))

st.divider()

# Accesos directos (con borde y botón: aquí se hace clic). Textos de igual largo para que las tarjetas queden parejas.
col1, col2 = st.columns(2, gap='medium')
with col1, st.container(border=True):
    st.subheader(t('⚔️ Jugar', '⚔️ Play'))
    st.write(t('Elige un agente, lee cómo piensa y recibe un reto BO3 con tu equipo. '
               'Ves su recompensa en tiempo real.',
               'Pick an agent, read how it thinks and get a BO3 challenge with your team. '
               'You see its reward in real time.'))
    if st.button(t('Ir a Jugar →', 'Go to Play →'), type='primary', width='stretch', key='ir_jugar'):
        st.switch_page('pages/2_Jugar.py')
with col2, st.container(border=True):
    st.subheader(t('🧪 Laboratorio', '🧪 Lab'))
    st.write(t('Sesiones de práctica de un agente contra otros bots. '
               'Requieren tiempo y uso intensivo de CPU.',
               'Practice sessions of one agent against other bots. '
               'They take time and use the CPU heavily.'))
    if st.button(t('Abrir Laboratorio →', 'Open the Lab →'), width='stretch', key='ir_lab'):
        st.switch_page('pages/3_Laboratorio.py')

with st.expander(t('📖 Glosario rápido', '📖 Quick glossary'), expanded=False):
    st.markdown(t(
        """
- **Agente / bot:** programa que elige movimientos por ti en la batalla.
- **Movimiento legal:** acción que Showdown permite en ese turno.
- **BO3:** al mejor de 3 partidas (el primero en ganar 2).
- **Team Preview:** antes de cada juego eliges 4 de tus 6 Pokémon y los 2 que salen primero.
- **Stat Points (SP):** los antiguos EVs; en Open Team Sheets no se muestran.
- **Recompensa:** número interno que sube si al bot le va bien y baja si le va mal (no es Elo).
- **Export de equipo:** texto que copias desde el teambuilder de Showdown.
- **Preview congelado:** selector de equipo ya entrenado; el combate no decide `/team`.
""",
        """
- **Agent / bot:** a program that chooses moves in the battle.
- **Legal move:** an action Showdown allows this turn.
- **BO3:** best of 3 games (the first to win 2).
- **Team preview:** before each game you choose 4 of your 6 Pokémon and the 2 that lead.
- **Stat Points (SP):** the former EVs; open team sheets do not show them.
- **Reward:** an internal number that goes up when the bot does well and down when it does badly (it is not Elo).
- **Team export:** the text you copy from the Showdown teambuilder.
- **Frozen preview:** an already trained team selector; combat does not decide `/team`.
"""
    ))

st.caption('IAPSVGC Lab')
