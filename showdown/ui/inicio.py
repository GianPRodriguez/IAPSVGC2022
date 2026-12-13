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
from showdown.ui.style import apply_global_style  # noqa: E402

st.set_page_config(page_title='IAPSVGC Lab', page_icon='🎮', layout='centered')
apply_global_style()

st.title('🎮 IAPSVGC Lab')
st.markdown(
    'Laboratorio local para **jugar** un BO3 contra agentes de VGC en Pokémon Showdown (**Reglamento M-D**), '
    '**entender** cómo decide cada uno y **practicar** contra bots.'
)

# Estado del entorno: lo que hoy se puede hacer.
bot_user, bot_pass, _ = load_bot_credentials()
cuenta_ok = bool(bot_user and bot_pass)
n_ok, n_all = len(PLAYABLE_LETTERS), len(AGENT_LETTERS)
c1, c2, c3 = st.columns(3)
with c1, st.container(border=True):
    st.metric('Formato', 'Reg M-D')
    st.caption('BO3 · Open Team Sheets')
with c2, st.container(border=True):
    st.metric('Agentes listos', f'{n_ok} / {n_all}')
    st.caption(f'{PLAYABLE_LETTERS[0]}–{PLAYABLE_LETTERS[-1]} listos · {AGENT_LETTERS[n_ok]}–{AGENT_LETTERS[-1]} entrenando')
with c3, st.container(border=True):
    st.metric('Cuenta del bot', 'Configurada' if cuenta_ok else 'Falta')
    st.caption(f'🟢 {bot_user}' if cuenta_ok else '🔴 Agrega PS_USERNAME y PS_PASSWORD al .env')

st.divider()

# Accesos directos.
col1, col2 = st.columns(2, gap='medium')
with col1, st.container(border=True):
    st.subheader('⚔️ Jugar')
    st.write('Elige un agente, lee cómo piensa y recibe un reto BO3 en Showdown con el equipo que subas. '
             'Mientras juegas, ves su recompensa en tiempo real.')
    st.page_link('pages/2_Jugar.py', label='Ir a Jugar →', width='stretch')
with col2, st.container(border=True):
    st.subheader('🧪 Laboratorio')
    st.write('Sesiones de práctica de un agente contra otros bots en Showdown. '
             'Consumen tiempo y CPU: lee la advertencia antes de empezar.')
    st.page_link('pages/3_Laboratorio.py', label='Abrir Laboratorio →', width='stretch')

with st.expander('📖 Glosario rápido', expanded=False):
    st.markdown(
        """
- **Agente / bot:** programa que elige movimientos por ti en la batalla.
- **Movimiento legal:** acción que Showdown permite en ese turno.
- **BO3:** al mejor de 3 partidas (el primero en ganar 2).
- **Team Preview:** antes de cada juego eliges 4 de tus 6 Pokémon y los 2 que salen primero.
- **Stat Points (SP):** los antiguos EVs; en Open Team Sheets no se muestran.
- **Recompensa:** número interno que sube si al bot le va bien y baja si le va mal (no es Elo).
- **Export de equipo:** texto que copias desde el teambuilder de Showdown.
- **Preview congelado:** selector de equipo ya entrenado; el combate no decide `/team`.
"""
    )

st.caption('IAPSVGC Lab')
