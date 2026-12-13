"""Página de inicio de IAPSVGC Lab (antes, el cuerpo de ``app.py``)."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui.style import apply_global_style  # noqa: E402

apply_global_style()

st.title('IAPSVGC Lab')
st.markdown(
    """
Laboratorio local para **jugar** un BO3 contra los agentes de VGC en Pokémon Showdown (Reglamento M-D),
**aprender** cómo piensa cada uno y **practicar** en el laboratorio.

Usa el menú de la izquierda:

1. **Jugar** — eliges uno de los 11 agentes (A–K), ves cómo piensa y el bot te invita a un BO3 en el servidor
   oficial. Hoy se juega contra los heurísticos A–D; E–K esperan sus versiones de Reg M-D (corte del 20-12)
2. **Laboratorio** — práctica agente vs bots en Showdown

Público: jugadores de VGC y estudiantes. Todo el texto está en español.
"""
)

st.info(
    'Formato fijo: **gen9championsvgc2026regmdbo3** (VGC Reg M-D, Open Team Sheets, BO3), en el servidor '
    'oficial de Showdown. '
    'La cuenta del bot se lee del archivo `.env` del proyecto (no hace falta pegar su contraseña aquí).'
)

with st.expander('Glosario rápido', expanded=False):
    st.markdown(
        """
- **Agente / bot:** programa que elige movimientos por ti en la batalla.
- **Movimiento legal:** acción que Showdown permite en ese turno.
- **BO3:** al mejor de 3 partidas (el primero en ganar 2).
- **Recompensa:** número interno que sube si al bot le va bien y baja si le va mal (no es Elo).
- **Export de equipo:** texto que copias desde el teambuilder de Showdown.
- **Team Preview:** antes de cada juego eliges 4 de tus 6 Pokémon y los 2 que salen primero.
- **Stat Points (SP):** los antiguos EVs; en Open Team Sheets no se muestran.
- **Preview congelado:** selector de equipo ya entrenado; el combate no decide `/team`.
"""
    )

col1, col2 = st.columns(2)
with col1:
    st.subheader('Jugar')
    st.write('Elige el agente y mira su ficha (analogía con el ajedrez). Tú juegas; el agente usa el equipo que '
             'subas, y la recompensa del bot se ve en vivo.')
with col2:
    st.subheader('Laboratorio')
    st.write('Sesiones de práctica vs otros bots. Consume tiempo y CPU: léete la advertencia.')

st.caption('IAPSVGC2022 · Streamlit · Jugar (con fichas de los 11 agentes) · Laboratorio')
