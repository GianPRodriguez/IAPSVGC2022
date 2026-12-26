"""
IAPSVGC Lab — interfaz educativa y de uso (Streamlit).

Arranque (desde la raíz del repo)::

    streamlit run showdown/ui/app.py

Requisitos: ``pip install streamlit`` (también en requirements-ui.txt).
Credenciales del bot: ``PS_USERNAME`` / ``PS_PASSWORD`` en ``.env``.

Este archivo solo arma la navegación (``st.navigation``): el menú lateral muestra nombres limpios
(Inicio, Jugar, Partidas, Laboratorio) en vez de ``app`` y los nombres de archivo.
El contenido de la portada está en ``inicio.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Raíz del repo en sys.path (imports run / showdown)
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

st.set_page_config(
    page_title='IAPSVGC Lab',
    page_icon='🎮',
    layout='wide',               # Inicio lo cambia a «centered»; Jugar y Laboratorio, a «wide»
    initial_sidebar_state='expanded',
)

_UI = Path(__file__).resolve().parent
# Aprender quedó dentro de Jugar (la ficha aparece al elegir el agente) y Figuras y tune salió del menú
# (``pages/4_Figuras_y_tune.py`` sigue en el repo).
from showdown.ui.i18n import language_selector, t  # noqa: E402

PAGES = [
    st.Page(_UI / 'inicio.py', title=t('Inicio', 'Home'), icon='🎮', default=True),
    st.Page(_UI / 'pages' / '2_Jugar.py', title=t('Jugar', 'Play'), icon='⚔️', url_path='jugar'),
    st.Page(_UI / 'pages' / '5_Partidas.py', title=t('Partidas', 'Game review'), icon='📈', url_path='partidas'),
    st.Page(_UI / 'pages' / '3_Laboratorio.py', title=t('Laboratorio', 'Lab'), icon='🧪', url_path='laboratorio'),
]

nav = st.navigation(PAGES)

# Barra lateral, debajo del menú: formato y servidor (iguales en todas las páginas).
from showdown.ui.battle_bridge import FORMAT_FIXED, SERVER_OFFICIAL, load_bot_credentials  # noqa: E402

with st.sidebar:
    language_selector()
    _bot = load_bot_credentials()[0] or t('— (falta en .env)', '— (missing in .env)')
    st.caption(f'**Bot:** {_bot}  \n**{t("Formato", "Format")}:** `{FORMAT_FIXED}`  \n'
               f'**{t("Servidor", "Server")}:** {t("oficial", "official")} (`{SERVER_OFFICIAL.split(":")[0]}`)')

nav.run()
