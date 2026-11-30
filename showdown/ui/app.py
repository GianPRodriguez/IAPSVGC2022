"""
IAPSVGC Lab — interfaz educativa y de uso (Streamlit).

Arranque (desde la raíz del repo)::

    streamlit run showdown/ui/app.py

Requisitos: ``pip install streamlit`` (también en requirements-ui.txt).
Credenciales del bot: ``PS_USERNAME`` / ``PS_PASSWORD`` en ``.env``.

Este archivo solo arma la navegación (``st.navigation``): el menú lateral muestra nombres limpios
(Inicio, Aprender, Jugar, Laboratorio, Figuras y tune) en vez de ``app`` y los nombres de archivo.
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
    layout='wide',
    initial_sidebar_state='expanded',
)

_UI = Path(__file__).resolve().parent
PAGES = [
    st.Page(_UI / 'inicio.py', title='Inicio', icon='🎮', default=True),
    st.Page(_UI / 'pages' / '1_Aprender.py', title='Aprender', icon='📚', url_path='aprender'),
    st.Page(_UI / 'pages' / '2_Jugar.py', title='Jugar', icon='⚔️', url_path='jugar'),
    st.Page(_UI / 'pages' / '3_Laboratorio.py', title='Laboratorio', icon='🧪', url_path='laboratorio'),
    st.Page(_UI / 'pages' / '4_Figuras_y_tune.py', title='Figuras y tune', icon='📈', url_path='figuras'),
]

st.navigation(PAGES).run()
