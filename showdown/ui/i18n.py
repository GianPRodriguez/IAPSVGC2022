"""Idioma de la interfaz (español / inglés).

``t('texto', 'text')`` devuelve el texto del idioma elegido; los dos van juntos en el código para que no se separen.
El idioma se elige en la barra lateral (``language_selector``) o con ``?lang=en`` en la dirección. Las páginas toman las
fichas de ``content()``: el módulo en español o su versión en inglés, con los mismos nombres.
"""
from __future__ import annotations

from types import ModuleType

import streamlit as st

LANGS = {'es': 'Español', 'en': 'English'}
DEFAULT = 'es'
_KEY = 'lang'


def lang() -> str:
    """Idioma actual; la primera vez se toma de ``?lang=`` y, si no viene, español."""
    cur = st.session_state.get(_KEY)
    if cur not in LANGS:
        cur = st.query_params.get('lang', DEFAULT)
        cur = cur if cur in LANGS else DEFAULT
        st.session_state[_KEY] = cur
    return cur


def t(es: str, en: str) -> str:
    return en if lang() == 'en' else es


def content() -> ModuleType:
    """Textos de los agentes en el idioma actual."""
    if lang() == 'en':
        from showdown.ui.content import agents_v2_en as mod
    else:
        from showdown.ui.content import agents_v2_es as mod
    return mod


def _pick() -> None:
    new = st.session_state.get('_lang_widget')
    if new in LANGS:                      # al pulsar la opción ya elegida, el control devuelve None: se conserva
        st.session_state[_KEY] = new


def language_selector() -> None:
    """Selector Español / English (barra lateral)."""
    st.session_state['_lang_widget'] = lang()
    st.segmented_control('Idioma / Language', list(LANGS), format_func=LANGS.get, key='_lang_widget', on_change=_pick)
