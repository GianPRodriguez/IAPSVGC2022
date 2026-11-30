"""Estilo común de IAPSVGC Lab: oculta los controles de desarrollo de Streamlit y ajusta la vista en móvil."""
from __future__ import annotations

import streamlit as st

_GLOBAL_CSS = """
<style>
/* Producción web: sin botón Deploy, menú principal, barra de herramientas, footer ni anclas de encabezados. */
[data-testid="stAppDeployButton"],
#MainMenu,
[data-testid="stToolbarActions"],
[data-testid="stHeaderActionElements"],
footer {
    display: none !important;
    visibility: hidden !important;
}

/* Tablas: sin la barra flotante de acciones (descargar, buscar, pantalla completa). */
[data-testid="stElementToolbar"] {
    display: none !important;
}

/* Vista compacta (tarjetas) solo en pantallas chicas; la tabla, solo en pantallas grandes. */
.st-key-vistazo_tarjetas {
    display: none;
}
@media (max-width: 640px) {
    .st-key-vistazo_tabla {
        display: none !important;
    }
    .st-key-vistazo_tarjetas {
        display: block !important;
    }
}

/* Móvil: menos relleno arriba y controles más fáciles de tocar. */
@media (max-width: 768px) {
    .block-container {
        padding-top: 1.25rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
    .stButton button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    [data-baseweb="select"] > div,
    [data-testid="stSegmentedControl"] button {
        min-height: 44px;
    }
    [data-testid="stRadio"] label {
        padding-top: 0.35rem;
        padding-bottom: 0.35rem;
    }
}
</style>
"""


def apply_global_style() -> None:
    """Inyecta el CSS común (llamar al inicio de cada página)."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)
