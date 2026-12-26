"""Vista del equipo del agente: imagen de cada Pokémon, objeto, habilidad, naturaleza y movimientos.

Las imágenes se enlazan al servidor de sprites de Pokémon Showdown (no se guardan en el repo). Los SP (los antiguos
EVs) no se muestran. Si una imagen no existe (p. ej. Megas nuevas de Champions), se usa la de la especie base; si
tampoco hay, queda solo el nombre.
"""
from __future__ import annotations

import re
import urllib.request
from typing import Dict, List, Optional

import streamlit as st

from showdown.ui.i18n import t

SPRITE_BASE = 'https://play.pokemonshowdown.com/sprites/gen5'


def to_id(text: str) -> str:
    """El id de Showdown: minúsculas, solo letras y números."""
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


def sprite_id(species: str) -> str:
    """Nombre del sprite: especie base + forma, p. ej. «Arcanine-Hisui» → «arcanine-hisui»."""
    base, _, forme = (species or '').strip().partition('-')
    return to_id(base) + (f'-{to_id(forme)}' if to_id(forme) else '')


def parse_export(text: str) -> List[Dict[str, object]]:
    """Lee un export de Showdown. Devuelve, por Pokémon: species, item, ability, nature, moves."""
    mons: List[Dict[str, object]] = []
    for block in re.split(r'\n\s*\n', (text or '').replace('\r', '').strip()):
        lines = [ln.strip() for ln in block.split('\n') if ln.strip()]
        if not lines:
            continue
        head, _, item = lines[0].partition('@')
        head = re.sub(r'\((M|F)\)\s*$', '', head.strip()).strip()
        m = re.search(r'\(([^()]+)\)\s*$', head)       # «Apodo (Especie)»
        species = m.group(1).strip() if m else head
        mon: Dict[str, object] = {'species': species, 'item': item.strip(), 'ability': '', 'nature': '',
                                  'moves': []}
        for ln in lines[1:]:
            if ln.startswith('Ability:'):
                mon['ability'] = ln.split(':', 1)[1].strip()
            elif ln.endswith('Nature'):
                mon['nature'] = ln[:-len('Nature')].strip()
            elif ln.startswith('-'):
                mon['moves'].append(ln[1:].strip())   # type: ignore[union-attr]
        if species:
            mons.append(mon)
    return mons


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def _exists(url: str) -> bool:
    try:
        req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': 'iapsvgc-ui'})
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def sprite_url(species: str) -> Optional[str]:
    """URL del sprite; si la forma no tiene imagen, la de la especie base; None si no hay ninguna."""
    sid = sprite_id(species)
    for cand in dict.fromkeys([sid, sid.split('-')[0]]):
        url = f'{SPRITE_BASE}/{cand}.png'
        if _exists(url):
            return url
    return None


def render_team(text: str, *, per_row: int = 3) -> None:
    """Tarjetas del equipo (sin SP)."""
    mons = parse_export(text)
    if not mons:
        st.caption(t('No se pudo leer el equipo.', 'The team could not be read.'))
        return
    for start in range(0, len(mons), per_row):
        cols = st.columns(per_row)
        for col, mon in zip(cols, mons[start:start + per_row]):
            with col, st.container(border=True):
                url = sprite_url(str(mon['species']))
                if url:
                    st.image(url, width=96)
                item = f" @ {mon['item']}" if mon['item'] else ''
                st.markdown(f"**{mon['species']}**{item}")
                info = ' · '.join(x for x in (str(mon['ability']), f"{mon['nature']}" if mon['nature'] else '') if x)
                if info:
                    st.caption(info)
                moves = mon['moves'] or []
                if moves:
                    st.markdown('\n'.join(f'- {mv}' for mv in moves))  # type: ignore[union-attr]


def render_team_strip(text: str) -> None:
    """Una fila con la imagen y el nombre de cada Pokémon (vista rápida antes de invitar)."""
    mons = parse_export(text)
    if not mons:
        return
    cols = st.columns(max(len(mons), 6))
    for col, mon in zip(cols, mons):
        with col:
            url = sprite_url(str(mon['species']))
            if url:
                st.image(url, width=64)
            st.caption(str(mon['species']))
