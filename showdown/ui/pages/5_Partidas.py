"""Partidas: series del ladder guardadas, turno por turno, con la recompensa del agente. Sin nombres de cuentas."""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import streamlit as st

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui import replay_view as rv  # noqa: E402
from showdown.ui.i18n import content, lang, t  # noqa: E402
from showdown.ui.style import apply_global_style  # noqa: E402
from showdown.ui.team_view import sprite_url  # noqa: E402

st.set_page_config(page_title=t('Partidas · IAPSVGC', 'Game review · IAPSVGC'), page_icon='📈', layout='wide')
apply_global_style()

BLUE, ORANGE, INK = '#257DE0', '#F47230', '#666666'
CLASSES = {'tailwind': 'Tailwind', 'trick_room': 'Trick Room', 'clima': t('Clima', 'Weather'),
           'terreno': t('Terreno', 'Terrain'), 'sin plan': t('Sin plan', 'No plan')}
SIDE = {'yo': t('Agente', 'Agent'), 'rival': t('Rival', 'Opponent')}
TAGS = {'supereffective': t('supereficaz', 'super effective'), 'resisted': t('poco eficaz', 'resisted'),
        'crit': t('golpe crítico', 'critical hit'), 'immune': t('inmune', 'immune'), 'miss': t('falló', 'missed'),
        'protected': t('protegido', 'protected'), 'fail': t('sin efecto', 'failed')}


@st.cache_data(show_spinner=False)
def _load(root: str, agent: str, _stamp: float):
    return rv.by_series(rv.load_games(Path(root), agent)), rv.series_rows(Path(root), agent)


def _num(x: float) -> str:
    return f'{x:+.1f}'.replace('-', '−')


def _describe(a: rv.Action) -> str:
    who = f'**{a.species}**'
    if a.kind == 'switch':
        return t(f'{who} entra al campo', f'{who} enters the field')
    if a.kind == 'mega':
        return t(f'{who}: Megaevolución', f'{who}: Mega Evolution')
    if a.kind == 'faint':
        return t(f'{who} se debilita', f'{who} faints')
    if a.kind == 'cant':
        return t(f'{who} no puede actuar', f'{who} cannot act') + (f' ({a.name})' if a.name else '')
    parts = []
    for h in a.hits:
        bits = [f'−{100 * h.loss:.0f}%'] if h.loss > 0 else []
        bits += [TAGS[x] for x in h.tags]
        bits += [t('**debilitado**', '**KO**')] if h.ko else []
        parts.append(h.species + (f' ({", ".join(bits)})' if bits else ''))
    extra = ''.join(f' · {TAGS[x]}' for x in a.tags)
    return f'{who}: {a.name}' + (' → ' + '; '.join(parts) if parts else '') + extra


def _side_board(state: rv.State, who: str, brought: int, images: bool) -> None:
    fx = ' · '.join(state.side[who])
    alive = brought - sum(m.fainted for m in state.mons[who].values())
    st.markdown(f'**{SIDE[who]}** · ' + t(f'quedan {alive} de {brought}', f'{alive} of {brought} left')
                + (f' · 🌀 {fx}' if fx else ''))
    cols = st.columns(2)
    for col, nick in zip(cols, state.active[who]):
        mon = state.mons[who].get(nick) if nick else None
        with col, st.container(border=True):
            if mon is None or mon.fainted:
                st.caption(t('Puesto vacío', 'Empty slot'))
                continue
            url = sprite_url(mon.species) if images else None
            if url:
                st.image(url, width=60)
            st.progress(mon.hp, text=f'**{mon.species}** · {100 * mon.hp:.0f}% ' + t('PS', 'HP'))


def _reward_chart(game: rv.Game, n: int) -> alt.Chart:
    rows = [{'turn': x.n, 'total': round(x.total, 1), 'delta': round(x.reward, 1)} for x in game.turns]
    x = alt.X('turn:O', title=t('Turno', 'Turn'), axis=alt.Axis(labelAngle=0))
    y = alt.Y('total:Q', title=t('Recompensa acumulada', 'Cumulative reward'))
    tip = [alt.Tooltip('turn:O', title=t('Turno', 'Turn')), alt.Tooltip('delta:Q', title=t('En el turno', 'This turn')),
           alt.Tooltip('total:Q', title=t('Acumulada', 'Cumulative'))]
    base = alt.Chart(alt.Data(values=rows))
    zero = alt.Chart(alt.Data(values=[{'y': 0}])).mark_rule(color='#bbbbbb').encode(y='y:Q')
    line = base.mark_line(color=BLUE, strokeWidth=2).encode(x=x, y=y)
    dots = base.mark_circle(color=BLUE, opacity=1).encode(
        x=x, y=y, tooltip=tip,
        size=alt.condition(alt.datum.turn == n, alt.value(190), alt.value(60)))
    label = base.transform_filter(alt.datum.turn == n).mark_text(dy=-16, fontSize=13, fontWeight='bold').encode(
        x=x, y=y, text=alt.Text('total:Q', format='+.1f'))
    return (zero + line + dots + label).properties(height=290)


def _left_chart(game: rv.Game) -> alt.Chart:
    rows = []
    for who in ('yo', 'rival'):
        rows.append({'turn': 0, 'side': SIDE[who], 'left': float(game.brought[who])})
        rows += [{'turn': x.n, 'side': SIDE[who], 'left': round(x.end.left(who, game.brought[who]), 2)}
                 for x in game.turns]
    return alt.Chart(alt.Data(values=rows)).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X('turn:O', title=t('Final del turno (0 = inicio)', 'End of turn (0 = start)'),
                axis=alt.Axis(labelAngle=0)),
        y=alt.Y('left:Q', title=t('Vida total (en Pokémon)', 'Total HP (in Pokémon)'),
                scale=alt.Scale(domain=[0, 4]), axis=alt.Axis(values=[0, 1, 2, 3, 4])),
        color=alt.Color('side:N', title=None, legend=alt.Legend(orient='top', symbolStrokeWidth=0),
                        scale=alt.Scale(domain=[SIDE['yo'], SIDE['rival']], range=[BLUE, ORANGE])),
        strokeDash=alt.StrokeDash('side:N', legend=None,
                                  scale=alt.Scale(domain=[SIDE['yo'], SIDE['rival']], range=[[1, 0], [6, 3]])),
        tooltip=[alt.Tooltip('side:N', title=t('Lado', 'Side')), alt.Tooltip('turn:O', title=t('Turno', 'Turn')),
                 alt.Tooltip('left:Q', title=t('Vida', 'HP'))],
    ).properties(height=290)


st.title(t('Partidas del ladder', 'Ladder game review'))
st.caption(t('Series BO3 reales jugadas por los agentes en el ladder oficial de Showdown (Reg M-D, diciembre de 2026). '
             'Los nombres de las cuentas no se muestran.',
             'Real BO3 series played by the agents on the official Showdown ladder (Reg M-D, December 2026). '
             'Account names are not shown.'))

root = rv.data_root()
agents = [a for a in rv.AGENTS if (root / a / 'replays').is_dir()]
if not agents:
    st.info(t(f'No hay partidas guardadas en `{root.name}`. Indica la carpeta con la variable `IAPSVGC_LADDER_DIR`.',
              f'No saved games in `{root.name}`. Set the folder with the `IAPSVGC_LADDER_DIR` variable.'))
    st.stop()

q = st.query_params
c_agent, c_series, c_game, c_img = st.columns([1.2, 2, 1.2, 1], vertical_alignment='bottom')
with c_agent:
    names = content().agent_title
    agent = st.selectbox(t('Agente', 'Agent'), agents, format_func=names,
                         index=agents.index(q['agent']) if q.get('agent') in agents else 0)
series, rows = _load(str(root), agent, (root / agent / 'replays').stat().st_mtime)
if not series:
    st.info(t('Este agente no tiene partidas terminadas.', 'This agent has no finished games.'))
    st.stop()


def _qint(name: str, hi: int) -> int:
    """Entero de la dirección (?series=…), dentro de 1..hi."""
    try:
        return max(1, min(hi, int(q.get(name, 1))))
    except ValueError:
        return 1


def _series_label(i: int) -> str:
    w = sum(g.won is True for g in series[i])
    lost = sum(g.won is False for g in series[i])
    res = t('ganada', 'won') if w >= 2 else t('perdida', 'lost') if lost >= 2 else t('incompleta', 'incomplete')
    return t(f'Serie {i + 1} · {res} {w}–{lost}', f'Series {i + 1} · {res} {w}–{lost}')


with c_series:
    si = st.selectbox(t('Serie', 'Series'), range(len(series)), format_func=_series_label,
                      index=_qint('series', len(series)) - 1)
with c_game:
    gi = st.selectbox(t('Partida', 'Game'), range(len(series[si])), key=f'game_{agent}_{si}',
                      format_func=lambda i: t(f'Partida {series[si][i].game}', f'Game {series[si][i].game}'),
                      index=min(_qint('game', 3), len(series[si])) - 1)
with c_img:
    images = st.toggle(t('Imágenes', 'Images'), value=q.get('images', '1') != '0')
game = series[si][gi]

tab_turn, tab_sum = st.tabs([t('Turno por turno', 'Turn by turn'), t('Resumen del agente', 'Agent summary')])

with tab_turn:
    play = {x.n: x.reward for x in game.turns}           # sin el ±100 del resultado, que cae en el último turno
    play[game.turns[-1].n] -= 100 if game.won else -100 if game.won is False else 0
    best, worst = max(play, key=play.get), min(play, key=play.get)
    m = st.columns(5)
    m[0].metric(t('Resultado del agente', 'Agent result'), t('Ganó', 'Won') if game.won else
                t('Perdió', 'Lost') if game.won is False else t('Empató', 'Tied'))
    m[1].metric(t('Turnos', 'Turns'), len(game.turns))
    m[2].metric(t('Recompensa final', 'Final reward'), _num(game.turns[-1].total))
    m[3].metric(t('Mejor turno', 'Best turn'), f'{best} ({_num(play[best])})')
    m[4].metric(t('Peor turno', 'Worst turn'), f'{worst} ({_num(play[worst])})')

    left, right = st.columns([1.15, 1], gap='large')
    with left:
        n = 1
        if len(game.turns) > 1:
            n = st.slider(t('Turno', 'Turn'), 1, len(game.turns), _qint('turn', len(game.turns)),
                          key=f'turn_{agent}_{si}_{gi}')
        turn = game.turns[n - 1]
        s0 = turn.start
        fx = [rv.WEATHER[s0.weather][lang() == 'en']] if s0.weather in rv.WEATHER else []
        st.caption(t('Al empezar el turno', 'At the start of the turn') + ' · ' + t('campo: ', 'field: ')
                   + (' · '.join(fx + s0.fields) or t('sin efectos', 'no effects')))
        _side_board(s0, 'rival', game.brought['rival'], images)
        _side_board(s0, 'yo', game.brought['yo'], images)
        sign = '🔼' if turn.reward > 0 else '🔽' if turn.reward < 0 else '⏸️'
        st.markdown(f'**{t("Qué pasó en el turno", "What happened in turn")} {turn.n}** · {sign} '
                    f'{t("recompensa", "reward")} {_num(turn.reward)}')
        with st.container(border=True):
            for a in turn.actions:
                mark = '🔵' if a.who == 'yo' else '🟠'
                st.markdown(f'{mark} {SIDE[a.who]} · {_describe(a)}')
            if not turn.actions:
                st.caption(t('Sin acciones: la partida terminó por abandono o tiempo.',
                             'No actions: the game ended by forfeit or timeout.'))
    with right:
        st.markdown(f'**{t("Rendimiento por turno", "Performance by turn")}**')
        st.altair_chart(_reward_chart(game, turn.n), width='stretch')
        st.markdown(f'**{t("Vida que le queda a cada equipo", "HP left on each team")}**')
        st.altair_chart(_left_chart(game), width='stretch')
    st.caption(t('Recompensa: la señal con la que entrena el agente, ×100, recalculada por turno desde el registro '
                 'público. Sube con el daño y los KO, baja con los KO propios; ganar suma 100 y perder resta 100. '
                 'No es una probabilidad de ganar. El mejor y el peor turno no cuentan esos ±100.',
                 'Reward: the signal the agent trains with, ×100, recomputed per turn from the public log. It goes up '
                 'with damage and KOs and down with own KOs; winning adds 100 and losing subtracts 100. '
                 'It is not a win probability. Best and worst turn leave out those ±100.'))

with tab_sum:
    s = rv.summary(rows)
    if not s['decididas']:
        st.info(t('Sin series decididas.', 'No decided series.'))
    else:
        m = st.columns(3)
        m[0].metric(t('Series ganadas', 'Series won'), f'{s["ganadas"]} / {s["decididas"]}')
        m[1].metric(t('% de series', 'Win rate'), f'{100 * s["ganadas"] / s["decididas"]:.0f}%')
        m[2].metric(t('Rating final', 'Final rating'), s['rating'] or '—')
        data = [{'c': CLASSES.get(k, k), 'p': 100 * w / d, 'l': f'{100 * w / d:.0f}%  ({w}/{d})', 'n': d}
                for k, (w, d) in s['clases'].items()]
        st.markdown(f'**{t("Series ganadas según el plan del rival", "Series won by plan of the opponent")}**')
        base = alt.Chart(alt.Data(values=data)).encode(
            y=alt.Y('c:N', title=None, sort=alt.EncodingSortField('n', order='descending')),
            x=alt.X('p:Q', title=t('% de series ganadas', '% of series won'), scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(values=[0, 25, 50, 75, 100])))
        st.altair_chart((base.mark_bar(color=BLUE, size=18, cornerRadiusEnd=4)
                         + base.mark_text(align='left', dx=6, color=INK).encode(text='l:N')).properties(height=220),
                        width='stretch')
        st.caption(t('Entre paréntesis, series ganadas y jugadas. Con pocas series, el porcentaje es solo orientativo.',
                     'In brackets, series won and played. With few series, the percentage is only a rough guide.'))
