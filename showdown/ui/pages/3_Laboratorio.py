"""Laboratorio: práctica agente vs bots en PS (v1 heurísticos)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from showdown.ui.content.agents_es import AGENT_LABELS, AGENT_LABELS_EN, agent_options  # noqa: E402
from showdown.ui.i18n import lang, t  # noqa: E402

st.set_page_config(page_title=t('Laboratorio · IAPSVGC', 'Lab · IAPSVGC'), page_icon='🧪', layout='wide')
from showdown.ui.style import apply_global_style  # noqa: E402

apply_global_style()
st.title(t('Laboratorio (práctica en Showdown)', 'Lab (practice on Showdown)'))

st.warning(t(
    """
**Advertencia — sección de laboratorio**

- Usa **CPU**, red y un servidor Pokémon Showdown (**local** con `--start-ps`).  
- Puede tardar **varios minutos** (sobre todo con Expectimax).  
- En v1 esto es **práctica / evaluación** entre bots (no entrena redes PPO/QD).  
- El aprendizaje por gradiente se integrará en una versión posterior de la UI.
""",
    """
**Warning — lab section**

- It uses **CPU**, network and a Pokémon Showdown server (**local** with `--start-ps`).
- It can take **several minutes** (especially with Expectimax).
- This is **practice / evaluation** between bots (it does not train the PPO/QD networks).
- Gradient learning will be added in a later version of the interface.
"""
))

st.markdown(
    t('Lanza series BO3 cruzadas con el harness robusto (`run_robust_e2e`) '
      'para ver cómo se comporta el agente frente a otro bot en PS local.',
      'Runs crossed BO3 series with the robust harness (`run_robust_e2e`) to see how the agent behaves against '
      'another bot on a local Showdown server.')
)

opts = agent_options()
keys = [k for k, _ in opts]
LABELS = AGENT_LABELS_EN if lang() == 'en' else AGENT_LABELS
agent = st.selectbox(t('Agente A', 'Agent A'), keys, format_func=lambda k: LABELS[k])
opponent = st.selectbox(
    t('Rival (bot B)', 'Opponent (bot B)'),
    keys,
    index=0,
    format_func=lambda k: LABELS[k],
)
# --teams N (par): N/2 matchups × 2 BO3 cruzados. 4 = humo razonable
n_teams = st.select_slider(
    t('Tamaño de práctica (equipos MetaVGC, debe ser par)', 'Practice size (MetaVGC teams, must be even)'),
    options=[2, 4, 6, 8],
    value=4,
)

with st.expander(t('Controles avanzados (ocultos / experimentales)', 'Advanced controls (hidden / experimental)'), expanded=False):
    st.caption(t('Reservado para seeds, checkpoints RL y presupuestos. No activos en v1.',
                 'Reserved for seeds, RL checkpoints and budgets. Not active in v1.'))
    st.text_input(t('Seed (próximamente)', 'Seed (coming soon)'), value='0', disabled=True)
    st.number_input(t('Pasos de entrenamiento RL (próximamente)', 'RL training steps (coming soon)'), value=0, disabled=True)

run = st.button(t('Iniciar práctica en PS local', 'Start practice on local PS'), type='primary')

if run:
    if agent == opponent:
        st.warning(t('Elige agentes distintos para A y B (o acepta un espejo consciente).',
                     'Pick different agents for A and B (or accept a mirror match).'))
    log_box = st.empty()
    prog = st.progress(0, text=t('Arrancando…', 'Starting…'))
    cmd = [
        sys.executable,
        '-m',
        'showdown.inference_sim.run_robust_e2e',
        '--teams',
        str(int(n_teams)),
        '--player-a',
        agent,
        '--player-b',
        opponent,
        '--start-ps',
        '--workers',
        '1',
    ]
    log_lines = [f'{t("Comando", "Command")}: {" ".join(cmd)}']
    log_box.code('\n'.join(log_lines), language=None)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        assert proc.stdout is not None
        for i, line in enumerate(proc.stdout):
            log_lines.append(line.rstrip())
            if len(log_lines) > 100:
                log_lines = log_lines[-100:]
            log_box.code('\n'.join(log_lines), language=None)
            prog.progress(min(0.95, 0.05 + i * 0.01), text=t('Práctica en curso…', 'Practice in progress…'))
        code = proc.wait(timeout=7200)
        prog.progress(1.0, text=t('Listo', 'Done'))
        report = _ROOT / 'logs' / 'robust_e2e_report.txt'
        if report.is_file():
            st.subheader(t('Reporte', 'Report'))
            st.text(report.read_text(encoding='utf-8', errors='replace')[-5000:])
        if code == 0:
            st.success(t('Práctica terminada. Revisa el reporte arriba o en logs/robust_e2e_report.txt',
                         'Practice finished. See the report above or in logs/robust_e2e_report.txt'))
        else:
            st.error(t(f'Proceso terminó con código {code}. Revisa el log.',
                       f'The process ended with code {code}. Check the log.'))
    except Exception as exc:
        st.error(str(exc))

st.caption(
    t('PS local: el harness puede arrancarlo con `--start-ps` (comando canónico con `--no-security`).',
      'Local PS: the harness can start it with `--start-ps` (canonical command with `--no-security`).')
)
