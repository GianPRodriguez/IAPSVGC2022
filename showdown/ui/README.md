# IAPSVGC Lab (Streamlit)

Interfaz en español para **aprender**, **jugar** (invitación BO3) y **laboratorio**.

## Arranque

Desde la raíz del repo:

```bat
pip install -r requirements.txt -r requirements-ui.txt
streamlit run showdown/ui/app.py
```

## Requisitos

| Pieza | Uso |
|-------|-----|
| `.env` con `PS_USERNAME` / `PS_PASSWORD` | Cuenta del bot (invitar / aceptar) |
| Cliente Showdown | Aceptar el BO3 cuando te inviten |
| PS local opcional | `node pokemon-showdown start --no-security` |

Formato fijo: `gen9championsvgc2026regmdbo3` (Reg M-D), siempre en el servidor oficial (`sim.smogon.com`).

## Páginas

`app.py` solo arma la navegación (`st.navigation`). El menú lateral muestra **Inicio, Jugar y Laboratorio**. La
portada está en `inicio.py`, y `style.py` aplica a todas las páginas el CSS común (oculta los controles de
desarrollo y ajusta la vista en móvil). Figuras y tune salió del menú (`pages/4_Figuras_y_tune.py` sigue en el repo).

**Inicio** (`inicio.py`, ancho centrado): estado del entorno (formato Reg M-D, agentes listos sobre 11, cuenta del bot
configurada o no en `.env`), dos tarjetas con acceso directo a Jugar y Laboratorio y el glosario cerrado. La barra
lateral de todas las páginas muestra el formato y el servidor oficial. Jugar y Laboratorio usan ancho completo.

1. **Jugar** (incluye la antigua Aprender):
   - Dos zonas: a la izquierda la preparación (1. agente y ficha, 2. equipo, 3. usuario + Invitar en una línea); a la
     derecha el **monitor de la partida** (estado, rival, serie BO3 y recompensa en vivo), siempre a la vista. En
     pantallas chicas se apilan. La guía de Team Preview y combate está en el botón «❓ Guía rápida VGC».
   - Ficha con selector compacto «Jugador de VGC / Estudiante / tesis» (`st.segmented_control`).
   - Equipo en pestañas: pegar export, subir .txt o **equipo de muestra** (equipos A y B de E/F en M-D). Al cargarlo
     aparece «Equipo listo: …», una fila con las 6 imágenes y el detalle en un desplegable.
   - **Agentes:** los 11 (A–K). Hoy se invita a los heurísticos A–D (motor clásico, `battle_bridge.py`). E–K
     aparecen con su ficha y la etiqueta «en entrenamiento», con el botón Invitar desactivado, hasta que el corte
     del 20-12 entregue sus versiones de Reg M-D. `rl_bridge.py` (PPO / DDQN) queda listo en formato M-D para
     cuando estén los checkpoints.
   - **Ficha** (`agent_info.py`): analogía de ajedrez, cómo elige su equipo y cómo decide cada turno. En el modo
     «Estudiante / tesis», la **nota de tesis** dice cómo funciona por dentro (entradas, salidas, qué optimiza) y
     el **FODA resumido** (hipótesis de `docs/foda_agentes.md`, que se validan en el corte).
   - **Equipo** (`team_view.py`): se sube o se pega el export y se muestra como tarjetas con la imagen de cada
     Pokémon (enlazada al servidor de sprites de Showdown, no guardada en el repo), objeto, habilidad,
     naturaleza y movimientos. Los Stat Points (antes EVs) no se muestran.
   - **Recompensa:** en tiempo real (se actualiza cada segundo); un interruptor permite ocultarla.
2. **Laboratorio** — práctica en PS (advertencia de tiempo). Controles RL avanzados ocultos (v1).

## Agentes

- **Aprender (v2):** los 11 pipelines A–K. Textos en `content/agents_v2_es.py`
  (pares según `showdown/inference_sim/conclusion_eval/pipelines.py`).
- **Jugar / Laboratorio (v1):** solo A–D — `random`, `greedy_solo`, `greedy_joint`,
  `expectimax_bayesian` (`content/agents_es.py`).

| Letra | Team Preview | Combate |
|---|---|---|
| A | random | random |
| B | greedy_solo | greedy_solo |
| C | greedy_solo | greedy_joint |
| D | expectimax_bayesian | expectimax_bayesian |
| E | team_preview_ppo | ddqn |
| F | team_preview_ppo | ppo |
| G | team_preview_nash | mcts_puct |
| H | team_preview_nash | mcts_puct_nash |
| I | team_preview_qd_pga | qd_ppo |
| J | team_preview_qd_pga | qd_pga |
| K | team_preview_qd_pga | qd_ppga |
