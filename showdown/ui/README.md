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

Formato fijo: `gen9championsvgc2026regmcbo3`.

## Páginas

`app.py` solo arma la navegación (`st.navigation`). El menú lateral muestra **Inicio, Jugar y Laboratorio**. La
portada está en `inicio.py`, y `style.py` aplica a todas las páginas el CSS común (oculta los controles de
desarrollo y ajusta la vista en móvil). Figuras y tune salió del menú (`pages/4_Figuras_y_tune.py` sigue en el repo).

1. **Jugar** (incluye la antigua Aprender):
   - Al elegir el agente aparece su ficha (`agent_info.py`, analogías de ajedrez, nivel simple o de tesis).
   - **Agentes:** los 4 baselines (motor clásico, `battle_bridge.py`) y la **última versión estable de DDQN y PPO**
     (`rl_bridge.py`: `DDQNPlayer` / `PPOPlayer` de poke-env, la misma ruta y versión que la web de AWS, leída de
     `scripts/online/web_agents.json`).
   - **Equipo:** para DDQN y PPO se elige en una lista (por ahora, solo el equipo de entrenamiento) y se muestra su
     export. Para los baselines se sube o se pega.
   - **Recompensa:** en tiempo real (se actualiza cada segundo); un interruptor permite ocultarla.
   - Al final, un desplegable con los 11 agentes de un vistazo, el comparador y la nota sobre los previews
     compartidos.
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
