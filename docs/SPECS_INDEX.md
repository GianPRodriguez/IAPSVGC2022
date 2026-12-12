# Índice de especificaciones (tesis IAPSVGC2022)

Guía de lectura para alguien que aprende IA y para quien implementa.
Cada contrato exclusivo vive en su propio `*_spec.md`. El entorno compartido
está en [`rl_env_spec.md`](rl_env_spec.md). La evaluación final está en
[`conclusion_eval_protocol.md`](conclusion_eval_protocol.md).

## Cómo leer (orden sugerido)

1. **Formato y reglas** — Reg M-C, Mega on, Tera off → `rl_env_spec.md` §formato / Tera.
2. **Qué ve y qué recibe el agente** — observación, acciones, recompensa → `rl_env_spec.md`.
   Fundamento teórico de la representación (obs OTS, acciones v2, máscaras, codificador
   estructurado, simetrías) → [`tesis_representacion_rl.md`](tesis_representacion_rl.md).
3. **Baselines sin aprendizaje** — Random → Greedy-Solo → Greedy-Joint → Expectimax.
   Cómo se afirma "A > B" → [`protocolo_evaluacion.md`](protocolo_evaluacion.md); variedad
   de juego de los baselines como rivales de entrenamiento →
   [`diversidad_baselines.md`](diversidad_baselines.md).
4. **Team Preview aprendido** — Masked PPO → Payoff Nash → QD-PGA (solo formación).
5. **Combate aprendido / planificado** — DDQN, PPO, MCTS, MCTS–Nash, QD-*.
   Antes de entrenar DDQN → [`ddqn_kickoff_checklist.md`](ddqn_kickoff_checklist.md). Memorización de equipos rivales y equipos sintéticos →
   [`memorizacion_equipos.md`](memorizacion_equipos.md).
6. **Conclusión** — 11 pipelines (preview + turnos) en un todos contra todos (v2.0, borrador: Reg M-D, BO3, pool común de 5 equipos, uno por arquetipo).

## Mapa rápido

| Spec | Fase | ¿Entrena? | Rol en Conclusión |
|------|------|-----------|-------------------|
| [`random_spec`](random_spec.md) | Preview + turnos | No | Baseline piso |
| [`greedy_solo_spec`](greedy_solo_spec.md) | Preview + turnos | No | Baseline factored |
| [`greedy_joint_spec`](greedy_joint_spec.md) | Preview + turnos | No | Baseline joint; también \(\pi_c\) de preview |
| [`expectimax_bayesian_spec`](expectimax_bayesian_spec.md) | Preview + turnos | No | Mejor baseline heurístico |
| [`team_preview_masked_ppo_spec`](team_preview_masked_ppo_spec.md) | Solo preview | Sí | Preview de DDQN y PPO |
| [`team_preview_nash_spec`](team_preview_nash_spec.md) | Solo preview | Sí (red) + LP | Preview de MCTS / MCTS–Nash |
| [`team_preview_qd_pga_spec`](team_preview_qd_pga_spec.md) | Solo preview | Sí (archive) | Preview de QD-PPO / QD-PGA / QD-PPGA |
| [`ddqn_spec`](ddqn_spec.md) | Solo turnos (MDP) | Sí | Combate + preview PPO; DDQN v3 (1.30, entrenado contra el nivel 4) con memoria de serie BO3 |
| [`ppo_spec`](ppo_spec.md) | Solo turnos (MDP) | Sí | Combate + preview PPO; PPO v4 (1.23: memoria de serie + tarea auxiliar de modelado del rival) |
| [`human_bc_spec`](human_bc_spec.md) | Preview + turnos | Sí (supervisado, BC) | Baseline 5: imitador humano con repeticiones de Showdown; rival de entrenamiento y de evaluación (`human_bc`) (v0.26: ningún BC puro pasa la B; híbrido `k_tr_arq` 14 de 27 (§5.34); nivel 2 sin mejora contra arquetipos, tablero 16 de 27 (§5.35); diagnóstico: observación y vista previa como causas principales (§5.36); v0.29: BC6 no pasa la etapa 1 con PPO (§5.37); v0.30: vista previa sobreajustada al nivel 4 (§5.38); v0.32: BC6T (solo turnos) mejora a BC5, `pv7` no pasa por 0,014 pts (§5.39); v0.34: BC8, BC6T > C5 no se confirma, BC6T > BC5 sí (§5.40); v0.35: BC9 pre-registrado (§4.41); v0.36: opción D, currículo de TR (§4.42); v0.37: regla de plan de tailwind, BC6TW (§4.43); v0.38: BC9 p = 0,051 (§5.41), BC10 R-D3 ✅ BC6TR > C5 (§5.42); v0.39: apoyo al TR en el BC; v0.40: BC12 pre-registrado (§4.44); v0.41: recolección M-D lanzada; v0.42: dex M-D, primera recolección M-D casi vacía (escalera de 4 días); v0.43: línea Reg M-D, pool v2, conjunto M-C + M-D y cola preparada (§4.46); v0.44: BC11, BC6TW no mejora a BC6T pero BC6TW > C5 (§5.43); v0.45: línea M-D v2, BCMDW (§4.47); v0.46: BC12, ni `pvTR` ni el apoyo al TR mejoran (§5.44); v0.47: línea M-D v3, vista previa con efectos de campo (§4.48); v0.48–0.49: robot espectador M-D, solo BO3 (§25–26); v0.50: md1, BCMD no supera a C5MD en el total (§5.46); v0.51: md2, BCMDW > C5MD pero no > BCMD (§5.47)) |
| [`mcts_puct_spec`](mcts_puct_spec.md) | Solo turnos | No (búsqueda) | Combate + preview greedy (desde v3.1; `team_preview_nash` sin entrenar) |
| [`mcts_puct_nash_spec`](mcts_puct_nash_spec.md) | Solo turnos | No (búsqueda) | Combate + preview Nash |
| [`qd_ppo_spec`](qd_ppo_spec.md) | Solo turnos | Sí | Combate + preview QD-PGA (en Reg M-D: preview de la línea PPO, protocolo §4.50) |
| [`qd_pga_map_elites_spec`](qd_pga_map_elites_spec.md) | Solo turnos | Sí | Combate + preview QD-PGA (en Reg M-D: preview de la línea PPO, protocolo §4.50) |
| [`qd_ppga_spec`](qd_ppga_spec.md) | Solo turnos | Sí | Combate + preview QD-PGA (en Reg M-D: preview de la línea PPO, protocolo §4.50) |
| [`rl_env_spec`](rl_env_spec.md) | Contrato común | — | Obs / Reward / Action / Tera; v1.35: memoria y modo serie BO3, máscara del Protect consecutivo; v1.39: turnos del campo y plan del rival (BC6); v1.44: `CHAMPIONS_DEX=md` (dex de Reg M-D, opcional); v1.45: pool v2, rival M-D, vocabulario M-D y capa de regulación; v1.46: efectos de campo en las matrices de la vista previa (`PREVIEW_OBS_FIELD`, opcional); v1.47: enfrentamientos fijos con series BO3 |
| [`heuristic_agents_spec`](heuristic_agents_spec.md) | Umbrella | — | Escalera heurística |
| [`conclusion_eval_protocol`](conclusion_eval_protocol.md) | Eval final | Borrador 2.0 | Todos contra todos, 11 agentes, pool de 5 arquetipos |
| [`foda_agentes`](foda_agentes.md) | FODA y mejora | 0.1 | FODA de A–K como hipótesis medibles en el corte del 20-12 y plan de mejoramiento por agente |

## Pipelines familiares (Conclusión)

| Preview | Combates |
|---------|----------|
| `team_preview_ppo` | `ddqn`, `ppo` |
| `team_preview_nash` | `mcts_puct_nash` (y `mcts_puct` hasta v3.0; desde v3.1 G usa el preview greedy: `team_preview_nash` nunca se entrenó) |
| `team_preview_qd_pga` | `qd_ppo`, `qd_pga`, `qd_ppga` |
| Preview propio §3 | `random`, `greedy_solo`, `greedy_joint`, `expectimax_bayesian` (desde expectimax v1.7, B/C/D comparten el preview por tipos + BST; el de roles se descartó por medición, ver `expectimax_diagnostico.md`) |

## Convención de tablas de parámetros

En las specs enriquecidas, los hiperparámetros usan:

| Columna | Significado |
|---------|-------------|
| **Parámetro** | Nombre / símbolo |
| **Valor** | Default del contrato |
| **Propósito** | Para qué existe en el algoritmo |
| **Cómo influye** | Qué pasa si sube / baja / se apaga |

## Entrenamiento vs inferencia (resumen)

- **Heurísticas:** no entrenan; la “calidad” es el diseño de reglas.
- **Orden familiar:** (1) train preview → (2) train combate **bajo** ese preview congelado (`frozen_preview.py`).
- **Preview RL / QD:** entrenan con \(\pi_c\) de combate **congelado** (default `greedy_joint`); persisten `final.pt` / `archive.pt`.
- **DDQN / PPO / QD combate:** entrenan pesos bajo preview familiar; live `PokeEnvBattleBackend(combat_family=…)`.
- **Pairing:** PPO-preview→DDQN/PPO; Nash-preview→MCTS*; QD-PGA-preview→QD-*.  
- **Tune HP (pesos vs knobs):**  
  - DDQN: `python -m showdown.inference_sim.run_ddqn_hp_tune`  
  - PPO combate: `python -m showdown.inference_sim.run_ppo_hp_tune`  
  - Preview PPO: `python -m showdown.inference_sim.run_team_preview_ppo_hp_tune`  
  - Preview Nash: `python -m showdown.inference_sim.run_team_preview_nash_hp_tune` (`lr`; score `-loss`)  
  - Preview QD-PGA: `python -m showdown.inference_sim.run_team_preview_qd_pga_hp_tune` (`lr`/`clip_eps`; score `best_f`)  
  - QD-PPO / QD-PGA / QD-PPGA: `run_qd_{ppo,pga,ppga}_hp_tune` (actor `lr`/`clip_eps`; tracking `prev→new`)  
  - Expectimax (heurístico): `python -m showdown.inference_sim.run_expectimax_tune`  
- **MCTS / MCTS–Nash:** no hay gradientes; se congela el **presupuesto de búsqueda** (`n_sims`, etc.).
  Barrido de meseta: `python -m showdown.inference_sim.run_mcts_sims_sweep --agent both ...`
  (ver §6 de [`mcts_puct_spec`](mcts_puct_spec.md) / [`mcts_puct_nash_spec`](mcts_puct_nash_spec.md)).
- **Figuras reales (tune/train):** al cerrar un tune/sweep se escriben SVG (+ PNG si hay matplotlib) en
  `logs/figures/` y se **append** a `logs/figures/hp_tune_ledger.jsonl` (histórico tesis).
  Regenerar: `python -m showdown.inference_sim.run_plot_tune_history --all`
  UI: Streamlit **Figuras y tune** (`streamlit run showdown/ui/app.py`) y
  mock + galería [`thesis_figures_mock/`](thesis_figures_mock/README.md)
  (pestañas Pipelines / Tune HP / Figuras reales).
