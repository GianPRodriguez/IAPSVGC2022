#!/bin/bash
# FASE 0 DE PPO v4 / DDQN v3 (protocolo §4.23, docs/analisis_web_y_plan_rl_v4.md): diagnósticos, no confirmatorio.
#   0. Espera a la elección de semilla por val de PPO v3 / DDQN v2 (L3_VAL_DONE): un método a la vez.
#   1. Tests.
#   2. D-acts + validación del nivel 4: policy_diag sobre eval, 200 partidas por rival (random, solo, joint,
#      expectimax, nivel 3, nivel 4), --context (hábitos de cada lado), PPO v3 y DDQN v2 s0–s2. De a $JOBS.
#   3. D-search-preview: PPO v3 s0–s2 en series BO3 con el preview v2.1b frente al preview por búsqueda de G
#      (RL_PREVIEW_SEARCH=1), contra joint, nivel 3 y nivel 4, 80 series BO3 por rival, pareado por serie.
#   4. D-team: G 8 (G 5.2 + serie) con el equipo fijo del agente (GT3) frente a G 8 con equipos del pool (GN3),
#      contra el nivel 3; y G 8 contra el nivel 4 (GN4). Bloque 11301–11304, 300 BO3, registro por serie.
#   Informe: scripts/analysis/rl4_phase0_report.py -> $OUT/rl4_phase0_report.md. Marca: RL4_P0_DONE.
# Caché de la calculadora propia de la cola, borrada al terminar cada etapa (regla: nunca > 250 GB).
#
#   JOBS=6 bash scripts/server/rl4_phase0_queue.sh ~/iapsvgc_runs/rl4_p0
set -u
OUT=${1:-$HOME/iapsvgc_runs/rl4_p0}
JOBS=${JOBS:-6}
PROCS=${PROCS:-28}
L3=${L3:-$HOME/iapsvgc_runs/l3}
PREVLOG=${PREVLOG:-$HOME/iapsvgc_runs/l3/val/queue.log}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/acts "$OUT"/sp "$OUT"/team/raw "$OUT"/team/reports "$OUT"/team/series
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND RL_PREVIEW_SEARCH \
  MCTS_PUCT_VERSION MCTS_SERIES MCTS_ARCH MCTS_OWN_PLAN ROBUST_SERIES_JSONL ROBUST_TEAM_A_FILE L4_STATS_FILE RL_ARQ4_WEIGHTS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
clean_ps() { pkill -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
drop_cache() { log "caché $(du -sh "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1) borrada"; rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; }
TEAM=showdown/rl/data/ddqn_team.txt

log "esperando la elección de semilla por val ($PREVLOG)"
until tail -n 1 "$PREVLOG" 2>/dev/null | grep -q " L3_VAL_DONE\$"; do sleep 120; done
while ps -eo cmd | grep -q "[r]un_robust_e2e --teams"; do log "hay una corrida activa; espero"; sleep 300; done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"
clean_ps
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_joint_level4.py tests/test_joint_archetype_v3.py \
  tests/test_context_diag.py tests/test_search_preview_rl.py tests/test_rl4_phase0.py tests/test_l3_report.py \
  tests/test_gh_plan_stats.py tests/test_ppo_v2.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "RL4_P0_DONE"; exit 1; }

# ---------------------------------------------------------------- policy_diag en paralelo
diag_port() {  # puerto dir nombre familia checkpoint foes extra_env [args...]
  local port=$1 dir=$2 name=$3 fam=$4 ck=$5 foes=$6 xenv=$7; shift 7
  [ -s "$OUT/$dir/$name.json" ] && { log "$dir/$name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "$dir/$name: falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval L4_STATS_FILE="$OUT/$dir/l4stats_$name" $xenv python -m showdown.rl.ddqn.policy_diag \
    --agent "$fam" --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --games 200 \
    --context --mask-protect 1 --foes "$foes" "$@" --out "$OUT/$dir/$name.json" > "$OUT/$dir/$name.txt" 2>&1
  log "$dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8470 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}

# ---------------------------------------------------------------- 2. D-acts + validación del nivel 4
ALL=random,greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3,greedy_joint_arq4
for fam in ppo ddqn; do for s in 0 1 2; do
  launch acts "ev_${fam}_s$s" "$fam" "$L3/${fam}_L3_s$s/final.pt" "$ALL" ""
done; done
wait
log "D-acts terminado"; drop_cache

# ---------------------------------------------------------------- 3. D-search-preview
SPF=greedy_joint,greedy_joint_arq3,greedy_joint_arq4
for s in 0 1 2; do
  launch sp "ev_ppo_v21b_s$s" ppo "$L3/ppo_L3_s$s/final.pt" "$SPF" "" --series --games 80
  launch sp "ev_ppo_search_s$s" ppo "$L3/ppo_L3_s$s/final.pt" "$SPF" "RL_PREVIEW_SEARCH=1" --series --games 80
done
wait
log "D-search-preview terminado"; drop_cache

# ---------------------------------------------------------------- 4. D-team (run_robust_e2e, de a una)
G8="MCTS_PUCT_VERSION=5 MCTS_SERIES=1"
team_run() {  # brazo semilla entorno
  local arm=$1 seed=$2 xenv=$3
  local rpt="$OUT/team/reports/${arm}_s${seed}.txt"
  [ -s "$rpt" ] && { log "team $arm s$seed ya hecho (reanudación)"; return; }
  rm -f logs/robust_e2e_report.txt "$OUT/team/series/${arm}_s${seed}.jsonl"
  local t0=$SECONDS
  env $G8 $xenv ROBUST_SERIES_JSONL="$OUT/team/series/${arm}_s${seed}.jsonl" python -m showdown.inference_sim.run_robust_e2e \
    --teams 300 --procs "$PROCS" --seed "$seed" --restart-ps --player-a mcts_puct --player-b greedy_joint --timeout 2400 \
    > "$OUT/team/raw/${arm}_s${seed}.txt" 2>&1
  local rc=$?
  [ -s logs/robust_e2e_report.txt ] && cp logs/robust_e2e_report.txt "$rpt"
  log "team $arm s$seed rc=$rc $(( SECONDS - t0 ))s $(grep -E '^player_a_wins|^series_errors' "$rpt" 2>/dev/null | tr '\n' ' ')"
  clean_ps
}
for s in 11301 11302 11303 11304; do
  team_run GT3 "$s" "PS_JOINT_ARCHETYPE=3 ROBUST_TEAM_A_FILE=$REPO/$TEAM"
  team_run GN3 "$s" "PS_JOINT_ARCHETYPE=3"
  team_run GN4 "$s" "PS_JOINT_ARCHETYPE=4 L4_STATS_FILE=$OUT/team/l4stats"
done
log "D-team terminado"; drop_cache

python scripts/analysis/rl4_phase0_report.py "$OUT" > "$OUT/report.err" 2>&1
log "informe rc=$? ($OUT/rl4_phase0_report.md)"
log "RL4_P0_DONE"
