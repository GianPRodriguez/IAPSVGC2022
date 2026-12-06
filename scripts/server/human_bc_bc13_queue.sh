#!/bin/bash
# BC13 (protocolo §4.45: ¿dejar fuera a Primarina contra equipos de sol mejora?; pre-registro del 06-12-2026). Solo PPO.
#   0. espera a que termine BC12
#   1. pruebas y humo (4 partidas sin Primarina contra sol)
#   2. BC6TR s0, s1, s2, s10, s11, s12 (BC10) contra los equipos de clima de eval que ponen sol (--foe-weather sun),
#      H 2.3 y htr_arq, 120 partidas pareadas por rival, con log: vista previa v2.1b (BC6TRsol) y v2.1b con
#      PREVIEW_EXCLUDE=primarina (BC6TRsinP), mismas partidas (semilla 23000 + 1000·índice)
#   3. informe bc13_report
# Reanudable (salta json existentes). Marca BC13_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc13_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc13}
BC9=${BC9:-$HOME/iapsvgc_runs/bc9}
BC10=${BC10:-$HOME/iapsvgc_runs/bc10}
BC11=${BC11:-$HOME/iapsvgc_runs/bc11}
L2=${L2:-$HOME/iapsvgc_runs/bc_nivel2}
BC12=${BC12:-$HOME/iapsvgc_runs/bc12}
WAIT_MARK=${WAIT_MARK:-$BC12/BC12_DONE}
TR_P=${TR_P:-0.6}
PV_TR=${PV_TR:-0.5}
PV_UPDATES=${PV_UPDATES:-100}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
N2A_GAMES=${N2A_GAMES:-120}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
PHASES_BC=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC=human_bc:0.892
FOES_PV=greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian
SEEDS="0 1 2 10 11 12"
mkdir -p "$OUT/diag" "$OUT/replays"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
unset PS_RL_STRICT RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER \
  PS_JOINT_ARCHETYPE PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE \
  PS_TEAM_SPLIT RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND \
  RL_PREVIEW_SEARCH L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS RL_REWARD_HP_SELF L4_VERSION L4_V3_READS RL_OBS_PLAN \
  HUMAN_BC_HUMAN_TEAMS HUMAN_BC_TEMPERATURE HUMAN_BC_PREVIEW_MODE HUMAN_BC_PLAN HUMAN_BC_TOP_P HUMAN_BC_HABIT_BAND \
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA HUMAN_BC_PREVIEW MCTS_ARCH MCTS_SERIES MCTS_NASH_SIMS HUMAN_BC_TR_SUPPORT \
  RL_OBS_FIELD_TURNS RL_OBS_FOE_PLAN RL_TR_CURRICULUM RL_TR_CURRICULUM_FOES PREVIEW_PILOT_CHECKPOINT PREVIEW_FOE_PILOT \
  PREVIEW_FOE_ARQ4_WEIGHTS PREVIEW_TR_CURRICULUM PREVIEW_EXCLUDE L2_ARMS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BC13_DONE"; log "BC13_DONE $2"; exit "$1"; }
clean_ps() { pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}
k_trs_arq_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV" HUMAN_BC_TR_SUPPORT=1; }
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htrs_arq_env() { echo "$(htr_arq_env)" HUMAN_BC_TR_SUPPORT=1; }


# 0. Espera a BC12.
log "BC13 en $(git rev-parse --short HEAD); JOBS=$JOBS; N2A_GAMES=$N2A_GAMES"
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca BC13"
for f in "$M0" "$BCPV" "$PV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
bc6tr() { echo "$BC10/ppo_BC6TR_s$1/final.pt"; }
for k in $SEEDS; do [ -f "$(bc6tr "$k")" ] || finish 1 "ERROR: falta $(bc6tr "$k")"; done
cache_guard

# 1. Pruebas y humo.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_bc13.py tests/test_bc12.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
if [ ! -f "$OUT/humo/OK" ]; then
  mkdir -p "$OUT/humo"
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 PREVIEW_EXCLUDE=primarina $(htr_arq_env) python -m showdown.rl.ddqn.policy_diag     --agent ppo --checkpoint "$(bc6tr 0)" --port 8760 --agent-team $TEAM --preview-checkpoint "$PV" --context     --mask-protect 1 --foes human_bc --foe-class clima --foe-weather sun --games 4 --seed 99000     --save-replays "$OUT/humo/rep.jsonl" --out "$OUT/humo/diag.json" > "$OUT/humo.txt" 2>&1
  rc=$?; kill_port 8760
  log "humo rc=$rc $(grep -o 'equipos de clase clima: [0-9]*' "$OUT/humo.txt")"
  [ $rc = 0 ] && grep -q '"preview_excluye": "primarina"' "$OUT/humo/diag.json" || finish 1 "ERROR: humo (ver humo.txt)"
  touch "$OUT/humo/OK"
fi

# 2. Evaluación (puertos 8760–8765).
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8760 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
idx() { case $1 in 0) echo 0;; 1) echo 1;; 2) echo 2;; 10) echo 3;; 11) echo 4;; 12) echo 5;; esac; }
diag_port() {  # puerto brazo semilla
  local port=$1 arm=$2 k=$3 out="$OUT/diag/sol_ppo_$2_s$3" excl=''
  [ -s "$out.json" ] && return
  [ "$arm" = BC6TRsinP ] && excl=primarina
  local envs=(); read -ra envs <<< "$(htr_arq_env)"
  local rep="$OUT/replays/replays_ppo_${arm}_s${k}_sol.jsonl"
  rm -f "$rep"
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 PREVIEW_EXCLUDE="$excl" "${envs[@]}" python -m showdown.rl.ddqn.policy_diag     --agent ppo --checkpoint "$(bc6tr "$k")" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --context     --mask-protect 1 --foes mcts_h,human_bc --foe-class clima --foe-weather sun --paired --games "$N2A_GAMES"     --save-replays "$rep" --seed $((23000 + 1000 * $(idx "$k"))) --out "$out.json" > "$out.txt" 2>&1
  log "sol_ppo_${arm}_s$k rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for k in $SEEDS; do for arm in BC6TRsol BC6TRsinP; do launch "$arm" "$k"; done; done
wait
log "evaluación terminada"; cache_guard

# 3. Informe.
python -m showdown.human_bc.bc13_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'R-P1: [a-z ]*' "$OUT/bc13.md" | head -1)"
finish 0 ok
