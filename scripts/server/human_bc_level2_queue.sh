#!/bin/bash
# NIVEL 2 DEL BASELINE 5 CON EL HÍBRIDO k_tr_arq (protocolo §4.35; decisión del usuario del 04-12-2026, desvío declarado).
#   1. pruebas
#   2. humos: entrenamiento corto de PPO con el híbrido (estricto) y 2 partidas contra H 2.3 (mcts_h)
#   3. entrenamientos: por familia (PPO desde PPO v4 = mem/ppo_M_s<k>, DDQN desde DDQN v3 = l4/ddqn_L4_s<k>),
#      semilla y brazo (C5 control / BC5 con el híbrido al 25 % de los pasos), +1M pasos cada uno, de uno en uno
#   4. evaluación en eval: N2a (H 2.3 y htr_arq por clase), N2b (3 heurísticas + nivel 3), N2c (series),
#      descriptivo (nivel 4 y k_tr_arq)
#   5. informe level2_report → nivel2.json y tablero completo en $RUNS/fase_b_v7
# Marca LEVEL2_DONE.  (setsid nohup bash scripts/server/human_bc_level2_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc_nivel2}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
L4R=${L4R:-$HOME/iapsvgc_runs/l4}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
PHASES_C5=random:100000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
PHASES_BC5=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC5=human_bc:0.892
mkdir -p "$OUT"/diag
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
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA HUMAN_BC_PREVIEW MCTS_ARCH MCTS_SERIES MCTS_NASH_SIMS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/LEVEL2_DONE"; log "LEVEL2_DONE $2"; exit "$1"; }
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
# Configuraciones del rival human_bc (las lee el proceso al crear el rival).
k_tr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }

log "nivel 2 del baseline 5 en $(git rev-parse --short HEAD); JOBS=$JOBS"
for f in "$M3" "$M0" "$BCPV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for s in 0 1 2; do
  [ -f "$MEM/ppo_M_s$s/final.pt" ] && [ -f "$L4R/ddqn_L4_s$s/final.pt" ] || finish 1 "ERROR: faltan PPO v4 / DDQN v3 s$s"
done

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_level2.py tests/test_human_bc_foe.py \
  tests/test_human_bc_closure.py tests/test_ppo_v2.py tests/test_rl_ppo.py tests/test_rl_ddqn.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

# 2. Humos.
if [ ! -f "$OUT/humo_train/OK" ]; then
  rm -rf "$OUT/humo_train"
  env PS_RL_STRICT=1 $(k_tr_arq_env) python -m showdown.rl.ppo.train --seed 0 --device cuda --start-ps --expand-omega \
    --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 --phases human_bc:3000 --opponent-weights "$W_BC5" \
    --eval-every 1000000 --eval-games 1 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 \
    --init-from "$MEM/ppo_M_s0/final.pt" --checkpoint-dir "$OUT/humo_train" > "$OUT/humo_train.txt" 2>&1
  rc=$?; clean_ps
  log "humo de entrenamiento rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo_train/final.pt" ] || finish 1 "ERROR: el entrenamiento con el híbrido falla (ver humo_train.txt)"
  touch "$OUT/humo_train/OK"
fi
env PS_TEAM_SPLIT=eval PS_RL_STRICT=1 OMP_NUM_THREADS=2 python -m showdown.rl.ddqn.policy_diag --agent ppo \
  --checkpoint "$MEM/ppo_M_s0/final.pt" --port 8670 --agent-team $TEAM --preview-checkpoint "$PV" --context \
  --mask-protect 1 --foes mcts_h --foe-class trick_room --games 2 --seed 0 --out "$OUT/humo_h.json" > "$OUT/humo_h.txt" 2>&1
rc=$?; kill_port 8670
log "humo contra H 2.3 rc=$rc $(grep '^| mcts_h |' "$OUT/humo_h.txt")"
[ $rc = 0 ] && [ -s "$OUT/humo_h.json" ] || finish 1 "ERROR: H 2.3 como rival falla (ver humo_h.txt)"

# 3. Entrenamientos.
train() {  # familia brazo semilla
  local fam=$1 arm=$2 s=$3 dir="$OUT/${1}_${2}_s${3}"
  if [ -f "$dir/final.pt" ]; then log "${fam}_${arm}_s$s ya entrenado (reanudación)"; return; fi
  local ck mem aux extra=()
  if [ "$fam" = ppo ]; then ck="$MEM/ppo_M_s$s/final.pt"; mem=1; aux=0.1
  else ck="$L4R/ddqn_L4_s$s/final.pt"; mem=0; aux=0; extra=(--lr 1e-4 --batch-size 256); fi
  local phases=$PHASES_C5 wts=() envs=()
  if [ "$arm" = BC5 ]; then phases=$PHASES_BC5; wts=(--opponent-weights "$W_BC5"); read -ra envs <<< "$(k_tr_arq_env)"; fi
  local t0=$SECONDS
  env PS_RL_STRICT=1 ${envs[@]+"${envs[@]}"} python -m showdown.rl.$fam.train --seed "$s" --device cuda --start-ps \
    --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$phases" \
    ${wts[@]+"${wts[@]}"} --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM \
    --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory $mem \
    --aux-coef $aux --init-from "$ck" ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "${fam}_${arm}_s$s rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for fam in ppo ddqn; do for s in 0 1 2; do for arm in C5 BC5; do train $fam $arm $s; done; done; done
log "entrenamientos terminados"

# 4. Evaluación.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8671 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto nombre familia checkpoint config_human_bc foes [args...]
  local port=$1 name=$2 fam=$3 ck=$4 bccfg=$5 foes=$6; shift 6
  [ -s "$OUT/diag/$name.json" ] && return
  [ -f "$ck" ] || { log "diag $name: falta $ck"; return; }
  local envs=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent "$fam" \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 \
    --foes "$foes" "$@" --out "$OUT/diag/$name.json" > "$OUT/diag/$name.txt" 2>&1
  log "diag $name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
for fam in ppo ddqn; do for s in 0 1 2; do for arm in C5 BC5; do
  ck="$OUT/${fam}_${arm}_s$s/final.pt"
  for c in clima trick_room tailwind; do
    launch "n2a_${fam}_${arm}_s${s}_$c" "$fam" "$ck" htr_arq_env mcts_h,human_bc --foe-class "$c" --paired --games 60 --seed "$s"
    launch "n2c_${fam}_${arm}_s${s}_$c" "$fam" "$ck" htr_arq_env mcts_h,human_bc --foe-class "$c" --series --games 20 --seed "$s"
    launch "desc_${fam}_${arm}_s${s}_$c" "$fam" "$ck" k_tr_arq_env greedy_joint_arq4,human_bc --foe-class "$c" --paired --games 30 --seed "$s"
  done
  launch "n2b_${fam}_${arm}_s$s" "$fam" "$ck" '' "$NI" --games 200 --seed "$s"
done; done; done
wait
log "evaluaciones terminadas"; cache_guard

# 5. Informe y tablero completo.
python -m showdown.human_bc.level2_report "$OUT" > "$OUT/report.log" 2>&1
log "informe rc=$?"
cp "$OUT/nivel2_report.md" "$RUNS/nivel2_report.md" 2>/dev/null
python -m showdown.human_bc.closure_report --runs "$RUNS" --fase-b "$RUNS/fase_b_v7" --bc-result "$RUNS/paso3/m3/bc_result.json" \
  --imitacion "$RUNS/fase_b_v7/imitacion.json" --nivel2 "$OUT/nivel2.json" \
  --etiqueta "baseline 5 híbrido (k_tr_arq) con el nivel 2" > /dev/null 2>>"$LOG"
log "tablero: $(grep -o '\*\*[✅❌][^*]*' "$RUNS/fase_b_v7/tablero_cierre.md")"
finish 0 ok
