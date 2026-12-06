#!/bin/bash
# BC9 (protocolo §4.41; decisión del usuario del 05-12-2026: opción A). Solo PPO.
#   1. pruebas y humo
#   2. 6 entrenamientos de +1M pasos, de uno en uno: C5 y BC6T con semillas de entrenamiento 10, 11, 12, arranque desde
#      PPO v4 ppo_M_s{k-10} (solo hay bases s0–s2). Recetas idénticas a §4.35 (C5) y §4.39 (BC6T)
#   3. evaluación con partidas nuevas (semilla de partida 2000 + 1000·(k−10)): N2a 120 partidas por celda (con log),
#      N2b 200, N2c 20 series por clase
#   4. informe bc9_report (réplica independiente; las 6 corridas agrupadas como descriptivo)
# Reanudable (salta final.pt y json existentes). Marca BC9_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc9_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc9}
BC8=${BC8:-$HOME/iapsvgc_runs/bc8}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
N2A_GAMES=${N2A_GAMES:-120}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
PHASES_C5=random:100000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
PHASES_BC=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC=human_bc:0.892
SEEDS="10 11 12"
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
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA HUMAN_BC_PREVIEW MCTS_ARCH MCTS_SERIES MCTS_NASH_SIMS \
  RL_OBS_FIELD_TURNS RL_OBS_FOE_PLAN PREVIEW_PILOT_CHECKPOINT PREVIEW_FOE_PILOT PREVIEW_FOE_ARQ4_WEIGHTS L2_ARMS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
DONE_NAME=${DONE_NAME:-BC9_DONE}  # repetición de la evaluación (06-12): DONE_NAME=BC9B_DONE
WAIT_FOR=${WAIT_FOR:-}  # repetición: espera a que termine BC10 (de a un método en el servidor)
finish() { touch "$OUT/$DONE_NAME"; log "$DONE_NAME $2"; exit "$1"; }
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
k_tr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }

log "BC9 en $(git rev-parse --short HEAD); JOBS=$JOBS; N2A_GAMES=$N2A_GAMES"
for f in "$M3" "$M0" "$BCPV" "$PV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for b in 0 1 2; do [ -f "$MEM/ppo_M_s$b/final.pt" ] || finish 1 "ERROR: falta PPO v4 s$b"; done
if [ -n "$WAIT_FOR" ]; then log "espera a $WAIT_FOR"; while [ ! -e "$WAIT_FOR" ]; do sleep 300; done; log "arranca"; fi
[ -e "$BC8/BC8_DONE" ] || finish 1 "ERROR: falta BC8 (corridas viejas del descriptivo)"
cache_guard

# 1. Pruebas y humo (BC6T, 3k pasos).
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_bc9.py tests/test_bc8.py tests/test_bc7.py \
  tests/test_bc6_ab.py tests/test_bc6_obs.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
if [ ! -f "$OUT/humo/OK" ]; then
  rm -rf "$OUT/humo"
  env PS_RL_STRICT=1 $(k_tr_arq_env) python -m showdown.rl.ppo.train --seed 10 --device cuda --start-ps --expand-omega \
    --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 --phases human_bc:3000 --opponent-weights "$W_BC" \
    --eval-every 1000000 --eval-games 1 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 \
    --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MEM/ppo_M_s0/final.pt" --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; clean_ps
  log "humo rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo/final.pt" ] || finish 1 "ERROR: humo (ver humo.txt)"
  touch "$OUT/humo/OK"
fi

# 2. Entrenamientos, de uno en uno (con uno solo queda ~36 % de CPU libre: no da para dos).
train() {  # brazo semilla
  local arm=$1 k=$2 dir="$OUT/ppo_${1}_s${2}"
  if [ -f "$dir/final.pt" ]; then log "ppo_${arm}_s$k ya entrenado (reanudación)"; return; fi
  local phases=$PHASES_C5 wts=() envs=() obs=()
  if [ "$arm" = BC6T ]; then
    phases=$PHASES_BC; wts=(--opponent-weights "$W_BC"); read -ra envs <<< "$(k_tr_arq_env)"
    obs=(--obs-field-turns 1 --obs-foe-plan 0)
  fi
  local t0=$SECONDS
  env PS_RL_STRICT=1 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ppo.train --seed "$k" --device cuda --start-ps \
    --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$phases" \
    ${wts[@]+"${wts[@]}"} --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM \
    --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 \
    --aux-coef 0.1 ${obs[@]+"${obs[@]}"} --init-from "$MEM/ppo_M_s$((k - 10))/final.pt" \
    --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "ppo_${arm}_s$k rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for k in $SEEDS; do train C5 "$k"; train BC6T "$k"; done
log "entrenamientos terminados"
for k in $SEEDS; do for arm in C5 BC6T; do
  [ -f "$OUT/ppo_${arm}_s$k/final.pt" ] || finish 1 "ERROR: ppo_${arm}_s$k sin final.pt (ver ppo_${arm}_s$k.txt)"
done; done

# 3. Evaluación (puertos 8730–8735).
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8730 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays [args...]
  local port=$1 name=$2 arm=$3 k=$4 bccfg=$5 foes=$6 rep=$7; shift 7
  local out="$OUT/diag/$name" ck="$OUT/ppo_${arm}_s${k}/final.pt"  # corrección 06-12: antes $3/$4 tras el shift
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((2000 + 1000 * (k - 10))) --out "$out.json" > "$out.txt" 2>&1
  log "$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
for k in $SEEDS; do
  for c in clima trick_room tailwind; do
    for arm in C5 BC6T; do
      launch "n2a_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_arq_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${k}_$c.jsonl" --foe-class "$c" --paired --games "$N2A_GAMES"
      launch "n2c_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_arq_env mcts_h,human_bc '' --foe-class "$c" --series --games 20
    done
  done
  for arm in C5 BC6T; do launch "n2b_ppo_${arm}_s$k" "$arm" "$k" '' "$NI" '' --games 200; done
done
wait
log "evaluación terminada"; cache_guard

# 4. Informe.
python -m showdown.human_bc.bc9_report "$OUT" "$BC8" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'Regla principal: [a-z ]*' "$OUT/bc9.md")"
finish 0 ok
