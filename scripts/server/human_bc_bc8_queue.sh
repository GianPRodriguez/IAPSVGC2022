#!/bin/bash
# BC8 (protocolo §4.40; decisión del usuario del 05-12-2026). Solo PPO, sin entrenar.
#   1. pruebas
#   2. partidas nuevas, todas en esta corrida, semillas de partida s + 1000 (sin solaparse con §5.35 / §5.39):
#      C5, BC5, BC6T (vista previa v2.1b) y BC6Tpv7 (BC6T con pv7): N2a (con log) y N2b; C5 y BC6T: N2c (series)
#   3. informe bc8_report → $OUT/bc8.md
# Reanudable: salta los json que ya existen. Marca BC8_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc8_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc8}
BC7=${BC7:-$HOME/iapsvgc_runs/bc7}
L2=${L2:-$HOME/iapsvgc_runs/bc_nivel2}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
P7=${P7:-$BC7/preview_ppo/best.pt}
JOBS=${JOBS:-6}
SEED_OFF=${SEED_OFF:-1000}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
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
finish() { touch "$OUT/BC8_DONE"; log "BC8_DONE $2"; exit "$1"; }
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
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
ckpt() {  # brazo semilla
  case $1 in
    C5|BC5) echo "$L2/ppo_$1_s$2/final.pt" ;;
    BC6T|BC6Tpv7) echo "$BC7/ppo_BC6T_s$2/final.pt" ;;
  esac
}
preview() { [ "$1" = BC6Tpv7 ] && echo "$P7" || echo "$PV"; }

log "BC8 en $(git rev-parse --short HEAD); JOBS=$JOBS; SEED_OFF=$SEED_OFF"
for f in "$M0" "$BCPV" "$PV" "$P7"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for s in 0 1 2; do
  for arm in C5 BC5 BC6T; do [ -f "$(ckpt $arm $s)" ] || finish 1 "ERROR: falta $(ckpt $arm $s)"; done
done
cache_guard

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_bc8.py tests/test_bc7.py tests/test_bc6_ab.py \
  tests/test_bc6_obs.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

# 2. Partidas en paralelo (puertos 8720–8725).
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8720 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays [args...]
  local port=$1 name=$2 arm=$3 s=$4 bccfg=$5 foes=$6 rep=$7; shift 7
  local out="$OUT/diag/$name" ck pv
  ck=$(ckpt "$arm" "$s"); pv=$(preview "$arm")
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$pv" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((s + SEED_OFF)) --out "$out.json" > "$out.txt" 2>&1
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

# Intercalado por semilla y brazo: si la cola se corta, los brazos quedan parejos.
for s in 0 1 2; do
  for c in clima trick_room tailwind; do
    for arm in C5 BC5 BC6T BC6Tpv7; do
      launch "n2a_ppo_${arm}_s${s}_$c" "$arm" "$s" htr_arq_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${s}_$c.jsonl" --foe-class "$c" --paired --games 60
    done
    for arm in C5 BC6T; do
      launch "n2c_ppo_${arm}_s${s}_$c" "$arm" "$s" htr_arq_env mcts_h,human_bc '' --foe-class "$c" --series --games 20
    done
  done
  for arm in C5 BC5 BC6T BC6Tpv7; do
    launch "n2b_ppo_${arm}_s$s" "$arm" "$s" '' "$NI" '' --games 200
  done
done
wait
log "partidas terminadas"; cache_guard

# 3. Informe.
python -m showdown.human_bc.bc8_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -E '^\| Q' "$OUT/bc8.md" | cut -d'|' -f2,10 | tr '\n' ';')"
finish 0 ok
