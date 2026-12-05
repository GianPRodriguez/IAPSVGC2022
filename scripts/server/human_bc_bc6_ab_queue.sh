#!/bin/bash
# POR QUÉ FALLÓ BC6 (protocolo §4.38; decisión del usuario del 05-12-2026). Sin entrenar.
#   1. pruebas
#   2. B: N2a de BC5 y BC6v21 (vista previa v2.1b) en las 3 clases, con el log de cada partida (--save-replays)
#   3. A: BC6v21 contra el nivel 4 (mismo comando que las partidas descriptivas de §5.37)
#   4. informe bc6_ab → $OUT/ab/ab.md
# Reanudable: salta los json que ya existen. Marca AB_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc6_ab_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc6}
AB="$OUT/ab"
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
mkdir -p "$AB/replays" "$AB/b"
[ -e "$AB/diag" ] || ln -s "$OUT/diag" "$AB/diag"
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
LOG="$AB/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$AB/AB_DONE"; log "AB_DONE $2"; exit "$1"; }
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

log "§4.38 en $(git rev-parse --short HEAD); JOBS=$JOBS"
for s in 0 1 2; do
  for f in "$OUT/ppo_BC5_s$s/final.pt" "$OUT/ppo_BC6_s$s/final.pt"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
done
cache_guard

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_bc6_ab.py tests/test_bc6_obs.py > "$AB/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$AB/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8700 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto salida checkpoint config_human_bc foes replays [args...]
  local port=$1 out=$2 ck=$3 bccfg=$4 foes=$5 rep=$6; shift 6
  [ -s "$out.json" ] && return
  local envs=() extra=(); read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 "${envs[@]}" python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --out "$out.json" > "$out.txt" 2>&1
  log "$(basename "$out") rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}

for s in 0 1 2; do
  for c in clima trick_room tailwind; do
    # 2. B: mismas partidas que N2a, ahora con el log
    for arm in BC5 BC6v21; do
      d=BC5; [ "$arm" = BC6v21 ] && d=BC6
      launch "$AB/b/n2a_ppo_${arm}_s${s}_$c" "$OUT/ppo_${d}_s$s/final.pt" htr_arq_env mcts_h,human_bc \
        "$AB/replays/replays_ppo_${arm}_s${s}_$c.jsonl" --foe-class "$c" --paired --games 60 --seed "$s"
    done
    # 3. A: BC6 con la v2.1b contra el nivel 4 (mismo comando que desc de §5.37)
    launch "$OUT/diag/desc_ppo_BC6v21_s${s}_$c" "$OUT/ppo_BC6_s$s/final.pt" k_tr_arq_env greedy_joint_arq4,human_bc '' \
      --foe-class "$c" --paired --games 30 --seed "$s"
  done
done
wait
log "partidas terminadas"; cache_guard

# 4. Informe.
python -m showdown.human_bc.bc6_ab "$AB" > "$AB/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "A: $(grep -o 'A se confirma:\*\* [a-zí]*' "$AB/ab.md"); B: $(grep -o 'B se confirma en clima:\*\* [a-zí]*' "$AB/ab.md")"
finish 0 ok
