#!/bin/bash
# DIAGNÓSTICO DEL NIVEL 2 (protocolo §4.36; decisión del usuario del 05-12-2026). Sin entrenamientos nuevos.
#   1. pruebas
#   2. D6: comprobación de la obs en vivo (ppo_BC5_s0/final.pt contra k_tr_arq, 10 partidas por clase, --obs-check)
#   3. D5: curva contra k_tr_arq con checkpoints existentes (inicio = PPO v4 / DDQN v3; phase_0_human_bc en BC5;
#      ~250k / ~500k / ~750k; final), 30 partidas por clase, eval, --paired con la semilla de la corrida
#   4. informe level2_diag (D1, D2, D3, D5, D6, D7) → $OUT/diagnostico.md
# Reanudable: salta los json que ya existen (sirve con cache_watchdog.sh). Marca DIAG_DONE.
#   (setsid nohup bash scripts/server/human_bc_level2_diag_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc_nivel2}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
L4R=${L4R:-$HOME/iapsvgc_runs/l4}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
GAMES=${GAMES:-30}
OBS_GAMES=${OBS_GAMES:-10}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
mkdir -p "$OUT/curva" "$OUT/obs"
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
export HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"
LOG="$OUT/diag_queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/DIAG_DONE"; log "DIAG_DONE $2"; exit "$1"; }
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
log "diagnóstico del nivel 2 en $(git rev-parse --short HEAD); JOBS=$JOBS"
for f in "$M3" "$BCPV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_level2_diag.py tests/test_human_bc_level2.py \
  > "$OUT/diag_tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/diag_tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8681 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
run_diag() {  # puerto salida familia checkpoint semilla clase partidas [args...]
  local port=$1 out=$2 fam=$3 ck=$4 s=$5 c=$6 n=$7; shift 7
  [ -s "$out.json" ] && return
  [ -f "$ck" ] || { log "falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" \
    --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --mask-protect 1 --foes human_bc --foe-class "$c" \
    --paired --games "$n" --seed "$s" "$@" --out "$out.json" > "$out.txt" 2>&1
  log "$(basename "$out") rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  run_diag "$p" "$@" &
  PORT_PID[$p]=$!
}
nearest() {  # carpeta pasos → step_*.pt más cercano
  local dir=$1 want=$2 best='' bd=999999999 f n d
  for f in "$dir"/step_*.pt; do
    [ -f "$f" ] || continue
    n=$(basename "$f" .pt); n=${n#step_}; d=$(( n > want ? n - want : want - n ))
    if [ "$d" -lt "$bd" ]; then bd=$d; best=$f; fi
  done
  echo "$best"
}

# 2. D6: obs en vivo.
for c in clima trick_room tailwind; do
  launch "$OUT/obs/obs_ppo_BC5_s0_$c" ppo "$OUT/ppo_BC5_s0/final.pt" 0 "$c" "$OBS_GAMES" --obs-check
done
wait

# 3. D5: curva contra el compañero.
for fam in ppo ddqn; do for s in 0 1 2; do
  if [ "$fam" = ppo ]; then ini="$MEM/ppo_M_s$s/final.pt"; else ini="$L4R/ddqn_L4_s$s/final.pt"; fi
  for c in clima trick_room tailwind; do launch "$OUT/curva/${fam}_ini_s${s}_$c" "$fam" "$ini" "$s" "$c" "$GAMES"; done
  for arm in C5 BC5; do
    d="$OUT/${fam}_${arm}_s$s"
    cks="final:$d/final.pt s250k:$(nearest "$d" 250000) s500k:$(nearest "$d" 500000) s750k:$(nearest "$d" 750000)"
    [ "$arm" = BC5 ] && cks="$cks phase0:$d/phase_0_human_bc.pt"
    for item in $cks; do
      tag=${item%%:*}; ck=${item#*:}
      for c in clima trick_room tailwind; do
        launch "$OUT/curva/${fam}_${arm}_${tag}_s${s}_$c" "$fam" "$ck" "$s" "$c" "$GAMES"
      done
    done
  done
done; done
wait
cache_guard
log "partidas terminadas"

# 4. Informe.
python -m showdown.human_bc.level2_diag "$OUT" > "$OUT/diag_report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver diag_report.log)"
log "causas: $(python -c "import json; print('; '.join(json.load(open('$OUT/diagnostico.json'))['causas']))" 2>/dev/null)"
finish 0 ok
