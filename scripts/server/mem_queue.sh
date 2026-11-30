#!/bin/bash
# FASE 3 DE PPO v4 / DDQN v3 (protocolo §4.24): memoria de serie con tarea auxiliar de modelado del rival.
# PREPARADA: se lanza con el ganador de la fase 2 (L4 si T4 y N4 se confirman en la familia; si no, el brazo que
# decida el usuario) como punto de partida: START_PPO / START_DDQN = carpeta con <fam>_<brazo>_s<k>/final.pt.
#   Brazo M: punto de partida + 1M pasos en series BO3 con máscara, CON memoria de serie (--series-memory 1) y
#   tarea auxiliar (--aux-coef 0.1), mezcla de rivales de la fase 2 (con el nivel 4, que se adapta en la serie).
#   Brazo N (control): el mismo punto de partida + 1M con la misma mezcla, sin memoria ni tarea auxiliar.
#   Semillas 0–2 por familia; de uno en uno.
#   Evaluación (mismas semillas en los brazos):
#     - en series BO3 (policy_diag --series, 80 series por rival) contra joint, nivel 3 y nivel 4: prueba M > N;
#     - en partidas sueltas (200 por rival) contra las 3 heurísticas y el nivel 3: no inferioridad.
#   Informe: scripts/analysis/mem_report.py -> $OUT/mem_report.md. Marca: MEM_DONE.
#
#   START_PPO=~/iapsvgc_runs/l4 ARM_PPO=L4 START_DDQN=~/iapsvgc_runs/l4 ARM_DDQN=L4 \
#   PREVLOG=<log anterior> PREVMARK=<marca> JOBS=6 bash scripts/server/mem_queue.sh ~/iapsvgc_runs/mem
set -u
OUT=${1:-$HOME/iapsvgc_runs/mem}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-180}
START_PPO=${START_PPO:?carpeta del punto de partida de PPO (ganador de la fase 2)}
ARM_PPO=${ARM_PPO:?brazo del punto de partida de PPO (p. ej. L4)}
START_DDQN=${START_DDQN:?carpeta del punto de partida de DDQN}
ARM_DDQN=${ARM_DDQN:?brazo del punto de partida de DDQN}
PREVLOG=${PREVLOG:-$HOME/iapsvgc_runs/l4/queue.log}
PREVMARK=${PREVMARK:-L4_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/diag
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND RL_PREVIEW_SEARCH \
  L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
clean_ps() { pkill -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }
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
TEAM=showdown/rl/data/ddqn_team.txt
PHASES=random:100000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000

log "esperando $PREVMARK ($PREVLOG)"
until tail -n 1 "$PREVLOG" 2>/dev/null | grep -q " $PREVMARK\$"; do sleep 120; done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS; PPO desde $START_PPO ($ARM_PPO), DDQN desde $START_DDQN ($ARM_DDQN)"
clean_ps
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_aux_targets.py tests/test_mem_report.py \
  tests/test_series_memory_v3.py tests/test_rl_ppo.py tests/test_rl_ddqn.py tests/test_joint_level4.py \
  > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "MEM_DONE"; exit 1; }

start_ck() { if [ "$1" = ppo ]; then echo "$START_PPO/ppo_${ARM_PPO}_s$2/final.pt"; else echo "$START_DDQN/ddqn_${ARM_DDQN}_s$2/final.pt"; fi; }

train() {  # familia brazo semilla
  local fam=$1 arm=$2 s=$3 dir="$OUT/${1}_${2}_s${3}"
  if [ -f "$dir/final.pt" ]; then log "${fam}_${arm}_s$s ya entrenado (reanudación)"; return; fi
  local ck; ck=$(start_ck "$fam" "$s")
  [ -f "$ck" ] || { log "ERROR ${fam}_${arm}_s$s: falta $ck"; return; }
  local mem=0 aux=0; [ "$arm" = M ] && { mem=1; aux=0.1; }
  local extra=(); [ "$fam" = ddqn ] && extra=(--lr 1e-4 --batch-size 256)
  local t0=$SECONDS
  python -m showdown.rl.$fam.train --seed "$s" --device cuda --start-ps --expand-omega \
    --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$PHASES" \
    --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory $mem --aux-coef $aux --init-from "$ck" \
    ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "${fam}_${arm}_s$s rc=$? $(( (SECONDS - t0) / 60 )) min $(grep -o 'aux_acc=[^ ]*' "$dir.txt" | tail -1)"
  clean_ps; cache_guard
}
for fam in ppo ddqn; do for s in 0 1 2; do for arm in M N; do train $fam $arm $s; done; done; done
log "entrenamientos terminados"

diag_port() {  # puerto nombre familia checkpoint foes [args...]
  local port=$1 name=$2 fam=$3 ck=$4 foes=$5; shift 5
  [ -s "$OUT/diag/$name.json" ] && { log "diag $name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "diag $name: falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foes" "$@" \
    --out "$OUT/diag/$name.json" > "$OUT/diag/$name.txt" 2>&1
  log "diag $name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8500 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
SER=greedy_joint,greedy_joint_arq3,greedy_joint_arq4
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
for fam in ppo ddqn; do for s in 0 1 2; do for arm in M N; do
  launch "ser_${fam}_${arm}_s$s" "$fam" "$OUT/${fam}_${arm}_s$s/final.pt" "$SER" --series --games 80
  launch "ev_${fam}_${arm}_s$s" "$fam" "$OUT/${fam}_${arm}_s$s/final.pt" "$NI" --games 200
done; done; done
wait
log "evaluaciones terminadas"; cache_guard
python scripts/analysis/mem_report.py "$OUT" > "$OUT/mem_report.err" 2>&1
log "informe rc=$?"
log "MEM_DONE"
