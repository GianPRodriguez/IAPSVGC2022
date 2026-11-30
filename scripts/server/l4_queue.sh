#!/bin/bash
# PPO v4 / DDQN v3: ENTRENAMIENTO CONTRA EL NIVEL 4 (protocolo §4.23, fase 2). PREPARADA: se lanza tras revisar la
# fase 0 (rl4_phase0_queue.sh) y con la aprobación del usuario.
#   Brazo L4: PPO v3 / DDQN v2 (brazo L3 de §4.20) + 1M pasos en series BO3 con máscara, sin memoria, arranque en
#   caliente, con el nivel 4 en la mezcla de rivales (PHASES_L4).
#   Brazo C4 (control de pasos): el mismo punto de partida + 1M con la mezcla de L3 (PHASES_C4).
#   Recompensa sin cambios (decisión del usuario, 30-11-2026). Semillas 0–2 por familia; de uno en uno.
#   Evaluación: L4, C4 y prev (= L3), policy_diag sobre eval, 200 partidas por rival (random, solo, joint,
#   expectimax, nivel 3, nivel 4), --context, máscara activada, de a $JOBS.
#   Informe: scripts/analysis/l4_report.py -> $OUT/l4_report.md. Marca: L4_DONE.
# Caché de la calculadora propia; se borra si pasa de $CACHE_GB GB entre entrenamientos (regla: nunca > 250 GB).
#
#   PREVLOG=<log de la cola anterior> PREVMARK=<marca> JOBS=6 bash scripts/server/l4_queue.sh ~/iapsvgc_runs/l4
set -u
OUT=${1:-$HOME/iapsvgc_runs/l4}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-180}
L3=${L3:-$HOME/iapsvgc_runs/l3}
PREVLOG=${PREVLOG:-$HOME/iapsvgc_runs/rl4_p0/queue.log}
PREVMARK=${PREVMARK:-RL4_P0_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/diag
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND RL_PREVIEW_SEARCH \
  L4_STATS_FILE RL_ARQ4_WEIGHTS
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
PHASES_L4=random:100000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
PHASES_C4=random:150000,greedy_solo:200000,greedy_joint:200000,greedy_joint_arq3:200000,expectimax_bayesian:250000

log "esperando $PREVMARK ($PREVLOG)"
until tail -n 1 "$PREVLOG" 2>/dev/null | grep -q " $PREVMARK\$"; do sleep 120; done
[ -f "$PV" ] || { log "ERROR: falta el preview $PV"; log "L4_DONE"; exit 1; }
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"
clean_ps
pkill -f "calc_serve[r].js" 2>/dev/null; sleep 2
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_l4_report.py tests/test_joint_level4.py \
  tests/test_joint_archetype_v3.py tests/test_series_memory_v3.py tests/test_rl_ppo.py tests/test_rl_ddqn.py \
  tests/test_ppo_v2.py tests/test_context_diag.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "L4_DONE"; exit 1; }

train() {  # familia brazo semilla
  local fam=$1 arm=$2 s=$3 dir="$OUT/${1}_${2}_s${3}"
  if [ -f "$dir/final.pt" ]; then log "${fam}_${arm}_s$s ya entrenado (reanudación)"; return; fi
  local ck="$L3/${fam}_L3_s$s/final.pt"
  [ -f "$ck" ] || { log "ERROR ${fam}_${arm}_s$s: falta $ck"; return; }
  local phases=$PHASES_C4; [ "$arm" = L4 ] && phases=$PHASES_L4
  local extra=(); [ "$fam" = ddqn ] && extra=(--lr 1e-4 --batch-size 256)
  local t0=$SECONDS
  env L4_STATS_FILE="$dir.l4stats" python -m showdown.rl.$fam.train --seed "$s" --device cuda --start-ps --expand-omega \
    --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$phases" \
    --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 0 --init-from "$ck" \
    ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "${fam}_${arm}_s$s rc=$? $(( (SECONDS - t0) / 60 )) min"; clean_ps; cache_guard
}
for fam in ppo ddqn; do for s in 0 1 2; do for arm in L4 C4; do train $fam $arm $s; done; done; done
log "entrenamientos terminados"

diag_port() {  # puerto nombre familia checkpoint
  local port=$1 name=$2 fam=$3 ck=$4
  [ -s "$OUT/diag/$name.json" ] && { log "diag $name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "diag $name: falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --games 200 --context --mask-protect 1 \
    --foes random,greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3,greedy_joint_arq4 \
    --out "$OUT/diag/$name.json" > "$OUT/diag/$name.txt" 2>&1
  log "diag $name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8480 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for fam in ppo ddqn; do
  for s in 0 1 2; do
    launch ev_${fam}_L4_s$s $fam "$OUT/${fam}_L4_s$s/final.pt"
    launch ev_${fam}_C4_s$s $fam "$OUT/${fam}_C4_s$s/final.pt"
    launch ev_${fam}_prev_s$s $fam "$L3/${fam}_L3_s$s/final.pt"
  done
done
wait
log "evaluaciones terminadas"; cache_guard
python scripts/analysis/l4_report.py "$OUT" > "$OUT/l4_report.err" 2>&1
log "informe rc=$?"
log "L4_DONE"
