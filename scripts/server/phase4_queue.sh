#!/bin/bash
# FASE 4 DE PPO v4 / DDQN v3 (protocolo §4.25), antes de publicar las versiones:
#   1. Revalidación del nivel 4 v3: PPO v4 (M de la fase 3) y DDQN v3 (L4 de la fase 2), s0–s2, 200 partidas por
#      rival sobre eval, con --context y telemetría del rival. Variantes: v2 (contra nivel 3 y nivel 4 v2), v3a
#      (L4_VERSION=3 L4_V3_READS=0: solo menos azar) y v3b (L4_VERSION=3: menos azar + lecturas). Elección por la
#      regla pre-registrada (phase4_report.py select) -> l4_version.json.
#   2. Brazo A (PPO): PPO v3 + 1M pasos en series BO3, tarea auxiliar 0,1 SIN memoria, misma mezcla que la fase 3
#      (nivel 4 v2). Se compara con N y M de la fase 3 ($MEM).
#   3. Brazos R / C (PPO desde v4 = M, con memoria y tarea auxiliar; DDQN desde v3 = L4): +1M pasos con la mezcla de la
#      fase 3 y el nivel 4 elegido en 1. R con --reward-hp-self 1 (término simétrico de vida, §4.23); C sin él.
#   4. Evaluaciones como en la fase 3 (series: joint, nivel 3, nivel 4; sueltas: 3 heurísticas + nivel 3), con el
#      nivel 4 de cada comparación (A: v2; R / C: el elegido).
#   5. Informe: phase4_report.py -> $OUT/phase4_report.md. Marca: P4_DONE.
#
#   PREVLOG=<log anterior> PREVMARK=<marca> JOBS=6 bash scripts/server/phase4_queue.sh ~/iapsvgc_runs/p4
set -u
OUT=${1:-$HOME/iapsvgc_runs/p4}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-180}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
L4DIR=${L4DIR:-$HOME/iapsvgc_runs/l4}
L3=${L3:-$HOME/iapsvgc_runs/l3}
PREVLOG=${PREVLOG:-$MEM/aux_probe_queue.log}
PREVMARK=${PREVMARK:-AUXP_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/acts "$OUT"/diag
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND RL_PREVIEW_SEARCH \
  L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS RL_REWARD_HP_SELF L4_VERSION L4_V3_READS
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
v4ck() { if [ "$1" = ppo ]; then echo "$MEM/ppo_M_s$2/final.pt"; else echo "$L4DIR/ddqn_L4_s$2/final.pt"; fi; }

log "esperando $PREVMARK ($PREVLOG)"
until tail -n 1 "$PREVLOG" 2>/dev/null | grep -q " $PREVMARK\$"; do sleep 120; done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"
clean_ps
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_joint_level4.py tests/test_phase4_report.py \
  tests/test_aux_targets.py tests/test_ally_mask_and_reward.py tests/test_mem_report.py tests/test_rl_ppo.py \
  tests/test_rl_ddqn.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "P4_DONE"; exit 1; }

# ------------------------------------------------------------------ evaluaciones en paralelo (puertos 8530+)
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8530 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto carpeta nombre familia checkpoint foes "envs" [args...]
  local port=$1 dir=$2 name=$3 fam=$4 ck=$5 foes=$6 envs=$7; shift 7
  [ -s "$dir/$name.json" ] && { log "diag $name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "diag $name: falta $ck"; return; }
  local t0=$SECONDS
  # shellcheck disable=SC2086
  env PS_TEAM_SPLIT=eval $envs python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foes" "$@" \
    --out "$dir/$name.json" > "$dir/$name.txt" 2>&1
  log "diag $name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}

# ------------------------------------------------------------------ 1. revalidación del nivel 4 v3
for fam in ppo ddqn; do for s in 0 1 2; do
  ck=$(v4ck $fam $s)
  launch "$OUT/acts" "rv_${fam}_s${s}_v2" "$fam" "$ck" greedy_joint_arq3,greedy_joint_arq4 \
    "L4_STATS_FILE=$OUT/acts/l4stats_${fam}_s${s}_v2" --games 200
  launch "$OUT/acts" "rv_${fam}_s${s}_v3a" "$fam" "$ck" greedy_joint_arq4 \
    "L4_VERSION=3 L4_V3_READS=0 L4_STATS_FILE=$OUT/acts/l4stats_${fam}_s${s}_v3a" --games 200
  launch "$OUT/acts" "rv_${fam}_s${s}_v3b" "$fam" "$ck" greedy_joint_arq4 \
    "L4_VERSION=3 L4_V3_READS=1 L4_STATS_FILE=$OUT/acts/l4stats_${fam}_s${s}_v3b" --games 200
done; done
wait
VER=$(python scripts/analysis/phase4_report.py select "$OUT" 2> "$OUT/select.err" | tail -1)
case "$VER" in
  3a) L4ENV="L4_VERSION=3 L4_V3_READS=0" ;;
  3b) L4ENV="L4_VERSION=3 L4_V3_READS=1" ;;
  *)  VER=2; L4ENV="L4_VERSION=2" ;;
esac
log "revalidación terminada: nivel 4 elegido v$VER ($L4ENV)"
cache_guard

# ------------------------------------------------------------------ 2 y 3. entrenamientos (de uno en uno)
train() {  # familia brazo semilla checkpoint_inicial "envs" [flags...]
  local fam=$1 arm=$2 s=$3 ck=$4 envs=$5; shift 5
  local dir="$OUT/${fam}_${arm}_s${s}"
  if [ -f "$dir/final.pt" ]; then log "${fam}_${arm}_s$s ya entrenado (reanudación)"; return; fi
  [ -f "$ck" ] || { log "ERROR ${fam}_${arm}_s$s: falta $ck"; return; }
  local extra=(); [ "$fam" = ddqn ] && extra=(--lr 1e-4 --batch-size 256)
  local t0=$SECONDS
  # shellcheck disable=SC2086
  env $envs L4_STATS_FILE="$dir.l4stats" python -m showdown.rl.$fam.train --seed "$s" --device cuda --start-ps \
    --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$PHASES" \
    --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --init-from "$ck" "$@" \
    ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "${fam}_${arm}_s$s rc=$? $(( (SECONDS - t0) / 60 )) min $(grep -o 'aux_acc=[^ ]*' "$dir.txt" | tail -1)"
  clean_ps; cache_guard
}
for s in 0 1 2; do
  train ppo A "$s" "$L3/ppo_L3_s$s/final.pt" "L4_VERSION=2" --series-memory 0 --aux-coef 0.1
done
for fam in ppo ddqn; do for s in 0 1 2; do
  flags=(--series-memory 0 --aux-coef 0); [ "$fam" = ppo ] && flags=(--series-memory 1 --aux-coef 0.1)
  train $fam R "$s" "$(v4ck $fam $s)" "$L4ENV" "${flags[@]}" --reward-hp-self 1
  train $fam C "$s" "$(v4ck $fam $s)" "$L4ENV" "${flags[@]}"
done; done
log "entrenamientos terminados"

# ------------------------------------------------------------------ 4. evaluaciones
SER=greedy_joint,greedy_joint_arq3,greedy_joint_arq4
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
for s in 0 1 2; do
  launch "$OUT/diag" "ser_ppo_A_s$s" ppo "$OUT/ppo_A_s$s/final.pt" "$SER" "L4_VERSION=2" --series --games 80
  launch "$OUT/diag" "ev_ppo_A_s$s" ppo "$OUT/ppo_A_s$s/final.pt" "$NI" "L4_VERSION=2" --games 200
done
for fam in ppo ddqn; do for s in 0 1 2; do for arm in R C; do
  launch "$OUT/diag" "ser_${fam}_${arm}_s$s" "$fam" "$OUT/${fam}_${arm}_s$s/final.pt" "$SER" "$L4ENV" --series --games 80
  launch "$OUT/diag" "ev_${fam}_${arm}_s$s" "$fam" "$OUT/${fam}_${arm}_s$s/final.pt" "$NI" "$L4ENV" --games 200
done; done; done
wait
log "evaluaciones terminadas"; cache_guard
python scripts/analysis/phase4_report.py "$OUT" "$MEM" > "$OUT/phase4_report.err" 2>&1
log "informe rc=$?"
log "P4_DONE"
