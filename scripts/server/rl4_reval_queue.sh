#!/bin/bash
# REVALIDACIÓN DEL NIVEL 4 v2 (protocolo §4.23; la fase 0 mostró que el nivel 4 v1 no era más difícil que el nivel 3:
# PPO 78,8 frente a 79,0 %; DDQN 57,8 frente a 52,7 %; Protect 2,8 % frente a 9,9 % de las personas).
# Cambios v2: menos azar (τ ∈ [0,1; 0,4]), Protect como una persona (con probabilidad, si hay amenaza fuerte, en el
# turno 1 o para gastar el campo ajeno) y lecturas fuertes (con evidencia, pegarle al compañero del que suele hacer
# Protect).
#   0. Espera a que termine la repetición de D-search-preview de la fase 0 (RL4_P0_DONE después de "repetición").
#   1. Tests.  2. policy_diag sobre eval, PPO v3 y DDQN v2 s0–s2, contra joint, nivel 3 y nivel 4 v2, 200 partidas
#   por rival, --context, de a $JOBS.  3. Informe de hábitos y tasas: $OUT/rl4_reval_report.md. Marca: RL4_REVAL_DONE.
#
#   JOBS=6 bash scripts/server/rl4_reval_queue.sh ~/iapsvgc_runs/rl4_reval
set -u
OUT=${1:-$HOME/iapsvgc_runs/rl4_reval}
JOBS=${JOBS:-6}
L3=${L3:-$HOME/iapsvgc_runs/l3}
P0LOG=${P0LOG:-$HOME/iapsvgc_runs/rl4_p0/queue.log}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/acts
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
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
TEAM=showdown/rl/data/ddqn_team.txt

log "esperando la repetición de D-search-preview ($P0LOG)"
until grep -q "repetición de D-search-preview" "$P0LOG" 2>/dev/null && tail -n 1 "$P0LOG" | grep -q " RL4_P0_DONE\$"; do
  sleep 120
done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_joint_level4.py tests/test_joint_archetype_v3.py \
  tests/test_context_diag.py tests/test_rl4_phase0.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "RL4_REVAL_DONE"; exit 1; }

diag_port() {  # puerto nombre familia checkpoint
  local port=$1 name=$2 fam=$3 ck=$4
  [ -s "$OUT/acts/$name.json" ] && { log "$name ya hecho (reanudación)"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval L4_STATS_FILE="$OUT/acts/l4stats_$name" python -m showdown.rl.ddqn.policy_diag \
    --agent "$fam" --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --games 200 \
    --context --mask-protect 1 --foes greedy_joint,greedy_joint_arq3,greedy_joint_arq4 \
    --out "$OUT/acts/$name.json" > "$OUT/acts/$name.txt" 2>&1
  log "$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8490 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for fam in ppo ddqn; do for s in 0 1 2; do
  launch "ev_${fam}_s$s" "$fam" "$L3/${fam}_L3_s$s/final.pt"
done; done
wait
rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
python - "$OUT" > "$OUT/report.err" 2>&1 <<'PY'
import sys
from pathlib import Path
from scripts.analysis import rl4_phase0_report as R
out = Path(sys.argv[1])
txt = '# Revalidación del nivel 4 v2 (protocolo §4.23)\n\n' + '\n'.join(R.acts_section(out)) + '\n'
(out / 'rl4_reval_report.md').write_text(txt, encoding='utf-8')
print(txt)
PY
log "informe rc=$? ($OUT/rl4_reval_report.md)"
log "RL4_REVAL_DONE"
