#!/bin/bash
# ELECCIÓN DE SEMILLA DE PPO v4 / DDQN v3 POR VAL (pendiente desde §5.22 / §5.23; preparada el 02-12-2026 a pedido
# del usuario). Mismo procedimiento que PPO v2 y PPO v3 / DDQN v2 (l3_val_queue.sh): policy_diag sobre val, 200
# partidas por rival (random, solo, joint, expectimax, nivel 3 y, descriptivo, nivel 4), --context, máscara activada.
# Criterio (l3_val_select.py): media de las 3 heurísticas; desempate por el nivel 3.
#   PPO v4 = ~/iapsvgc_runs/mem/ppo_M_s{0,1,2}/final.pt   DDQN v3 = ~/iapsvgc_runs/l4/ddqn_L4_s{0,1,2}/final.pt
#   0. Espera PHASEB_DONE (fase B del BC): un método a la vez en el servidor.
# Salida: $OUT/ev_<fam>_s<k>.json y $OUT/v4_val_select.md (+ copia a docs al documentar). Marca: V4_VAL_DONE.
#   (setsid nohup bash scripts/server/v4_val_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/v4_val}
JOBS=${JOBS:-6}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
L4DIR=${L4DIR:-$HOME/iapsvgc_runs/l4}
PREVMARK=${PREVMARK:-$HOME/iapsvgc_runs/human_bc/PHASEB_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND RL_PREVIEW_SEARCH \
  L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS RL_REWARD_HP_SELF L4_VERSION L4_V3_READS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
TEAM=showdown/rl/data/ddqn_team.txt
ck() { if [ "$1" = ppo ]; then echo "$MEM/ppo_M_s$2/final.pt"; else echo "$L4DIR/ddqn_L4_s$2/final.pt"; fi; }

log "esperando $PREVMARK"
until [ -f "$PREVMARK" ]; do sleep 120; done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"
diag_port() {  # puerto familia semilla
  local port=$1 fam=$2 s=$3 name="ev_$2_s$3" c; c=$(ck "$2" "$3")
  [ -s "$OUT/$name.json" ] && { log "val $name ya hecho (reanudación)"; return; }
  [ -f "$c" ] || { log "val $name: falta $c"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$c" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --games 200 --context --mask-protect 1 \
    --foes random,greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3,greedy_joint_arq4 \
    --out "$OUT/$name.json" > "$OUT/$name.txt" 2>&1
  log "val $name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8460 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for fam in ppo ddqn; do for s in 0 1 2; do launch $fam $s; done; done
wait
python scripts/analysis/l3_val_select.py "$OUT" "PPO v4 / DDQN v3" > "$OUT/v4_val_select.md" 2> "$OUT/select.err"
log "elección rc=$?: $(grep '^Elegida' "$OUT/v4_val_select.md" | tr '\n' ' ')"
log "V4_VAL_DONE"
