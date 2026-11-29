#!/bin/bash
# ELECCIÓN DE SEMILLA DE PPO v3 / DDQN v2 POR VAL (decisión del usuario, 29-11-2026; son las últimas versiones,
# no las finales). Igual que en PPO v2: policy_diag sobre val, 200 partidas por rival (random, solo, joint,
# expectimax y nivel 3), --context, máscara activada, de a $JOBS en paralelo. Criterio en
# scripts/analysis/l3_val_select.py (media de las 3 heurísticas; desempate por el nivel 3).
#   0. Espera a que termine la confirmación de G 8 / H 2.3 (GH_CONF_DONE): un método a la vez en el servidor.
# Salida: $OUT/val/ev_<fam>_s<k>.json y $OUT/l3_val_select.md. Marca: L3_VAL_DONE.
#
#   JOBS=6 bash scripts/server/l3_val_queue.sh ~/iapsvgc_runs/l3
set -u
OUT=${1:-$HOME/iapsvgc_runs/l3}
JOBS=${JOBS:-6}
PREVLOG=${PREVLOG:-$HOME/iapsvgc_runs/gh_conf/queue.log}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/val
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND
log() { echo "$(date '+%F %T') $*" >> "$OUT/val/queue.log"; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
TEAM=showdown/rl/data/ddqn_team.txt

log "esperando el fin de la confirmación de G 8 / H 2.3 ($PREVLOG)"
until grep -v "vigía caché" "$PREVLOG" 2>/dev/null | tail -n 1 | grep -q " GH_CONF_DONE\$"; do sleep 120; done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"

diag_port() {  # puerto familia semilla
  local port=$1 fam=$2 s=$3 name="ev_$2_s$3" ck="$OUT/$2_L3_s$3/final.pt"
  [ -s "$OUT/val/$name.json" ] && { log "val $name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "val $name: falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --games 200 --context --mask-protect 1 \
    --foes random,greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3 \
    --out "$OUT/val/$name.json" > "$OUT/val/$name.txt" 2>&1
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
python scripts/analysis/l3_val_select.py "$OUT/val" > "$OUT/l3_val_select.md" 2> "$OUT/val/select.err"
log "elección rc=$?: $(grep '^Elegida' "$OUT/l3_val_select.md" | tr '\n' ' ')"
log "L3_VAL_DONE"
