#!/bin/bash
# DIAGNÓSTICO DE TRICK ROOM (protocolo §4.28; pedido por el usuario el 02-12-2026 tras §5.27).
# ¿El BC usa Trick Room cuando puede, como los humanos? Misma medida (context_diag.tr_opportunities) en:
#   1. las repeticiones humanas de la escalera (todas las perspectivas humanas);
#   2. partidas en vivo en eval, equipos rivales de clase trick room, PPO v4 s0–s2, 134 partidas pareadas por semilla,
#      contra el nivel 4 (referencia) y las variantes del BC t0_bc, t10_bc y t0_arq.
# Antes, una prueba de 2 partidas confirma que el protocolo trae la hoja del rival (|showteam|). Marca TRDIAG_DONE.
#   (setsid nohup bash scripts/server/human_bc_tr_diag_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$RUNS/tr_diag}
JOBS=${JOBS:-6}
GAMES=${GAMES:-134}
CACHE_GB=${CACHE_GB:-180}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
TEAM=showdown/rl/data/ddqn_team.txt
mkdir -p "$OUT/live"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
unset PS_RL_STRICT RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER \
  PS_JOINT_ARCHETYPE PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE \
  PS_TEAM_SPLIT RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND \
  RL_PREVIEW_SEARCH L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS RL_REWARD_HP_SELF L4_VERSION L4_V3_READS \
  HUMAN_BC_HUMAN_TEAMS HUMAN_BC_TEMPERATURE HUMAN_BC_PREVIEW_MODE
export HUMAN_BC_CHECKPOINT="$RUNS/elegido/bc.pt" HUMAN_BC_PREVIEW="$RUNS/preview/elegido/preview_bc.pt"
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
finish() { touch "$RUNS/TRDIAG_DONE"; log "TRDIAG_DONE $*"; exit "${1:-0}"; }
log "diagnóstico de trick room en $(git rev-parse --short HEAD); JOBS=$JOBS GAMES=$GAMES"
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_tr_opportunities.py tests/test_human_bc_foe.py \
  > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan"; finish 1; }

run() {  # puerto carpeta semilla foe tau vista_previa partidas
  local port=$1 dir=$2 s=$3 foe=$4 tau=$5 pm=$6 n=$7
  local name="cls_ppo_s${s}_trick_room"
  mkdir -p "$OUT/live/$dir"
  [ -s "$OUT/live/$dir/$name.json" ] && return
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 HUMAN_BC_TEMPERATURE="$tau" HUMAN_BC_PREVIEW_MODE="$pm" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s$s/final.pt" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foe" --foe-class trick_room \
    --paired --games "$n" --seed "$s" --out "$OUT/live/$dir/$name.json" > "$OUT/live/$dir/$name.txt" 2>&1
  log "$dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
# 1. Prueba: 2 partidas; el lado rival debe traer su hoja.
OUT_SMOKE="$OUT/smoke"; mkdir -p "$OUT_SMOKE"
env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 HUMAN_BC_TEMPERATURE=0 HUMAN_BC_PREVIEW_MODE=bc \
  python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s0/final.pt" --port 8600 \
  --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes human_bc --foe-class trick_room \
  --paired --games 2 --seed 0 --out "$OUT_SMOKE/smoke.json" > "$OUT_SMOKE/smoke.txt" 2>&1
kill_port 8600
ok=$(python -c "import json,sys
d=json.load(open('$OUT_SMOKE/smoke.json'))
g=d.get('partidas') or []
print(int(bool(g) and all('sin_hoja' not in (x.get('tr_oportunidades') or {}).get('rival', {'sin_hoja':1}) for x in g)))" 2>>"$OUT/queue.log")
log "prueba: hoja del rival en el protocolo = $ok"
[ "$ok" = 1 ] || { log "ERROR: sin |showteam| del rival; se detiene"; finish 1; }

# 2. Humanos (solo CPU, en segundo plano).
python -m showdown.human_bc.tr_diag --out "$OUT" --replays "$REPLAYS/bo3" "$REPLAYS/bo1" \
  --bots "$REPLAYS/audit/bots.json" > "$OUT/humanos.log" 2>&1 &
HPID=$!

# 3. En vivo.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8600 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  run "$p" "$@" &
  PORT_PID[$p]=$!
}
for s in 0 1 2; do
  launch ref_l4 $s greedy_joint_arq4 1.0 bc "$GAMES"
  launch t0_bc $s human_bc 0 bc "$GAMES"
  launch t10_bc $s human_bc 1.0 bc "$GAMES"
  launch t0_arq $s human_bc 0 arq "$GAMES"
done
wait
wait $HPID 2>/dev/null; [ -s "$OUT/humanos_tr.json" ] && log "humanos ok" || log "aviso: humanos FALLÓ (ver humanos.log)"
rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
python -m showdown.human_bc.tr_diag --out "$OUT" --runs "$OUT/live" > "$OUT/report.log" 2>&1
log "informe rc=$?"
cp "$OUT/tr_diag.md" "$RUNS/tr_diag.md" 2>/dev/null
finish 0
