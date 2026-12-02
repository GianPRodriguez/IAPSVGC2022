#!/bin/bash
# VARIANTES DEL BC (protocolo §4.27; pedidas por el usuario el 02-12-2026 tras el fracaso de la fase B, §5.25).
# Mismo BC elegido (cero_todo), sin reentrenar. Rejilla: temperatura del combate (1,0 / 0,5 / 0,3 / 0 = determinista)
# × vista previa (bc con sorteo / bc_greedy / arq = regla de arquetipos del nivel 3) = 12 variantes.
#   1. En val: PPO v4 s0–s2 contra cada variante y contra el nivel 4 (referencia), equipos rivales de clima, trick room
#      y tailwind de val, semillas pareadas, 60 partidas por clase y semilla.
#   2. Elección por la regla de §4.27 (showdown.human_bc.variant_select): banda de hábitos y luego la que deja a PPO v4
#      con menos victorias en clima + trick room.
#   3. Fase B en eval con la variante elegida (human_bc_phase_b_queue.sh, mismos criterios 4–6 de §4.26), en
#      $RUNS/fase_b_v2. Marca VARIANT_DONE.
#   (setsid nohup bash scripts/server/human_bc_variant_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$RUNS/variantes_val}
JOBS=${JOBS:-6}
GAMES=${GAMES:-60}
CACHE_GB=${CACHE_GB:-180}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
TEAM=showdown/rl/data/ddqn_team.txt
mkdir -p "$OUT"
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
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}
log "variantes del BC en $(git rev-parse --short HEAD); JOBS=$JOBS GAMES=$GAMES"
[ -f "$HUMAN_BC_CHECKPOINT" ] || { log "ERROR: falta $HUMAN_BC_CHECKPOINT"; touch "$RUNS/VARIANT_DONE"; exit 1; }
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_foe.py tests/test_human_bc_phase_b.py \
  tests/test_human_bc_variants.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; touch "$RUNS/VARIANT_DONE"; exit 1; }

declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8580 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto carpeta semilla clase foe tau vista_previa
  local port=$1 dir=$2 s=$3 c=$4 foe=$5 tau=$6 pm=$7
  local name="cls_ppo_s${s}_${c}"
  mkdir -p "$OUT/$dir"
  [ -s "$OUT/$dir/$name.json" ] && return
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val OMP_NUM_THREADS=2 HUMAN_BC_TEMPERATURE="$tau" HUMAN_BC_PREVIEW_MODE="$pm" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s$s/final.pt" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foe" --foe-class "$c" --paired \
    --games "$GAMES" --seed "$s" --out "$OUT/$dir/$name.json" > "$OUT/$dir/$name.txt" 2>&1
  log "$dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
# Referencia: el nivel 4 con las mismas semillas y equipos.
for s in 0 1 2; do for c in clima trick_room tailwind; do launch ref_l4 $s $c greedy_joint_arq4 1.0 bc; done; done
while read -r name tau pm; do
  for s in 0 1 2; do for c in clima trick_room tailwind; do launch "$name" $s $c human_bc "$tau" "$pm"; done; done
done < <(python -c "from showdown.human_bc.variant_select import variants
for n, t, p in variants(): print(n, t, p)")
wait
cache_guard
python -m showdown.human_bc.variant_select "$OUT" > "$OUT/select.log" 2>&1
read -r _ PICK TAU PMODE < <(grep '^ELEGIDA ' "$OUT/select.log")
if [ -z "${PICK:-}" ]; then log "ERROR: sin variante elegida (ver select.log)"; touch "$RUNS/VARIANT_DONE"; exit 1; fi
log "elegida $PICK (τ=$TAU, vista previa $PMODE)"
cp "$OUT/variantes_val.md" "$RUNS/variantes_val.md" 2>/dev/null
# Fase B en eval con la variante elegida (criterios 4–6 de §4.26).
OUT="$RUNS/fase_b_v2" MARK="$RUNS/PHASEB2_DONE" WAIT="$RUNS/BC_DONE" REPORT_COPY="$RUNS/fase_b_v2_report.md" \
  BC_TAU="$TAU" BC_PREVIEW_MODE="$PMODE" LABEL="variante $PICK (τ = $TAU, vista previa $PMODE)" JOBS="$JOBS" \
  bash scripts/server/human_bc_phase_b_queue.sh
log "fase B de la variante: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v2_report.md" 2>/dev/null)"
touch "$RUNS/VARIANT_DONE"
log "VARIANT_DONE"
