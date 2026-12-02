#!/bin/bash
# HÍBRIDO BC + PLAN (protocolo §4.29; pedido por el usuario el 02-12-2026 tras el diagnóstico de trick room, §5.28).
# BC con τ = 0 y la regla de plan (HUMAN_BC_PLAN = tr / plan) × vista previa (bc / arq) = 4 variantes, más h0_bc
# (t0_bc sin regla) y el nivel 4 como referencias.
#   0. Prueba de 2 partidas: la regla se aplica (plan forzado > 0) y sin excepciones.
#   1. En val: PPO v4 s0–s2, equipos rivales de clima, trick room y tailwind, semillas pareadas, 60 por clase y semilla.
#   2. Elección (showdown.human_bc.hybrid_select) y diagnóstico de trick room sobre la rejilla (tr_diag).
#   3. Fase B en eval de la elegida (human_bc_phase_b_queue.sh) en $RUNS/fase_b_v3. Marca HYBRID_DONE.
#   (setsid nohup bash scripts/server/human_bc_hybrid_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$RUNS/hibrido_val}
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
  HUMAN_BC_HUMAN_TEAMS HUMAN_BC_TEMPERATURE HUMAN_BC_PREVIEW_MODE HUMAN_BC_PLAN
export HUMAN_BC_CHECKPOINT="$RUNS/elegido/bc.pt" HUMAN_BC_PREVIEW="$RUNS/preview/elegido/preview_bc.pt"
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
finish() { touch "$RUNS/HYBRID_DONE"; log "HYBRID_DONE $2"; exit "$1"; }
log "híbrido BC + plan en $(git rev-parse --short HEAD); JOBS=$JOBS GAMES=$GAMES"
[ -f "$HUMAN_BC_CHECKPOINT" ] || { log "ERROR: falta $HUMAN_BC_CHECKPOINT"; finish 1 error; }
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_foe.py tests/test_human_bc_phase_b.py \
  tests/test_human_bc_variants.py tests/test_human_bc_hybrid.py tests/test_tr_opportunities.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; finish 1 error; }

diag() {  # puerto carpeta semilla clase foe tau vista_previa plan partidas
  local port=$1 dir=$2 s=$3 c=$4 foe=$5 tau=$6 pm=$7 pl=$8 n=$9
  local name="cls_ppo_s${s}_${c}"
  mkdir -p "$OUT/$dir"
  [ -s "$OUT/$dir/$name.json" ] && return
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val OMP_NUM_THREADS=2 HUMAN_BC_TEMPERATURE="$tau" HUMAN_BC_PREVIEW_MODE="$pm" HUMAN_BC_PLAN="$pl" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s$s/final.pt" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foe" --foe-class "$c" --paired \
    --games "$n" --seed "$s" --out "$OUT/$dir/$name.json" > "$OUT/$dir/$name.txt" 2>&1
  log "$dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
# 0. Prueba.
diag 8620 prueba 0 trick_room human_bc 0 arq tr 4
ok=$(python -c "import json
d=json.load(open('$OUT/prueba/cls_ppo_s0_trick_room.json'))
g=(d.get('rival_decisiones') or {}).get('human_bc') or {}
print(int((g.get('plan') or {}).get('forzado', 0) > 0 and not g.get('excepciones')), g)" 2>>"$OUT/queue.log")
log "prueba: $ok"
[ "${ok%% *}" = 1 ] || { log "ERROR: la regla de plan no se aplicó o hubo excepciones; se detiene"; finish 1 error; }

declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8620 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag "$p" "$@" &
  PORT_PID[$p]=$!
}
for s in 0 1 2; do for c in clima trick_room tailwind; do
  launch ref_l4 $s $c greedy_joint_arq4 1.0 bc "" "$GAMES"
done; done
while read -r name tau pm pl; do
  for s in 0 1 2; do for c in clima trick_room tailwind; do launch "$name" $s $c human_bc "$tau" "$pm" "$pl" "$GAMES"; done; done
done < <(python -c "from showdown.human_bc.hybrid_select import variants
for n, t, p, l in variants(): print(n, t, p, l or '-')" | sed 's/ -$/ /')
wait
rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
python -m showdown.human_bc.hybrid_select "$OUT" > "$OUT/select.log" 2>&1
python -m showdown.human_bc.tr_diag --out "$OUT/tr_diag" --runs "$OUT" > "$OUT/tr_diag.log" 2>&1
cp "$RUNS/tr_diag/humanos_tr.json" "$OUT/tr_diag/" 2>/dev/null && \
  python -m showdown.human_bc.tr_diag --out "$OUT/tr_diag" --runs "$OUT" > "$OUT/tr_diag.log" 2>&1
read -r _ PICK TAU PMODE PLAN < <(grep '^ELEGIDA ' "$OUT/select.log")
[ -n "${PICK:-}" ] || { log "ERROR: sin variante elegida (ver select.log)"; finish 1 error; }
log "elegida $PICK (τ=$TAU, vista previa $PMODE, plan $PLAN)"
cp "$OUT/hibrido_val.md" "$RUNS/hibrido_val.md" 2>/dev/null
# 3. Fase B en eval (criterios 4–6 de §4.26).
OUT="$RUNS/fase_b_v3" MARK="$RUNS/PHASEB3_DONE" WAIT="$RUNS/BC_DONE" REPORT_COPY="$RUNS/fase_b_v3_report.md" \
  BC_TAU="$TAU" BC_PREVIEW_MODE="$PMODE" BC_PLAN="$PLAN" JOBS="$JOBS" \
  LABEL="híbrido $PICK (τ = $TAU, vista previa $PMODE, regla de plan $PLAN)" \
  bash scripts/server/human_bc_phase_b_queue.sh
log "fase B del híbrido: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v3_report.md" 2>/dev/null)"
finish 0 ok
