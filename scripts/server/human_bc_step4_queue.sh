#!/bin/bash
# PASO 4 DEL BC: piKL (protocolo §4.33; pedido por el usuario el 04-12-2026).
# π ∝ p_BC(M3, τ = 1) · exp((Q − max Q) / λ), Q = puntaje del evaluador conjunto del nivel 4.
#   1. pruebas
#   2. humo estricto de 4 partidas con λ = 10 (se detiene si hay excepciones o si piKL no recibe puntajes)
#   3. rejilla en val: λ ∈ {5, 10, 25, 50} + nivel 4 de referencia; elección (step4_select)
#   4. fase B en eval (EXTENDED=1, banda de la escalera) → $RUNS/fase_b_v6
#   5. tablero de cierre (imitación: cobertura del núcleo en la fase B + NLL de M3)
# Marca STEP4_DONE.  (setsid nohup bash scripts/server/human_bc_step4_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
V4="$MEM/ppo_M_s0/final.pt"
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
GAMES=${GAMES:-60}
CACHE_GB=${CACHE_GB:-60}
TEAM=showdown/rl/data/ddqn_team.txt
CKPT="$RUNS/paso3/m3/bc.pt"
BCRES="$RUNS/paso3/m3/bc_result.json"
P4="$RUNS/paso4"
GRID="$P4/lambda_val"
mkdir -p "$P4" "$GRID"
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
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA
LOG="$P4/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$RUNS/STEP4_DONE"; log "STEP4_DONE $2"; exit "$1"; }
BAND="$RUNS/banda_escalera.json"
log "paso 4 del BC (piKL) en $(git rev-parse --short HEAD); JOBS=$JOBS GAMES=$GAMES"
[ -s "$BAND" ] || finish 1 "ERROR: falta $BAND (§4.30)"
[ -f "$CKPT" ] || finish 1 "ERROR: falta M3 ($CKPT)"

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_foe.py tests/test_human_bc_phase_b.py \
  tests/test_human_bc_variants.py tests/test_human_bc_step3.py tests/test_human_bc_step4.py \
  tests/test_human_bc_closure.py > "$P4/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$P4/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

export HUMAN_BC_CHECKPOINT="$CKPT" HUMAN_BC_PREVIEW="$RUNS/preview/elegido/preview_bc.pt" HUMAN_BC_HABIT_BAND="$BAND"
export HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=1 HUMAN_BC_PREVIEW_MODE=bc
[ -f "$HUMAN_BC_PREVIEW" ] || { log "aviso: falta la vista previa del BC; usa la de PPO con sorteo"; unset HUMAN_BC_PREVIEW; }
export DAMAGE_CALC_CACHE="$GRID/calc_cache.sqlite"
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

# 2. Humo estricto con λ = 10.
env PS_TEAM_SPLIT=val PS_RL_STRICT=1 OMP_NUM_THREADS=2 HUMAN_BC_PIKL_LAMBDA=10 \
  python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$V4" --port 8650 --agent-team $TEAM \
  --preview-checkpoint "$PV" --context --mask-protect 1 --foes human_bc --foe-class trick_room --games 4 --seed 0 \
  --out "$P4/humo.json" > "$P4/humo.txt" 2>&1
rc=$?; kill_port 8650
HUMO=$(python -c "import json; g=json.load(open('$P4/humo.json'))['rival_decisiones']['human_bc']; print(g.get('exceptions'), json.dumps(g.get('pikl') or {}))" 2>/dev/null)
log "humo rc=$rc excepciones/piKL: $HUMO"
[ $rc = 0 ] && [ -s "$P4/humo.json" ] || finish 1 "ERROR: el humo falla (ver humo.txt)"
python -c "import json,sys; k=json.load(open('$P4/humo.json'))['rival_decisiones']['human_bc'].get('pikl') or {}; sys.exit(0 if k.get('con_puntajes', 0) > 0 else 1)" \
  || finish 1 "ERROR: piKL no recibió puntajes del nivel 4 en el humo"

# 3. Rejilla de λ en val.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8651 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto carpeta semilla clase foe lambda
  local port=$1 dir=$2 s=$3 c=$4 foe=$5 lam=$6
  local name="cls_ppo_s${s}_${c}"
  mkdir -p "$GRID/$dir"
  [ -s "$GRID/$dir/$name.json" ] && return
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val OMP_NUM_THREADS=2 HUMAN_BC_PIKL_LAMBDA="$lam" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s$s/final.pt" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foe" --foe-class "$c" --paired \
    --games "$GAMES" --seed "$s" --out "$GRID/$dir/$name.json" > "$GRID/$dir/$name.txt" 2>&1
  log "λ $dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for s in 0 1 2; do for c in clima trick_room tailwind; do launch ref_l4 $s $c greedy_joint_arq4 ''; done; done
while read -r name lam; do
  for s in 0 1 2; do for c in clima trick_room tailwind; do launch "$name" $s $c human_bc "$lam"; done; done
done < <(python -c "from showdown.human_bc.step4_select import LAMBDAS
for n, l in LAMBDAS: print(n, l)")
wait
cache_guard
python -m showdown.human_bc.step4_select "$GRID" > "$P4/select.log" 2>&1
read -r _ PICK LAM < <(grep '^ELEGIDO ' "$P4/select.log")
[ -n "${PICK:-}" ] || finish 1 "ERROR: sin λ elegido (ver select.log)"
log "λ elegido $LAM ($PICK): $(grep -o 'Elegido: [^*]*\*\* ([^)]*)' "$GRID/paso4_lambda.md")"

# 4. Fase B en eval.
OUT="$RUNS/fase_b_v6" MARK="$RUNS/PHASEB6_DONE" WAIT="$RUNS/BC_DONE" REPORT_COPY="$RUNS/fase_b_v6_report.md" \
  BC_TAU=1.0 BC_TOP_P=1 BC_PIKL="$LAM" BC_CKPT="$CKPT" BC_PREVIEW_MODE=bc BC_PLAN= EXTENDED=1 JOBS="$JOBS" \
  LABEL="paso 4: piKL con el nivel 4, λ = $LAM, sobre M3 a τ = 1, banda de la escalera (§4.33)" \
  bash scripts/server/human_bc_phase_b_queue.sh
log "fase B: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v6_report.md" 2>/dev/null)"

# 5. Tablero (imitación: cobertura del núcleo en las partidas de la fase B y NLL de M3).
python - "$RUNS/fase_b_v6/fase_b_result.json" "$BCRES" "$LAM" "$RUNS/fase_b_v6/imitacion.json" <<'EOF'
import json, sys
fb, res, lam, out = sys.argv[1:]
cov = json.load(open(fb, encoding='utf-8'))['integridad']['pikl']['cobertura']
d = {'cobertura': cov, 'forma': f'núcleo 0,95 del BC en vivo, piKL λ = {lam}',
     'nll_prueba': json.load(open(res, encoding='utf-8'))['test']['nll'], 'modelo': 'M3'}
json.dump(d, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
EOF
log "imitación rc=$? $(cat "$RUNS/fase_b_v6/imitacion.json" 2>/dev/null)"
python -m showdown.human_bc.closure_report --runs "$RUNS" --fase-b "$RUNS/fase_b_v6" --bc-result "$BCRES" \
  --imitacion "$RUNS/fase_b_v6/imitacion.json" --etiqueta "paso 4 (piKL, λ = $LAM)" > /dev/null 2>>"$LOG"
log "tablero: $(grep -o '\*\*[✅❌][^*]*' "$RUNS/fase_b_v6/tablero_cierre.md")"
finish 0 ok
