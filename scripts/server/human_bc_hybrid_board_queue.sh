#!/bin/bash
# BASELINE 5 HÍBRIDO (protocolo §4.34; decisión del usuario del 04-12-2026): BC + regla de plan, validado con el tablero.
#   1. pruebas
#   2. humo estricto de 4 partidas con k_plan_arq (M3, top-p 0,95, regla plan, vista previa arq)
#   3. rejilla en val: 5 candidatos + nivel 4 de referencia; elección por 6 chequeos (hybrid_board_select)
#   4. fase B en eval (EXTENDED=1, banda de la escalera) → $RUNS/fase_b_v7
#   5. tablero de cierre (imitación: cobertura offline de su forma de elegir y NLL de su red)
# Marca HYBRID_BOARD_DONE.  (setsid nohup bash scripts/server/human_bc_hybrid_board_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
V4="$MEM/ppo_M_s0/final.pt"
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
GAMES=${GAMES:-60}
CACHE_GB=${CACHE_GB:-60}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
OUTD="$RUNS/hibrido_tablero"
GRID="$OUTD/val"
mkdir -p "$OUTD" "$GRID"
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
LOG="$OUTD/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$RUNS/HYBRID_BOARD_DONE"; log "HYBRID_BOARD_DONE $2"; exit "$1"; }
BAND="$RUNS/banda_escalera.json"
log "baseline 5 híbrido en $(git rev-parse --short HEAD); JOBS=$JOBS GAMES=$GAMES"
[ -s "$BAND" ] || finish 1 "ERROR: falta $BAND (§4.30)"
[ -f "$M3" ] && [ -f "$M0" ] || finish 1 "ERROR: faltan M3 o M0"
ckpt_of() { [ "$1" = m3 ] && echo "$M3" || echo "$M0"; }

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_foe.py tests/test_human_bc_phase_b.py \
  tests/test_human_bc_variants.py tests/test_human_bc_hybrid.py tests/test_human_bc_hybrid_board.py \
  tests/test_human_bc_closure.py > "$OUTD/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUTD/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

export HUMAN_BC_PREVIEW="$RUNS/preview/elegido/preview_bc.pt" HUMAN_BC_HABIT_BAND="$BAND"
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

# 2. Humo estricto con k_plan_arq.
env PS_TEAM_SPLIT=val PS_RL_STRICT=1 OMP_NUM_THREADS=2 HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 \
  HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=plan HUMAN_BC_PREVIEW_MODE=arq \
  python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$V4" --port 8660 --agent-team $TEAM \
  --preview-checkpoint "$PV" --context --mask-protect 1 --foes human_bc --foe-class trick_room --games 4 --seed 0 \
  --out "$OUTD/humo.json" > "$OUTD/humo.txt" 2>&1
rc=$?; kill_port 8660
log "humo rc=$rc $(python -c "import json; g=json.load(open('$OUTD/humo.json'))['rival_decisiones']['human_bc']; print('excepciones', g.get('exceptions'), 'plan', g.get('plan'))" 2>/dev/null)"
[ $rc = 0 ] && [ -s "$OUTD/humo.json" ] || finish 1 "ERROR: el humo falla (ver humo.txt)"

# 3. Rejilla en val.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8661 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto carpeta semilla clase foe red tau top_p plan vista_previa
  local port=$1 dir=$2 s=$3 c=$4 foe=$5 net=$6 tau=$7 tp=$8 plan=$9 pv=${10}
  local name="cls_ppo_s${s}_${c}"
  mkdir -p "$GRID/$dir"
  [ -s "$GRID/$dir/$name.json" ] && return
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val OMP_NUM_THREADS=2 HUMAN_BC_CHECKPOINT="$(ckpt_of "$net")" HUMAN_BC_TEMPERATURE="$tau" \
    HUMAN_BC_TOP_P="$tp" HUMAN_BC_PLAN="$plan" HUMAN_BC_PREVIEW_MODE="$pv" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s$s/final.pt" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foe" --foe-class "$c" --paired \
    --games "$GAMES" --seed "$s" --out "$GRID/$dir/$name.json" > "$GRID/$dir/$name.txt" 2>&1
  log "val $dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for s in 0 1 2; do for c in clima trick_room tailwind; do launch ref_l4 $s $c greedy_joint_arq4 m3 1.0 1 '' bc; done; done
while read -r name net tau tp plan pv; do
  for s in 0 1 2; do for c in clima trick_room tailwind; do launch "$name" $s $c human_bc "$net" "$tau" "$tp" "$plan" "$pv"; done; done
done < <(python -c "from showdown.human_bc.hybrid_board_select import CANDIDATES
for c in CANDIDATES: print(*c)")
wait
cache_guard
python -m showdown.human_bc.hybrid_board_select "$GRID" > "$OUTD/select.log" 2>&1
read -r _ PICK NET TAU TOPP PLAN PVM < <(grep '^ELEGIDO ' "$OUTD/select.log")
[ -n "${PICK:-}" ] || finish 1 "ERROR: sin candidato elegido (ver select.log)"
log "elegido $PICK (red $NET, τ=$TAU, top-p $TOPP, regla $PLAN, vista previa $PVM): $(grep -o 'Elegido: [^*]*\*\*[^.]*' "$GRID/hibrido_tablero.md")"
CKPT="$(ckpt_of "$NET")"
BCRES="$(dirname "$CKPT")/bc_result.json"

# 4. Fase B en eval.
OUT="$RUNS/fase_b_v7" MARK="$RUNS/PHASEB7_DONE" WAIT="$RUNS/BC_DONE" REPORT_COPY="$RUNS/fase_b_v7_report.md" \
  BC_TAU="$TAU" BC_TOP_P="$TOPP" BC_CKPT="$CKPT" BC_PREVIEW_MODE="$PVM" BC_PLAN="$PLAN" BC_PIKL= EXTENDED=1 JOBS="$JOBS" \
  LABEL="baseline 5 híbrido $PICK (red ${NET^^}, τ = $TAU, top-p $TOPP, regla $PLAN, vista previa $PVM), banda de la escalera (§4.34)" \
  bash scripts/server/human_bc_phase_b_queue.sh
log "fase B: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v7_report.md" 2>/dev/null)"

# 5. Tablero (imitación: cobertura offline de su forma de elegir en val, §5.32, y NLL de su red).
python - "$RUNS/paso3/calib_$NET/tr_calib.json" "$BCRES" "$TAU" "$TOPP" "${NET^^}" "$RUNS/fase_b_v7/imitacion.json" <<'EOF'
import json, sys
cal, res, tau, tp, net, out = sys.argv[1:]
if float(tau) == 0:
    name = 'τ = 0 (determinista)'
elif float(tp) < 1:
    name = 'top-p ' + ('%g' % float(tp)).replace('.', ',')
else:
    name = 'τ = 1'
h = json.load(open(cal, encoding='utf-8'))['habitos'][name]
d = {'cobertura': h['cobertura'] / 100.0, 'forma': f'{name}, offline en val',
     'nll_prueba': json.load(open(res, encoding='utf-8'))['test']['nll'], 'modelo': net}
json.dump(d, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
EOF
log "imitación rc=$? $(cat "$RUNS/fase_b_v7/imitacion.json" 2>/dev/null)"
python -m showdown.human_bc.closure_report --runs "$RUNS" --fase-b "$RUNS/fase_b_v7" --bc-result "$BCRES" \
  --imitacion "$RUNS/fase_b_v7/imitacion.json" --etiqueta "baseline 5 híbrido ($PICK)" > /dev/null 2>>"$LOG"
log "tablero: $(grep -o '\*\*[✅❌][^*]*' "$RUNS/fase_b_v7/tablero_cierre.md")"
finish 0 ok
