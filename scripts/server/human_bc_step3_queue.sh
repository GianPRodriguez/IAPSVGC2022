#!/bin/bash
# PASO 3 DEL BC (protocolo §4.32; docs/human_bc_spec.md §9; pedido por el usuario el 04-12-2026).
# Mejorar el BC sin reglas: bloque de plan en la obs (y rating), elegir modelo y forma de elegir, fase B y tablero.
#   1. pruebas
#   2. conjunto con RL_OBS_PLAN=1 → ~/iapsvgc_data/human_bc_dataset_plan
#   3. M1 (--plan-obs), M2 (--plan-obs --rating-cond), M3 (M2 afinado en clima + trick room) → $RUNS/paso3/m{1,2,3}
#   4. tr_calib --split val de M0–M3 → $RUNS/paso3/calib_m{0..3}
#   5. elección del modelo (step3_select modelos)
#   6. humo de 4 partidas con el elegido (se detiene si hay excepciones)
#   7. rejilla en val: elegido × {τ = 1, top-p 0,95} + nivel 4 de referencia; elección de la forma (step3_select forma)
#   8. fase B en eval (EXTENDED=1, banda de la escalera) → $RUNS/fase_b_v5
#   9. tablero de cierre con la imitación del modelo elegido
# Marca STEP3_DONE.  (setsid nohup bash scripts/server/human_bc_step3_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_plan}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
V4="$MEM/ppo_M_s0/final.pt"
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
PROCS=${PROCS:-24}
JOBS=${JOBS:-6}
GAMES=${GAMES:-60}
CACHE_GB=${CACHE_GB:-180}
TEAM=showdown/rl/data/ddqn_team.txt
P3="$RUNS/paso3"
GRID="$P3/forma_val"
mkdir -p "$P3" "$GRID"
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
  HUMAN_BC_CHECKPOINT
LOG="$P3/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$RUNS/STEP3_DONE"; log "STEP3_DONE $2"; exit "$1"; }
BAND="$RUNS/banda_escalera.json"
log "paso 3 del BC en $(git rev-parse --short HEAD); PROCS=$PROCS JOBS=$JOBS GAMES=$GAMES"
[ -s "$BAND" ] || finish 1 "ERROR: falta $BAND (§4.30)"
[ -f "$RUNS/elegido/bc.pt" ] || finish 1 "ERROR: falta el BC actual (M0)"

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_foe.py tests/test_human_bc_phase_b.py \
  tests/test_human_bc_variants.py tests/test_human_bc_hybrid.py tests/test_human_bc_tr_calib.py \
  tests/test_human_bc_closure.py tests/test_human_bc_convert.py tests/test_human_bc_train.py \
  tests/test_human_bc_step3.py > "$P3/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$P3/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

# 2. Conjunto con el bloque de plan.
export RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1
if [ ! -f "$DATA/DONE" ]; then
  t0=$SECONDS
  rm -rf "$DATA"
  RL_OBS_PLAN=1 OMP_NUM_THREADS=1 python -m showdown.human_bc.build_dataset --out "$DATA" \
    --bots "$REPLAYS/audit/bots.json" --procs "$PROCS" "$REPLAYS/bo3" "$REPLAYS/bo1" > "$P3/dataset.log" 2>&1
  rc=$?; log "conjunto rc=$rc $(( (SECONDS - t0) / 60 )) min; $(du -sh "$DATA" 2>/dev/null | cut -f1)"
  [ $rc = 0 ] || finish 1 "ERROR: conjunto (ver dataset.log)"
  touch "$DATA/DONE"
fi

# 3. Modelos (GPU con más memoria libre; el servidor es compartido).
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
log "GPU $CUDA_VISIBLE_DEVICES"
train() {  # nombre, flags...
  local name="$1"; shift
  if [ -f "$P3/$name/bc_result.json" ]; then log "$name ya entrenado (reanudación)"; return 0; fi
  rm -f "$P3/$name/progress.jsonl"
  local t0=$SECONDS
  OMP_NUM_THREADS=4 python -m showdown.human_bc.train_bc --data "$DATA" --out "$P3/$name" --name "$name" \
    --compare "$V4" "$@" > "$P3/$name.log" 2>&1
  local rc=$?
  log "$name rc=$rc $(( (SECONDS - t0) / 60 )) min $(python -c "import json; r=json.load(open('$P3/$name/bc_result.json')); print('NLL prueba %.3f top-1 %.1f %%' % (r['test']['nll'], 100*r['test']['top1']))" 2>/dev/null)"
  return $rc
}
train m1 --plan-obs
train m2 --plan-obs --rating-cond
if [ -f "$P3/m2/bc.pt" ]; then
  train m3 --init "$P3/m2/bc.pt" --only-class clima,trick_room --lr 1e-4 --epochs 20 --patience 3
fi
unset CUDA_VISIBLE_DEVICES

# 4. Calibración de Trick Room en val (situaciones con el bloque; cada modelo usa las columnas que espera).
for m in m0 m1 m2 m3; do
  ck="$P3/$m/bc.pt"; [ $m = m0 ] && ck="$RUNS/elegido/bc.pt"
  [ -f "$ck" ] || { log "calib $m: sin checkpoint"; continue; }
  [ -s "$P3/calib_$m/tr_calib.json" ] && continue
  t0=$SECONDS
  RL_OBS_PLAN=1 OMP_NUM_THREADS=1 python -m showdown.human_bc.tr_calib --checkpoint "$ck" --out "$P3/calib_$m" \
    --split val --procs "$PROCS" --bots "$REPLAYS/audit/bots.json" "$REPLAYS/bo3" "$REPLAYS/bo1" \
    > "$P3/calib_$m.log" 2>&1
  log "calib $m rc=$? $(( (SECONDS - t0) / 60 )) min"
done

# 5. Modelo.
python -m showdown.human_bc.step3_select modelos "$RUNS" "$P3" > "$P3/select_modelo.log" 2>&1
read -r _ PICK CKPT < <(grep '^ELEGIDO ' "$P3/select_modelo.log")
[ -n "${PICK:-}" ] && [ -f "${CKPT:-}" ] || finish 1 "ERROR: sin modelo elegido (ver select_modelo.log)"
log "modelo elegido $PICK ($CKPT)"
BCRES="$(dirname "$CKPT")/bc_result.json"
unset RL_OBS_SERIES_MEMORY RL_OBS_ABILITIES

export HUMAN_BC_CHECKPOINT="$CKPT" HUMAN_BC_PREVIEW="$RUNS/preview/elegido/preview_bc.pt" HUMAN_BC_HABIT_BAND="$BAND"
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

# 6. Humo: 4 partidas estrictas con el elegido (obs con bloque, sorteo recortado).
env PS_TEAM_SPLIT=val PS_RL_STRICT=1 OMP_NUM_THREADS=2 HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 \
  python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$V4" --port 8640 --agent-team $TEAM \
  --preview-checkpoint "$PV" --context --mask-protect 1 --foes human_bc --foe-class trick_room --games 4 --seed 0 \
  --out "$P3/humo.json" > "$P3/humo.txt" 2>&1
rc=$?; kill_port 8640
log "humo rc=$rc"
[ $rc = 0 ] && [ -s "$P3/humo.json" ] || finish 1 "ERROR: el humo falla (ver humo.txt)"

# 7. Forma de elegir en val (§4.31 paso 2 con la banda de la escalera).
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8641 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto carpeta semilla clase foe tau top_p
  local port=$1 dir=$2 s=$3 c=$4 foe=$5 tau=$6 tp=$7
  local name="cls_ppo_s${s}_${c}"
  mkdir -p "$GRID/$dir"
  [ -s "$GRID/$dir/$name.json" ] && return
  local t0=$SECONDS
  env PS_TEAM_SPLIT=val OMP_NUM_THREADS=2 HUMAN_BC_TEMPERATURE="$tau" HUMAN_BC_TOP_P="$tp" HUMAN_BC_PREVIEW_MODE=bc \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$MEM/ppo_M_s$s/final.pt" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foe" --foe-class "$c" --paired \
    --games "$GAMES" --seed "$s" --out "$GRID/$dir/$name.json" > "$GRID/$dir/$name.txt" 2>&1
  log "forma $dir/$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
for s in 0 1 2; do for c in clima trick_room tailwind; do launch ref_l4 $s $c greedy_joint_arq4 1.0 1; done; done
while read -r name tau tp; do
  for s in 0 1 2; do for c in clima trick_room tailwind; do launch "$name" $s $c human_bc "$tau" "$tp"; done; done
done < <(python -c "from showdown.human_bc.step3_select import DECODINGS
for n, t, p in DECODINGS: print(n, t, p)")
wait
cache_guard
python -m showdown.human_bc.step3_select forma "$GRID" > "$P3/select_forma.log" 2>&1
read -r _ FORMA TAU TOPP < <(grep '^ELEGIDA ' "$P3/select_forma.log")
[ -n "${FORMA:-}" ] || finish 1 "ERROR: sin forma elegida (ver select_forma.log)"
log "forma elegida $FORMA (τ=$TAU, top-p $TOPP)"

# 8. Fase B en eval.
OUT="$RUNS/fase_b_v5" MARK="$RUNS/PHASEB5_DONE" WAIT="$RUNS/BC_DONE" REPORT_COPY="$RUNS/fase_b_v5_report.md" \
  BC_TAU="$TAU" BC_TOP_P="$TOPP" BC_CKPT="$CKPT" BC_PREVIEW_MODE=bc BC_PLAN= EXTENDED=1 JOBS="$JOBS" \
  LABEL="paso 3: modelo $PICK, $FORMA (τ = $TAU, top-p $TOPP), sin reglas, banda de la escalera (§4.32)" \
  bash scripts/server/human_bc_phase_b_queue.sh
log "fase B: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v5_report.md" 2>/dev/null)"

# 9. Tablero de cierre (imitación: cobertura de la forma elegida en val y, si cambió la red, NLL de prueba).
python - "$P3/calib_${PICK,,}/tr_calib.json" "$BCRES" "$PICK" "$TOPP" "$RUNS/fase_b_v5/imitacion.json" <<'EOF'
import json, sys
cal, res, pick, tp, out = sys.argv[1:]
name = 'τ = 1' if float(tp) >= 1 else 'top-p ' + ('%g' % float(tp)).replace('.', ',')
h = json.load(open(cal, encoding='utf-8'))['habitos'][name]
d = {'cobertura': h['cobertura'] / 100.0, 'forma': name}
if pick != 'M0':
    d['nll_prueba'] = json.load(open(res, encoding='utf-8'))['test']['nll']
    d['modelo'] = pick
json.dump(d, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
EOF
log "imitación rc=$? $(cat "$RUNS/fase_b_v5/imitacion.json" 2>/dev/null)"
python -m showdown.human_bc.closure_report --runs "$RUNS" --fase-b "$RUNS/fase_b_v5" --bc-result "$BCRES" \
  --imitacion "$RUNS/fase_b_v5/imitacion.json" --etiqueta "paso 3 ($PICK, $FORMA)" > /dev/null 2>>"$LOG"
log "tablero: $(grep -o '\*\*[✅❌][^*]*' "$RUNS/fase_b_v5/tablero_cierre.md")"
finish 0 ok
