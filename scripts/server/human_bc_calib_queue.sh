#!/bin/bash
# CALIBRACIÓN DEL BC Y TABLEROS DE CIERRE (protocolo §4.31, paso 1; pedido por el usuario el 04-12-2026).
#   1. tr_calib: probabilidad de Trick Room, hábitos y cobertura por forma de elegir, sobre situaciones humanas
#      reconstruidas (offline) → $RUNS/calib.
#   2. Tablero de cierre de cada fase B ya medida (closure_report) → tablero_cierre.md en cada carpeta.
#   Marca CALIB_DONE.  (setsid nohup bash scripts/server/human_bc_calib_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
PROCS=${PROCS:-24}
OUT="$RUNS/calib"
mkdir -p "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 OMP_NUM_THREADS=1
unset HUMAN_BC_HABIT_BAND HUMAN_BC_TEMPERATURE HUMAN_BC_PREVIEW_MODE HUMAN_BC_PLAN
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
finish() { touch "$RUNS/CALIB_DONE"; log "CALIB_DONE $2"; exit "$1"; }
log "calibración en $(git rev-parse --short HEAD); PROCS=$PROCS"
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_tr_calib.py tests/test_human_bc_closure.py \
  tests/test_human_bc_convert.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
# 2 primero (segundos): tableros de las fases B medidas.
for d in fase_b fase_b_v2 fase_b_v3 fase_b_v3_banda2 fase_b_v4; do
  [ -s "$RUNS/$d/fase_b_result.json" ] || continue
  python -m showdown.human_bc.closure_report --runs "$RUNS" --fase-b "$RUNS/$d" --etiqueta "$d" > /dev/null 2>>"$OUT/queue.log"
  log "tablero $d: $(grep -o '\*\*[✅❌][^*]*' "$RUNS/$d/tablero_cierre.md")"
done
# 1. Calibración.
t0=$SECONDS
python -m showdown.human_bc.tr_calib --checkpoint "$RUNS/elegido/bc.pt" --out "$OUT" --procs "$PROCS" \
  --bots "$REPLAYS/audit/bots.json" "$REPLAYS/bo3" "$REPLAYS/bo1" > "$OUT/tr_calib.log" 2>&1
rc=$?; log "tr_calib rc=$rc $(( (SECONDS - t0) / 60 )) min"
[ -s "$OUT/tr_calib.md" ] || finish 1 "ERROR: sin informe (ver tr_calib.log)"
finish 0 ok
