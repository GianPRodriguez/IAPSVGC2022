#!/bin/bash
# BANDA DE HÁBITOS DE LA ESCALERA (protocolo §4.30; decisión del usuario del 02-12-2026 tras §5.29).
#   1. Banda = P25–P75 de las tasas por jugador (≥ 100 acciones) en las repeticiones de la escalera
#      (showdown.human_bc.habit_band) → $RUNS/banda_escalera.json.
#   2. Fase B de htr_arq (§5.29) puntuada de nuevo con esa banda, sin partidas nuevas → $RUNS/fase_b_v3_banda2.
#   3. Fase B en eval de hplan_arq (regla plan + vista previa arq, τ = 0) con esa banda → $RUNS/fase_b_v4.
#   Marca BAND2_DONE.  (setsid nohup bash scripts/server/human_bc_band2_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
JOBS=${JOBS:-6}
LOG="$RUNS/band2_queue.log"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
unset HUMAN_BC_HABIT_BAND HUMAN_BC_TEMPERATURE HUMAN_BC_PREVIEW_MODE HUMAN_BC_PLAN
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$RUNS/BAND2_DONE"; log "BAND2_DONE $2"; exit "$1"; }
log "banda de la escalera en $(git rev-parse --short HEAD)"
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_habit_band.py tests/test_human_bc_phase_b.py \
  tests/test_human_bc_variants.py tests/test_human_bc_hybrid.py tests/test_human_bc_foe.py > "$RUNS/band2_tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$RUNS/band2_tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
# 1. Banda.
BAND="$RUNS/banda_escalera.json"
python -m showdown.human_bc.habit_band --out "$BAND" --bots "$REPLAYS/audit/bots.json" "$REPLAYS/bo3" "$REPLAYS/bo1" \
  > "$RUNS/band2_banda.log" 2>&1
[ -s "$BAND" ] || finish 1 "ERROR: no se calculó la banda (ver band2_banda.log)"
log "banda: $(python -c "import json; d=json.load(open('$BAND')); print('Protect', d['protect'], 'cambios', d['cambios'], 'jugadores', d['jugadores'])")"
export HUMAN_BC_HABIT_BAND="$BAND"
# 2. htr_arq con la banda nueva.
rm -rf "$RUNS/fase_b_v3_banda2"; cp -r "$RUNS/fase_b_v3" "$RUNS/fase_b_v3_banda2"
rm -f "$RUNS/fase_b_v3_banda2"/calc_cache.sqlite*
HUMAN_BC_TEMPERATURE=0 HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PLAN=tr python -m showdown.human_bc.phase_b_report \
  "$RUNS/fase_b_v3_banda2" "híbrido htr_arq con la banda de la escalera (§4.30)" > "$RUNS/fase_b_v3_banda2/report.log" 2>&1
log "htr_arq con la banda nueva: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v3_banda2/fase_b_report.md")"
# 3. hplan_arq en eval.
OUT="$RUNS/fase_b_v4" MARK="$RUNS/PHASEB4_DONE" WAIT="$RUNS/BC_DONE" REPORT_COPY="$RUNS/fase_b_v4_report.md" \
  BC_TAU=0 BC_PREVIEW_MODE=arq BC_PLAN=plan JOBS="$JOBS" \
  LABEL="híbrido hplan_arq (τ = 0, vista previa arq, regla de plan plan) con la banda de la escalera (§4.30)" \
  bash scripts/server/human_bc_phase_b_queue.sh
log "hplan_arq: $(grep -o 'Fase B: \*\*[^*]*' "$RUNS/fase_b_v4_report.md" 2>/dev/null)"
finish 0 ok
