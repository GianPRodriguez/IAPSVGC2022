#!/bin/bash
# Entrenamiento del baseline 5 (BC), protocolo §4.26 / docs/human_bc_spec.md §4.
# Espera CONVERT_DONE (cola human_bc_queue.sh) y entrena 4 variantes pre-registradas:
#   cero_todo  : desde cero, todas las decisiones de entrenamiento
#   v4_todo    : arranque desde PPO v4 (ppo_M_s0/final.pt)
#   cero_alto  : desde cero, solo la mitad superior por rating (cuantil 0,5)
#   v4_alto    : arranque desde PPO v4, mitad superior
# Elige la de menor NLL en validación (bc_report.py) y la copia a $RUNS/elegido/bc.pt. Marcador BC_DONE.
#   (setsid nohup scripts/server/human_bc_train_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
D="${HUMAN_REPLAYS_DIR:-$HOME/iapsvgc_data/human_replays}"
DATA="${HUMAN_BC_DATASET:-$HOME/iapsvgc_data/human_bc_dataset}"
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
V4="${PPO_V4_CK:-$HOME/iapsvgc_runs/mem/ppo_M_s0/final.pt}"
LOG="$RUNS/human_bc_train_queue.log"
mkdir -p "$RUNS"
cd "$REPO"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "cola de entrenamiento BC en $(git rev-parse --short HEAD); esperando CONVERT_DONE"
until [ -f "$D/CONVERT_DONE" ]; do sleep 120; done
# GPU con más memoria libre (el servidor es compartido).
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
log "GPU $CUDA_VISIBLE_DEVICES"
train() {  # nombre, flags...
  local name="$1"; shift
  if [ -f "$RUNS/$name/bc_result.json" ]; then log "$name ya entrenado (reanudación)"; return; fi
  rm -f "$RUNS/$name/progress.jsonl"
  log "entrena $name $*"
  if OMP_NUM_THREADS=4 python -m showdown.human_bc.train_bc --data "$DATA" --out "$RUNS/$name" --name "$name" \
      --compare "$V4" "$@" > "$RUNS/$name.log" 2>&1; then log "$name ok"; else log "$name FALLÓ (ver $name.log)"; fi
}
train cero_todo
train v4_todo --init "$V4"
train cero_alto --min-rating-q 0.5
train v4_alto --init "$V4" --min-rating-q 0.5
python -m showdown.human_bc.bc_report "$RUNS" "$RUNS/bc_report.md" cero_todo v4_todo cero_alto v4_alto \
  > "$RUNS/bc_report.log" 2>&1 && log "informe ok: $(cat "$RUNS/elegido/ELEGIDO.txt" 2>/dev/null)" || log "informe FALLÓ"
cp "$DATA/convert_report.md" "$RUNS/convert_report.md" 2>/dev/null
cp "$D/audit/audit.md" "$RUNS/audit.md" 2>/dev/null
touch "$RUNS/BC_DONE"
log "fin"
