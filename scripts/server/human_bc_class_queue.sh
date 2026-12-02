#!/bin/bash
# Criterio 3 de la fase A del BC y copias por arquetipo (protocolo §4.26; showdown/human_bc/class_finetune.py).
# Espera BC_DONE. Si alguna clase con ≥ 300 slots en prueba queda bajo 0,8 × el top-1 global, afina una copia del BC
# elegido con esa clase y repite el criterio; las copias que cumplen van a $RUNS/elegido/clases/<clase>/bc.pt y el
# rival human_bc las usa en la fase B (que espera CLASS_DONE). Sin clases que fallen no entrena nada.
#   (setsid nohup bash scripts/server/human_bc_class_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${HUMAN_BC_DATASET:-$HOME/iapsvgc_data/human_bc_dataset}"
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
LOG="$RUNS/human_bc_class_queue.log"
mkdir -p "$RUNS"
cd "$REPO"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "cola de copias por arquetipo en $(git rev-parse --short HEAD); esperando BC_DONE"
until [ -f "$RUNS/BC_DONE" ]; do sleep 120; done
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
if OMP_NUM_THREADS=4 RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 python -m showdown.human_bc.class_finetune \
    --runs "$RUNS" --data "$DATA" > "$RUNS/clases.log" 2>&1; then
  log "criterio 3: $(python -c "import json;r=json.load(open('$RUNS/clases_result.json'));print('fallan', list(r['fallan']), 'cumple', r['criterio_3'])")"
else
  log "class_finetune FALLÓ (ver clases.log)"
fi
touch "$RUNS/CLASS_DONE"
log "fin"
