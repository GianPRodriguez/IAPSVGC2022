#!/bin/bash
# Cola del baseline 5 (BC, imitador humano), docs/human_bc_spec.md.
# Espera a que termine la descarga (COLLECT_DONE) y corre la auditoría de los datos. Los pasos siguientes
# (conversor, entrenamiento BC, validación) se agregan aquí cuando estén implementados.
#   (setsid nohup scripts/server/human_bc_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
D="${HUMAN_REPLAYS_DIR:-$HOME/iapsvgc_data/human_replays}"
LOG="$D/human_bc_queue.log"
cd "$REPO"
echo "[$(date '+%F %T')] cola BC en $(git rev-parse --short HEAD); esperando COLLECT_DONE" >> "$LOG"
until [ -f "$D/COLLECT_DONE" ]; do sleep 120; done
echo "[$(date '+%F %T')] auditoría" >> "$LOG"
if python -m showdown.human_bc.audit --out "$D/audit" "$D/bo3" "$D/bo1" > "$D/audit.log" 2>&1; then
  echo "[$(date '+%F %T')] auditoría ok; marca de bots" >> "$LOG"
  python -m showdown.human_bc.bots --out "$D/audit" "$D/bo3" "$D/bo1" >> "$D/audit.log" 2>&1     || echo "[$(date '+%F %T')] marca de bots FALLÓ (ver audit.log)" >> "$LOG"
  touch "$D/AUDIT_DONE"
else
  echo "[$(date '+%F %T')] auditoría FALLÓ (ver audit.log)" >> "$LOG"
fi
