#!/bin/bash
# Vista previa del baseline 5 (BC), protocolo §4.26 / docs/human_bc_spec.md §4.
# Espera BC_DONE (cola human_bc_train_queue.sh) y entrena la cabeza de vista previa con preview.jsonl.gz:
#   cero : desde cero
#   v21b : arranque desde la vista previa de PPO v4 (preview_v21b/preview_s0/best.pt)
# Elige la de menor NLL en validación y la copia a $RUNS/preview/elegido/preview_bc.pt. Después comprueba sin
# servidor que el rival human_bc carga el BC elegido, la vista previa y los equipos humanos. Marcador PREVIEW_DONE.
#   (setsid nohup scripts/server/human_bc_preview_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
D="${HUMAN_REPLAYS_DIR:-$HOME/iapsvgc_data/human_replays}"
DATA="${HUMAN_BC_DATASET:-$HOME/iapsvgc_data/human_bc_dataset}"
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
PV="${PPO_V4_PREVIEW:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}"
OUT="$RUNS/preview"
LOG="$RUNS/human_bc_preview_queue.log"
mkdir -p "$OUT"
cd "$REPO"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "cola de vista previa BC en $(git rev-parse --short HEAD); esperando BC_DONE"
until [ -f "$RUNS/BC_DONE" ]; do sleep 120; done
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
log "GPU $CUDA_VISIBLE_DEVICES"
train() {  # nombre, flags...
  local name="$1"; shift
  if [ -f "$OUT/$name/preview_bc_result.json" ]; then log "$name ya entrenado (reanudación)"; return; fi
  log "entrena $name $*"
  if OMP_NUM_THREADS=4 python -m showdown.human_bc.preview_bc --data "$DATA" --out "$OUT/$name" --name "$name" \
      --compare "$PV" "$@" > "$OUT/$name.log" 2>&1; then log "$name ok"; else log "$name FALLÓ (ver $name.log)"; fi
}
train cero
train v21b --init "$PV"
python -m showdown.human_bc.preview_bc --out "$OUT" --report cero v21b > "$OUT/report.log" 2>&1 \
  && log "informe ok: $(cat "$OUT/elegido/ELEGIDO.txt" 2>/dev/null)" || log "informe FALLÓ"
# Comprobación sin servidor del rival (no juega partidas: la fase B espera el OK del usuario).
HUMAN_BC_CHECKPOINT="$RUNS/elegido/bc.pt" HUMAN_BC_PREVIEW="$OUT/elegido/preview_bc.pt" \
HUMAN_BC_TEAMS="$D/audit/human_teams.json" python - >> "$LOG" 2>&1 <<'PY'
from poke_env.ps_client import AccountConfiguration
from showdown.human_bc.foe import build_human_bc_foe
from showdown.human_bc.teams import class_counts, human_teams
f = build_human_bc_foe(account_configuration=AccountConfiguration('BotBCCheck', None),
                       battle_format='gen9championsvgc2026regmc', team=None, server_configuration=None,
                       log_level=40, start_listening=False)
fp = f._frozen_preview
print('rival human_bc: greedy', f.greedy, 'T', f.temperature, '| memoria', f.agent.cfg.series_memory,
      '| vista previa cargada', bool(fp and fp.available), 'sorteo', bool(fp and not fp.greedy),
      '| equipos humanos', len(human_teams()), class_counts())
PY
touch "$RUNS/PREVIEW_DONE"
log "fin"
