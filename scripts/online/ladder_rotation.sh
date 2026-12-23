#!/bin/bash
# Ladder Reg M-D BO3 de §4.58 (parte B, enmienda B): F', I', J' y K' DE A UNO, en rondas de BLOCK series por agente
# hasta SERIES cada uno. De a uno para que nuestras cuentas no se crucen en el ladder (regla 4 de Showdown, «don't game
# the system»); en rondas para que, si el laptop se detiene, los cuatro agentes tengan datos parecidos.
# Reanudable: ladder_md_bo3.py cuenta las series ya anotadas en su series.jsonl. Se detiene con el archivo $OUT/STOP.
#   bash scripts/online/ladder_rotation.sh            (modelos en ~/iapsvgc_online/ladder/models)
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
OUT=${OUT:-$HOME/iapsvgc_online/ladder}
M=${M:-$OUT/models}
SERIES=${SERIES:-50}
BLOCK=${BLOCK:-5}
LOG="$OUT/rotation.log"
mkdir -p "$OUT"
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
log "inicio en $(git -C "$REPO" rev-parse --short HEAD): $SERIES series por agente, rondas de $BLOCK"
for ((n = BLOCK; ; n += BLOCK)); do
  [ $n -gt $SERIES ] && n=$SERIES
  for a in F I J K; do
    [ -e "$OUT/STOP" ] && { log "STOP encontrado"; exit 0; }
    if [ $a = F ]; then ck="$M/F/final.pt"; rep=(); else ck="$M/$a/best_elite.pt"; rep=(--repertorio "$M/$a/repertorio.json"); fi
    python "$REPO/scripts/online/ladder_md_bo3.py" --agent $a --account-env PS_LADDER_$a --checkpoint "$ck" \
      --preview "$M/preview/final.pt" "${rep[@]}" --pool "$M/pool5" --series $n --out "$OUT/$a" >> "$OUT/$a.log" 2>&1
    rc=$?
    done_a=$( [ -f "$OUT/$a/series.jsonl" ] && grep -c . "$OUT/$a/series.jsonl" || echo 0 )
    log "$a rc=$rc series $done_a/$SERIES"
    [ $rc = 0 ] || sleep 60
  done
  [ $n -ge $SERIES ] && break
done
log "fin"
[ -e "$OUT/STOP" ] || touch "$OUT/LADDER_DONE"
