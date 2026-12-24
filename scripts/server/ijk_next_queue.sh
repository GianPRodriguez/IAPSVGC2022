#!/bin/bash
# I, J y K desde el F que dejen §4.61 / §4.63 (protocolo §4.66). PREPARADA, NO ENCOLADA. Sin autojuego.
#   Misma receta y evaluación que I', J' y K' (ijk_mega_queue.sh, §4.58): solo cambian el F de partida, el BC y el mosaico,
#   que salen de f_next.env. El control (ctl) es ese F sin entrenar más. Marca: IJKM_DONE en su propia carpeta.
#   Si F no cambió y la base es la misma que la de I'/J'/K', no hay nada que heredar y no corre.
#
#   F_NEXT=~/iapsvgc_runs/f_ancla/f_next.env bash scripts/server/ijk_next_queue.sh
set -u
export OUT=${OUT:-$HOME/iapsvgc_runs/ijk_next}
F_NEXT=${F_NEXT:-$HOME/iapsvgc_runs/f_bc/f_next.env}
MEGA=${MEGA:-$HOME/iapsvgc_runs/mega_fix}
FDIR=$(dirname "$F_NEXT")
mkdir -p "$OUT"
decir() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
while [ ! -e "$FDIR/FBC_DONE" ]; do sleep 600; done
if ! grep -q "FBC_DONE ok" "$FDIR/queue.log" || [ ! -s "$F_NEXT" ]; then
  decir "IJKM_DONE ERROR: $FDIR no terminó bien"; touch "$OUT/IJKM_DONE"; exit 1
fi
set -a
# shellcheck disable=SC1090
source "$F_NEXT"      # F_CK, MOS, F_PV, BASE_ENV
set +a
if [ "$F_CK" = "$MEGA/mega/final.pt" ]; then
  decir "IJKM_DONE ok (F no cambió: I', J' y K' siguen vigentes)"; touch "$OUT/IJKM_DONE"; exit 0
fi
decir "F de partida: $F_CK; mosaico $MOS; base $BASE_ENV"
WAIT=0 SEED_BASE=${SEED_BASE:-86000} exec bash "$(dirname "$0")/ijk_mega_queue.sh"
