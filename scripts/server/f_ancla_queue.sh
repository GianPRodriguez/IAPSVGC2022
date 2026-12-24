#!/bin/bash
# F con el imitador humano como ancla (protocolo §4.63), encadenada a §4.61.
#   Espera FBC_DONE ok de §4.61 y toma de su f_next.env el F de partida, la mezcla vigente y el BC. Después corre
#   f_bc_queue.sh con EXP=ancla en este mismo proceso, para que el arranque automático la reconozca por su nombre.
#   Marca: FBC_DONE en ~/iapsvgc_runs/f_ancla. Reanudable.
set -u
EXP=ancla
OUT=${OUT:-$HOME/iapsvgc_runs/f_ancla}
FBC=${FBC:-$HOME/iapsvgc_runs/f_bc}
mkdir -p "$OUT"
echo "$(date '+%F %T') en espera de $FBC/FBC_DONE" >> "$OUT/queue.log"
while [ ! -e "$FBC/FBC_DONE" ]; do sleep 300; done
if ! grep -q "FBC_DONE ok" "$FBC/queue.log" || [ ! -s "$FBC/f_next.env" ]; then
  echo "$(date '+%F %T') FBC_DONE ERROR: §4.61 no terminó bien o no dejó f_next.env" >> "$OUT/queue.log"
  touch "$OUT/FBC_DONE"; exit 1
fi
# shellcheck disable=SC1091
source "$FBC/f_next.env"      # F_CK, MOS, F_PV, BASE_ENV
MOS_CTL=$MOS
echo "$(date '+%F %T') parte de $F_CK; mezcla $MOS_CTL; base $BASE_ENV" >> "$OUT/queue.log"
# shellcheck disable=SC1091
source "$(dirname "$0")/f_bc_queue.sh"
