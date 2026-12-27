#!/bin/bash
# F con entradas nuevas (protocolo §4.69), encadenada a §4.68. Corre f_bc_queue.sh con EXP=entradas en este mismo proceso, para que el arranque
# automático la reconozca por su nombre. Si la anterior termina con error, queda en pausa.   Marca: FBC_DONE en f_entradas. Reanudable.
set -u
EXP=entradas
R=$HOME/iapsvgc_runs
OUT=${OUT:-$R/f_entradas}
DESDE=$R/f_liga
CTL_DE=$R/f_liga
mkdir -p "$OUT"
# shellcheck disable=SC1091
source "$(dirname "$0")/f_tras.sh"
echo "$(date '+%F %T') en espera" >> "$OUT/queue.log"
espera_ok "$R/f_liga/queue.log" "FBC_DONE ok"
# shellcheck disable=SC1091
source "$(dirname "$0")/f_bc_queue.sh"
