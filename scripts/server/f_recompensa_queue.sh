#!/bin/bash
# F con otra recompensa (protocolo §4.71), encadenada a §4.69. Corre f_bc_queue.sh con EXP=recompensa en este mismo proceso, para que el arranque
# automático la reconozca por su nombre. Si la anterior termina con error, queda en pausa.   Marca: FBC_DONE en f_recompensa. Reanudable.
set -u
EXP=recompensa
R=$HOME/iapsvgc_runs
OUT=${OUT:-$R/f_recompensa}
CTL_DE=$R/f_entradas
mkdir -p "$OUT"
# shellcheck disable=SC1091
source "$(dirname "$0")/f_tras.sh"
echo "$(date '+%F %T') en espera" >> "$OUT/queue.log"
espera_ok "$R/f_entradas/queue.log" "FBC_DONE ok"
# shellcheck disable=SC1091
source "$(dirname "$0")/f_bc_queue.sh"
