#!/bin/bash
# F con autojuego y rivales mixtos (protocolo §4.68), encadenada a §4.63, §4.70 y §4.72 (parte A). Corre f_bc_queue.sh con EXP=liga en este mismo proceso, para que el arranque
# automático la reconozca por su nombre. Si la anterior termina con error, queda en pausa.   Marca: FBC_DONE en f_liga. Reanudable.
set -u
EXP=liga
R=$HOME/iapsvgc_runs
OUT=${OUT:-$R/f_liga}
LIGA_DESDE=$R/f_ancla
mkdir -p "$OUT"
# shellcheck disable=SC1091
source "$(dirname "$0")/f_tras.sh"
echo "$(date '+%F %T') en espera" >> "$OUT/queue.log"
espera_ok "$R/f_ancla/queue.log" "FBC_DONE ok" "$R/bc_ref/queue.log" "BCREF_DONE ok"
while [ ! -e "$R/bc_clases/BCCLS_DONE" ]; do sleep 300; done   # solo para no correr a la vez: su resultado no cambia esta corrida
# shellcheck disable=SC1091
source "$(dirname "$0")/f_bc_queue.sh"
