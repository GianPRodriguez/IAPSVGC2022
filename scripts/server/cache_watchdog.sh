#!/bin/bash
# Vigía de la caché de cálculo de una cola reanudable (regla del usuario: una corrida no debe llenar más de 250 GB;
# si pasa, borrar la caché y empezar otra vez).
# Las colas solo revisan la caché entre trabajos; durante la evaluación en paralelo no hay ese hueco. Este vigía revisa
# cada INTERVAL s y, si la caché llega a LIMIT_GB: detiene la cola y sus procesos, borra la caché (sin procesos que la
# tengan abierta, para que el espacio se libere de verdad) y relanza la cola desde el mismo worktree. La cola se
# reanuda sola (salta entrenamientos con final.pt y evaluaciones con json).
#   WT=<worktree> QUEUE=scripts/server/human_bc_level2_queue.sh OUT=<carpeta de salida> MARK=<marca de fin> \
#     (setsid nohup bash cache_watchdog.sh </dev/null >/dev/null 2>&1 &)
set -u
WT=${WT:?worktree}
QUEUE=${QUEUE:?cola relativa al worktree}
OUT=${OUT:?carpeta de salida}
MARK=${MARK:?marca de fin}
LIMIT_GB=${LIMIT_GB:-220}
INTERVAL=${INTERVAL:-60}
CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
QNAME=$(basename "$QUEUE")
log() { echo "$(date '+%F %T') vigía: $*" >> "$LOG"; }
log "inicio (límite ${LIMIT_GB} GB, cada ${INTERVAL} s)"
while [ ! -e "$MARK" ]; do
  gb=$(du -cBG "$CACHE" "$CACHE"-wal 2>/dev/null | tail -1 | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$LIMIT_GB" ]; then
    log "caché de ${gb} GB: detengo la cola, borro la caché y relanzo"
    pkill -u "$(whoami)" -f "^bash $QUEUE\$" 2>/dev/null
    sleep 2
    pkill -u "$(whoami)" -f "[s]howdown\.rl\..*$OUT/" 2>/dev/null
    sleep 10
    pkill -9 -u "$(whoami)" -f "[s]howdown\.rl\..*$OUT/" 2>/dev/null
    pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null
    pkill -u "$(whoami)" -f "[p]s_seeded_start\.js" 2>/dev/null
    for _ in $(seq 1 30); do fuser -s "$CACHE" 2>/dev/null || break; sleep 2; done
    fuser -s "$CACHE" 2>/dev/null && log "aviso: aún hay procesos con la caché abierta"
    rm -f "$CACHE" "$CACHE"-wal "$CACHE"-shm
    log "caché borrada; relanzo $QNAME"
    (cd "$WT" && setsid nohup bash "$QUEUE" </dev/null >/dev/null 2>&1 &)
    sleep 300
  fi
  sleep "$INTERVAL"
done
log "fin (marca encontrada)"
