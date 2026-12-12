#!/bin/bash
# Relanza las colas cortadas por un reinicio del servidor (pedido del usuario, 11-12-2026). Va en el crontab:
#   @reboot bash $HOME/iapsvgc_scratch/resume_queues.sh
# Registro: $HOME/iapsvgc_scratch/colas_activas.txt, una cola por línea, campos separados por '|':
#   carpeta_de_trabajo|scripts/server/<cola>.sh|carpeta_de_salida|nombre_de_la_marca_de_fin
# Para cada cola sin su marca de fin y que no esté corriendo: relanza la cola y su vigía de caché desde la misma carpeta
# (las colas se reanudan solas). Las colas terminadas se ignoran; se pueden borrar del registro cuando se quiera.
# DRY=1: solo informa qué haría. WAIT: segundos de espera al arrancar (red, GPU y disco listos).
set -u
REG=${REG:-$HOME/iapsvgc_scratch/colas_activas.txt}
LOG=${LOG:-$HOME/iapsvgc_scratch/resume_queues.log}
WD=${WD:-$HOME/iapsvgc_scratch/cache_watchdog.sh}
DRY=${DRY:-0}
log() { echo "$(date '+%F %T') $*" >> "$LOG"; [ "$DRY" = 1 ] && echo "$*"; }
[ "$DRY" = 1 ] || sleep "${WAIT:-180}"
[ -s "$REG" ] || { log "sin registro ($REG)"; exit 0; }
log "inicio (arranque del servidor: $(uptime -s 2>/dev/null))"
while IFS='|' read -r wt queue out mark; do
  [ -z "${wt// }" ] && continue
  case "$wt" in \#*) continue ;; esac
  wt=${wt/#\~/$HOME}; out=${out/#\~/$HOME}
  name=$(basename "$queue")
  if [ -e "$out/$mark" ]; then log "$name: terminada ($mark), no se relanza"; continue; fi
  if pgrep -u "$(whoami)" -f "^bash $queue\$" > /dev/null; then log "$name: ya corre"; continue; fi
  if [ ! -f "$wt/$queue" ]; then log "$name: ERROR, falta $wt/$queue"; continue; fi
  if [ "$DRY" = 1 ]; then log "$name: se relanzaría desde $wt"; continue; fi
  mkdir -p "$out"
  echo "$(date '+%F %T') relanzada sola tras el reinicio del servidor ($(uptime -s 2>/dev/null))" >> "$out/queue.log"
  (cd "$wt" && setsid nohup bash "$queue" </dev/null >/dev/null 2>&1 &)
  sleep 3
  (cd "$wt" && WT="$wt" QUEUE="$queue" OUT="$out" MARK="$out/$mark" setsid nohup bash "$WD" </dev/null >/dev/null 2>&1 &)
  log "$name: relanzada desde $wt (con vigía)"
  sleep 5
done < "$REG"
log "fin"
