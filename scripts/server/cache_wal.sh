#!/bin/bash
# Devuelve al disco el archivo auxiliar (-wal) de la caché de cálculo al terminar cada entrenamiento de una cola.
# El -wal conserva su tamaño máximo entre entrenamientos y el vigía (cache_watchdog.sh) lo cuenta: con varios seguidos
# podría llegar al límite y cortar uno a medias. No borra datos: solo consolida (checkpoint de SQLite).
#   OUT=<carpeta de salida> MARK=<marca de fin> setsid nohup bash cache_wal.sh </dev/null >/dev/null 2>&1 &
set -u
OUT=${OUT:?}; MARK=${MARK:?}; DB="$OUT/calc_cache.sqlite"
n() { grep -cE "/s[0-9]+/[a-z0-9]+ rc=0 [0-9]+ min" "$OUT/queue.log"; }
gb() { du -cBG "$DB" "$DB"-wal 2>/dev/null | tail -1 | cut -f1; }
prev=$(n)
while [ ! -e "$MARK" ]; do
  sleep 10; now=$(n); [ "$now" = "$prev" ] && continue; prev=$now
  [ -e "$DB" ] || continue
  a=$(gb); r=$(python3 - "$DB" <<'P'
import sqlite3, sys
c = sqlite3.connect(f'file:{sys.argv[1]}?mode=rw', uri=True, timeout=20)
print(c.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchone(), c.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone())
P
  ) 2>/dev/null
  echo "$(date '+%F %T') caché consolidada: $a -> $(gb) $r" >> "$OUT/queue.log"
done
