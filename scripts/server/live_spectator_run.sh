#!/bin/bash
# Lanzador del robot espectador Reg M-D BO3 (docs/human_bc_spec.md §26). Sin Claude: corre solo en el servidor.
# - Relanza el robot si se cae (red, error), con 60 s de espera.
# - Se detiene si existe OUT/STOP (crearlo a mano para pararlo) o OUT/CAP_REACHED (tope de 10 GB).
# - Un solo lanzador a la vez (candado en OUT/run.lock).
# Lanzar desde una carpeta de trabajo congelada (no la de una cola en curso):
#   (OUT=~/iapsvgc_data/human_replays/md_live setsid nohup bash scripts/server/live_spectator_run.sh </dev/null >/dev/null 2>&1 &)
# Para que vuelva solo tras un reinicio del servidor, una línea en crontab (crontab -e):
#   @reboot cd <carpeta de trabajo> && OUT=<salida> setsid nohup bash scripts/server/live_spectator_run.sh </dev/null >/dev/null 2>&1
# Detener: touch <salida>/STOP   (y borrar STOP para volver a lanzar)
set -u
OUT=${OUT:-$HOME/iapsvgc_data/human_replays/md_live}
CAP_GB=${CAP_GB:-10}
mkdir -p "$OUT"
exec 9>"$OUT/run.lock"
flock -n 9 || { echo "$(date '+%F %T') lanzador: ya hay otro corriendo" >> "$OUT/live.log"; exit 0; }
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
echo "$(date '+%F %T') lanzador: inicio en $(git rev-parse --short HEAD 2>/dev/null) ($REPO)" >> "$OUT/live.log"
while [ ! -e "$OUT/STOP" ] && [ ! -e "$OUT/CAP_REACHED" ]; do
  nice -n 10 python -m showdown.human_bc.live_spectator --out "$OUT" --cap-gb "$CAP_GB" >> "$OUT/robot.out" 2>&1
  rc=$?
  [ -e "$OUT/STOP" ] || [ -e "$OUT/CAP_REACHED" ] && break
  echo "$(date '+%F %T') lanzador: el robot salió (rc=$rc); se relanza en 60 s" >> "$OUT/live.log"
  sleep 60
done
echo "$(date '+%F %T') lanzador: fin ($( [ -e "$OUT/CAP_REACHED" ] && echo tope de disco || echo STOP))" >> "$OUT/live.log"
