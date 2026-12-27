#!/bin/bash
# Descarga incremental de Reg M-D (docs/human_bc_spec.md §27; protocolo §4.51). Solo red: puede correr junto a otra cola.
#   BO3 rating >= 1200 y BO1 >= 1400 (umbrales del usuario del 06-12-2026), con las dos hojas abiertas; jugadores anónimos.
#   Rehace el índice (el anterior queda en *.prev_<fecha>) y baja solo lo que falta (done_ids.txt).
#   Equipos públicos de MetaVGC: a un archivo aparte ($POOL/metavgc_md.json), sembrado con los del pool v2.
#   Bots: $D/audit_md_v3/bots.json (audit_md, la entrada de md1, no se toca).
# Reanudable (volver a lanzar). Marca $POOL/COLLECT_DONE con la fecha; bloqueo para no correr dos a la vez.
#   (setsid nohup bash scripts/server/collect_md.sh </dev/null >/dev/null 2>&1 &)
set -u
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
cd "$REPO" || exit 1
D=${D:-$HOME/iapsvgc_data/human_replays}
POOL=${POOL:-$HOME/iapsvgc_data/pool_v3}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
mkdir -p "$POOL"
exec 9> "$POOL/collect.lock"
flock -n 9 || { echo "$(date '+%F %T') otra descarga en curso" >> "$POOL/collect.log"; exit 3; }
log() { echo "$(date '+%F %T') $*" >> "$POOL/collect.log"; }
rm -f "$POOL/COLLECT_DONE"
log "inicio en $(git rev-parse --short HEAD)"
TAG=$(date '+%m%d_%H%M')
bad=0
collect() {  # carpeta formato rating
  local d="$D/$1"
  # Índice terminado: se rehace para ver lo nuevo. Índice a medias: se reanuda.
  if grep -q '"done": true' "$d/index_state.json" 2>/dev/null; then
    for f in index.jsonl index_state.json collect_summary.json; do [ -f "$d/$f" ] && mv "$d/$f" "$d/$f.prev_$TAG"; done
  fi
  python -m showdown.human_bc.collect --out "$d" --format "$2" --min-rating "$3" >> "$D/$1.log" 2>&1
}
collect md_bo3 gen9championsvgc2026regmdbo3 1200 & P3=$!
collect md_bo1 gen9championsvgc2026regmd 1400 & P1=$!
META="$POOL/metavgc_md.json"
[ -s "$META" ] || cp showdown/inference_sim/metavgc_regmd_teams.json "$META"
python - "$META" > "$POOL/scrape.log" 2>&1 <<'PY' &
import sys
from pathlib import Path
from showdown.inference_sim import scrape_metavgc as S
S.set_reg('md')
S.OUT = Path(sys.argv[1])  # nunca el JSON del repositorio: el pool v2 queda congelado
r = S.append_from_sitemap(S.OUT)  # el índice completo del sitio (§4.70); el recorrido por enlaces solo veía ~50
sys.exit(1 if r['errores'] else 0)
PY
PM=$!
wait $P3; rc=$?; [ $rc = 0 ] || bad=1; log "BO3 rc=$rc $(grep fin "$D/md_bo3.log" | tail -1)"
wait $PM; rc=$?; [ $rc = 0 ] || bad=1; log "MetaVGC rc=$rc $(tail -1 "$POOL/scrape.log")"
wait $P1; rc=$?; [ $rc = 0 ] || bad=1; log "BO1 rc=$rc $(grep fin "$D/md_bo1.log" | tail -1)"
python -m showdown.human_bc.bots --out "$D/audit_md_v3" "$D/md_bo3" "$D/md_bo1" > "$POOL/bots.log" 2>&1
rc=$?; [ $rc = 0 ] || bad=1; log "bots rc=$rc $(tail -1 "$POOL/bots.log")"
[ $bad = 0 ] && { date '+%F %T' > "$POOL/COLLECT_DONE"; log "fin ok"; } || log "fin con errores"
exit $bad
