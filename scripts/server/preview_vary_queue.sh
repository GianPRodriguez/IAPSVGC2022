#!/bin/bash
# Variar la formación de F entre partidas (protocolo §4.73, paso 2). Se lanza aparte, con el OK del usuario. No entrena nada.
#   0. espera al techo ($TECHO, PREV_DONE ok) y usa el mismo F que la última corrida de la cadena ($DESDE)
#   1. pruebas  2. humo
#   3. el rival que castiga: por enfrentamiento y pareja nuestra, busca en partidas simuladas su mejor respuesta → tabla.json
#   4. series BO3: fija, sorteo y cambia contra el que castiga, el que se adapta como los humanos y el que no se adapta
#   Salida: vary.md.   Marca: VARY_DONE. Reanudable.
#   Ensayo: SMOKE_ONLY=1 WAIT=0 DESDE=~/iapsvgc_runs/f_bc OUT=~/iapsvgc_runs/vary_ensayo JOBS=3 bash scripts/server/preview_vary_queue.sh
set -u
R=$HOME/iapsvgc_runs
OUT=${OUT:-$R/preview_vary}
TECHO=${TECHO:-$R/preview_plan}
WAIT=${WAIT:-1}
RAMA=${RAMA:-$R/bc_rama}           # §4.67: vista previa humana con contexto de la serie
S_ADAPT=${S_ADAPT:-60}             # series por enfrentamiento y brazo contra los que se adaptan
S_FIJO=${S_FIJO:-120}              # y contra el que no
DESDE=${DESDE:-$R/f_recompensa}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
SMOKE_ONLY=${SMOKE_ONLY:-0}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
mkdir -p "$OUT/series" "$OUT/sin_clases"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/VARY_DONE"; log "VARY_DONE $2"; exit "$1"; }
kill_port() {
  pkill -u "$(whoami)" -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -u "$(whoami)" -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}
port_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }
source scripts/server/f_tras.sh

log "variar la formación de F (§4.73, paso 2) en $(git rev-parse --short HEAD) ($REPO), desde $DESDE"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
espera_ok "$DESDE/queue.log" "FBC_DONE ok"
[ "$WAIT" = 1 ] && espera_ok "$TECHO/queue.log" "PREV_DONE ok"
F_PV=''; BASE_ENV=''
# shellcheck disable=SC1091
source "$DESDE/f_next.env" || finish 1 "ERROR: falta f_next.env en $DESDE"
F_PV=${F_PV:-$R/corte_ef/preview_ppo_$(python -c "import json; print(json.load(open('$R/corte_ef/val/pick_ppo.json'))['vista_previa'])")/final.pt}
# shellcheck disable=SC1090
source "${BASE_ENV:=$R/bc_pretrain/base_v6.env}" || finish 1 "ERROR: falta $BASE_ENV"
PV_CTX="$RAMA/$(python -c "import json; d = json.load(open('$RAMA/nll.json')); print('pv_ctx_lr' + d['lr']['pv_ctx']['lr'] + '_s' + str(d['semilla']['pv_ctx']))")/preview_bc.pt"
for f in "$F_CK" "$F_PV" "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$PV_CTX"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
export PS_TEAM_SPLIT=val CHAMPIONS_DEX=md PREVIEW_VOCAB=md2 PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5" PS_RL_STRICT=1 OMP_NUM_THREADS=2 \
  DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
export HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_CLASS_DIR="$OUT/sin_clases" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr
log "F = $F_CK; vista previa $F_PV; BC $MDBASE_BC"

# 1. Pruebas, en paralelo.
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_preview_plan test_frozen_preview test_human_bc_foe test_series_memory_v3 test_own_team_pool; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB -u PS_TEAM_EXCLUDE_DIR -u PREVIEW_KIND -u PREVIEW_VOCAB -u HUMAN_BC_CHECKPOINT -u HUMAN_BC_CLASS_DIR \
      -u HUMAN_BC_TEMPERATURE -u HUMAN_BC_TOP_P -u HUMAN_BC_PLAN -u PS_RL_STRICT -u PS_TEAM_SPLIT python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done
[ ${#PORTS[@]} -ge 1 ] || finish 1 "ERROR: sin puertos libres en 8790–8798"
declare -A PORT_PID
free_port() {
  local p pid
  for p in "${PORTS[@]}"; do
    pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
espera_puerto() { while :; do p=$(free_port); [ -n "$p" ] && return; wait -n 2>/dev/null || sleep 5; done; }

castigo() {  # puerto equipo_propio salida [extra...]
  local port=$1 own=$2 out=$3 t0=$SECONDS; shift 3
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" python -m showdown.rl.preview_punish build --checkpoint "$F_CK" \
    --preview-checkpoint "$F_PV" --agent-team "$POOL5" --own "$own" --port "$port" --out "$out" "$@" >> "$out.txt" 2>&1
  log "castigo $(basename "$out") rc=$? $(( (SECONDS - t0) / 60 )) min"; kill_port "$port"
}
serie() {  # puerto rival brazo equipo_propio series tabla salida [extra...]
  local port=$1 foe=$2 arm=$3 own=$4 n=$5 tabla=$6 o=$7 mode=arq pv=$MDBASE_BC_PREVIEW t0=$SECONDS; shift 7
  [ "$foe" = castiga ] || tabla=''
  [ "$foe" = humano ] && { mode=bc; pv=$PV_CTX; }
  env PREVIEW_VARY="$arm" HUMAN_BC_PREVIEW_MODE=$mode HUMAN_BC_PREVIEW="$pv" HUMAN_BC_PREVIEW_PUNISH="$tabla" \
    python -m showdown.rl.preview_punish series --checkpoint "$F_CK" --preview-checkpoint "$F_PV" --agent-team "$POOL5" --own "$own" \
    --port "$port" --foe "$foe" --games "$n" --out "$o" "$@" >> "$o.txt" 2>&1
  log "$(basename "$o") rc=$? $(( (SECONDS - t0) / 60 )) min"; kill_port "$port"
}

# 2. Humo: búsqueda mínima y unas series de cada brazo; el rival tiene que encontrar su respuesta y los brazos hacer lo que dicen.
if [ ! -f "$OUT/HUMO_OK" ]; then
  h="$OUT/humo_$(date +%s)"; mkdir -p "$h/series"
  castigo "${PORTS[0]}" 1 "$h/busca_own1.jsonl" --smoke
  [ -s "$h/busca_own1.jsonl.ok" ] || finish 1 "ERROR: humo de la búsqueda (ver $h)"
  python -c "
from pathlib import Path
from showdown.rl.preview_punish import make_table
print('humo:', len(make_table(Path('$h'), expect=1)), 'respuestas')" >> "$LOG" 2>&1 || finish 1 "ERROR: humo de la tabla"
  for a in fija sorteo cambia; do for foe in castiga humano quieto; do
    espera_puerto; serie "$p" "$foe" "$a" 1 6 "$h/tabla.json" "$h/series/${foe}_${a}_own1.jsonl" --smoke & PORT_PID[$p]=$!
  done; done
  wait
  python - "$h" <<'PY' >> "$LOG" 2>&1 || finish 1 "ERROR: humo de las series"
import json, sys
from showdown.rl.preview_vary_report import habits
d = sys.argv[1] + '/series/'
h, c = {}, {}
for f in ('castiga', 'humano', 'quieto'):
    for a in ('fija', 'sorteo', 'cambia'):
        n = f'{d}{f}_{a}_own1.jsonl'
        h[f, a] = habits([json.loads(x) for x in open(n) if x.strip()])
        c[f, a] = json.load(open(n + '.ok'))
print('humo, repite tras perder:', {'/'.join(k): (v['repite_tras_perder'], v['n_repite']) for k, v in h.items()})
print('humo, rival que castiga:', {a: c['castiga', a] for a in ('fija', 'sorteo', 'cambia')})
assert all(h[f, 'fija']['repite_tras_perder'] in (None, 100) and h[f, 'cambia']['repite_tras_perder'] in (None, 0) for f in ('castiga', 'humano', 'quieto'))
assert c['castiga', 'fija']['responde'] >= 6 and c['castiga', 'fija']['sin_tabla'] == 0
assert not c['quieto', 'fija'].get('responde')
PY
  touch "$OUT/HUMO_OK"; log "humo ok"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 3. El rival que castiga: un proceso por equipo propio, reanudable partida por partida.
for _ in 1 2 3; do
  for k in 0 1 2 3 4; do
    [ -s "$OUT/busca_own$k.jsonl.ok" ] && continue
    espera_puerto; castigo "$p" "$k" "$OUT/busca_own$k.jsonl" & PORT_PID[$p]=$!
  done
  wait; cache_guard
done
[ -s "$OUT/tabla.json" ] || python -m showdown.rl.preview_punish table "$OUT" >> "$LOG" 2>&1 || finish 1 "ERROR: tabla del rival incompleta"

# 4. Series: 3 rivales × 3 brazos × 5 equipos propios.
for _ in 1 2 3; do
  for k in 0 1 2 3 4; do for foe in castiga humano quieto; do for a in fija sorteo cambia; do
    o="$OUT/series/${foe}_${a}_own$k.jsonl"; [ -s "$o.ok" ] && continue
    n=$S_ADAPT; [ "$foe" = quieto ] && n=$S_FIJO
    espera_puerto; serie "$p" "$foe" "$a" "$k" "$n" "$OUT/tabla.json" "$o" & PORT_PID[$p]=$!
  done; done; done
  wait; cache_guard
done
[ "$(ls "$OUT"/series/*.ok 2>/dev/null | wc -l)" = 45 ] || finish 1 "ERROR: faltan series"
python -m showdown.rl.preview_vary_report "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: informe"
log "adopta $(python -c "import json; print(json.load(open('$OUT/vary.json'))['adopta'])")"
CACHE_GB=1 cache_guard   # la caché propia ya no sirve
finish 0 ok
