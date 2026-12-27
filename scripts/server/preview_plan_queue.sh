#!/bin/bash
# Vista previa de F (protocolo §4.73). Se lanza aparte, con el OK del usuario. No entrena nada.
#   0. espera a la última corrida de F de la cadena ($DESDE, por defecto f_recompensa) y usa el F y la vista previa que dejó
#   1. pruebas  2. humo
#   3. paso 1, techo: las 90 formaciones por enfrentamiento contra el BC, y la mejor frente a la actual en partidas nuevas
#   4. (solo con PASOS="techo vary") paso 2, variar: fija, sorteo y cambia, en series BO3 contra dos rivales que se adaptan y uno que no
#   Salida: techo/techo.md, vary/vary.md.   Marca: PREV_DONE. Reanudable.
#   Ensayo: SMOKE_ONLY=1 DESDE=~/iapsvgc_runs/f_bc OUT=~/iapsvgc_runs/preview_ensayo JOBS=2 bash scripts/server/preview_plan_queue.sh
set -u
R=$HOME/iapsvgc_runs
OUT=${OUT:-$R/preview_plan}
DESDE=${DESDE:-$R/f_recompensa}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
RAMA=${RAMA:-$R/bc_rama}           # §4.67: vista previa humana con contexto de la serie
SMOKE_ONLY=${SMOKE_ONLY:-0}
PASOS=${PASOS:-techo}               # «techo vary» corre también el paso 2, aplazado en §4.73
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
S_ADAPT=${S_ADAPT:-600}            # series por clase y brazo contra cada rival que se adapta
S_FIJO=${S_FIJO:-1200}             # y contra el que no se adapta
CLASES=(clima sin_plan tailwind terreno trick_room)
mkdir -p "$OUT/techo" "$OUT/vary/diag" "$OUT/sin_clases"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/PREV_DONE"; log "PREV_DONE $2"; exit "$1"; }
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

log "vista previa de F (§4.73) en $(git rev-parse --short HEAD) ($REPO), desde $DESDE"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
espera_ok "$DESDE/queue.log" "FBC_DONE ok"
F_PV=''; BASE_ENV=''
# shellcheck disable=SC1091
source "$DESDE/f_next.env" || finish 1 "ERROR: falta f_next.env en $DESDE"
F_PV=${F_PV:-$R/corte_ef/preview_ppo_$(python -c "import json; print(json.load(open('$R/corte_ef/val/pick_ppo.json'))['vista_previa'])")/final.pt}
# shellcheck disable=SC1090
source "${BASE_ENV:=$R/bc_pretrain/base_v6.env}" || finish 1 "ERROR: falta $BASE_ENV"
PV_CTX="$RAMA/$(python -c "import json; d = json.load(open('$RAMA/nll.json')); print('pv_ctx_lr' + d['lr']['pv_ctx']['lr'] + '_s' + str(d['semilla']['pv_ctx']))")/preview_bc.pt"
for f in "$F_CK" "$F_PV" "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$PV_CTX"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
export CHAMPIONS_DEX=md PREVIEW_VOCAB=md2 PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5" PS_RL_STRICT=1 OMP_NUM_THREADS=2 \
  DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
export HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_CLASS_DIR="$OUT/sin_clases" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr
log "F = $F_CK; vista previa $F_PV; BC $MDBASE_BC; humano con contexto $PV_CTX"

# 1. Pruebas, en paralelo.
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_preview_plan test_frozen_preview test_human_bc_foe test_series_memory_v3 test_own_team_pool; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB -u PS_TEAM_EXCLUDE_DIR -u PREVIEW_KIND -u PREVIEW_VOCAB -u HUMAN_BC_CHECKPOINT -u HUMAN_BC_CLASS_DIR \
      -u HUMAN_BC_TEMPERATURE -u HUMAN_BC_TOP_P -u HUMAN_BC_PLAN -u PS_RL_STRICT python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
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

techo() {  # puerto equipo_propio salida [extra...]
  local port=$1 own=$2 out=$3 t0=$SECONDS; shift 3
  PS_TEAM_SPLIT=val HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" python -m showdown.rl.preview_ceiling run --checkpoint "$F_CK" \
    --preview-checkpoint "$F_PV" --agent-team "$POOL5" --own "$own" --port "$port" --out "$out" "$@" >> "$out.txt" 2>&1
  log "techo $(basename "$out") rc=$? $(( (SECONDS - t0) / 60 )) min"; kill_port "$port"
}
serie() {  # puerto rival brazo clase series salida(sin .json)
  local port=$1 foe=$2 arm=$3 c=$4 n=$5 o=$6 mode=arq pv=$MDBASE_BC_PREVIEW ad=0
  [ "$foe" = adapta ] && ad=1
  [ "$foe" = humano ] && { mode=bc; pv=$PV_CTX; }
  env PS_TEAM_SPLIT=eval_md PREVIEW_VARY="$arm" HUMAN_BC_PREVIEW_MODE=$mode HUMAN_BC_PREVIEW="$pv" HUMAN_BC_PREVIEW_ADAPT=$ad \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --family ppo --checkpoint "$F_CK" --port "$port" --agent-team "$POOL5" \
    --preview-checkpoint "$F_PV" --mask-protect 1 --foes human_bc --foe-class "${c/sin_plan/sin plan}" --paired --series \
    --games "$n" --seed 121000 --out "$o.json" > "$o.txt" 2>&1
  log "$(basename "$o") rc=$?"; kill_port "$port"
}

# 2. Humo: un enfrentamiento corto del techo y dos series de cada brazo; los brazos tienen que hacer lo que dicen.
if [ ! -f "$OUT/HUMO_OK" ]; then
  h="$OUT/humo_$(date +%s)"; mkdir -p "$h"
  techo "${PORTS[0]}" 0 "$h/own0.jsonl" --smoke --max-duels 1
  [ -s "$h/own0.jsonl.ok" ] || finish 1 "ERROR: humo del techo (ver $h)"
  for a in fija sorteo cambia; do espera_puerto; serie "$p" adapta "$a" tailwind 8 "$h/adapta_$a" & PORT_PID[$p]=$!; done
  espera_puerto; serie "$p" humano cambia tailwind 4 "$h/humano_cambia" & PORT_PID[$p]=$!
  wait
  python - "$h" <<'PY' >> "$LOG" 2>&1 || finish 1 "ERROR: humo (ver el registro)"
import json, sys
from showdown.rl.preview_vary_report import habits
d = sys.argv[1]
r = {a: json.load(open(f'{d}/{a}.json')) for a in ('adapta_fija', 'adapta_sorteo', 'adapta_cambia', 'humano_cambia')}
h = {a: habits([{**p, 'clase': 'tailwind'} for p in x['partidas']]) for a, x in r.items()}
print('humo:', {a: (v['repite_tras_perder'], v['n_repite']) for a, v in h.items()})
assert all(x['rival_decisiones']['human_bc']['exceptions'] == 0 for x in r.values()), [x['rival_decisiones'] for x in r.values()]
assert all(r[a]['rival_decisiones']['human_bc']['vista_previa']['cambia'] > 0 for a in ('adapta_fija', 'adapta_cambia')), 'el rival no se adapta'
assert h['adapta_cambia']['repite_tras_perder'] in (None, 0), 'cambia repite la pareja después de perder'
assert h['adapta_fija']['repite_tras_perder'] in (None, 100), 'fija no repite'
PY
  touch "$OUT/HUMO_OK"; log "humo ok"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 3. Techo: un proceso por equipo propio, reanudable partida por partida.
for _ in 1 2 3; do
  for k in 0 1 2 3 4; do
    [ -s "$OUT/techo/own$k.jsonl.ok" ] && continue
    espera_puerto; techo "$p" "$k" "$OUT/techo/own$k.jsonl" & PORT_PID[$p]=$!
  done
  wait; cache_guard
done
for k in 0 1 2 3 4; do [ -s "$OUT/techo/own$k.jsonl.ok" ] || finish 1 "ERROR: techo del equipo $k incompleto"; done
python -m showdown.rl.preview_ceiling report "$OUT/techo" > "$OUT/techo/report.log" 2>&1 || finish 1 "ERROR: informe del techo"
log "techo: $(python -c "import json; print(json.load(open('$OUT/techo/techo.json'))['decision'])")"

# 4. Variar: 3 rivales × 3 brazos × 5 clases. Solo si se pide (PASOS).
if [[ " $PASOS " != *" vary "* ]]; then CACHE_GB=1 cache_guard; finish 0 "ok (solo el techo)"; fi
for _ in 1 2 3; do
  for c in "${CLASES[@]}"; do for foe in adapta humano quieto; do for a in fija sorteo cambia; do
    o="$OUT/vary/diag/${foe}_${a}_$c"; [ -s "$o.json" ] && continue
    n=$S_ADAPT; [ "$foe" = quieto ] && n=$S_FIJO
    espera_puerto; serie "$p" "$foe" "$a" "$c" "$n" "$o" & PORT_PID[$p]=$!
  done; done; done
  wait; cache_guard
done
[ "$(ls "$OUT"/vary/diag/*.json 2>/dev/null | wc -l)" = 45 ] || finish 1 "ERROR: faltan series"
python -m showdown.rl.preview_vary_report "$OUT/vary" > "$OUT/vary/report.log" 2>&1 || finish 1 "ERROR: informe de variar"
log "variar: adopta $(python -c "import json; print(json.load(open('$OUT/vary/vary.json'))['adopta'])")"
CACHE_GB=1 cache_guard   # la caché propia ya no sirve
finish 0 ok
