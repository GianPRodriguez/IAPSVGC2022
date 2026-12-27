#!/bin/bash
# Un BC por arquetipo frente al BC global (protocolo §4.72, parte A). Se lanza aparte, con el OK del usuario.
#   0. espera BCREF_DONE ok (§4.70)  1. pruebas  2. 15 ajustes: 5 clases × 3 semillas, desde el BC de base_v7.env
#   3. NLL por clase en jugadores no vistos  4. juego contra F' solo con las clases que imitan mejor  5. decisión
#   Salida: clases/<clase>/bc.pt con las copias adoptadas (puede quedar vacía). No cambia base_v7.env ni entrena a F: eso
#   es la parte B, EXP=arquetipos bash scripts/server/f_bc_queue.sh.   Marca: BCCLS_DONE. Reanudable.
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/bc_clases}
BCREF=${BCREF:-$HOME/iapsvgc_runs/bc_ref}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_plan_md_v6}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
EPOCHS=${EPOCHS:-20}
JOBS=${JOBS:-5}
GAMES=${GAMES:-400}          # partidas de F' por clase y brazo
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
CLASES=(clima sin_plan tailwind terreno trick_room)
mkdir -p "$OUT/diag" "$OUT/sin_clases"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BCCLS_DONE"; log "BCCLS_DONE $2"; exit "$1"; }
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
pick_gpu() {  # con NVML roto nvidia-smi escribe el error en stdout: solo índices numéricos
  local g; g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | grep -E '^ *[0-9]+, *[0-9]+ *$' \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  [[ "$g" =~ ^[0-9]+$ ]] || g=0
  echo "$g"
}
port_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }
apartar() { [ -e "$1" ] && mv "$1" "$1.parcial_$(date +%s)"; return 0; }   # restos de un intento a medias: se renombran
jget() { python -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

log "un BC por arquetipo (§4.72, parte A) en $(git rev-parse --short HEAD) ($REPO)"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
while [ ! -e "$BCREF/BCREF_DONE" ]; do sleep 300; done
grep -q "BCREF_DONE ok" "$BCREF/queue.log" 2>/dev/null || finish 1 "ERROR: §4.70 no terminó bien"
# shellcheck disable=SC1091
source "$BCREF/base_v7.env" || finish 1 "ERROR: falta base_v7.env"
F_PV="$EF/preview_ppo_$(jget "$EF/val/pick_ppo.json" vista_previa)/final.pt"
for f in "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$F_CK" "$F_PV" "$DATA/DONE"; do [ -e "$f" ] || finish 1 "ERROR: falta $f"; done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
export CHAMPIONS_DEX=md PREVIEW_VOCAB=md DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"

# 1. Pruebas, en paralelo.
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_bc_class test_human_bc_foe test_human_bc_train test_bc_pretrain; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 2. Ajustes: las 3 semillas a la vez, clase por clase.
export CUDA_VISIBLE_DEVICES="$(pick_gpu)"
semilla() {
  local c n
  for c in "${CLASES[@]}"; do
    n="${c}_s$1"
    [ -f "$OUT/$n/bc_result.json" ] && continue
    apartar "$OUT/$n"
    HUMAN_BC_CLASS_BALANCE=por_reg RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 OMP_NUM_THREADS=4 python -m showdown.human_bc.train_bc \
      --data "$DATA" --out "$OUT/$n" --name "$n" --init "$MDBASE_BC" --only-class "${c/sin_plan/sin plan}" --seed "$1" --lr 1e-4 \
      --patience 3 --epochs "$EPOCHS" > "$OUT/$n.log" 2>&1 || { log "$n FALLA"; return 1; }
    log "$n listo"
  done
}
pids=(); rc=0
for s in 0 1 2; do semilla "$s" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || finish 1 "ERROR: ajustes (ver los .log)"

# 3. NLL por clase y copias candidatas.
if [ ! -s "$OUT/nll.json" ]; then
  python -m showdown.human_bc.bc_class_report nll --data "$DATA" --base "$MDBASE_BC" --root "$OUT" > "$OUT/nll.log" 2>&1 \
    || finish 1 "ERROR: NLL (ver nll.log)"
fi
unset CUDA_VISIBLE_DEVICES
CAND=(); for c in "${CLASES[@]}"; do [ -f "$OUT/clases_cand/$c/bc.pt" ] && CAND+=("$c"); done
log "imitan mejor que el global (R-CA1): ${CAND[*]:-ninguna}"

# 4. Juego: F' contra el global y contra la copia, mismas partidas, equipos eval_md de esa clase.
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
fuerza() {  # puerto brazo clase
  local o="$OUT/diag/fuerza_$2_$3" dir="$OUT/sin_clases"
  [ "$2" = copia ] && dir="$OUT/clases_cand"
  env PREVIEW_VOCAB=md2 PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5" PS_TEAM_SPLIT=eval_md PS_RL_STRICT=1 OMP_NUM_THREADS=2 \
    HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_CLASS_DIR="$dir" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
    HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --family ppo --checkpoint "$F_CK" --port "$1" --agent-team "$POOL5" \
    --preview-checkpoint "$F_PV" --context --mask-protect 1 --foes human_bc --foe-class "${3/sin_plan/sin plan}" --paired --games "$GAMES" \
    --seed 112000 --out "$o.json" > "$o.txt" 2>&1
  log "$(basename "$o") rc=$?"; kill_port "$1"
}
for _ in 1 2; do
  for c in ${CAND[@]+"${CAND[@]}"}; do for a in global copia; do
    [ -s "$OUT/diag/fuerza_${a}_$c.json" ] && continue
    while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
    fuerza "$p" "$a" "$c" & PORT_PID[$p]=$!
  done; done
  wait
done
for c in ${CAND[@]+"${CAND[@]}"}; do for a in global copia; do
  [ -s "$OUT/diag/fuerza_${a}_$c.json" ] || finish 1 "ERROR: faltan partidas de $a $c"
done; done

# 5. Decisión.
python -m showdown.human_bc.bc_class_report decide --root "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: informe (ver report.log)"
log "adoptadas: $(jget "$OUT/clases.json" adoptadas)"
cache_guard
finish 0 ok
