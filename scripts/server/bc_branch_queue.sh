#!/bin/bash
# BC fijo, solo se entrena la rama nueva (protocolo §4.67, exploratorio). Parte del BC de §4.60. Sin autojuego.
#   tm8 (memoria de 8 decisiones) | tm1 (la misma rama sin historia) | pv_ctx (contexto de la serie); 3 tasas y 3 semillas.
#   0. pruebas  1. ensayo corto  2. entrenamientos  3. tasa por validación  4. NLL por jugador
#   5. fuerza en series BO3 contra F', solo de lo que pasa el paso 4  6. decisión y, si algo cambia, base_v7.env (no se activa sola)
#   Marca: BCRAMA_DONE. Reanudable.
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/bc_rama}
BCPRE=${BCPRE:-$HOME/iapsvgc_runs/bc_pretrain}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_plan_md_v5g}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
WAIT=${WAIT:-1}
DRY=${DRY:-0}
EPOCHS=${EPOCHS:-60}
LRS=${LRS:-3e-4 1e-3 3e-3}
TJOBS=${TJOBS:-5}      # entrenamientos a la vez
JOBS=${JOBS:-5}
SERIES=${SERIES:-120}    # series BO3 de F' por clase rival y brazo (5 clases = 600 pares)
ENSAYO=${ENSAYO:-1}
if [ "$DRY" = 1 ]; then EPOCHS=1; SERIES=2; ENSAYO=0; fi
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
BASE_PORT=${BASE_PORT:-8600}
mkdir -p "$OUT/diag"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BCRAMA_DONE"; log "BCRAMA_DONE $2"; exit "$1"; }
kill_port() {
  pkill -u "$(whoami)" -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -u "$(whoami)" -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
clean_ps() {  # solo los puertos de esta cola: nunca los de otra cola que esté corriendo
  local p
  for p in $(seq "$BASE_PORT" $((BASE_PORT + 15))); do kill_port "$p"; done
  sleep 5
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

log "BC con base fija (§4.67) en $(git rev-parse --short HEAD) ($REPO); DRY=$DRY"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ "$WAIT" = 1 ]; then while [ ! -e "$BCPRE/BCPRE_DONE" ]; do sleep 300; done; fi
grep -q "BCPRE_DONE ok" "$BCPRE/queue.log" || finish 1 "ERROR: §4.60 no terminó bien"
J0="$BCPRE/pretrain.json"
BC0="$BCPRE/$(jget "$J0" combate)_s$(jget "$J0" semilla_combate)/bc.pt"          # antes del ajuste a clima y trick room
PV0="$BCPRE/pv_$(jget "$J0" vista_previa)_s$(jget "$J0" semilla_vista_previa)/preview_bc.pt"
F_PV="$EF/preview_ppo_$(jget "$EF/val/pick_ppo.json" vista_previa)/final.pt"
for f in "$BC0" "$PV0" "$F_CK" "$F_PV" "$DATA/DONE" "$BCPRE/base_v6.env"; do [ -e "$f" ] || finish 1 "ERROR: falta $f"; done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
# shellcheck disable=SC1091
source "$BCPRE/base_v6.env"
LW=1; [ "$(jget "$J0" combate)" = gana ] && LW=0.5      # se conserva el peso de las partidas perdidas que eligió §4.60
export PREVIEW_VOCAB=md HUMAN_BC_CLASS_BALANCE=por_reg DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"

# 1. Pruebas (en paralelo).
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_bc_branch test_bc_advanced test_bc_adv_report test_human_bc_train test_human_bc_foe; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 2. Ensayo de la cola completa con 1 época y 2 series por celda.
if [ "$ENSAYO" = 1 ] && [ ! -f "$OUT/ENSAYO_OK" ]; then
  apartar "$OUT/ensayo"; mkdir -p "$OUT/ensayo"; touch "$OUT/ensayo/TESTS_OK"
  DRY=1 WAIT=0 OUT="$OUT/ensayo" DATA="$DATA" BCPRE="$BCPRE" CALC_PORT="$CALC_PORT" bash scripts/server/bc_branch_queue.sh
  grep -q "BCRAMA_DONE ok" "$OUT/ensayo/queue.log" || finish 1 "ERROR: el ensayo falla (ver ensayo/queue.log)"
  touch "$OUT/ENSAYO_OK"; log "ensayo ok"
fi

# 3. Entrenamientos: solo se mueve la rama; la época 0 (BC sin cambios) también compite.
export CUDA_VISIBLE_DEVICES="$(pick_gpu)"
run() {  # módulo resultado carpeta flags...
  local mod=$1 res=$2 n=$3 rc; shift 3
  [ -f "$OUT/$n/$res" ] && return 0
  apartar "$OUT/$n"
  RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 OMP_NUM_THREADS=3 python -m "showdown.human_bc.$mod" --data "$DATA" --out "$OUT/$n" \
    --name "$n" --epochs "$EPOCHS" "$@" > "$OUT/$n.log" 2>&1
  rc=$?; log "$n rc=$rc"; return $rc
}
rc=0
for lr in $LRS; do for s in 0 1 2; do for a in tm8 tm1 pv_ctx; do
  while [ "$(jobs -rp | wc -l)" -ge "$TJOBS" ]; do wait -n || rc=1; done
  case $a in
    tm*) HUMAN_BC_LOSS_WEIGHT=$LW run train_bc bc_result.json "${a}_lr${lr}_s$s" --init "$BC0" --seed "$s" --lr "$lr" --patience 8 \
           --turn-memory "${a#tm}" --freeze-base & ;;
    *) run preview_bc preview_bc_result.json "${a}_lr${lr}_s$s" --init "$PV0" --seed "$s" --lr "$lr" --patience 8 --ctx --freeze-base & ;;
  esac
done; done; done
wait
for lr in $LRS; do for s in 0 1 2; do
  for f in "tm8_lr${lr}_s$s/bc_result.json" "tm1_lr${lr}_s$s/bc_result.json" "pv_ctx_lr${lr}_s$s/preview_bc_result.json"; do [ -s "$OUT/$f" ] || rc=1; done
done; done
[ $rc = 0 ] || finish 1 "ERROR: entrenamientos (ver los .log con rc distinto de 0)"

# 4. Tasa por validación y NLL en jugadores M-D no vistos.
R="python -m showdown.human_bc.bc_branch_report"
[ -s "$OUT/nll.json" ] || { $R lr --root "$OUT" && $R nll --data "$DATA" --root "$OUT" --base "$BC0" --pv-base "$PV0"; } > "$OUT/nll.log" 2>&1 \
  || finish 1 "ERROR: NLL (ver nll.log)"
unset CUDA_VISIBLE_DEVICES HUMAN_BC_CLASS_BALANCE

# 5. Fuerza: series BO3 de F' contra cada brazo, mismas semillas y equipos.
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
fuerza() {  # puerto brazo clase checkpoint modo vista_previa
  local o="$OUT/diag/fuerza_$2_$3" c=$3
  [ "$c" = sin_plan ] && c="sin plan"
  env PREVIEW_VOCAB=md2 PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5" PS_TEAM_SPLIT=eval_md PS_RL_STRICT=1 OMP_NUM_THREADS=2 \
    HUMAN_BC_CHECKPOINT="$4" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr HUMAN_BC_PREVIEW_MODE="$5" \
    HUMAN_BC_PREVIEW="$6" python -m showdown.rl.ddqn.policy_diag --agent ppo --family ppo --checkpoint "$F_CK" --port "$1" \
    --agent-team "$POOL5" --preview-checkpoint "$F_PV" --context --mask-protect 1 --foes human_bc --foe-class "$c" --paired \
    --series --games "$SERIES" --seed 83000 --out "$o.json" > "$o.txt" 2>&1
  log "$(basename "$o") rc=$?"; kill_port "$1"
}
medir() {  # líneas «brazo checkpoint modo vista_previa»
  local c a ck m pv p miss
  for _ in 1 2; do
    miss=0
    while read -r a ck m pv; do
      for c in clima sin_plan tailwind terreno trick_room; do
        [ -s "$OUT/diag/fuerza_${a}_$c.json" ] && continue
        while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
        fuerza "$p" "$a" "$c" "$ck" "$m" "$pv" < /dev/null & PORT_PID[$p]=$!
      done
    done <<< "$1"
    wait
    while read -r a _; do
      for c in clima sin_plan tailwind terreno trick_room; do [ -s "$OUT/diag/fuerza_${a}_$c.json" ] || miss=$((miss + 1)); done
    done <<< "$1"
    [ $miss = 0 ] && return 0
  done
  finish 1 "ERROR: faltan $miss celdas de fuerza"
}
val() { python -c "import json, sys; d = json.load(open(sys.argv[1])); print($1)" "$OUT/nll.json"; }
TM="$OUT/$(val "'tm8_lr' + d['lr']['tm8']['lr'] + '_s' + str(d['semilla']['tm8'])")/bc.pt"
PC="$OUT/$(val "'pv_ctx_lr' + d['lr']['pv_ctx']['lr'] + '_s' + str(d['semilla']['pv_ctx'])")/preview_bc.pt"
MED=$(val "' '.join(d['medir'])")
[ "$DRY" = 1 ] && MED="tm8 ctx"      # el ensayo recorre también la parte de fuerza
log "pasa la imitación: ${MED:-ninguna}"
if [ -n "$MED" ]; then
  L="base $BC0 arq $PV0"
  case " $MED " in *" tm8 "*) L="$L"$'\n'"tm8 $TM arq $PV0";; esac
  case " $MED " in *" ctx "*) L="$L"$'\n'"ctx $BC0 bc $PC";; esac
  medir "$L"
fi

# 6. Decisión y, si algo cambia, m3 del ganador y configuración para F.
$R decide --root "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: informe (ver report.log)"
J="$OUT/rama.json"; A=$(jget "$J" combate); P=$(jget "$J" vista_previa)
log "decisión: combate $A; vista previa $P"
if [ "$(jget "$J" cambia)" = True ] || [ "$DRY" = 1 ]; then
  M3=$MDBASE_BC; PV=$MDBASE_BC_PREVIEW; M=arq
  if [ "$A" = tm8 ] || [ "$DRY" = 1 ]; then
    export CUDA_VISIBLE_DEVICES="$(pick_gpu)" HUMAN_BC_CLASS_BALANCE=por_reg
    HUMAN_BC_LOSS_WEIGHT=$LW run train_bc bc_result.json final_m3 --init "$TM" --lr 1e-4 --only-class clima,trick_room --patience 3 \
      || finish 1 "ERROR: final_m3 (ver final_m3.log)"
    M3="$OUT/final_m3/bc.pt"
  fi
  [ "$P" = pv_ctx ] && { PV=$PC; M=bc; }
  { sed -e "s#^MDBASE_BC=.*#MDBASE_BC=$M3#" -e "s#^MDBASE_BC_PREVIEW=.*#MDBASE_BC_PREVIEW=$PV#" "$BCPRE/base_v6.env"
    echo "MDBASE_BC_PREVIEW_MODE=$M"; } > "$OUT/base_v7.env"
fi
cache_guard
finish 0 ok
