#!/bin/bash
# BC: solo M-D frente a preentrenar con M-C y ajustar con M-D (protocolo §4.60). 
#   Brazos × 3 semillas: md (desde cero, solo M-D) | pre (M-C → ajuste M-D) | gana (pre, con las partidas perdidas a la mitad)
#   y vista previa md | pre. Usa la foto congelada de mdbase5: todos los brazos ven las mismas partidas M-D.
#   0. espera MDBASE5_DONE ok  1. pruebas  2. conjunto M-D con la columna gano  3. entrenamientos  4. NLL por jugador
#   5. fuerza: F' contra cada BC, partidas pareadas  6. decisión  7. m3 del ganador y base_v6.env (no se activa sola)
#   8. curva de datos (R-BC4): el ganador con el 25 y el 50 % de las series M-D frente al 100 %; última, no cambia nada
#   Antes de lo caro corre un ensayo corto de toda la cola (ENSAYO=1).
#   Marca: BCPRE_DONE. Reanudable. Sin autojuego.
#   Ensayo: DRY=1 OUT=~/iapsvgc_runs/bcpre_ensayo DATA=~/iapsvgc_data/bcpre_ensayo_md bash scripts/server/bc_pretrain_queue.sh
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/bc_pretrain}
BASE5=${BASE5:-$HOME/iapsvgc_runs/mdbase5}
SNAP=${SNAP:-$HOME/iapsvgc_data/human_replays/md_snapshot_v5}
DATA_MC=${DATA_MC:-$HOME/iapsvgc_data/human_bc_dataset_plan}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_plan_md_v5g}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
WAIT=${WAIT:-1}
DRY=${DRY:-0}
PROCS=${PROCS:-16}
EPOCHS=${EPOCHS:-40}
JOBS=${JOBS:-5}
GAMES=${GAMES:-200}      # partidas de F' por clase rival y brazo (5 clases = 1 000 pares)
ENSAYO=${ENSAYO:-1}
LIMIT=()
if [ "$DRY" = 1 ]; then EPOCHS=1; GAMES=2; ENSAYO=0; LIMIT=(--limit-units 400); fi
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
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
finish() { touch "$OUT/BCPRE_DONE"; log "BCPRE_DONE $2"; exit "$1"; }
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

log "BC con y sin M-C (§4.60) en $(git rev-parse --short HEAD) ($REPO); DRY=$DRY"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ "$WAIT" = 1 ]; then while [ ! -e "$BASE5/MDBASE5_DONE" ]; do sleep 300; done; fi
grep -q "MDBASE5_DONE ok" "$BASE5/queue.log" || finish 1 "ERROR: mdbase5 no terminó bien"
F_PV="$EF/preview_ppo_$(jget "$EF/val/pick_ppo.json" vista_previa)/final.pt"
for f in "$F_CK" "$F_PV" "$PV" "$DATA_MC/DONE" "$SNAP/bots.json" "$BASE5/base_v5.env" "$BASE5/bc_md/preview/preview_bc.pt"; do
  [ -e "$f" ] || finish 1 "ERROR: falta $f"
done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
# shellcheck disable=SC1091
source "$BASE5/base_v5.env"
export PREVIEW_VOCAB=md HUMAN_BC_CLASS_BALANCE=por_reg DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"

# 1. Pruebas (en paralelo: no dependen entre sí).
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_bc_pretrain test_human_bc_train test_md_dataset test_human_bc_foe; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 1b. Ensayo de la cola completa con pocas series, 1 época y 2 partidas por celda.
if [ "$ENSAYO" = 1 ] && [ ! -f "$OUT/ENSAYO_OK" ]; then
  apartar "$OUT/ensayo"; mkdir -p "$OUT/ensayo"; touch "$OUT/ensayo/TESTS_OK"
  DRY=1 WAIT=0 OUT="$OUT/ensayo" DATA="$OUT/ensayo/datos_md" BASE5="$BASE5" SNAP="$SNAP" CALC_PORT="$CALC_PORT" \
    bash scripts/server/bc_pretrain_queue.sh
  grep -q "BCPRE_DONE ok" "$OUT/ensayo/queue.log" || finish 1 "ERROR: el ensayo falla (ver ensayo/queue.log)"
  touch "$OUT/ENSAYO_OK"; log "ensayo ok"
fi

# 2. Conjunto M-D con el resultado de la partida, desde la foto congelada.
if [ ! -f "$DATA/DONE" ]; then
  [ -e "$DATA" ] && [ ! -f "$DATA/EN_CURSO" ] && finish 1 "ERROR: $DATA existe y no es de esta cola"
  apartar "$DATA"; mkdir -p "$DATA"; touch "$DATA/EN_CURSO"
  RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 RL_OBS_PLAN=1 OMP_NUM_THREADS=1 python -m showdown.human_bc.build_dataset --out "$DATA" \
    --bots "$SNAP/bots.json" --procs "$PROCS" ${LIMIT[@]+"${LIMIT[@]}"} "$SNAP" > "$OUT/dataset.log" 2>&1
  rc=$?; log "conjunto M-D rc=$rc; $(grep -o 'muestras: [0-9]*' "$DATA/convert_report.md" 2>/dev/null)"
  [ $rc = 0 ] || finish 1 "ERROR: conjunto M-D (ver dataset.log)"
  touch "$DATA/DONE"; cache_guard
fi

# 3. Entrenamientos. pre y gana comparten la etapa M-C de su semilla.
export CUDA_VISIBLE_DEVICES="$(pick_gpu)"
run() {  # módulo resultado carpeta datos flags...
  local mod=$1 res=$2 n=$3 data=$4 rc; shift 4
  [ -f "$OUT/$n/$res" ] && return 0
  apartar "$OUT/$n"
  RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 OMP_NUM_THREADS=4 python -m "showdown.human_bc.$mod" --data "$data" --out "$OUT/$n" \
    --name "$n" --epochs "$EPOCHS" "$@" > "$OUT/$n.log" 2>&1
  rc=$?; log "$n rc=$rc"; return $rc
}
por_semilla() {  # función: una cadena por semilla, las 3 a la vez
  local fn=$1 s p rc=0 pids=()
  for s in 0 1 2; do "$fn" "$s" & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc = 0 ] || finish 1 "ERROR: entrenamientos de $fn (ver los .log con rc distinto de 0)"
}
bc() { run train_bc bc_result.json "$@"; }
pv() { run preview_bc preview_bc_result.json "$@"; }
FT=(--lr 1e-4)
brazos() {
  local s=$1
  bc "md_s$s" "$DATA" --plan-obs --seed "$s" &&
  bc "mc_s$s" "$DATA_MC" --plan-obs --seed "$s" &&
  bc "pre_s$s" "$DATA" --init "$OUT/mc_s$s/bc.pt" --seed "$s" "${FT[@]}" &&
  HUMAN_BC_LOSS_WEIGHT=0.5 bc "gana_s$s" "$DATA" --init "$OUT/mc_s$s/bc.pt" --seed "$s" "${FT[@]}" &&
  pv "pv_md_s$s" "$DATA" --init "$PV" --seed "$s" &&
  pv "pv_mc_s$s" "$DATA_MC" --init "$PV" --seed "$s" &&
  pv "pv_pre_s$s" "$DATA" --init "$OUT/pv_mc_s$s/preview_bc.pt" --seed "$s" "${FT[@]}"
}
por_semilla brazos

# 4. NLL en jugadores M-D no vistos.
[ -s "$OUT/nll.json" ] || python -m showdown.human_bc.bc_pretrain_report nll --data "$DATA" --root "$OUT" > "$OUT/nll.log" 2>&1 \
  || finish 1 "ERROR: NLL (ver nll.log)"
unset CUDA_VISIBLE_DEVICES HUMAN_BC_CLASS_BALANCE

# 5. Fuerza: F' contra la semilla elegida por val de cada brazo; misma vista previa BC y mismas partidas para los tres.
PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done
[ ${#PORTS[@]} -ge 1 ] || finish 1 "ERROR: sin puertos libres en 8790–8798"
declare -A PORT_PID
EXPECT=()
free_port() {
  local p pid
  for p in "${PORTS[@]}"; do
    pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
fuerza() {  # puerto brazo clase
  local o="$OUT/diag/fuerza_$2_$3" s c=$3
  [ "$c" = sin_plan ] && c="sin plan"
  s=$(python -c "import json; print(json.load(open('$OUT/nll.json'))['combate']['semilla']['$2'])")
  env PREVIEW_VOCAB=md2 PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5" PS_TEAM_SPLIT=eval_md PS_RL_STRICT=1 OMP_NUM_THREADS=2 \
    HUMAN_BC_CHECKPOINT="$OUT/$2_s$s/bc.pt" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr HUMAN_BC_PREVIEW_MODE=arq \
    HUMAN_BC_PREVIEW="$BASE5/bc_md/preview/preview_bc.pt" python -m showdown.rl.ddqn.policy_diag --agent ppo --family ppo \
    --checkpoint "$F_CK" --port "$1" --agent-team "$POOL5" --preview-checkpoint "$F_PV" --context --mask-protect 1 --foes human_bc \
    --foe-class "$c" --paired --games "$GAMES" --seed 80000 --out "$o.json" > "$o.txt" 2>&1
  log "$(basename "$o") rc=$?"; kill_port "$1"
}
for _ in 1 2; do
  for c in clima sin_plan tailwind terreno trick_room; do for a in md pre gana; do
    [ -s "$OUT/diag/fuerza_${a}_$c.json" ] && continue
    while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
    fuerza "$p" "$a" "$c" & PORT_PID[$p]=$!
  done; done
  wait
done
[ "$(ls "$OUT"/diag/fuerza_*.json 2>/dev/null | wc -l)" = 15 ] || finish 1 "ERROR: faltan partidas de fuerza"

# 6. Decisión.
python -m showdown.human_bc.bc_pretrain_report decide --root "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: informe (ver report.log)"
J="$OUT/pretrain.json"
A=$(jget "$J" combate); S=$(jget "$J" semilla_combate); P=$(jget "$J" vista_previa); PS=$(jget "$J" semilla_vista_previa)
log "decisión: combate $A s$S; vista previa $P s$PS"

# 7. m3 del ganador (ajuste a clima y trick room, como §4.59, sin rating) y configuración para F.
export CUDA_VISIBLE_DEVICES="$(pick_gpu)" HUMAN_BC_CLASS_BALANCE=por_reg
LW=1; [ "$A" = gana ] && LW=0.5
HUMAN_BC_LOSS_WEIGHT=$LW bc final_m3 "$DATA" --init "$OUT/${A}_s$S/bc.pt" --only-class clima,trick_room --lr 1e-4 --patience 3 \
  || finish 1 "ERROR: final_m3 (ver final_m3.log)"
sed -e "s#^MDBASE_BC=.*#MDBASE_BC=$OUT/final_m3/bc.pt#" -e "s#^MDBASE_BC_PREVIEW=.*#MDBASE_BC_PREVIEW=$OUT/pv_${P}_s$PS/preview_bc.pt#" \
  "$BASE5/base_v5.env" > "$OUT/base_v6.env"

# 8. Curva de datos: misma receta del ganador, recortando las series M-D de entrenamiento (la etapa M-C no se recorta).
curva() {
  local s=$1 f ini=(--plan-obs) pini=(--init "$PV")
  [ "$A" = md ] || ini=(--init "$OUT/mc_s$s/bc.pt" "${FT[@]}")
  [ "$P" = md ] || pini=(--init "$OUT/pv_mc_s$s/preview_bc.pt" "${FT[@]}")
  for f in 25 50; do
    HUMAN_BC_DATA_FRAC=0.$f HUMAN_BC_LOSS_WEIGHT=$LW bc "c${f}_s$s" "$DATA" "${ini[@]}" --seed "$s" || return 1
    HUMAN_BC_DATA_FRAC=0.$f pv "pv_c${f}_s$s" "$DATA" "${pini[@]}" --seed "$s" || return 1
  done
}
por_semilla curva
python -m showdown.human_bc.bc_pretrain_report curva --data "$DATA" --root "$OUT" > "$OUT/curva.log" 2>&1 || finish 1 "ERROR: curva (ver curva.log)"
log "curva: $(python -c "import json; d=json.load(open('$OUT/curva.json')); print({k: v['faltan_datos'] for k, v in d.items()})")"
cache_guard
finish 0 ok
