#!/bin/bash
# BC reajustado con las partidas M-D nuevas y pool v6 (protocolo §4.70).
#   1. mientras espera a §4.63: descarga incremental (solo red) de repeticiones y de los equipos M-D de la web
#   2. espera FBC_DONE de $ESPERA  3. pruebas  4. foto congelada  5. auditoría y pool v6 (diversidad)  6. conjunto M-D
#   7. ajuste del combate y de la vista previa, 3 semillas  8. NLL y m3  9. juego contra F'  10. decisión y base_v7.env
#   Marca: BCREF_DONE. Reanudable. No entrena a F ni a otro agente.
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/bc_ref}
OLD=${OLD:-$HOME/iapsvgc_runs/bc_pretrain}
ESPERA=${ESPERA:-$HOME/iapsvgc_runs/f_ancla/FBC_DONE}
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
POOL=${POOL:-$HOME/iapsvgc_data/pool_v6}
PREV=${PREV:-$HOME/iapsvgc_data/pool_v5}
SNAP=${SNAP:-$REPLAYS/md_snapshot_v6}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_plan_md_v6}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
NEAR_CAP=${NEAR_CAP:-3}       # como mucho 3 equipos casi iguales (5 de 6 Pokémon) por equipo
CADA_H=${CADA_H:-10}          # horas entre descargas durante la espera
PROCS=${PROCS:-16}
EPOCHS=${EPOCHS:-40}
JOBS=${JOBS:-5}
GAMES=${GAMES:-200}           # partidas de F' por clase y BC (5 clases = 1 000 pares)
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
mkdir -p "$OUT/diag" "$POOL"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BCREF_DONE"; log "BCREF_DONE $2"; exit "$1"; }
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

log "BC reajustado y pool v6 (§4.70) en $(git rev-parse --short HEAD) ($REPO)"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
F_PV="$EF/preview_ppo_$(jget "$EF/val/pick_ppo.json" vista_previa)/final.pt"
for f in "$OLD/base_v6.env" "$OLD"/{mc,pre,pv_md}_s{0,1,2} "$PREV/build/team_split_v3.json" "$F_CK" "$F_PV" "$PV" "$REPLAYS/md_live/replays.jsonl.gz"; do
  [ -e "$f" ] || finish 1 "ERROR: falta $f"
done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"

# 1 y 2. Descarga (solo red, puede convivir con la cola en curso) y espera.
[ -s "$POOL/metavgc_md.json" ] || cp "$PREV/metavgc_md.json" "$POOL/metavgc_md.json"
descarga() {
  local t0=$SECONDS rc
  REPO="$REPO" POOL="$POOL" D="$REPLAYS" INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd bash scripts/server/collect_md.sh; rc=$?
  date +%s > "$OUT/ULTIMA_DESCARGA"
  log "descarga rc=$rc $(( (SECONDS - t0) / 60 )) min; web: $(tail -1 "$POOL/scrape.log" 2>/dev/null)"
}
if [ ! -f "$SNAP/snapshot.json" ]; then
  while :; do
    [ $(( $(date +%s) - $(cat "$OUT/ULTIMA_DESCARGA" 2>/dev/null || echo 0) )) -ge $((CADA_H * 3600)) ] && descarga
    [ -e "$ESPERA" ] && break
    sleep 300
  done
fi
while [ ! -e "$ESPERA" ]; do sleep 300; done   # §4.63 puede acabar con error: eso no afecta a este paso
log "$ESPERA encontrada: arranca"
export CHAMPIONS_DEX=md PREVIEW_VOCAB=md INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd POKEMON_MODE=gen9championsvgc2026regmdbo3 \
  PS_TEAM_POOL=v2 PS_POOL_V3_DIR="$POOL/build" DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"

# 3. Pruebas, en paralelo.
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_bc_refresh test_bc_pretrain test_pool_v3 test_scrape_metavgc_reg test_human_bc_train test_md_dataset test_human_bc_foe; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 4. Foto congelada: el robot sigue corriendo, la foto ya no cambia.
if [ ! -f "$SNAP/snapshot.json" ]; then
  python -m showdown.human_bc.md_snapshot --out "$SNAP" --bots "$REPLAYS/md_live/bots.json" "$REPLAYS/audit_md_v3/bots.json" \
    "$REPLAYS/audit_md/bots.json" -- "$REPLAYS/md_live" "$REPLAYS/md_bo3" "$REPLAYS/md_bo1" > "$OUT/snapshot.log" 2>&1
  rc=$?; log "foto rc=$rc $(tr -d '\n' < "$SNAP/snapshot.json" 2>/dev/null)"
  [ $rc = 0 ] || finish 1 "ERROR: foto (ver snapshot.log)"
fi

# 5. Auditoría (informativa) y pool v6: cuota por arquetipo, 3 clones, 3 casi iguales, y cada grupo conserva el lado que tenía en v5.
[ -s "$OUT/audit/audit.md" ] || { python -m showdown.human_bc.audit --out "$OUT/audit" "$SNAP" > "$OUT/audit.log" 2>&1; log "auditoría rc=$?"; }
if [ ! -s "$PS_POOL_V3_DIR/team_pool_v3.json" ]; then
  python -m showdown.inference_sim.pool_v3 --make --meta "$POOL/metavgc_md.json" --sheets "$SNAP/hojas.json" --near-cap "$NEAR_CAP" \
    --prev "$PREV/build" > "$OUT/pool_v6.log" 2>&1
  rc=$?; log "pool v6 rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: pool v6 (ver pool_v6.log)"
fi
python - "$PS_POOL_V3_DIR/team_pool_v3.json" "$PREV/build/teams_md.json" >> "$LOG" 2>&1 <<'PY' || finish 1 "ERROR: el pool v6 es menos diverso que el v5"
import json, sys
from pathlib import Path
from showdown.inference_sim.pool_v3 import diversity
from showdown.inference_sim.team_factory import load_scraped_teams
r = json.load(open(sys.argv[1], encoding='utf-8'))['informe']
new, old = r['diversidad'], diversity(load_scraped_teams(Path(sys.argv[2])))
print('pool v6:', r['total_pool'], 'equipos;', r['grupos'], r['por_origen'], r['porcentaje_clase'], 'cuotas', r['cumple_cuotas'])
print('diversidad v5:', old); print('diversidad v6:', new)
assert r['cumple_cuotas'], 'cuotas por arquetipo'
assert new['especies'] >= old['especies'] and new['especies_efectivas'] >= old['especies_efectivas'], 'especies'
assert new['combinaciones'] >= old['combinaciones'] and new['casi_iguales']['media'] <= old['casi_iguales']['media'], 'combinaciones'
PY
log "equipos M-D por grupo: $(PS_TEAM_POOL=v3 python -m showdown.rl.md_only_pool 2>> "$OUT/pool_v6.log")"

# 6. Conjunto M-D.
export HUMAN_BC_CLASS_BALANCE=por_reg
if [ ! -f "$DATA/DONE" ]; then
  [ -e "$DATA" ] && [ ! -f "$DATA/EN_CURSO" ] && finish 1 "ERROR: $DATA existe y no es de esta cola"
  apartar "$DATA"; mkdir -p "$DATA"; touch "$DATA/EN_CURSO"
  RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1 RL_OBS_PLAN=1 OMP_NUM_THREADS=1 python -m showdown.human_bc.build_dataset --out "$DATA" \
    --bots "$SNAP/bots.json" --procs "$PROCS" "$SNAP" > "$OUT/dataset.log" 2>&1
  rc=$?; log "conjunto M-D rc=$rc; $(grep -o 'muestras: [0-9]*' "$DATA/convert_report.md" 2>/dev/null)"
  [ $rc = 0 ] || finish 1 "ERROR: conjunto M-D (ver dataset.log)"
  touch "$DATA/DONE"; cache_guard
fi

# 7. Ajustes con la receta que ganó en §4.60; las 3 semillas a la vez.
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
semilla() {
  run train_bc bc_result.json "new_s$1" "$DATA" --init "$OLD/mc_s$1/bc.pt" --seed "$1" --lr 1e-4 &&
  run preview_bc preview_bc_result.json "pv_new_s$1" "$DATA" --init "$PV" --seed "$1"
}
pids=(); rc=0
for s in 0 1 2; do semilla "$s" & pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || finish 1 "ERROR: ajustes (ver los .log con rc distinto de 0)"

# 8. NLL en jugadores no vistos y m3 (ajuste a clima y trick room) de la semilla elegida por validación.
[ -s "$OUT/nll.json" ] || python -m showdown.human_bc.bc_refresh_report nll --data "$DATA" --old "$OLD" --root "$OUT" > "$OUT/nll.log" 2>&1 \
  || finish 1 "ERROR: NLL (ver nll.log)"
pieza() { python -c "import json, sys; print(json.load(open('$OUT/nll.json', encoding='utf-8'))[sys.argv[1]][sys.argv[2]])" "$1" "$2"; }
S=$(pieza combate semilla); PS=$(pieza 'vista previa' semilla)
run train_bc bc_result.json final_m3 "$DATA" --init "$OUT/new_s$S/bc.pt" --only-class clima,trick_room --lr 1e-4 --patience 3 \
  || finish 1 "ERROR: final_m3 (ver final_m3.log)"
unset CUDA_VISIBLE_DEVICES HUMAN_BC_CLASS_BALANCE
# shellcheck disable=SC1091
source "$OLD/base_v6.env"; VIG_BC=$MDBASE_BC; VIG_PV=$MDBASE_BC_PREVIEW
export PS_POOL_V3_DIR="$POOL/build"
NUE_BC=$VIG_BC; NUE_PV=$VIG_PV   # solo entran las piezas que pasaron R-AC1 y R-AC2
[ "$(pieza combate adopta)" = True ] && NUE_BC="$OUT/final_m3/bc.pt"
[ "$(pieza 'vista previa' adopta)" = True ] && NUE_PV="$OUT/pv_new_s$PS/preview_bc.pt"
log "candidato: combate $NUE_BC; vista previa $NUE_PV"

# 9. Juego: F' contra el BC vigente y contra el nuevo, mismas partidas, equipos eval_md del pool v6.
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
  local o="$OUT/diag/fuerza_$2_$3" c=${3/_plan/ plan} bc=$VIG_BC pv=$VIG_PV
  [ "$2" = nuevo ] && { bc=$NUE_BC; pv=$NUE_PV; }
  env PREVIEW_VOCAB=md2 PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5" PS_TEAM_SPLIT=eval_md PS_RL_STRICT=1 OMP_NUM_THREADS=2 \
    HUMAN_BC_CHECKPOINT="$bc" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$pv" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --family ppo --checkpoint "$F_CK" --port "$1" --agent-team "$POOL5" \
    --preview-checkpoint "$F_PV" --context --mask-protect 1 --foes human_bc --foe-class "$c" --paired --games "$GAMES" --seed 106500 \
    --out "$o.json" > "$o.txt" 2>&1
  log "$(basename "$o") rc=$?"; kill_port "$1"
}
for _ in 1 2; do
  for c in clima sin_plan tailwind terreno trick_room; do for a in vigente nuevo; do
    [ -s "$OUT/diag/fuerza_${a}_$c.json" ] && continue
    while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
    fuerza "$p" "$a" "$c" & PORT_PID[$p]=$!
  done; done
  wait
done
[ "$(ls "$OUT"/diag/fuerza_*.json 2>/dev/null | wc -l)" = 10 ] || finish 1 "ERROR: faltan partidas de fuerza"

# 10. Decisión y configuración para lo que sigue. El rival de evaluación htr_md no cambia.
python -m showdown.human_bc.bc_refresh_report decide --root "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: informe (ver report.log)"
[ "$(jget "$OUT/refresh.json" combate_nuevo)" = True ] || NUE_BC=$VIG_BC
[ "$(jget "$OUT/refresh.json" vista_previa_nueva)" = True ] || NUE_PV=$VIG_PV
sed -e "s#^MDBASE_BC=.*#MDBASE_BC=$NUE_BC#" -e "s#^MDBASE_BC_PREVIEW=.*#MDBASE_BC_PREVIEW=$NUE_PV#" \
  -e "s#^export PS_POOL_V3_DIR=.*#export PS_POOL_V3_DIR=$POOL/build#" -e "1s/.*/# Base Reg M-D v7 (protocolo 4.70): pool v6 y BC reajustado./" \
  "$OLD/base_v6.env" > "$OUT/base_v7.env"
log "base_v7.env: $(grep -E '^MDBASE_BC(_PREVIEW)?=' "$OUT/base_v7.env" | tr '\n' ' ')"
cache_guard
finish 0 ok
