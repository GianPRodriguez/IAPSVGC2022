#!/bin/bash
# BASE REG M-D v5 (protocolo §4.59; human_bc_spec §28; decisiones del usuario del 23-12-2026): solo Reg M-D.
#   - BC entrenado SOLO con partidas M-D (robot espectador + descargas de Showdown); sin M-C ni unión.
#   - Equipos: pool v5 = pool armado con las hojas M-D nuevas; los rivales de entrenamiento salen solo de M-D
#     (PS_TEAM_MD_PROB=1). Los grupos de evaluación congelados se mantienen.
#   - Adopción directa (decisión del usuario): la comparación con el BC vigente (mdbase4 m1–m3 + vista previa de md1)
#     se informa como descriptiva.
#   1. pruebas  2. última pasada de descarga y foto congelada  3. auditoría y pool v5  4. conjunto M-D
#   5. BC m1, m2, m3 y vista previa (peso natural: todo M-D)  6. comparación descriptiva  8. base_v5.env  7. humo
# No entrena PPO. Corre desde una carpeta de trabajo dentro de ~/iapsvgc_scratch/md/. Reanudable. Marca MDBASE5_DONE.
#   (setsid nohup bash scripts/server/md_base_v5_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/mdbase5}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
CUR=${CUR:-$HOME/iapsvgc_runs/mdbase4}
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
POOL=${POOL:-$HOME/iapsvgc_data/pool_v5}
SNAP=${SNAP:-$REPLAYS/md_snapshot_v5}
DATA_MD=${DATA_MD:-$HOME/iapsvgc_data/human_bc_dataset_plan_md_v5}
WAIT_MARK=${WAIT_MARK:-$HOME/iapsvgc_runs/ijk_mega/IJKM_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
V4=${V4:-$HOME/iapsvgc_runs/mem/ppo_M_s0/final.pt}
PVMD=${PVMD:-$MD1/preview_pvMD/final.pt}
PROCS=${PROCS:-16}
CACHE_GB=${CACHE_GB:-120}
EPOCHS=${EPOCHS:-40}
LIMIT=${LIMIT:-}        # prueba en seco: --limit-units
COLLECT=${COLLECT:-1}   # 0 = sin la última pasada (prueba en seco)
SMOKE=${SMOKE:-1}
TEAM=showdown/rl/data/ddqn_team.txt
mkdir -p "$OUT" "$POOL"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
export PS_TEAM_POOL=v2 CHAMPIONS_DEX=md PREVIEW_VOCAB=md HUMAN_BC_CLASS_BALANCE=por_reg \
  INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd POKEMON_MODE=gen9championsvgc2026regmdbo3 DAMAGE_CALC_PORT="${CALC_PORT:-8799}" \
  DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PS_POOL_V3_DIR="$POOL/build"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/MDBASE5_DONE"; log "MDBASE5_DONE $2"; exit "$1"; }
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
pick_gpu() {
  local g; g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | grep -E '^ *[0-9]+, *[0-9]+ *$' \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  [[ "$g" =~ ^[0-9]+$ ]] || g=0
  echo "$g"
}

# 0. Comprobaciones y espera (de a un método en el servidor).
log "base M-D v5 (solo M-D) en $(git rev-parse --short HEAD) ($REPO)"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
for f in "$PV" "$V4" "$PVMD" "$CUR/bc_s10/m1/bc.pt" "$CUR/bc_s10/m2/bc.pt" "$CUR/bc_s10/m3/bc.pt" \
  "$MD1/bc/m1/bc.pt" "$MD1/bc/preview/preview_bc.pt" "$MD1/ppo_BCMD_s0/final.pt" "$REPLAYS/md_live/replays.jsonl.gz"; do
  [ -e "$f" ] || finish 1 "ERROR: falta $f"
done
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca"

# 1. Pruebas.
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_pool_v3.py tests/test_pool_v2.py tests/test_md_dataset.py \
    tests/test_meta_sp_prior_pool.py tests/test_human_bc_train.py tests/test_regmd_dex.py tests/test_regulation_md.py \
    tests/test_md_base_v5.py > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi

# 2. Última pasada y foto congelada (el robot sigue corriendo; la foto no cambia después).
if [ ! -f "$SNAP/snapshot.json" ]; then
  if [ "$COLLECT" = 1 ]; then
    t0=$SECONDS
    while :; do
      REPO="$REPO" POOL="$POOL" D="$REPLAYS" bash scripts/server/collect_md.sh; rc=$?
      [ $rc = 3 ] || break   # 3 = la descarga lanzada aparte sigue en curso
      sleep 300
    done
    log "descarga rc=$rc $(( (SECONDS - t0) / 60 )) min (con error se sigue con lo ya bajado; ver $POOL/collect.log)"
  fi
  B="$REPLAYS/audit_md_v3/bots.json"; [ -s "$B" ] || B="$REPLAYS/audit_md/bots.json"
  python -m showdown.human_bc.md_snapshot --out "$SNAP" --bots "$REPLAYS/md_live/bots.json" "$B" "$REPLAYS/audit_md/bots.json" -- \
    "$REPLAYS/md_live" "$REPLAYS/md_bo3" "$REPLAYS/md_bo1" > "$OUT/snapshot.log" 2>&1
  rc=$?; log "foto rc=$rc $(tr -d '\n' < "$SNAP/snapshot.json" 2>/dev/null)"
  [ $rc = 0 ] || finish 1 "ERROR: foto (ver snapshot.log)"
fi

# 3. Auditoría y pool v5 (mismo armador que v3/v4, con las hojas M-D nuevas).
[ -s "$OUT/audit/audit.md" ] || { python -m showdown.human_bc.audit --out "$OUT/audit" "$SNAP" > "$OUT/audit.log" 2>&1; log "auditoría rc=$?"; }
if [ ! -s "$PS_POOL_V3_DIR/team_pool_v3.json" ]; then
  META="$POOL/metavgc_md.json"; [ -s "$META" ] || META=showdown/inference_sim/metavgc_regmd_teams.json
  python -m showdown.inference_sim.pool_v3 --make --meta "$META" --sheets "$SNAP/hojas.json" > "$OUT/pool_v5.log" 2>&1
  rc=$?; log "pool v5 rc=$rc"
  [ $rc = 0 ] || finish 1 "ERROR: pool v5 (ver pool_v5.log)"
fi
log "pool v5: $(python -c "import json; r=json.load(open('$PS_POOL_V3_DIR/team_pool_v3.json'))['informe']; print(r['total_pool'], 'equipos;', r['grupos'], r['porcentaje_clase'], 'cuotas', r['cumple_cuotas'])")"
log "pool v5, equipos M-D por grupo: $(PS_TEAM_POOL=v3 python -m showdown.rl.md_only_pool 2>>"$OUT/pool_v5.log")"

# 4. Conjunto M-D (sin unión con M-C).
export RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1
if [ ! -f "$DATA_MD/DONE" ]; then
  t0=$SECONDS
  rm -rf "$DATA_MD"
  RL_OBS_PLAN=1 OMP_NUM_THREADS=1 python -m showdown.human_bc.build_dataset --out "$DATA_MD" --bots "$SNAP/bots.json" \
    --procs "$PROCS" ${LIMIT:+--limit-units "$LIMIT"} "$SNAP" > "$OUT/dataset_md.log" 2>&1
  rc=$?; log "conjunto M-D rc=$rc $(( (SECONDS - t0) / 60 )) min; $(grep -o 'muestras: [0-9]*' "$DATA_MD/convert_report.md" 2>/dev/null)"
  [ $rc = 0 ] || finish 1 "ERROR: conjunto M-D (ver dataset_md.log)"
  touch "$DATA_MD/DONE"; cache_guard
fi

# 5. BC solo M-D (peso natural; rating en la escala M-D propia: sin M-C no hay mapeo por percentil).
export CUDA_VISIBLE_DEVICES="$(pick_gpu)"
BC="$OUT/bc_md"
train_bc() {  # nombre flags...
  local name=$1 dir; shift; dir="$BC/$name"
  [ -f "$dir/bc_result.json" ] && return 0
  rm -f "$dir/progress.jsonl"; mkdir -p "$BC"
  local t0=$SECONDS
  OMP_NUM_THREADS=4 python -m showdown.human_bc.train_bc --data "$DATA_MD" --out "$dir" \
    --name "$name" --compare "$V4" --epochs "$EPOCHS" "$@" > "$dir.log" 2>&1
  local rc=$?
  log "BC solo M-D $name rc=$rc $(( (SECONDS - t0) / 60 )) min $(python -c "import json; r=json.load(open('$dir/bc_result.json')); print('NLL prueba %.3f' % r['test']['nll'])" 2>/dev/null)"
  return $rc
}
train_bc m1 --plan-obs || finish 1 "ERROR: BC m1"
train_bc m2 --plan-obs --rating-cond || finish 1 "ERROR: BC m2"
train_bc m3 --init "$BC/m2/bc.pt" --only-class clima,trick_room --lr 1e-4 --patience 3 || finish 1 "ERROR: BC m3"
if [ ! -f "$BC/preview/preview_bc_result.json" ]; then
  OMP_NUM_THREADS=4 python -m showdown.human_bc.preview_bc --data "$DATA_MD" --out "$BC/preview" \
    --name "v21b_md_solo" --init "$PV" --compare "$PV" > "$BC/preview.log" 2>&1
  rc=$?; log "BC vista previa rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: vista previa"
fi

# 6. Comparación descriptiva con el BC vigente (combate mdbase4 bc_s10; vista previa vigente = la de md1).
OLD="$OUT/bc_vigente"
mkdir -p "$OLD"
for m in m1 m2 m3; do ln -sfn "$CUR/bc_s10/$m" "$OLD/$m"; done
ln -sfn "$MD1/bc/preview" "$OLD/preview"
if [ ! -s "$OUT/bc_compare.json" ]; then
  python -m showdown.human_bc.bc_compare --data "$DATA_MD" --old "$OLD" --new md="$BC" --out "$OUT" > "$OUT/bc_compare.log" 2>&1
  rc=$?; [ $rc = 0 ] || finish 1 "ERROR: comparación (ver bc_compare.log)"
fi
grep '^\[bc_compare\]' "$OUT/bc_compare.log" >> "$LOG"
unset CUDA_VISIBLE_DEVICES RL_OBS_SERIES_MEMORY RL_OBS_ABILITIES HUMAN_BC_CLASS_BALANCE

# 8. Configuración para lo que sigue (adopción directa; el rival de evaluación htr_md sigue congelado en md1).
cat > "$OUT/base_v5.env" <<EOF
# Base Reg M-D v5 (protocolo 4.59): solo M-D. Rival de evaluacion htr_md: sigue el m1 y la vista previa de md1.
export PS_TEAM_POOL=v3
export PS_POOL_V3_DIR=$PS_POOL_V3_DIR
export PS_TEAM_MD_PROB=1.0
export CHAMPIONS_DEX=md
export PREVIEW_VOCAB=md
export INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd
export POKEMON_MODE=gen9championsvgc2026regmdbo3
MDBASE_BC=$BC/m3/bc.pt
MDBASE_BC_PREVIEW=$BC/preview/preview_bc.pt
MDBASE_RIVAL=$MD1/bc/m1/bc.pt
MDBASE_RIVAL_PREVIEW=$MD1/bc/preview/preview_bc.pt
MDBASE_BC_NUEVO=1
EOF
log "base_v5.env: $(grep MDBASE_BC "$OUT/base_v5.env" | tr '\n' ' ')"

# 7. Humo en vivo con pool v5 y rivales solo M-D.
if [ "$SMOKE" = 1 ] && [ ! -f "$OUT/humo/OK" ]; then
  # shellcheck disable=SC1090
  source "$OUT/base_v5.env"
  rm -rf "$OUT/humo"
  env PS_RL_STRICT=1 HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
    HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" python -m showdown.rl.ppo.train \
    --seed 0 --device cuda --start-ps --expand-omega --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 \
    --phases human_bc:3000 --opponent-weights human_bc:0.892 --eval-every 1000000 --eval-games 1 --suite-games 0 \
    --agent-team $TEAM --preview-checkpoint "$PVMD" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 \
    --series-memory 1 --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MD1/ppo_BCMD_s0/final.pt" \
    --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5   # solo corre sin otra cola activa
  log "humo entrenamiento (pool v5, rivales solo M-D) rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo/final.pt" ] || finish 1 "ERROR: humo (ver humo.txt)"
  env PS_TEAM_SPLIT=eval_md PS_RL_STRICT=1 OMP_NUM_THREADS=2 HUMAN_BC_CHECKPOINT="$MDBASE_RIVAL" HUMAN_BC_TEMPERATURE=0 \
    HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_RIVAL_PREVIEW" \
    python -m showdown.rl.ddqn.policy_diag --agent ppo --checkpoint "$OUT/humo/final.pt" --port 8770 --agent-team $TEAM \
    --preview-checkpoint "$PVMD" --context --mask-protect 1 --foes human_bc,mcts_h --foe-regulation md --games 4 --seed 99000 \
    --out "$OUT/humo/diag.json" > "$OUT/humo_diag.txt" 2>&1
  rc=$?; kill_port 8770; log "humo evaluación (eval_md) rc=$rc"
  [ $rc = 0 ] && [ -s "$OUT/humo/diag.json" ] || finish 1 "ERROR: humo eval_md (ver humo_diag.txt)"
  touch "$OUT/humo/OK"
fi
cache_guard
finish 0 ok
