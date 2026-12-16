#!/bin/bash
# BASE REG M-D v3 (protocolo §4.51; human_bc_spec §27; decisiones del usuario del 10-12-2026): datos, equipos y BC.
#   0. espera a que termine md3 (de a un método en el servidor)
#   1. pruebas
#   2. última pasada de descarga (collect_md.sh: incremental) y foto congelada de robot + Showdown (el robot sigue)
#   3. auditoría y pool v3 (v2 intacto; equipos M-D nuevos con cuota por arquetipo; grupo eval_md)
#   4. conjunto M-D nuevo y unión con M-C
#   5. BC m1, m2, m3 y vista previa, con balance por arquetipo dentro de cada regulación; cuotas M-D 0,10, 0,25 y 0,50;
#      la parada temprana pondera la validación M-D con su cuota
#   6. comparación con el BC de md1 en jugadores no vistos y regla R-B → bc_compare.md
#   7. humo en vivo con pool v3 (entrenamiento corto con rival M-D al 50 % y 4 partidas en eval_md)
#   8. $OUT/base_v3.env: configuración para las colas siguientes
# No entrena PPO. Corre desde una carpeta de trabajo dentro de ~/iapsvgc_scratch/md/. Reanudable. Marca MDBASE_DONE.
#   (setsid nohup bash scripts/server/md_base_v3_queue.sh </dev/null >/dev/null 2>&1 &)
#   (WT=$PWD QUEUE=scripts/server/md_base_v3_queue.sh OUT=~/iapsvgc_runs/mdbase MARK=~/iapsvgc_runs/mdbase/MDBASE_DONE \
#     setsid nohup bash ~/iapsvgc_scratch/cache_watchdog.sh </dev/null >/dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/mdbase}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
POOL=${POOL:-$HOME/iapsvgc_data/pool_v3}
SNAP=${SNAP:-$REPLAYS/md_snapshot_v3}
DATA_MC=${DATA_MC:-$HOME/iapsvgc_data/human_bc_dataset_plan}
DATA_MD=${DATA_MD:-$HOME/iapsvgc_data/human_bc_dataset_plan_md_v3}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_mcmd_v3}
WAIT_MARK=${WAIT_MARK:-$HOME/iapsvgc_runs/md3/MD3_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
V4=${V4:-$HOME/iapsvgc_runs/mem/ppo_M_s0/final.pt}
PVMD=${PVMD:-$MD1/preview_pvMD/final.pt}
# §4.56 (refresco v4): BC de referencia para R-B y respaldos si no se adopta el nuevo (por defecto, los de md1 como en v3).
OLD_BC=${OLD_BC:-$MD1/bc}
FALLBACK_BC=${FALLBACK_BC:-$MD1/bc/m3/bc.pt}
FALLBACK_PV=${FALLBACK_PV:-$MD1/bc/preview/preview_bc.pt}
PROCS=${PROCS:-24}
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
export PS_TEAM_POOL=v2 CHAMPIONS_DEX=md PREVIEW_VOCAB=md HUMAN_BC_MD_RATING=percentil HUMAN_BC_CLASS_BALANCE=por_reg HUMAN_BC_VAL=cuota \
  INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd POKEMON_MODE=gen9championsvgc2026regmdbo3 DAMAGE_CALC_PORT="${CALC_PORT:-8799}" \
  DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PS_POOL_V3_DIR="$POOL/build"
[ -n "${BUILD_DIR:-}" ] && export PS_POOL_V3_DIR="$BUILD_DIR"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/MDBASE_DONE"; log "MDBASE_DONE $2"; exit "$1"; }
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

# 0. Espera.
log "base M-D v3 en $(git rev-parse --short HEAD) ($REPO)"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
for f in "$PV" "$V4" "$PVMD" "$DATA_MC/DONE" "$MD1/bc/m1/bc.pt" "$MD1/bc/m3/bc.pt" "$MD1/bc/preview/preview_bc.pt" \
  "$MD1/ppo_BCMD_s0/final.pt" "$REPLAYS/md_live/replays.jsonl.gz"; do
  [ -e "$f" ] || finish 1 "ERROR: falta $f"
done
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca"

# 1. Pruebas.
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_pool_v3.py tests/test_pool_v2.py tests/test_md_dataset.py \
    tests/test_meta_sp_prior_pool.py tests/test_human_bc_train.py tests/test_regmd_dex.py tests/test_regulation_md.py \
    > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi

# 2. Última pasada y foto congelada.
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

# 3. Auditoría y pool v3.
[ -s "$OUT/audit/audit.md" ] || { python -m showdown.human_bc.audit --out "$OUT/audit" "$SNAP" > "$OUT/audit.log" 2>&1; log "auditoría rc=$?"; }
if [ ! -s "$PS_POOL_V3_DIR/team_pool_v3.json" ]; then
  META="$POOL/metavgc_md.json"; [ -s "$META" ] || META=showdown/inference_sim/metavgc_regmd_teams.json
  python -m showdown.inference_sim.pool_v3 --make --meta "$META" --sheets "$SNAP/hojas.json" > "$OUT/pool_v3.log" 2>&1
  rc=$?; log "pool v3 rc=$rc"
  [ $rc = 0 ] || finish 1 "ERROR: pool v3 (ver pool_v3.log)"
fi
log "pool v3: $(python -c "import json; r=json.load(open('$PS_POOL_V3_DIR/team_pool_v3.json'))['informe']; print(r['total_pool'], 'equipos;', r['grupos'], r['porcentaje_clase'], 'cuotas', r['cumple_cuotas'])")"

# 4. Conjunto M-D y unión.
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
if [ ! -f "$DATA/DONE" ]; then
  python -m showdown.human_bc.merge_datasets --out "$DATA" "$DATA_MC" "$DATA_MD" > "$OUT/merge.log" 2>&1 \
    || finish 1 "ERROR: unión (ver merge.log)"
  touch "$DATA/DONE"; log "unión M-C + M-D lista"
fi

# 5. BC con tres cuotas M-D.
export CUDA_VISIBLE_DEVICES="$(pick_gpu)"
train_bc() {  # cuota nombre flags...
  local share=$1 name=$2 dir; shift 2; dir="$OUT/bc_$share/$name"
  [ -f "$dir/bc_result.json" ] && return 0
  rm -f "$dir/progress.jsonl"; mkdir -p "$OUT/bc_$share"
  local t0=$SECONDS
  HUMAN_BC_MD_SHARE=0.${share#s} OMP_NUM_THREADS=4 python -m showdown.human_bc.train_bc --data "$DATA" --out "$dir" \
    --name "$name" --compare "$V4" --epochs "$EPOCHS" "$@" > "$dir.log" 2>&1
  local rc=$?
  log "BC $share $name rc=$rc $(( (SECONDS - t0) / 60 )) min $(python -c "import json; r=json.load(open('$dir/bc_result.json')); print('NLL prueba %.3f; pesos M-D %s' % (r['test']['nll'], {k: round(v, 2) for k, v in r['pesos'].get('md', {}).items()}))" 2>/dev/null)"
  return $rc
}
for s in s10 s25 s50; do
  train_bc $s m1 --plan-obs || finish 1 "ERROR: BC $s m1"
  train_bc $s m2 --plan-obs --rating-cond || finish 1 "ERROR: BC $s m2"
  train_bc $s m3 --init "$OUT/bc_$s/m2/bc.pt" --only-class clima,trick_room --lr 1e-4 --patience 3 || finish 1 "ERROR: BC $s m3"
  if [ ! -f "$OUT/bc_$s/preview/preview_bc_result.json" ]; then
    HUMAN_BC_MD_SHARE=0.${s#s} OMP_NUM_THREADS=4 python -m showdown.human_bc.preview_bc --data "$DATA" --out "$OUT/bc_$s/preview" \
      --name "v21b_md_$s" --init "$PV" --compare "$PV" > "$OUT/bc_$s/preview.log" 2>&1
    rc=$?; log "BC $s vista previa rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: vista previa $s"
  fi
done

# 6. Comparación y regla R-B.
if [ ! -s "$OUT/bc_compare.json" ]; then
  python -m showdown.human_bc.bc_compare --data "$DATA" --old "$OLD_BC" --new s10="$OUT/bc_s10" s25="$OUT/bc_s25" s50="$OUT/bc_s50" --out "$OUT" \
    > "$OUT/bc_compare.log" 2>&1
  rc=$?; [ $rc = 0 ] || finish 1 "ERROR: comparación (ver bc_compare.log)"
fi
grep '^\[bc_compare\]' "$OUT/bc_compare.log" >> "$LOG"
unset CUDA_VISIBLE_DEVICES RL_OBS_SERIES_MEMORY RL_OBS_ABILITIES HUMAN_BC_CLASS_BALANCE HUMAN_BC_VAL

# 8. Configuración para lo que sigue (antes del humo: el humo la usa).
python - "$OUT" "$MD1" "$PS_POOL_V3_DIR" "$FALLBACK_BC" "$FALLBACK_PV" <<'PY' || finish 1 "ERROR: base_v3.env"
import json, sys
out, md1, pool, fb_bc, fb_pv = sys.argv[1:]
r = json.load(open(f'{out}/bc_compare.json', encoding='utf-8'))
m3 = r['m3']['ruta'] if r['m3']['adoptar'] else fb_bc
pv = r['vista previa']['ruta'] if r['vista previa']['adoptar'] else fb_pv
L = ['# Base Reg M-D v3 (protocolo 4.51). Rival de evaluacion htr_md: sigue el m1 y la vista previa de md1.',
     'export PS_TEAM_POOL=v3', f'export PS_POOL_V3_DIR={pool}', 'export PS_TEAM_MD_PROB=0.5', 'export CHAMPIONS_DEX=md',
     'export PREVIEW_VOCAB=md', 'export INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd',
     'export POKEMON_MODE=gen9championsvgc2026regmdbo3',
     f'MDBASE_BC={m3}', f'MDBASE_BC_PREVIEW={pv}', f'MDBASE_RIVAL={md1}/bc/m1/bc.pt',
     f'MDBASE_RIVAL_PREVIEW={md1}/bc/preview/preview_bc.pt', f"MDBASE_BC_NUEVO={int(r['m3']['adoptar'])}"]
open(f'{out}/base_v3.env', 'w').write('\n'.join(L) + '\n')
PY
log "base_v3.env: $(grep MDBASE_BC "$OUT/base_v3.env" | tr '\n' ' ')"

# 7. Humo en vivo con pool v3.
if [ "$SMOKE" = 1 ] && [ ! -f "$OUT/humo/OK" ]; then
  # shellcheck disable=SC1091
  source "$OUT/base_v3.env"
  rm -rf "$OUT/humo"
  env PS_RL_STRICT=1 HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
    HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" python -m showdown.rl.ppo.train \
    --seed 0 --device cuda --start-ps --expand-omega --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 \
    --phases human_bc:3000 --opponent-weights human_bc:0.892 --eval-every 1000000 --eval-games 1 --suite-games 0 \
    --agent-team $TEAM --preview-checkpoint "$PVMD" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 \
    --series-memory 1 --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MD1/ppo_BCMD_s0/final.pt" \
    --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5   # solo corre sin otra cola activa
  log "humo entrenamiento (pool v3) rc=$rc"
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
