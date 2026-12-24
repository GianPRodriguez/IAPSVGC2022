#!/bin/bash
# F con más peso del BC humano (protocolo §4.61). PREPARADA, NO ENCOLADA. Sin autojuego ni copias propias como rivales.
#   Dos brazos desde F' (§4.56, brazo mega), +1M pasos y 3 semillas de entrenamiento cada uno:
#     ctl = mosaico bcmd (BC 25 %);  bch = mosaico humano (BC 50 %).
#   Los dos usan el BC que dejó §4.60 (base_v6.env) y rivales solo M-D. Evaluación pareada como §4.56, sin series.
#   0. espera BCPRE_DONE ok  1. pruebas  2. humo  3. seis entrenamientos, en serie  4. evaluación  5. informe f_bc.md
#   Marca: FBC_DONE. Reanudable.
#   Ensayo: SMOKE_ONLY=1 OUT=~/iapsvgc_runs/f_bc_ensayo CALC_PORT=8789 BASE_PORT=8700 bash scripts/server/f_bc_queue.sh
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/f_bc}
BCPRE=${BCPRE:-$HOME/iapsvgc_runs/bc_pretrain}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
SEEDS=(0 1 2)
WAIT=${WAIT:-1}
SMOKE_ONLY=${SMOKE_ONLY:-0}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
BASE_PORT=${BASE_PORT:-8600}
NENV=${NENV:-32}
T_EXTRA=${T_EXTRA:-1000000}
G_RULE=${G_RULE:-160}
G_NB=${G_NB:-240}
G_DESC=${G_DESC:-80}
SEED_BASE=${SEED_BASE:-81000}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
mkdir -p "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/FBC_DONE"; log "FBC_DONE $2"; exit "$1"; }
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

log "F con más BC (§4.61) en $(git rev-parse --short HEAD) ($REPO); T_EXTRA=$T_EXTRA NENV=$NENV"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ "$WAIT" = 1 ]; then while [ ! -e "$BCPRE/BCPRE_DONE" ]; do sleep 600; done; fi
grep -q "BCPRE_DONE ok" "$BCPRE/queue.log" || finish 1 "ERROR: §4.60 no terminó bien"
# shellcheck disable=SC1091
source "$BCPRE/base_v6.env" || finish 1 "ERROR: falta base_v6.env"
export PREVIEW_VOCAB=md2 DAMAGE_CALC_PORT="$CALC_PORT" DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" \
  PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5"
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
F_PV="$EF/preview_ppo_$(jget "$EF/val/pick_ppo.json" vista_previa)/final.pt"   # vista previa elegida por val en el corte
TR_SUP=$(jget "$MD1/decision.json" tr_support)
for f in "$F_CK" "$F_PV" "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$MDBASE_RIVAL" "$MDBASE_RIVAL_PREVIEW"; do
  [ -f "$f" ] || finish 1 "ERROR: falta $f"
done
PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done
[ ${#PORTS[@]} -ge 1 ] || finish 1 "ERROR: sin puertos libres en 8790–8798"
CL_MD=$(python -c "
from showdown.inference_sim.team_factory import active_teams
from showdown.rl.foe_pool import _plan_class
from collections import Counter
print(' '.join(f'{k.replace(chr(32), chr(95))}={v}' for k, v in sorted(Counter(_plan_class(t) for t in active_teams('eval_md')).items())))") \
  || finish 1 "ERROR: no se puede leer eval_md"
log "arranca: F = $F_CK, BC $MDBASE_BC; eval_md: $CL_MD; puertos ${PORTS[*]}"
k_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" HUMAN_BC_TR_SUPPORT="$TR_SUP"; }
htr_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_RIVAL" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_RIVAL_PREVIEW"; }

train_arm() {  # brazo semilla carpeta pasos [extra...]
  local arm=$1 seed=$2 dir=$3 steps=$4 t0=$SECONDS envs=() mos=bcmd rc; shift 4
  [ -f "$dir/summary.json" ] && { log "$dir ya entrenado (reanudación)"; return 0; }
  apartar "$dir"
  [ "$arm" = bch ] && mos=humano
  read -ra envs <<< "$(k_env) RL_TR_CURRICULUM=0.6 RL_TR_CURRICULUM_FOES=human_bc"
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 "${envs[@]}" python -m showdown.rl.qd_ppo.train2 --seed "$seed" --device cuda \
    --start-ps --num-envs "$NENV" --envs-per-server 4 --base-port "$BASE_PORT" --init-checkpoint "$F_CK" \
    --preview-checkpoint "$F_PV" --require-preview --agent-team "$POOL5" --t-extra "$steps" --control --reset-optim \
    --obs-mega-live 1 --mosaic "$mos" --checkpoint-dir "$dir" "$@" > "$dir.txt" 2>&1
  rc=$?; log "$dir rc=$rc $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
  return $rc
}
declare -A PORT_PID
EXPECT=()
free_port() {
  local p pid
  for p in "${PORTS[@]}"; do
    pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto salida(sin .json) familia checkpoint grupo semilla config_human_bc foes [args...]
  local port=$1 out=$2 fam=$3 ck=$4 split=$5 seed=$6 cfg=$7 foes=$8; shift 8
  local envs=() t0=$SECONDS
  [ -n "$cfg" ] && read -ra envs <<< "$($cfg)"
  env PS_TEAM_SPLIT="$split" OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag \
    --agent ppo --family "$fam" --checkpoint "$ck" --port "$port" --agent-team "$POOL5" --preview-checkpoint "$F_PV" \
    --context --mask-protect 1 --foes "$foes" --seed "$seed" "$@" --out "$out.json" > "$out.txt" 2>&1
  log "$(basename "$out") rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  EXPECT+=("$1")
  [ -s "$1.json" ] && return
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
arm_eval() {  # brazo semilla: los dos brazos de una semilla juegan las mismas partidas
  local arm=$1 s=$2 d="$OUT/s$2/diag" ck="$OUT/s$2/$1/final.pt" sb=$((SEED_BASE + 1000 * $2)) c
  mkdir -p "$d"
  for c in clima trick_room tailwind; do
    launch "$d/n2amd_${arm}_$c" ppo "$ck" eval_md "$sb" htr_env mcts_h,human_bc --foe-class "$c" --paired --games "$G_RULE"
    launch "$d/n2a_${arm}_$c" ppo "$ck" eval "$sb" htr_env mcts_h,human_bc --foe-class "$c" --paired --games "$G_RULE"
  done
  launch "$d/n2b_$arm" ppo "$ck" eval "$sb" '' "$NI" --games "$G_NB"
  for c in sin_plan terreno; do
    [[ " $CL_MD " == *" $c="* ]] || continue
    launch "$d/descmd_${arm}_$c" ppo "$ck" eval_md "$sb" htr_env mcts_h,human_bc --foe-class "${c/_/ }" --paired --games "$G_DESC"
  done
}
finish_eval() {
  local o miss s a
  for _ in 1 2; do
    EXPECT=()
    for s in "${SEEDS[@]}"; do for a in ctl bch; do arm_eval "$a" "$s"; done; done
    wait; miss=0
    for o in "${EXPECT[@]}"; do [ -s "$o.json" ] || miss=$((miss + 1)); done
    [ $miss = 0 ] && break
    log "evaluación: faltan $miss"
  done
  cache_guard
  [ $miss = 0 ] || finish 1 "ERROR: faltan $miss evaluaciones tras reintentar"
  log "evaluación: ${#EXPECT[@]} listas"
}

# 1. Pruebas (en paralelo).
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_bc_pretrain test_obs_mega_live test_qd_md_line test_qd_ppo2 test_own_team_pool; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 2. Humo en vivo de los 2 brazos.
if [ ! -f "$OUT/HUMO_OK" ]; then
  apartar "$OUT/humo"; mkdir -p "$OUT/humo/diag"
  for a in ctl bch; do
    NENV=4 train_arm "$a" 0 "$OUT/humo/$a" 4096 --calibrate-games 8 --paired-games 4 --g-min 1 --reeval-top 2 --reeval-games 8 \
      --reeval-class-games 4 || finish 1 "ERROR: humo $a (ver humo/$a.txt)"
    want=bcmd; [ "$a" = bch ] && want=humano
    [ "$(jget "$OUT/humo/$a/summary.json" mosaic)" = "$want" ] || finish 1 "ERROR: humo $a sin el mosaico $want"
    [ "$(jget "$OUT/humo/$a/summary.json" obs_mega_live)" = True ] || finish 1 "ERROR: humo $a sin obs_mega_live"
    diag_port "${PORTS[0]}" "$OUT/humo/diag/$a" ppo "$OUT/humo/$a/final.pt" eval_md 99000 htr_env human_bc,mcts_h \
      --foe-class trick_room --paired --games 4
    [ -s "$OUT/humo/diag/$a.json" ] || finish 1 "ERROR: humo de la evaluación de $a"
  done
  touch "$OUT/HUMO_OK"; log "humo ok"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 3. Entrenamientos en serie, alternando brazos.
for s in "${SEEDS[@]}"; do
  mkdir -p "$OUT/s$s"
  for a in ctl bch; do
    train_arm "$a" "$s" "$OUT/s$s/$a" "$T_EXTRA" || finish 1 "ERROR: entrenamiento $a s$s"
    [ -f "$OUT/s$s/$a/final.pt" ] || finish 1 "ERROR: $a s$s sin final.pt"
  done
done

# 4. Evaluación pareada y 5. informe.
finish_eval
python -m showdown.rl.f_bc_report "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: el informe falla (ver report.log)"
log "R-FB1 $(jget "$OUT/f_bc.json" R-FB1), R-FB2 $(jget "$OUT/f_bc.json" R-FB2), adopta $(jget "$OUT/f_bc.json" adopta)"
finish 0 ok
