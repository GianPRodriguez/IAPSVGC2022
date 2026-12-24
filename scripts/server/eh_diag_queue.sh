#!/bin/bash
# Diagnóstico de E y H, y retornos de 3 pasos para E (protocolo §4.65). PREPARADA, NO ENCOLADA. Sin autojuego.
#   Parte A (siempre): Q de E frente al retorno real, y visitas de la matriz de H con su presupuesto y con 4 veces más.
#   Parte B (NSTEP=1, se aprueba aparte): E con retornos de 3 pasos (n3) frente a 1 paso (ctl), 3 semillas, y evaluación
#   pareada. Solo corre si la regla R-EQ de la parte A se cumple.
#   Marca: EHDIAG_DONE. Reanudable: la parte B se lanza después con el mismo OUT y NSTEP=1.
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/eh_diag}
WAIT_MARK=${WAIT_MARK:-}
NSTEP=${NSTEP:-0}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
BASE_ENV=${BASE_ENV:-$HOME/iapsvgc_runs/mdbase5/base_v5.env}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
JOBS=${JOBS:-6}
G_Q=${G_Q:-300}            # partidas por rival en el registro de Q
PROCS=${PROCS:-28}
SEEDS_H=$(seq 9201 9204)
NENV=${NENV:-32}
PHASES=${PHASES:-random:50000,greedy_solo:100000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:250000}
G_RULE=${G_RULE:-160}
G_NB=${G_NB:-240}
SEED_BASE=${SEED_BASE:-88000}
CACHE_GB=${CACHE_GB:-120}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
mkdir -p "$OUT"/q "$OUT"/h "$OUT"/raw
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2|ROBUST)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT META_SP_PRIOR_POOL
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/EHDIAG_DONE"; log "EHDIAG_DONE $2"; exit "$1"; }
clean_ps() { pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }   # corre sola: un método a la vez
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

log "diagnóstico de E y H (§4.65) en $(git rev-parse --short HEAD) ($REPO); NSTEP=$NSTEP"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ -n "$WAIT_MARK" ]; then
  while [ ! -e "$WAIT_MARK" ]; do sleep 600; done
  grep -q "$(basename "$WAIT_MARK") ok" "$(dirname "$WAIT_MARK")/queue.log" || finish 1 "ERROR: la cola anterior no terminó bien"
fi
# shellcheck disable=SC1090
source "$BASE_ENV" || finish 1 "ERROR: falta $BASE_ENV"
export PREVIEW_VOCAB=md2 DAMAGE_CALC_PORT=8799 DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PS_TEAM_EXCLUDE_DIR="$POOL5"
E_CK="$EF/ddqn_Emd_s$(jget "$EF/val/pick_ddqn.json" semilla)/final.pt"
E_PV="$EF/preview_ddqn_$(jget "$EF/val/pick_ddqn.json" vista_previa)/final.pt"
for f in "$E_CK" "$E_PV" "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$MDBASE_RIVAL" "$MDBASE_RIVAL_PREVIEW"; do
  [ -f "$f" ] || finish 1 "ERROR: falta $f"
done
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done
[ ${#PORTS[@]} -ge 1 ] || finish 1 "ERROR: sin puertos libres en 8790–8798"
k_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE="${MDBASE_BC_PREVIEW_MODE:-arq}" HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW"; }
htr_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_RIVAL" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_RIVAL_PREVIEW"; }

declare -A PORT_PID
EXPECT=()
free_port() {
  local p pid
  for p in "${PORTS[@]}"; do
    pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto salida(sin .json) checkpoint grupo semilla config_human_bc foes [args...]
  local port=$1 out=$2 ck=$3 split=$4 seed=$5 cfg=$6 foes=$7 envs=() t0=$SECONDS; shift 7
  [ -n "$cfg" ] && read -ra envs <<< "$($cfg)"
  env PS_TEAM_SPLIT="$split" OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ddqn \
    --checkpoint "$ck" --port "$port" --agent-team "$POOL5" --preview-checkpoint "$E_PV" --context --mask-protect 1 \
    --foes "$foes" --seed "$seed" "$@" --out "$out.json" > "$out.txt" 2>&1
  log "$(basename "$out") rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  EXPECT+=("$1")
  [ -s "$1.json" ] && return
  apartar "$1.jsonl"
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
finish_eval() {  # función que encola: se corre, se reintenta una vez lo que falte y se comprueba
  local o miss
  for _ in 1 2; do
    EXPECT=(); "$1"; wait; miss=0
    for o in "${EXPECT[@]}"; do [ -s "$o.json" ] || miss=$((miss + 1)); done
    [ $miss = 0 ] && break
    log "$1: faltan $miss"
  done
  cache_guard
  [ $miss = 0 ] || finish 1 "ERROR: $1: faltan $miss evaluaciones tras reintentar"
}

# 1. Pruebas (en paralelo).
if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_ddqn_nstep test_rl_ddqn test_ddqn_target_options test_own_team_pool test_rl_mcts_puct_nash; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB -u PS_TEAM_EXCLUDE_DIR OMP_NUM_THREADS=2 python -m pytest -q \
      -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 2. Q de E: equipos de val, un registro por rival.
q_runs() {
  local f
  for f in human_bc greedy_joint greedy_joint_arq3 expectimax_bayesian; do
    launch "$OUT/q/$f" "$E_CK" val 87000 k_env "$f" --games "$G_Q" --q-log "$OUT/q/$f.jsonl"
  done
}
if [ ! -s "$OUT/q_diag.json" ]; then
  finish_eval q_runs
  python -m showdown.rl.ddqn.q_diag "$OUT"/q/{human_bc,greedy_joint,greedy_joint_arq3,expectimax_bayesian}.jsonl --out "$OUT" \
    > "$OUT/q_diag.log" 2>&1 || finish 1 "ERROR: resumen de Q (ver q_diag.log)"
fi
log "$(grep '^R-EQ' "$OUT/q_diag.md")"

# 3. H 2.3 con 200 simulaciones (las suyas) y con 800, mismas semillas y equipos de val.
h_run() {  # simulaciones semilla
  local n=$1 s=$2 id="h$1_s$2" stamp="$OUT/.inicio" rc
  [ -s "$OUT/h/$id.txt" ] && return 0
  apartar "$OUT/h/$id"; mkdir -p "$OUT/h/$id"; touch "$stamp"; sleep 1
  env MCTS_NASH_VERSION=2 MCTS_NASH_MATRIX=8,6,4 MCTS_NASH_DECISION=visits MCTS_NASH_SOLVER=rm+ MCTS_ARCH=1 MCTS_SERIES=1 \
    PS_JOINT_ARCHETYPE=3 MCTS_NASH_SIMS="$n" MCTS_NASH_DIAG_FILE="$OUT/h/$id/filas" OMP_NUM_THREADS=1 \
    timeout 7200 python -m showdown.inference_sim.run_robust_e2e --teams "$NV" --team-split val --procs "$PROCS" --seed "$s" --restart-ps \
    --player-a mcts_puct_nash --player-b greedy_joint --sp-info-a standard --sp-info-b standard --timeout 3600 > "$OUT/raw/$id.txt" 2>&1
  rc=$?; clean_ps; cache_guard
  [ logs/robust_e2e_report.txt -nt "$stamp" ] || { log "ERROR: $id rc=$rc sin reporte"; return 1; }
  cp logs/robust_e2e_report.txt "$OUT/h/$id.txt"
  log "$id rc=$rc $(grep -E '^(player_a_wins|series_errors)' "$OUT/h/$id.txt" | tr '\n' ' ')"
}
if [ ! -s "$OUT/h_diag.txt" ]; then
  NV=$(python -c "
from showdown.inference_sim.team_factory import active_teams
n = len(active_teams('val')); print(n - n % 2)" 2>> "$LOG") || finish 1 "ERROR: no se pueden leer los equipos de val"
  for s in $SEEDS_H; do for n in 200 800; do h_run $n "$s" || h_run $n "$s" || finish 1 "ERROR: h$n s$s falla dos veces"; done; done
  for n in 200 800; do
    echo "=== H 2.3 con $n simulaciones: $(grep -hoE '^player_a_wins: *[0-9]+' "$OUT"/h/h${n}_s*.txt | awk '{s+=$2} END {print s}') series ganadas de $((NV * 4))"
    python -m showdown.rl.mcts_puct_nash.diag "$OUT"/h/h${n}_s*/filas.*
    echo
  done > "$OUT/h_diag.tmp" 2>> "$LOG"
  [ "$(grep -c 'celdas sin visitar' "$OUT/h_diag.tmp")" = 2 ] || finish 1 "ERROR: resumen de H"
  mv "$OUT/h_diag.tmp" "$OUT/h_diag.txt"
fi
log "H: $(grep -h 'sin visitar' "$OUT/h_diag.txt" | tr '\n' ';')"

# 4. Parte B: retornos de 3 pasos.
[ "$NSTEP" = 1 ] || finish 0 "ok (solo diagnóstico)"
[ "$(jget "$OUT/q_diag.json" R-EQ)" = True ] || finish 0 "ok (R-EQ no se cumple: no se prueban los 3 pasos)"
train_arm() {  # brazo semilla carpeta fases entornos
  local arm=$1 s=$2 dir=$3 n=1 t0=$SECONDS rc
  [ -f "$dir/final.pt" ] && { log "$dir ya entrenado (reanudación)"; return 0; }
  apartar "$dir"
  [ "$arm" = n3 ] && n=3
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 python -m showdown.rl.ddqn.train --seed "$s" --device cuda --start-ps \
    --expand-omega --num-envs "$5" --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$4" --eval-every 250000 \
    --eval-games 50 --suite-games 0 --agent-team "$POOL5" --preview-checkpoint "$E_PV" --obs-abilities 1 --obs-field-turns 1 \
    --combat-vocab md2 --series-bo3 1 --mask-protect-streak 1 --lr 1e-4 --batch-size 256 --series-memory 0 --n-step $n \
    --init-from "$E_CK" --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  rc=$?; log "$dir rc=$rc $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
  return $rc
}
if [ ! -f "$OUT/HUMO_OK" ]; then
  apartar "$OUT/humo"; mkdir -p "$OUT/humo"
  train_arm n3 0 "$OUT/humo/n3" greedy_joint_arq4:8000 8 || finish 1 "ERROR: humo n3 (ver humo/n3.txt)"
  python -c "
import torch
c = torch.load('$OUT/humo/n3/final.pt', map_location='cpu', weights_only=False)['config']
assert (c if isinstance(c, dict) else vars(c))['n_step'] == 3" 2>> "$LOG" || finish 1 "ERROR: humo sin n_step = 3"
  touch "$OUT/HUMO_OK"; log "humo ok"
fi
for s in 0 1 2; do
  mkdir -p "$OUT/s$s/diag"
  for a in ctl n3; do train_arm $a $s "$OUT/s$s/$a" "$PHASES" "$NENV" || finish 1 "ERROR: entrenamiento $a s$s"; done
done
n_runs() {
  local s a c d sb
  for s in 0 1 2; do for a in ctl n3; do
    d="$OUT/s$s/diag"; sb=$((SEED_BASE + 1000 * s))
    for c in clima trick_room tailwind; do
      launch "$d/n2amd_${a}_$c" "$OUT/s$s/$a/final.pt" eval_md "$sb" htr_env mcts_h,human_bc --foe-class "$c" --paired --games "$G_RULE"
      launch "$d/n2a_${a}_$c" "$OUT/s$s/$a/final.pt" eval "$sb" htr_env mcts_h,human_bc --foe-class "$c" --paired --games "$G_RULE"
    done
    launch "$d/n2b_$a" "$OUT/s$s/$a/final.pt" eval "$sb" '' "$NI" --games "$G_NB"
  done; done
}
finish_eval n_runs
python -m showdown.rl.f_bc_report "$OUT" n3 > "$OUT/report.log" 2>&1 || finish 1 "ERROR: el informe falla (ver report.log)"
log "R-EN1 $(jget "$OUT/f_bc.json" R-FB1), R-EN2 $(jget "$OUT/f_bc.json" R-FB2), adopta $(jget "$OUT/f_bc.json" adopta)"
finish 0 ok
