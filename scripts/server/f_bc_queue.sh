#!/bin/bash
# F con el BC humano (protocolo §4.61 y §4.63), con autojuego (§4.68) y con entradas nuevas (§4.69).
#   Cada experimento se lanza aparte, con el OK del usuario.
#   Dos brazos desde F' (§4.56, brazo mega), +1M pasos y 3 semillas de entrenamiento cada uno. EXP elige el experimento:
#     bc50  (§4.61): ctl = mosaico bcmd (BC 25 %);  bch = mosaico humano (BC 50 %).
#     ancla (§4.63): ctl = mosaico $MOS_CTL;        anc = el mismo mosaico + castigo por alejarse del imitador humano.
#     liga  (§4.68): ctl = la mezcla que quede vigente;  liga = 40 % copias anteriores de F, 30 % BC, 20 % baselines con
#           planes y 10 % I/J/K. F, mezcla, BC y vista previa salen del f_next.env de $LIGA_DESDE; si §4.63 adoptó el
#           ancla, la llevan los dos brazos.
#     entradas (§4.69): ctl = F, mezcla y ancla vigentes;  tac = lo mismo con el bloque táctico en la entrada. Sale de
#           $DESDE (f_liga, f_ancla o f_bc, la última que exista). Si §4.68 adoptó el autojuego, lo llevan los dos brazos.
#     recompensa (§4.71): ctl = lo vigente;  g99 = descuento 0,99;  fin = premios intermedios que bajan a 0 a mitad del
#           entrenamiento. Tres brazos (nueve entrenamientos). Exige el BC y el pool de §4.70.
#     arquetipos (§4.72, parte B): ctl = rival BC global;  cls = el mismo rival con las copias por arquetipo que pasaron la
#           parte A (bc_class_queue.sh). Exige BCCLS_DONE ok y al menos una copia.
#   Los dos usan el BC de $BASE_ENV (§4.60, o base_v7.env si pasa §4.62) y rivales solo M-D. Evaluación pareada como §4.56.
#   0. espera BCPRE_DONE ok  1. pruebas  1b. (ancla) imitador con la obs de F y piloto del peso  2. humo
#   3. seis entrenamientos, en serie (liga, entradas y recompensa: revisión tras 2 semillas, §4.74)  4. evaluación  5. informe y f_next.env (F y mosaico para lo que siga)
#   Marca: FBC_DONE. Reanudable.
#   Ancla: EXP=ancla bash scripts/server/f_bc_queue.sh
#   Autojuego: EXP=liga bash scripts/server/f_bc_queue.sh
#   Entradas: EXP=entradas bash scripts/server/f_bc_queue.sh
#   Recompensa: EXP=recompensa bash scripts/server/f_bc_queue.sh
#   Arquetipos: EXP=arquetipos bash scripts/server/f_bc_queue.sh
#   Ensayo: SMOKE_ONLY=1 OUT=~/iapsvgc_runs/f_bc_ensayo CALC_PORT=8789 BASE_PORT=8700 bash scripts/server/f_bc_queue.sh
set -u
EXP=${EXP:-bc50}
case "$EXP" in bc50) ARM=bch; OUT=${OUT:-$HOME/iapsvgc_runs/f_bc} ;; ancla) ARM=anc; OUT=${OUT:-$HOME/iapsvgc_runs/f_ancla} ;;
  liga) ARM=liga; OUT=${OUT:-$HOME/iapsvgc_runs/f_liga} ;;
  entradas) ARM=tac; OUT=${OUT:-$HOME/iapsvgc_runs/f_entradas} ;;
  recompensa) ARM='g99 fin'; OUT=${OUT:-$HOME/iapsvgc_runs/f_recompensa} ;;
  arquetipos) ARM=cls; OUT=${OUT:-$HOME/iapsvgc_runs/f_arquetipos} ;;
  *) echo "EXP debe ser bc50, ancla, liga, entradas, recompensa o arquetipos"; exit 2 ;; esac
BCPRE=${BCPRE:-$HOME/iapsvgc_runs/bc_pretrain}
BASE_ENV=${BASE_ENV:-$BCPRE/base_v6.env}
MOS_CTL=${MOS_CTL:-bcmd}
SNAP=${SNAP:-$HOME/iapsvgc_data/human_replays/md_snapshot_v5}      # ancla: mismas partidas humanas que §4.60
ANCLA_DATA=${ANCLA_DATA:-$HOME/iapsvgc_data/human_bc_dataset_md_v5_obsF}
COEFS=(0.02 0.05 0.1)
T_PILOT=${T_PILOT:-200000}
PROCS=${PROCS:-16}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
SEEDS=(0 1 2)
WAIT=${WAIT:-1}
PARADA=${PARADA:-$(case "$EXP" in liga|entradas|recompensa) echo 1;; *) echo 0;; esac)}   # §4.74: revisión tras 2 semillas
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
SEED_BASE=${SEED_BASE:-$(case "$EXP" in ancla) echo 91000;; liga) echo 96000;; entradas) echo 101000;; recompensa) echo 107000;; arquetipos) echo 113000;; *) echo 81000;; esac)}   # partidas de evaluación nuevas en cada experimento
G_H2H=${G_H2H:-200}                                                # liga y entradas: partidas contra el F de partida, por semilla
FBC=${FBC:-$HOME/iapsvgc_runs/f_bc}
FANCLA=${FANCLA:-$HOME/iapsvgc_runs/f_ancla}
LIGA_DESDE=${LIGA_DESDE:-$([ -d "$FANCLA" ] && echo "$FANCLA" || echo "$FBC")}   # última corrida de F terminada
FLIGA=${FLIGA:-$HOME/iapsvgc_runs/f_liga}
DESDE=${DESDE:-$([ -d "$FLIGA" ] && echo "$FLIGA" || echo "$LIGA_DESDE")}   # entradas: última corrida de F
if [ "$EXP" = recompensa ] || [ "$EXP" = arquetipos ]; then   # la última corrida de F que terminó, sin contar esta
  OTRA=$HOME/iapsvgc_runs/f_recompensa; [ "$EXP" = recompensa ] && OTRA=$HOME/iapsvgc_runs/f_arquetipos
  for d in "$OTRA" "${FENT:=$HOME/iapsvgc_runs/f_entradas}" "$FLIGA" "$FANCLA" "$FBC"; do
    [ -s "$d/f_next.env" ] && grep -q "FBC_DONE ok" "$d/queue.log" && { DESDE=$d; break; }
  done
fi
[[ " entradas recompensa arquetipos " == *" $EXP "* ]] && LIGA_DESDE=$DESDE
BCCLS=${BCCLS:-$HOME/iapsvgc_runs/bc_clases}    # §4.72, parte A: clases/ con las copias adoptadas
BCREF=${BCREF:-$HOME/iapsvgc_runs/bc_ref}    # §4.70: base_v7.env, si terminó bien
IJK=${IJK:-$HOME/iapsvgc_runs/ijk_mega}
LIGA_CK_QD=${LIGA_CK_QD:-$IJK/i/best_elite.pt,$IJK/j/best_elite.pt,$IJK/k/best_elite.pt}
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

log "F con el BC, experimento $EXP (§4.61 / §4.63 / §4.68 / §4.69 / §4.71 / §4.72), en $(git rev-parse --short HEAD) ($REPO); T_EXTRA=$T_EXTRA NENV=$NENV"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ "$WAIT" = 1 ]; then while [ ! -e "$BCPRE/BCPRE_DONE" ]; do sleep 600; done; fi
grep -q "BCPRE_DONE ok" "$BCPRE/queue.log" || finish 1 "ERROR: §4.60 no terminó bien"
ANC_CTL=()
if [[ " liga entradas recompensa arquetipos " == *" $EXP "* ]]; then   # F, mezcla vigente, vista previa y BC que dejó la última corrida de F
  grep -q "FBC_DONE ok" "$LIGA_DESDE/queue.log" 2>/dev/null && [ -s "$LIGA_DESDE/f_next.env" ] \
    || finish 1 "ERROR: $LIGA_DESDE no terminó bien o no tiene f_next.env"
  # shellcheck disable=SC1091
  F_RW=''; F_CLS=''
  source "$LIGA_DESDE/f_next.env"; MOS_CTL=$MOS
  if grep -q "BCREF_DONE ok" "$BCREF/queue.log" 2>/dev/null; then BASE_ENV="$BCREF/base_v7.env"
  elif [ "$EXP" = recompensa ] || [ "$EXP" = arquetipos ]; then finish 1 "ERROR: §4.70 no terminó bien"; fi
  if [ "$EXP" = arquetipos ]; then
    grep -q "BCCLS_DONE ok" "$BCCLS/queue.log" 2>/dev/null || finish 1 "ERROR: la parte A de §4.72 no terminó bien"
    [ -z "$F_CLS" ] || finish 1 "ERROR: F ya se entrenó con copias por arquetipo"
    ls "$BCCLS"/clases/*/bc.pt > /dev/null 2>&1 || finish 1 "ERROR: ninguna copia por arquetipo pasó la parte A; no hay nada que probar"
  fi
  if [ -s "$FANCLA/f_bc.json" ] && [ "$(jget "$FANCLA/f_bc.json" adopta)" = True ]; then
    ANC_CTL=(--bc-anchor "$FANCLA/ancla.pt" --bc-anchor-coef "$(cat "$FANCLA/COEF")" --bc-anchor-end 0)
    [ -f "$FANCLA/ancla.pt" ] && [ -s "$FANCLA/COEF" ] || finish 1 "ERROR: falta el ancla adoptada en $FANCLA"
  fi
  if [ "$EXP" != liga ] && [ -s "$FLIGA/f_bc.json" ] && [ "$(jget "$FLIGA/f_bc.json" adopta)" = True ]; then
    MOS_CTL=liga   # f_next.env no hereda 'liga' como mezcla: se mira aquí si se adoptó
  fi
  for f in ${LIGA_CK_QD//,/ }; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
  log "$EXP: parte de $LIGA_DESDE; mezcla vigente $MOS_CTL; base $BASE_ENV; ancla en los dos brazos: ${ANC_CTL[*]:-no}"
fi
# shellcheck disable=SC1091
source "$BASE_ENV" || finish 1 "ERROR: falta $BASE_ENV"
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
  HUMAN_BC_PREVIEW_MODE="${MDBASE_BC_PREVIEW_MODE:-arq}" HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" HUMAN_BC_TR_SUPPORT="$TR_SUP"; }
htr_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_RIVAL" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_RIVAL_PREVIEW" HUMAN_BC_CLASS_DIR="$SIN_CLASES"; }
cls_env() { echo "$(k_env)" HUMAN_BC_CLASS_DIR="$BCCLS/clases"; }
SIN_CLASES="$OUT/sin_clases"; mkdir -p "$SIN_CLASES"    # carpeta vacía: BC global
h2h_env() { echo LIGA_CHECKPOINTS="$F_CK" LIGA_PREVIEW="$F_PV"; }   # liga: contra el F de partida, congelado

train_arm() {  # brazo semilla carpeta pasos [extra...]
  local arm=$1 seed=$2 dir=$3 steps=$4 t0=$SECONDS envs=() mos=$MOS_CTL anc=() tac=0 rc rw=() cls=${F_CLS:-}; shift 4
  [ -f "$dir/summary.json" ] && { log "$dir ya entrenado (reanudación)"; return 0; }
  [ -s "$dir/entrenado.json" ] || apartar "$dir"   # entrenado sin medir: train2 solo repite la medición final
  apartar "$dir.txt"                                # el registro del intento anterior se conserva
  [ "$arm" = bch ] && mos=humano
  [ "$arm" = anc ] && anc=(--bc-anchor "$ANCLA" --bc-anchor-coef "${COEF:-$(cat "$OUT/COEF")}" --bc-anchor-end 0)
  read -ra rw <<< "${F_RW:-}"    # recompensa adoptada en §4.71: la llevan los dos brazos
  [ "$arm" = g99 ] && rw=(--gamma 0.99)
  [ "$arm" = fin ] && rw=(--dense-until 0.5)
  [[ " liga entradas recompensa arquetipos " == *" $EXP "* ]] && anc=(${ANC_CTL[@]+"${ANC_CTL[@]}"})
  [ "$arm" = cls ] && cls="$BCCLS/clases"
  [ "$arm" = liga ] && mos=liga
  [ "$arm" = tac ] && tac=1
  read -ra envs <<< "$(k_env) RL_TR_CURRICULUM=0.6 RL_TR_CURRICULUM_FOES=human_bc HUMAN_BC_CLASS_DIR=${cls:-$SIN_CLASES}"
  [ "$mos" = liga ] && envs+=(LIGA_CHECKPOINTS="$LIGA_CK_QD" LIGA_PREVIEW="$F_PV" LIGA_CADA="${LIGA_CADA:-50000}")
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 "${envs[@]}" python -m showdown.rl.qd_ppo.train2 --seed "$seed" --device cuda \
    --start-ps --num-envs "$NENV" --envs-per-server 4 --base-port "$BASE_PORT" --init-checkpoint "$F_CK" \
    --preview-checkpoint "$F_PV" --require-preview --agent-team "$POOL5" --t-extra "$steps" --control --reset-optim \
    --obs-mega-live 1 --obs-tactic "$tac" --mosaic "$mos" ${anc[@]+"${anc[@]}"} ${rw[@]+"${rw[@]}"} --checkpoint-dir "$dir" "$@" > "$dir.txt" 2>&1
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
    [ "${SOLO_MD:-0}" = 1 ] || launch "$d/n2a_${arm}_$c" ppo "$ck" eval "$sb" htr_env mcts_h,human_bc --foe-class "$c" --paired --games "$G_RULE"
  done
  [ "${SOLO_MD:-0}" = 1 ] && return 0
  launch "$d/n2b_$arm" ppo "$ck" eval "$sb" '' "$NI" --games "$G_NB"
  if [[ " liga entradas recompensa arquetipos " == *" $EXP "* ]]; then launch "$d/h2h_$arm" ppo "$ck" eval "$sb" h2h_env liga_fija --games "$G_H2H"; fi
  for c in sin_plan terreno; do
    [[ " $CL_MD " == *" $c="* ]] || continue
    launch "$d/descmd_${arm}_$c" ppo "$ck" eval_md "$sb" htr_env mcts_h,human_bc --foe-class "${c/_/ }" --paired --games "$G_DESC"
  done
}
finish_eval() {
  local o miss s a
  for _ in 1 2 3; do   # una partida que no inicia en 90 s corta la prueba: hasta 3 intentos (§4.63, incidencia)
    EXPECT=()
    for s in "${EV_SEEDS[@]}"; do for a in ctl $ARM; do arm_eval "$a" "$s"; done; done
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
  for t in test_bc_pretrain test_bc_anchor test_obs_mega_live test_qd_md_line test_qd_ppo2 test_own_team_pool test_league test_obs_tactic test_reward_mix test_bc_class; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

# 1b. Ancla: el imitador humano tiene que leer la obs de F. Mismo conjunto de partidas que §4.60 con las opciones de F;
#     dos arranques (desde cero y desde F), gana el de menor NLL de validación.
if [ "$EXP" = ancla ]; then
  ANCLA="$OUT/ancla.pt"
  if [ ! -f "$ANCLA_DATA/DONE" ]; then
    [ -e "$ANCLA_DATA" ] && [ ! -f "$ANCLA_DATA/EN_CURSO" ] && finish 1 "ERROR: $ANCLA_DATA existe y no es de esta cola"
    apartar "$ANCLA_DATA"; mkdir -p "$ANCLA_DATA"; touch "$ANCLA_DATA/EN_CURSO"
    python -m showdown.human_bc.obs_flags --checkpoint "$F_CK" > "$OUT/obs_F.env" 2>> "$LOG" || finish 1 "ERROR: obs de F"
    ( set -a; source "$OUT/obs_F.env"; OMP_NUM_THREADS=1 python -m showdown.human_bc.build_dataset --out "$ANCLA_DATA" \
        --bots "$SNAP/bots.json" --procs "$PROCS" "$SNAP" ) > "$OUT/ancla_datos.log" 2>&1 || finish 1 "ERROR: conjunto del ancla (ver ancla_datos.log)"
    touch "$ANCLA_DATA/DONE"; cache_guard
  fi
  if [ ! -f "$ANCLA" ]; then
    for v in cero desdeF; do
      [ -f "$OUT/ancla_$v/bc_result.json" ] && continue
      apartar "$OUT/ancla_$v"
      ini=(--like "$F_CK"); [ "$v" = desdeF ] && ini=(--init "$F_CK" --lr 1e-4)
      CUDA_VISIBLE_DEVICES="$(pick_gpu)" HUMAN_BC_CLASS_BALANCE=por_reg python -m showdown.human_bc.train_bc --data "$ANCLA_DATA" \
        --out "$OUT/ancla_$v" --name "ancla_$v" "${ini[@]}" > "$OUT/ancla_$v.log" 2>&1 || finish 1 "ERROR: ancla_$v (ver el log)"
    done
    V=$(python -c "
import json
r = {v: json.load(open('$OUT/ancla_' + v + '/bc_result.json'))['val']['nll'] for v in ('cero', 'desdeF')}
print(min(r, key=r.get))") || finish 1 "ERROR: elección del ancla"
    cp "$OUT/ancla_$V/bc.pt" "$ANCLA"; log "ancla: $V"
  fi
fi

# 2. Humo en vivo de los 2 brazos.
if [ ! -f "$OUT/HUMO_OK" ]; then
  apartar "$OUT/humo"; mkdir -p "$OUT/humo/diag"
  for a in ctl $ARM; do
    COEF=0.05 LIGA_CADA=1024
    NENV=4 train_arm "$a" 0 "$OUT/humo/$a" 4096 --calibrate-games 8 --paired-games 4 --g-min 1 --reeval-top 2 --reeval-games 8 \
      --reeval-class-games 4 || finish 1 "ERROR: humo $a (ver humo/$a.txt)"
    unset COEF LIGA_CADA
    want=$MOS_CTL; [ "$a" = bch ] && want=humano
    [ "$a" = liga ] && want=liga
    if [ "$want" = liga ]; then
      python - "$OUT/humo/$a/summary.json" <<'PY' >> "$LOG" 2>&1 || finish 1 "ERROR: humo de la mezcla con autojuego"
import json, sys
s = json.load(open(sys.argv[1]))
assert s['liga']['fotos'] >= 3, s['liga']
assert {'liga_pasado', 'liga_fija', 'human_bc'} <= set(s['rivales']), s['rivales']
print('humo liga:', s['liga'], s['rivales'])
PY
    fi
    if [[ " liga entradas recompensa arquetipos " == *" $EXP "* ]]; then
      diag_port "${PORTS[0]}" "$OUT/humo/diag/h2h_$a" ppo "$OUT/humo/$a/final.pt" eval 99000 h2h_env liga_fija --games 4
      [ -s "$OUT/humo/diag/h2h_$a.json" ] || finish 1 "ERROR: humo contra el F de partida"
    fi
    if [ "$a" = anc ]; then grep -q "'ancla_kl'\|ancla_kl" "$OUT/humo/$a/summary.json" || finish 1 "ERROR: humo sin KL del ancla"; fi
    [ "$(jget "$OUT/humo/$a/summary.json" mosaic)" = "$want" ] || finish 1 "ERROR: humo $a sin el mosaico $want"
    [ "$(jget "$OUT/humo/$a/summary.json" obs_mega_live)" = True ] || finish 1 "ERROR: humo $a sin obs_mega_live"
    if [ "$EXP" = recompensa ]; then
      [ "$(jget "$OUT/humo/$a/summary.json" gamma) $(jget "$OUT/humo/$a/summary.json" dense_until)" = \
        "$([ "$a" = g99 ] && echo 0.99 || echo 0.95) $([ "$a" = fin ] && echo 0.5 || echo 0.0)" ] || finish 1 "ERROR: humo $a con otra recompensa"
    else
    [ "$(jget "$OUT/humo/$a/summary.json" obs_tactic)" = "$([ "$a" = tac ] && echo True || echo False)" ] \
      || finish 1 "ERROR: humo $a con obs_tactic equivocado"
    fi
    if [ "$a" = cls ]; then   # la copia tiene que jugar de verdad, no solo cargarse
      c=$(basename "$(dirname "$(ls "$BCCLS"/clases/*/bc.pt | head -1)")"); case "$c" in sin_plan) k='sin plan';; *) k=$c;; esac
      diag_port "${PORTS[0]}" "$OUT/humo/diag/copia" ppo "$OUT/humo/$a/final.pt" eval_md 99000 cls_env human_bc --foe-class "$k" --paired --games 4
      python -m showdown.human_bc.bc_class_report uso "$OUT/humo/diag/copia.json" "$c" >> "$LOG" 2>&1 || finish 1 "ERROR: humo sin la copia de $c"
    fi
    diag_port "${PORTS[0]}" "$OUT/humo/diag/$a" ppo "$OUT/humo/$a/final.pt" eval_md 99000 htr_env human_bc,mcts_h \
      --foe-class trick_room --paired --games 4
    [ -s "$OUT/humo/diag/$a.json" ] || finish 1 "ERROR: humo de la evaluación de $a"
  done
  touch "$OUT/HUMO_OK"; log "humo ok"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 2b. Ancla: peso elegido con un piloto corto por peso, por el puntaje de validación que calcula el entrenador (nunca eval).
if [ "$EXP" = ancla ] && [ ! -s "$OUT/COEF" ]; then
  for c in "${COEFS[@]}"; do
    COEF=$c; train_arm anc 9 "$OUT/piloto_$c" "$T_PILOT" || finish 1 "ERROR: piloto $c"
  done
  unset COEF
  python -c "
import json, sys
r = {c: json.load(open(f'$OUT/piloto_{c}/summary.json'))['reeval'][0]['score'] for c in sys.argv[1:]}
print(max(r, key=r.get)); print(r, file=sys.stderr)" "${COEFS[@]}" > "$OUT/COEF" 2>> "$LOG" || finish 1 "ERROR: elección del peso"
  log "peso del ancla: $(cat "$OUT/COEF")"
fi

# 3. Entrenamientos en serie, alternando brazos. En la cadena (f_tras.sh), un control idéntico al de la corrida anterior se copia.
printf '%s\n' "F=$F_CK" "mezcla=$MOS_CTL" "ancla=${ANC_CTL[*]:-}" "recompensa=${F_RW:-}" "clases=${F_CLS:-}" "bc=$MDBASE_BC" "vista=$MDBASE_BC_PREVIEW" \
  "pool=$PS_POOL_V3_DIR" "f_pv=$F_PV" "pasos=$T_EXTRA" "entornos=$NENV" "liga=$LIGA_CK_QD" "codigo=$(git rev-parse HEAD)" > "$OUT/receta_ctl.txt"
[ -n "${CTL_DE:-}" ] && reusar_controles "$CTL_DE"
clean_ps; cache_guard   # restos de un intento anterior de esta cola (sus puertos y su caché)
# shellcheck disable=SC1091
source "$REPO/scripts/server/f_parada.sh"

# 4. Evaluación pareada y 5. informe. Con PARADA=1, revisión tras 2 semillas (§4.74).
entrena_y_evalua
python -m showdown.rl.f_bc_report "$OUT" "${ARM_TODOS// /,}" "${ARM// /,}" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: el informe falla (ver report.log)"
# F para lo que siga: si se adopta, la semilla del brazo con mejor puntaje de validación; si no, F' sin cambios.
python -m showdown.rl.f_bc_report next "$OUT" "${ARM_TODOS// /,}" "$F_CK" "$MOS_CTL" > "$OUT/f_next.env" 2>> "$LOG" || finish 1 "ERROR: f_next.env"
printf 'F_PV=%s\nBASE_ENV=%s\n' "$F_PV" "$BASE_ENV" >> "$OUT/f_next.env"
grep -q '^F_RW=' "$OUT/f_next.env" || printf "F_RW='%s'\n" "${F_RW:-}" >> "$OUT/f_next.env"
[ "$EXP" = arquetipos ] && [ "$(jget "$OUT/f_bc.json" adopta)" = True ] && F_CLS="$BCCLS/clases"
printf "F_CLS='%s'\n" "${F_CLS:-}" >> "$OUT/f_next.env"
log "R-FB1 $(jget "$OUT/f_bc.json" R-FB1), R-FB2 $(jget "$OUT/f_bc.json" R-FB2), adopta $(jget "$OUT/f_bc.json" adopta)"
[ "$EXP" = ancla ] || CACHE_GB=1 cache_guard   # la caché propia ya no sirve: no se acumula entre corridas
finish 0 ok
