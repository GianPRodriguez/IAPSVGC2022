#!/bin/bash
# LÍNEA REG M-D (protocolo §4.46; docs/human_bc_spec.md 0.43; decisiones del usuario del 06-12-2026). Solo PPO.
# Corre desde la carpeta M-D del servidor (~/iapsvgc_scratch/md/IAPSVGC2022: Showdown 7aa073fb2 y damage-calc 70dfff3
# en la carpeta padre), con pool v2, dex M-D y vocabulario M-D.
#   0. espera a que termine BC13 (de a un método en el servidor) y aplica las reglas condicionales de §4.46 con los
#      informes de BC12 (y BC11, solo informativo) → decision.json
#   1. pruebas
#   2. conjunto M-D (conversor con CHAMPIONS_DEX=md, mismas banderas que human_bc_dataset_plan) y unión con el M-C
#   3. BC M-D: m1 (--plan-obs), m2 (+ --rating-cond), m3 (m2 afinado en clima + trick room); cuota M-D 25 %, rating M-D
#      en escala M-C por percentil; vista previa del BC (desde v2.1b, pesos ensanchados al vocabulario M-D)
#   4. vista previa pvMD (desde v2.1b ensanchada, piloto BC6TR s0, currículo de TR según §4.46), se usa final.pt
#   5. humo (vista previa 1 actualización, 3k pasos con el compañero M-D, 8 partidas estrictas contra el rival M-D)
#   6. 12 entrenamientos (C5MD y BCMD × semillas 0, 1, 2, 10, 11, 12), de uno en uno
#   7. evaluación con las mismas partidas (semilla 29000 + 1000·índice): C5MD, BCMD y BC6TRmc (BC6TR de M-C sin
#      reentrenar, vista previa v2.1b): N2a 3 clases × 120, N2b 200, N2md 120 (solo rivales M-D), N2c 20 series por clase
#   8. informe md_report
# Reanudable (salta .pt y json existentes). Marca MD_DONE.
#   (setsid nohup bash scripts/server/md_line_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/md1}
REPLAYS=${REPLAYS:-$HOME/iapsvgc_data/human_replays}
DATA_MC=${DATA_MC:-$HOME/iapsvgc_data/human_bc_dataset_plan}
DATA_MD=${DATA_MD:-$HOME/iapsvgc_data/human_bc_dataset_plan_md}
DATA=${DATA:-$HOME/iapsvgc_data/human_bc_dataset_mcmd}
BC10=${BC10:-$HOME/iapsvgc_runs/bc10}
BC11=${BC11:-$HOME/iapsvgc_runs/bc11}
BC12=${BC12:-$HOME/iapsvgc_runs/bc12}
WAIT_MARK=${WAIT_MARK:-$HOME/iapsvgc_runs/bc13/BC13_DONE}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
V4="$MEM/ppo_M_s0/final.pt"
TR_P=${TR_P:-0.6}
PV_UPDATES=${PV_UPDATES:-100}
PROCS=${PROCS:-24}
JOBS=${JOBS:-6}
N2A_GAMES=${N2A_GAMES:-120}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
PHASES_C5=random:100000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
PHASES_BC=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC=human_bc:0.892
FOES_PV=greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian
SEEDS="0 1 2 10 11 12"
BCD="$OUT/bc"
mkdir -p "$OUT/diag" "$OUT/replays" "$BCD"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
unset PS_RL_STRICT RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER \
  PS_JOINT_ARCHETYPE PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE \
  PS_TEAM_SPLIT RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND \
  RL_PREVIEW_SEARCH L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS RL_REWARD_HP_SELF L4_VERSION L4_V3_READS RL_OBS_PLAN \
  HUMAN_BC_HUMAN_TEAMS HUMAN_BC_TEMPERATURE HUMAN_BC_PREVIEW_MODE HUMAN_BC_PLAN HUMAN_BC_TOP_P HUMAN_BC_HABIT_BAND \
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA HUMAN_BC_PREVIEW MCTS_ARCH MCTS_SERIES MCTS_NASH_SIMS HUMAN_BC_TR_SUPPORT \
  RL_OBS_FIELD_TURNS RL_OBS_FOE_PLAN RL_TR_CURRICULUM RL_TR_CURRICULUM_FOES PREVIEW_PILOT_CHECKPOINT PREVIEW_FOE_PILOT \
  PREVIEW_FOE_ARQ4_WEIGHTS PREVIEW_TR_CURRICULUM PREVIEW_EXCLUDE L2_ARMS POKEMON_SHOWDOWN_ROOT
# Reg M-D (decisiones del usuario del 06-12-2026): pool v2, rival M-D al 30 % en entrenamiento, cuota M-D 25 % en el BC,
# rating M-D por percentil. Calculadora propia (puerto y caché aparte: el daño M-D difiere del M-C).
export PS_TEAM_POOL=v2 CHAMPIONS_DEX=md PREVIEW_VOCAB=md PS_TEAM_MD_PROB=0.3 HUMAN_BC_MD_SHARE=0.25 \
  HUMAN_BC_MD_RATING=percentil INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd \
  POKEMON_MODE=gen9championsvgc2026regmdbo3 DAMAGE_CALC_PORT=8799 DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/MD_DONE"; log "MD_DONE $2"; exit "$1"; }
clean_ps() { pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}
pick_gpu() {  # con NVML roto (desajuste del controlador), nvidia-smi escribe el error en stdout: solo índices numéricos
  local g; g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | grep -E '^ *[0-9]+, *[0-9]+ *$'     | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  [[ "$g" =~ ^[0-9]+$ ]] || g=0
  echo "$g"
}

# 0. Espera y reglas condicionales.
log "línea M-D en $(git rev-parse --short HEAD) ($REPO); JOBS=$JOBS N2A_GAMES=$N2A_GAMES TR_P=$TR_P PV_UPDATES=$PV_UPDATES"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca la línea M-D"
if [ ! -s "$OUT/decision.json" ]; then
  python -m showdown.human_bc.md_report --decide "$BC12/bc12.json" "$BC11/bc11.json" > "$OUT/decision.json" 2>> "$LOG" \
    || finish 1 "ERROR: reglas condicionales"
fi
log "decisión §4.46: $(cat "$OUT/decision.json")"
read -r TR_SUP PV_CUR < <(python -c "import json; d=json.load(open('$OUT/decision.json')); print(d['tr_support'], d['preview_tr_curriculum'])")
grep -q '"bc12": "sin informe"' "$OUT/decision.json" && log "DESVÍO DECLARADO: sin bc12.json, se usan BC6TR y currículo 0"
bc6tr() { echo "$BC10/ppo_BC6TR_s$1/final.pt"; }
for f in "$PV" "$V4" "$DATA_MC/DONE" "$REPLAYS/md_bo3/replays.jsonl.gz" "$REPLAYS/audit_md/bots.json"; do
  [ -e "$f" ] || finish 1 "ERROR: falta $f"
done
for k in $SEEDS; do
  [ -f "$MEM/ppo_M_s$((k % 10))/final.pt" ] || finish 1 "ERROR: falta PPO v4 s$((k % 10))"
  [ -f "$(bc6tr "$k")" ] || finish 1 "ERROR: falta $(bc6tr "$k")"
done
cache_guard

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_md_dataset.py tests/test_pool_v2.py \
  tests/test_regulation_md.py tests/test_regmd_dex.py tests/test_preview_vocab_adapter.py tests/test_human_bc_train.py \
  tests/test_human_bc_hybrid.py tests/test_preview_tr_curriculum.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

# 2. Conjunto M-D y unión.
export RL_OBS_SERIES_MEMORY=1 RL_OBS_ABILITIES=1
if [ ! -f "$DATA_MD/DONE" ]; then
  t0=$SECONDS
  rm -rf "$DATA_MD"
  RL_OBS_PLAN=1 OMP_NUM_THREADS=1 python -m showdown.human_bc.build_dataset --out "$DATA_MD" \
    --bots "$REPLAYS/audit_md/bots.json" --procs "$PROCS" "$REPLAYS/md_bo3" "$REPLAYS/md_bo1" > "$OUT/dataset_md.log" 2>&1
  rc=$?; log "conjunto M-D rc=$rc $(( (SECONDS - t0) / 60 )) min; $(grep -o 'muestras: [0-9]*' "$DATA_MD/convert_report.md" 2>/dev/null)"
  [ $rc = 0 ] || finish 1 "ERROR: conjunto M-D (ver dataset_md.log)"
  touch "$DATA_MD/DONE"
fi
if [ ! -f "$DATA/DONE" ]; then
  python -m showdown.human_bc.merge_datasets --out "$DATA" "$DATA_MC" "$DATA_MD" > "$OUT/merge.log" 2>&1 \
    || finish 1 "ERROR: unión (ver merge.log)"
  touch "$DATA/DONE"; log "unión M-C + M-D: $(grep -o '"fragmentos": [0-9]*' "$DATA/merge_info.json" | tail -1)"
fi

# 3. BC M-D (GPU con más memoria libre; el servidor es compartido).
export CUDA_VISIBLE_DEVICES="$(pick_gpu)"
train_bc() {  # nombre, flags...
  local name="$1"; shift
  if [ -f "$BCD/$name/bc_result.json" ]; then log "$name ya entrenado (reanudación)"; return 0; fi
  rm -f "$BCD/$name/progress.jsonl"
  local t0=$SECONDS
  OMP_NUM_THREADS=4 python -m showdown.human_bc.train_bc --data "$DATA" --out "$BCD/$name" --name "$name" \
    --compare "$V4" "$@" > "$BCD/$name.log" 2>&1
  local rc=$?
  log "$name rc=$rc $(( (SECONDS - t0) / 60 )) min $(python -c "import json; r=json.load(open('$BCD/$name/bc_result.json')); print('NLL prueba %.3f top-1 %.1f %%' % (r['test']['nll'], 100*r['test']['top1']))" 2>/dev/null)"
  return $rc
}
train_bc m1 --plan-obs || finish 1 "ERROR: BC m1"
train_bc m2 --plan-obs --rating-cond || finish 1 "ERROR: BC m2"
train_bc m3 --init "$BCD/m2/bc.pt" --only-class clima,trick_room --lr 1e-4 --epochs 20 --patience 3 || finish 1 "ERROR: BC m3"
if [ ! -f "$BCD/preview/preview_bc_result.json" ]; then
  t0=$SECONDS
  OMP_NUM_THREADS=4 python -m showdown.human_bc.preview_bc --data "$DATA" --out "$BCD/preview" --name v21b_md \
    --init "$PV" --compare "$PV" > "$BCD/preview.log" 2>&1
  log "vista previa del BC rc=$? $(( (SECONDS - t0) / 60 )) min"
fi
unset CUDA_VISIBLE_DEVICES RL_OBS_SERIES_MEMORY RL_OBS_ABILITIES
M1="$BCD/m1/bc.pt"; M3="$BCD/m3/bc.pt"; BCPV="$BCD/preview/preview_bc.pt"
for f in "$M1" "$M3" "$BCPV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
# Compañero de entrenamiento (como k_tr_arq, con el BC M-D) y rival de evaluación (como htr_arq: τ = 0; m1 = modelo sin
# rating ni afinado, en el papel de M0).
k_md_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV" HUMAN_BC_TR_SUPPORT="$TR_SUP"; }
htr_md_env() { echo HUMAN_BC_CHECKPOINT="$M1" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }

# 4. Vista previa pvMD.
PVMD="$OUT/preview_pvMD/final.pt"
if [ ! -f "$PVMD" ]; then
  t0=$SECONDS
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_TR_CURRICULUM="$PV_CUR" PREVIEW_PILOT_CHECKPOINT="$(bc6tr 0)" \
    PREVIEW_FOE_PILOT=$FOES_PV DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 \
    --device cuda --backend live --num-workers 28 --envs-per-server 4 --start-ps --pilot ppo --updates "$PV_UPDATES" \
    --eval-every 20 --eval-periodic-episodes 256 --eval-baseline pilot --canonical --own-team $TEAM --ent-coef 0.005 \
    --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$OUT/preview_pvMD" > "$OUT/preview_pvMD.txt" 2>&1
  log "preview_pvMD rc=$? $(( (SECONDS - t0) / 60 )) min (currículo TR $PV_CUR)"
  clean_ps; cache_guard
fi
[ -f "$PVMD" ] || finish 1 "ERROR: preview_pvMD sin final.pt"

# 5. Humo.
if [ ! -f "$OUT/humo/OK" ]; then
  rm -rf "$OUT/humo"
  env PS_RL_STRICT=1 RL_TR_CURRICULUM=1 RL_TR_CURRICULUM_FOES=human_bc $(k_md_env) python -m showdown.rl.ppo.train \
    --seed 0 --device cuda --start-ps --expand-omega --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 \
    --phases human_bc:3000 --opponent-weights "$W_BC" --eval-every 1000000 --eval-games 1 --suite-games 0 \
    --agent-team $TEAM --preview-checkpoint "$PVMD" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 \
    --series-memory 1 --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MEM/ppo_M_s0/final.pt" \
    --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; clean_ps; log "humo entrenamiento rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo/final.pt" ] || finish 1 "ERROR: humo (ver humo.txt)"
  env PS_TEAM_SPLIT=eval PS_RL_STRICT=1 OMP_NUM_THREADS=2 $(htr_md_env) python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$OUT/humo/final.pt" --port 8770 --agent-team $TEAM --preview-checkpoint "$PVMD" --context --mask-protect 1 \
    --foes human_bc,mcts_h --foe-regulation md --games 4 --seed 99000 --out "$OUT/humo/diag.json" > "$OUT/humo_diag.txt" 2>&1
  rc=$?; kill_port 8770
  log "humo diag rc=$rc"
  [ $rc = 0 ] && [ -s "$OUT/humo/diag.json" ] || finish 1 "ERROR: humo diag (ver humo_diag.txt)"
  touch "$OUT/humo/OK"
fi

# 6. Entrenamientos, de uno en uno (C5MD y BCMD alternados por semilla).
train() {  # brazo semilla
  local arm=$1 k=$2 dir="$OUT/ppo_$1_s$2"
  if [ -f "$dir/final.pt" ]; then log "ppo_${arm}_s$k ya entrenado (reanudación)"; return; fi
  local envs=() extra=()
  if [ "$arm" = BCMD ]; then
    read -ra envs <<< "$(k_md_env) RL_TR_CURRICULUM=$TR_P RL_TR_CURRICULUM_FOES=human_bc"
    extra=(--phases "$PHASES_BC" --opponent-weights "$W_BC" --obs-field-turns 1 --obs-foe-plan 0)
  else
    extra=(--phases "$PHASES_C5")
  fi
  local t0=$SECONDS
  env PS_RL_STRICT=1 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ppo.train --seed "$k" --device cuda --start-ps \
    --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 "${extra[@]}" \
    --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PVMD" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 \
    --init-from "$MEM/ppo_M_s$((k % 10))/final.pt" --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "ppo_${arm}_s$k rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for k in $SEEDS; do train C5MD "$k"; train BCMD "$k"; done
log "entrenamientos terminados"
for k in $SEEDS; do for arm in C5MD BCMD; do
  [ -f "$OUT/ppo_${arm}_s$k/final.pt" ] || finish 1 "ERROR: ppo_${arm}_s$k sin final.pt"
done; done

# 7. Evaluación (puertos 8770–8775), mismas partidas para todos los brazos.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8770 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
idx() { case $1 in 0) echo 0;; 1) echo 1;; 2) echo 2;; 10) echo 3;; 11) echo 4;; 12) echo 5;; esac; }
ckpt() { case $1 in BC6TRmc) bc6tr "$2" ;; *) echo "$OUT/ppo_$1_s$2/final.pt" ;; esac; }
pview() { case $1 in BC6TRmc) echo "$PV" ;; *) echo "$PVMD" ;; esac; }
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays desplazamiento [args...]
  local port=$1 name=$2 arm=$3 k=$4 bccfg=$5 foes=$6 rep=$7 off=$8; shift 8
  local out="$OUT/diag/$name" ck pv
  ck=$(ckpt "$arm" "$k"); pv=$(pview "$arm")
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$pv" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((29000 + off + 1000 * $(idx "$k"))) --out "$out.json" > "$out.txt" 2>&1
  log "$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
ARMS="C5MD BCMD BC6TRmc"
for k in $SEEDS; do
  for c in trick_room clima tailwind; do
    for arm in $ARMS; do
      launch "n2a_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_md_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${k}_$c.jsonl" 0 --foe-class "$c" --paired --games "$N2A_GAMES"
    done
  done
  for arm in $ARMS; do
    launch "n2md_ppo_${arm}_s${k}_md" "$arm" "$k" htr_md_env mcts_h,human_bc '' 500 --foe-regulation md --paired \
      --games "$N2A_GAMES"
    launch "n2b_ppo_${arm}_s$k" "$arm" "$k" '' "$NI" '' 0 --games 200
  done
done
for k in $SEEDS; do for c in trick_room clima tailwind; do for arm in $ARMS; do
  launch "n2c_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_md_env mcts_h,human_bc '' 0 --foe-class "$c" --series --games 20
done; done; done
wait
log "evaluación terminada"; cache_guard

# 8. Informe.
python -m showdown.human_bc.md_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'R-MD1: [a-z ]*cumple' "$OUT/md.md" | head -1)"
finish 0 ok
