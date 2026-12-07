#!/bin/bash
# LÍNEA REG M-D, VERSIÓN 2 (protocolo §4.47; pedido del usuario del 06-12-2026 tras §5.43). Solo PPO.
# BCMDW = receta BCMD de la línea M-D (§4.46, con la configuración de md1/decision.json) + regla de plan de tailwind
# (HUMAN_BC_PLAN=trtw) en el compañero BC. Una sola diferencia con BCMD. Mismo BC M-D, misma vista previa pvMD, mismos
# arranques (ppo_M_s{k mod 10}).
#   0. espera MD_DONE de la línea M-D (md1) y comprueba sus artefactos (BC M-D, vista previa del BC, pvMD, C5MD, BCMD)
#   1. pruebas y humo (3k pasos con el compañero trtw; 4 partidas contra htw_md con decisiones forzadas)
#   2. 6 entrenamientos BCMDW (semillas 0, 1, 2, 10, 11, 12), de uno en uno
#   3. evaluación de C5MD, BCMD y BCMDW con partidas nuevas (semilla 35000 + 1000·índice; N2tw +500, N2md +700):
#      N2a 3 clases × 120, N2tw (tailwind contra htw_md) 120, N2md 120, N2b 200, N2c 20 series por clase
#   4. informe md2_report
# Corre desde una carpeta de trabajo dentro de ~/iapsvgc_scratch/md/ (motor M-D en la carpeta padre). Reanudable. Marca
# MD2_DONE. Lanzar junto con su vigía de caché (regla de los 250 GB):
#   (setsid nohup bash scripts/server/md2_line_queue.sh </dev/null >/dev/null 2>&1 &)
#   (WT=$PWD QUEUE=scripts/server/md2_line_queue.sh OUT=~/iapsvgc_runs/md2 MARK=~/iapsvgc_runs/md2/MD2_DONE \
#     setsid nohup bash ~/iapsvgc_scratch/cache_watchdog.sh </dev/null >/dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/md2}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
WAIT_MARK=${WAIT_MARK:-$MD1/MD_DONE}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
TR_P=${TR_P:-0.6}
JOBS=${JOBS:-6}
N2A_GAMES=${N2A_GAMES:-120}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
PHASES_BC=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC=human_bc:0.892
SEEDS="0 1 2 10 11 12"
mkdir -p "$OUT/diag" "$OUT/replays"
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
# Mismo entorno M-D que md1 (§4.46); caché de calculadora propia.
export PS_TEAM_POOL=v2 CHAMPIONS_DEX=md PREVIEW_VOCAB=md PS_TEAM_MD_PROB=0.3 HUMAN_BC_MD_SHARE=0.25 \
  HUMAN_BC_MD_RATING=percentil INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd \
  POKEMON_MODE=gen9championsvgc2026regmdbo3 DAMAGE_CALC_PORT=8799 DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/MD2_DONE"; log "MD2_DONE $2"; exit "$1"; }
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

# 0. Espera a la línea M-D y comprueba sus artefactos.
log "línea M-D v2 en $(git rev-parse --short HEAD) ($REPO); JOBS=$JOBS N2A_GAMES=$N2A_GAMES TR_P=$TR_P"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca la versión 2"
grep -q "MD_DONE ok" "$MD1/queue.log" || finish 1 "ERROR: la línea M-D (md1) no terminó bien"
[ -s "$MD1/decision.json" ] || finish 1 "ERROR: falta $MD1/decision.json"
read -r TR_SUP < <(python -c "import json; print(json.load(open('$MD1/decision.json'))['tr_support'])")
M1="$MD1/bc/m1/bc.pt"; M3="$MD1/bc/m3/bc.pt"; BCPV="$MD1/bc/preview/preview_bc.pt"; PVMD="$MD1/preview_pvMD/final.pt"
for f in "$M1" "$M3" "$BCPV" "$PVMD"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for k in $SEEDS; do
  [ -f "$MEM/ppo_M_s$((k % 10))/final.pt" ] || finish 1 "ERROR: falta PPO v4 s$((k % 10))"
  for arm in C5MD BCMD; do [ -f "$MD1/ppo_${arm}_s$k/final.pt" ] || finish 1 "ERROR: falta $arm s$k de md1"; done
done
log "configuración heredada de md1: $(cat "$MD1/decision.json")"
# Compañero BCMDW = compañero BCMD (md1) con trtw. Rivales de evaluación: htr_md (como md1) y htw_md (htr_md con trtw).
k_mdw_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=trtw \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV" HUMAN_BC_TR_SUPPORT="$TR_SUP"; }
htr_md_env() { echo HUMAN_BC_CHECKPOINT="$M1" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htw_md_env() { echo HUMAN_BC_CHECKPOINT="$M1" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=trtw \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
cache_guard

# 1. Pruebas y humo.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_md2_report.py tests/test_md_dataset.py \
  tests/test_bc11.py tests/test_human_bc_hybrid.py tests/test_pool_v2.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
if [ ! -f "$OUT/humo/OK" ]; then
  rm -rf "$OUT/humo"
  env PS_RL_STRICT=1 RL_TR_CURRICULUM=1 RL_TR_CURRICULUM_FOES=human_bc $(k_mdw_env) python -m showdown.rl.ppo.train \
    --seed 0 --device cuda --start-ps --expand-omega --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 \
    --phases human_bc:3000 --opponent-weights "$W_BC" --eval-every 1000000 --eval-games 1 --suite-games 0 \
    --agent-team $TEAM --preview-checkpoint "$PVMD" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 \
    --series-memory 1 --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MEM/ppo_M_s0/final.pt" \
    --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; clean_ps; log "humo entrenamiento rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo/final.pt" ] || finish 1 "ERROR: humo (ver humo.txt)"
  env PS_TEAM_SPLIT=eval PS_RL_STRICT=1 OMP_NUM_THREADS=2 $(htw_md_env) python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$OUT/humo/final.pt" --port 8780 --agent-team $TEAM --preview-checkpoint "$PVMD" --context --mask-protect 1 \
    --foes human_bc --foe-class tailwind --games 4 --seed 99000 --out "$OUT/humo/diag_htw.json" > "$OUT/humo_diag.txt" 2>&1
  rc=$?; kill_port 8780
  log "humo diag rc=$rc $(grep -o '"forzado": [0-9]*' "$OUT/humo/diag_htw.json" 2>/dev/null)"
  [ $rc = 0 ] && grep -q '"forzado": [1-9]' "$OUT/humo/diag_htw.json" || finish 1 "ERROR: humo diag sin decisiones forzadas"
  touch "$OUT/humo/OK"
fi

# 2. Entrenamientos BCMDW, de uno en uno (receta BCMD de md1 con el compañero trtw).
train() {  # semilla
  local k=$1 dir="$OUT/ppo_BCMDW_s$1"
  if [ -f "$dir/final.pt" ]; then log "ppo_BCMDW_s$k ya entrenado (reanudación)"; return; fi
  local envs=(); read -ra envs <<< "$(k_mdw_env) RL_TR_CURRICULUM=$TR_P RL_TR_CURRICULUM_FOES=human_bc"
  local t0=$SECONDS
  env PS_RL_STRICT=1 "${envs[@]}" python -m showdown.rl.ppo.train --seed "$k" --device cuda --start-ps --expand-omega \
    --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$PHASES_BC" \
    --opponent-weights "$W_BC" --obs-field-turns 1 --obs-foe-plan 0 --eval-every 250000 --eval-games 50 \
    --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PVMD" --obs-abilities 1 --series-bo3 1 \
    --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 --init-from "$MEM/ppo_M_s$((k % 10))/final.pt" \
    --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "ppo_BCMDW_s$k rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for k in $SEEDS; do train "$k"; done
log "entrenamientos terminados"
for k in $SEEDS; do [ -f "$OUT/ppo_BCMDW_s$k/final.pt" ] || finish 1 "ERROR: ppo_BCMDW_s$k sin final.pt"; done

# 3. Evaluación (puertos 8780–8785), mismas partidas para los tres brazos.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8780 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
idx() { case $1 in 0) echo 0;; 1) echo 1;; 2) echo 2;; 10) echo 3;; 11) echo 4;; 12) echo 5;; esac; }
ckpt() { case $1 in BCMDW) echo "$OUT/ppo_BCMDW_s$2/final.pt" ;; *) echo "$MD1/ppo_$1_s$2/final.pt" ;; esac; }
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays [args...]
  local port=$1 name=$2 arm=$3 k=$4 bccfg=$5 foes=$6 rep=$7; shift 7
  local out="$OUT/diag/$name" off=0
  case $name in n2tw_*) off=500 ;; n2md_*) off=700 ;; esac  # partidas distintas de las de N2a (g < 120)
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$(ckpt "$arm" "$k")" --port "$port" --agent-team $TEAM --preview-checkpoint "$PVMD" --context \
    --mask-protect 1 --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((35000 + 1000 * $(idx "$k") + off)) \
    --out "$out.json" > "$out.txt" 2>&1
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
ARMS="C5MD BCMD BCMDW"
for k in $SEEDS; do
  for c in trick_room clima tailwind; do
    for arm in $ARMS; do
      launch "n2a_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_md_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${k}_$c.jsonl" --foe-class "$c" --paired --games "$N2A_GAMES"
    done
  done
  for arm in $ARMS; do
    launch "n2tw_ppo_${arm}_s${k}_tailwind" "$arm" "$k" htw_md_env human_bc \
      "$OUT/replays/replays_tw_ppo_${arm}_s${k}_tailwind.jsonl" --foe-class tailwind --paired --games "$N2A_GAMES"
    launch "n2md_ppo_${arm}_s${k}_md" "$arm" "$k" htr_md_env mcts_h,human_bc '' --foe-regulation md --paired \
      --games "$N2A_GAMES"
    launch "n2b_ppo_${arm}_s$k" "$arm" "$k" '' "$NI" '' --games 200
  done
done
for k in $SEEDS; do for c in trick_room clima tailwind; do for arm in $ARMS; do
  launch "n2c_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_md_env mcts_h,human_bc '' --foe-class "$c" --series --games 20
done; done; done
wait
log "evaluación terminada"; cache_guard

# 4. Informe.
python -m showdown.human_bc.md2_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'BCMDW mejora (R-MW1 y R-MW2): [a-zí]*' "$OUT/md2.md")"
finish 0 ok
