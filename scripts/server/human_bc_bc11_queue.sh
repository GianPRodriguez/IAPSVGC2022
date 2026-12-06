#!/bin/bash
# BC11 (protocolo §4.43: regla de plan de tailwind en el compañero BC; pre-registro del 05-12-2026). Solo PPO.
#   0. espera a que termine BC10 (servidor de a un método)
#   1. pruebas y humo (entrenamiento corto con k_tw_arq; diag corto contra htw_arq con decisiones forzadas)
#   2. 6 entrenamientos BC6TW = receta BC6T con el compañero k_tw_arq (k_tr_arq con HUMAN_BC_PLAN=trtw: fuerza Trick
#      Room o Tailwind si es el plan del equipo), semillas 0, 1, 2, 10, 11, 12 (arranque ppo_M_s{k mod 10})
#   3. evaluación de C5, BC6T y BC6TW (18 checkpoints) con partidas nuevas (semilla 11000 + 1000·índice): N2a 120 partidas
#      por celda (con log), N2tw (tailwind contra htw_arq, 120 partidas, con log), N2b 200, N2c 20 series por clase
#   4. informe bc11_report
# Reanudable (salta final.pt y json existentes). Marca BC11_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc11_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc11}
BC7=${BC7:-$HOME/iapsvgc_runs/bc7}
BC9=${BC9:-$HOME/iapsvgc_runs/bc9}
BC10=${BC10:-$HOME/iapsvgc_runs/bc10}
WAIT_MARK=${WAIT_MARK:-$BC10/BC10_DONE}  # 06-12: espera a la repetición de la evaluación de BC9
L2=${L2:-$HOME/iapsvgc_runs/bc_nivel2}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
N2A_GAMES=${N2A_GAMES:-120}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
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
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA HUMAN_BC_PREVIEW MCTS_ARCH MCTS_SERIES MCTS_NASH_SIMS \
  RL_OBS_FIELD_TURNS RL_OBS_FOE_PLAN RL_TR_CURRICULUM RL_TR_CURRICULUM_FOES PREVIEW_PILOT_CHECKPOINT PREVIEW_FOE_PILOT PREVIEW_FOE_ARQ4_WEIGHTS L2_ARMS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BC11_DONE"; log "BC11_DONE $2"; exit "$1"; }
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
k_tr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
k_tw_arq_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=trtw \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htw_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=trtw \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }

# 0. Espera a BC10.
log "BC11 en $(git rev-parse --short HEAD); JOBS=$JOBS; N2A_GAMES=$N2A_GAMES"
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca BC11"
for f in "$M3" "$M0" "$BCPV" "$PV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
bc6t() { if [ "$1" -ge 10 ]; then echo "$BC9/ppo_BC6T_s$1/final.pt"; else echo "$BC7/ppo_BC6T_s$1/final.pt"; fi; }
c5() { if [ "$1" -ge 10 ]; then echo "$BC9/ppo_C5_s$1/final.pt"; else echo "$L2/ppo_C5_s$1/final.pt"; fi; }
for k in $SEEDS; do
  [ -f "$MEM/ppo_M_s$((k % 10))/final.pt" ] || finish 1 "ERROR: falta PPO v4 s$((k % 10))"
  [ -f "$(bc6t "$k")" ] || finish 1 "ERROR: falta $(bc6t "$k")"
  [ -f "$(c5 "$k")" ] || finish 1 "ERROR: falta $(c5 "$k")"
done
cache_guard

# 1. Pruebas y humo (BC6TW, 3k pasos contra k_tw_arq; diag de 4 partidas contra htw_arq en tailwind).
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_hybrid.py tests/test_bc11.py \
  tests/test_plan_phase.py tests/test_bc10.py tests/test_bc6_obs.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
if [ ! -f "$OUT/humo/OK" ]; then
  rm -rf "$OUT/humo"
  env PS_RL_STRICT=1 $(k_tw_arq_env) python -m showdown.rl.ppo.train --seed 0 --device cuda --start-ps \
    --expand-omega --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 --phases human_bc:3000 \
    --opponent-weights "$W_BC" --eval-every 1000000 --eval-games 1 --suite-games 0 --agent-team $TEAM \
    --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 \
    --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MEM/ppo_M_s0/final.pt" --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; clean_ps
  log "humo entrenamiento rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo/final.pt" ] || finish 1 "ERROR: humo (ver humo.txt)"
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 $(htw_arq_env) python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$OUT/humo/final.pt" --port 8740 --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 \
    --foes human_bc --foe-class tailwind --games 4 --seed 99000 --out "$OUT/humo/diag_htw.json" > "$OUT/humo_diag.txt" 2>&1
  rc=$?; kill_port 8740
  log "humo diag rc=$rc $(grep -o '"forzado": [0-9]*' "$OUT/humo/diag_htw.json" 2>/dev/null)"
  [ $rc = 0 ] && grep -q '"forzado": [1-9]' "$OUT/humo/diag_htw.json" || finish 1 "ERROR: humo diag (ver humo_diag.txt)"
  touch "$OUT/humo/OK"
fi

# 2. Entrenamientos BC6TW, de uno en uno.
train() {  # semilla
  local k=$1 dir="$OUT/ppo_BC6TW_s$1"
  if [ -f "$dir/final.pt" ]; then log "ppo_BC6TW_s$k ya entrenado (reanudación)"; return; fi
  local envs=(); read -ra envs <<< "$(k_tw_arq_env)"
  local t0=$SECONDS
  env PS_RL_STRICT=1 "${envs[@]}" python -m showdown.rl.ppo.train --seed "$k" --device cuda \
    --start-ps --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$PHASES_BC" \
    --opponent-weights "$W_BC" --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM \
    --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 \
    --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MEM/ppo_M_s$((k % 10))/final.pt" \
    --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "ppo_BC6TW_s$k rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for k in $SEEDS; do train "$k"; done
log "entrenamientos terminados"
for k in $SEEDS; do [ -f "$OUT/ppo_BC6TW_s$k/final.pt" ] || finish 1 "ERROR: ppo_BC6TW_s$k sin final.pt"; done

# 3. Evaluación (puertos 8740–8745).
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8740 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
idx() { case $1 in 0) echo 0;; 1) echo 1;; 2) echo 2;; 10) echo 3;; 11) echo 4;; 12) echo 5;; esac; }
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays [args...]
  local port=$1 name=$2 arm=$3 k=$4 bccfg=$5 foes=$6 rep=$7; shift 7
  local out="$OUT/diag/$name" ck off=0
  case $name in n2tw_*) off=500 ;; esac  # partidas distintas de las de N2a (g < 120)
  case $arm in BC6T) ck=$(bc6t "$k") ;; C5) ck=$(c5 "$k") ;; *) ck="$OUT/ppo_BC6TW_s$k/final.pt" ;; esac
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((11000 + 1000 * $(idx "$k") + off)) --out "$out.json" > "$out.txt" 2>&1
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
for k in $SEEDS; do
  for c in trick_room clima tailwind; do
    for arm in C5 BC6T BC6TW; do
      launch "n2a_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_arq_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${k}_$c.jsonl" --foe-class "$c" --paired --games "$N2A_GAMES"
    done
  done
  for arm in C5 BC6T BC6TW; do
    launch "n2tw_ppo_${arm}_s${k}_tailwind" "$arm" "$k" htw_arq_env human_bc \
      "$OUT/replays/replays_tw_ppo_${arm}_s${k}_tailwind.jsonl" --foe-class tailwind --paired --games "$N2A_GAMES"
    launch "n2b_ppo_${arm}_s$k" "$arm" "$k" '' "$NI" '' --games 200
  done
done
for k in $SEEDS; do for c in trick_room clima tailwind; do for arm in C5 BC6T BC6TW; do
  launch "n2c_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_arq_env mcts_h,human_bc '' --foe-class "$c" --series --games 20
done; done; done
wait
log "evaluación terminada"; cache_guard

# 4. Informe.
python -m showdown.human_bc.bc11_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'BC6TW mejora (R-W1 y R-W2): [a-zí]*' "$OUT/bc11.md")"
finish 0 ok
