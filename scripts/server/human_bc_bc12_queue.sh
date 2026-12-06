#!/bin/bash
# BC12 (protocolo §4.44: vista previa ante trick room y apoyo al TR en el BC; pre-registro del 06-12-2026). Solo PPO.
#   0. espera a que termine BC11 y rehace su informe con el código corregido (desborde binomial, 90ca7b6)
#   1. pruebas y humo (vista previa 1 actualización con el currículo; 3k pasos con el apoyo; diag con decisiones de apoyo)
#   2. parte T: dos vistas previas desde v2.1b con el piloto BC6TR s0, iguales salvo el currículo: pvC
#      (PREVIEW_TR_CURRICULUM=0) y pvTR (PREVIEW_TR_CURRICULUM=0.5); se usa final.pt de cada una
#   3. parte S: 6 entrenamientos BC6TRS = receta BC6TR + compañero BC con HUMAN_BC_TR_SUPPORT=1, semillas 0, 1, 2, 10, 11, 12
#   4. evaluación con las mismas partidas para todos (semilla 17000 + 1000·índice): BC6TR con v2.1b / pvC / pvTR, BC6TRS y
#      C5 (30 combinaciones): N2a 120 partidas por celda (con log), N2b 200, N2c 20 series por clase
#   5. informe bc12_report
# Reanudable (salta .pt y json existentes). Marca BC12_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc12_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc12}
BC9=${BC9:-$HOME/iapsvgc_runs/bc9}
BC10=${BC10:-$HOME/iapsvgc_runs/bc10}
BC11=${BC11:-$HOME/iapsvgc_runs/bc11}
L2=${L2:-$HOME/iapsvgc_runs/bc_nivel2}
WAIT_MARK=${WAIT_MARK:-$BC11/BC11_DONE}
TR_P=${TR_P:-0.6}
PV_TR=${PV_TR:-0.5}
PV_UPDATES=${PV_UPDATES:-100}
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
FOES_PV=greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian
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
  PREVIEW_FOE_ARQ4_WEIGHTS PREVIEW_TR_CURRICULUM L2_ARMS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BC12_DONE"; log "BC12_DONE $2"; exit "$1"; }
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
k_trs_arq_env() { echo HUMAN_BC_CHECKPOINT="$M3" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV" HUMAN_BC_TR_SUPPORT=1; }
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
htrs_arq_env() { echo "$(htr_arq_env)" HUMAN_BC_TR_SUPPORT=1; }

# 0. Espera a BC11 y rehace su informe.
log "BC12 en $(git rev-parse --short HEAD); JOBS=$JOBS; N2A_GAMES=$N2A_GAMES; TR_P=$TR_P; PV_TR=$PV_TR; PV_UPDATES=$PV_UPDATES"
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca BC12"
if [ ! -s "$BC11/bc11.md" ] || ! grep -q "BC6TW mejora" "$BC11/bc11.md"; then
  python -m showdown.human_bc.bc11_report "$BC11" > "$BC11/report.log" 2>&1
  log "informe de BC11 rehecho rc=$? $(grep -o 'BC6TW mejora (R-W1 y R-W2): [a-zí]*' "$BC11/bc11.md" 2>/dev/null)"
fi
for f in "$M3" "$M0" "$BCPV" "$PV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
c5() { if [ "$1" -ge 10 ]; then echo "$BC9/ppo_C5_s$1/final.pt"; else echo "$L2/ppo_C5_s$1/final.pt"; fi; }
bc6tr() { echo "$BC10/ppo_BC6TR_s$1/final.pt"; }
for k in $SEEDS; do
  [ -f "$MEM/ppo_M_s$((k % 10))/final.pt" ] || finish 1 "ERROR: falta PPO v4 s$((k % 10))"
  [ -f "$(bc6tr "$k")" ] || finish 1 "ERROR: falta $(bc6tr "$k")"
  [ -f "$(c5 "$k")" ] || finish 1 "ERROR: falta $(c5 "$k")"
done
cache_guard

# 1. Pruebas y humo.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_hybrid.py tests/test_preview_tr_curriculum.py \
  tests/test_bc12.py tests/test_tr_phase.py tests/test_tr_curriculum.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
if [ ! -f "$OUT/humo/OK" ]; then
  rm -rf "$OUT/humo" "$OUT/humo_preview"
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_TR_CURRICULUM=1 PREVIEW_PILOT_CHECKPOINT="$(bc6tr 0)" PREVIEW_FOE_PILOT=$FOES_PV \
    DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 --device cuda --backend live \
    --num-workers 8 --envs-per-server 4 --start-ps --pilot ppo --smoke --updates 1 --eval-every 0 \
    --eval-periodic-episodes 16 --eval-episodes 16 --eval-baseline pilot --canonical --own-team $TEAM --ent-coef 0.005 \
    --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$OUT/humo_preview" > "$OUT/humo_preview.txt" 2>&1
  rc=$?; clean_ps; log "humo vista previa rc=$rc"
  [ $rc = 0 ] && ls "$OUT/humo_preview/"*.pt > /dev/null 2>&1 || finish 1 "ERROR: humo de vista previa (ver humo_preview.txt)"
  env PS_RL_STRICT=1 RL_TR_CURRICULUM=1 RL_TR_CURRICULUM_FOES=human_bc $(k_trs_arq_env) python -m showdown.rl.ppo.train \
    --seed 0 --device cuda --start-ps --expand-omega --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 \
    --phases human_bc:3000 --opponent-weights "$W_BC" --eval-every 1000000 --eval-games 1 --suite-games 0 \
    --agent-team $TEAM --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 \
    --series-memory 1 --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 --init-from "$MEM/ppo_M_s0/final.pt" \
    --checkpoint-dir "$OUT/humo" > "$OUT/humo.txt" 2>&1
  rc=$?; clean_ps; log "humo entrenamiento rc=$rc"
  [ $rc = 0 ] && [ -f "$OUT/humo/final.pt" ] || finish 1 "ERROR: humo (ver humo.txt)"
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 $(htrs_arq_env) python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$OUT/humo/final.pt" --port 8750 --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 \
    --foes human_bc --foe-class trick_room --games 24 --seed 99000 --out "$OUT/humo/diag_apoyo.json" > "$OUT/humo_diag.txt" 2>&1
  rc=$?; kill_port 8750
  log "humo diag rc=$rc $(grep -o '"apoyo[a-z_]*": [0-9]*' "$OUT/humo/diag_apoyo.json" 2>/dev/null | tr '\n' ' ')"
  [ $rc = 0 ] && grep -q '"apoyo": [1-9]' "$OUT/humo/diag_apoyo.json" || finish 1 "ERROR: humo diag sin decisiones de apoyo"
  touch "$OUT/humo/OK"
fi

# 2. Parte T: dos vistas previas, iguales salvo el currículo.
preview() {  # nombre prob
  local name=$1 p=$2 dir="$OUT/preview_$1"
  if [ -f "$dir/final.pt" ]; then log "preview_$name ya entrenada (reanudación)"; return; fi
  local t0=$SECONDS
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_TR_CURRICULUM="$p" PREVIEW_PILOT_CHECKPOINT="$(bc6tr 0)" \
    PREVIEW_FOE_PILOT=$FOES_PV DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 \
    --device cuda --backend live --num-workers 28 --envs-per-server 4 --start-ps --pilot ppo --updates "$PV_UPDATES" \
    --eval-every 20 --eval-periodic-episodes 256 --eval-baseline pilot --canonical --own-team $TEAM --ent-coef 0.005 \
    --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "preview_$name rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
preview pvC 0
preview pvTR "$PV_TR"
for n in pvC pvTR; do [ -f "$OUT/preview_$n/final.pt" ] || finish 1 "ERROR: preview_$n sin final.pt"; done

# 3. Parte S: entrenamientos BC6TRS, de uno en uno.
train() {  # semilla
  local k=$1 dir="$OUT/ppo_BC6TRS_s$1"
  if [ -f "$dir/final.pt" ]; then log "ppo_BC6TRS_s$k ya entrenado (reanudación)"; return; fi
  local envs=(); read -ra envs <<< "$(k_trs_arq_env)"
  local t0=$SECONDS
  env PS_RL_STRICT=1 RL_TR_CURRICULUM="$TR_P" RL_TR_CURRICULUM_FOES=human_bc "${envs[@]}" python -m showdown.rl.ppo.train \
    --seed "$k" --device cuda --start-ps --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 \
    --log-every-sec 120 --phases "$PHASES_BC" --opponent-weights "$W_BC" --eval-every 250000 --eval-games 50 \
    --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 \
    --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 --obs-field-turns 1 --obs-foe-plan 0 \
    --init-from "$MEM/ppo_M_s$((k % 10))/final.pt" --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "ppo_BC6TRS_s$k rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for k in $SEEDS; do train "$k"; done
log "entrenamientos terminados"
for k in $SEEDS; do [ -f "$OUT/ppo_BC6TRS_s$k/final.pt" ] || finish 1 "ERROR: ppo_BC6TRS_s$k sin final.pt"; done

# 4. Evaluación (puertos 8750–8755), mismas partidas para todos los brazos.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8750 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
idx() { case $1 in 0) echo 0;; 1) echo 1;; 2) echo 2;; 10) echo 3;; 11) echo 4;; 12) echo 5;; esac; }
ckpt() {  # brazo semilla
  case $1 in C5) c5 "$2" ;; BC6TRS) echo "$OUT/ppo_BC6TRS_s$2/final.pt" ;; *) bc6tr "$2" ;; esac
}
pview() {  # brazo
  case $1 in BC6TRpvC) echo "$OUT/preview_pvC/final.pt" ;; BC6TRpvTR) echo "$OUT/preview_pvTR/final.pt" ;; *) echo "$PV" ;; esac
}
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays [args...]
  local port=$1 name=$2 arm=$3 k=$4 bccfg=$5 foes=$6 rep=$7; shift 7
  local out="$OUT/diag/$name" ck pv
  ck=$(ckpt "$arm" "$k"); pv=$(pview "$arm")
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$pv" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((17000 + 1000 * $(idx "$k"))) --out "$out.json" > "$out.txt" 2>&1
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
ARMS="BC6TR BC6TRpvC BC6TRpvTR BC6TRS C5"
for k in $SEEDS; do
  for c in trick_room clima tailwind; do
    for arm in $ARMS; do
      launch "n2a_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_arq_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${k}_$c.jsonl" --foe-class "$c" --paired --games "$N2A_GAMES"
    done
  done
  for arm in $ARMS; do launch "n2b_ppo_${arm}_s$k" "$arm" "$k" '' "$NI" '' --games 200; done
done
for k in $SEEDS; do for c in trick_room clima tailwind; do for arm in $ARMS; do
  launch "n2c_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_arq_env mcts_h,human_bc '' --foe-class "$c" --series --games 20
done; done; done
wait
log "evaluación terminada"; cache_guard

# 5. Informe.
python -m showdown.human_bc.bc12_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'Vista previa ante TR mejora (R-T1 y R-T2): [a-zí]*' "$OUT/bc12.md")"
log "$(grep -o 'Apoyo al TR mejora (R-S1 y R-S2): [a-zí]*' "$OUT/bc12.md")"
finish 0 ok
