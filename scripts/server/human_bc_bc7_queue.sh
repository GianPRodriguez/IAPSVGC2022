#!/bin/bash
# BC7 (protocolo §4.39; decisión del usuario del 05-12-2026). Solo PPO.
#   1. pruebas y humos
#   2. parte P: vista previa pv7 (piloto BC5 s0; rivales greedy_joint, nivel 3, nivel 4, expectimax en rotación;
#      equipos por arq4_weights; desde v2.1b, 100 actualizaciones, fit) y evaluación de BC5 con pv7
#   3. parte O: BC6T (solo turnos) y BC6P (solo plan del rival), receta de BC5, s0–s2, y evaluación con la v2.1b
#   4. informe bc7_report → $OUT/bc7.md
# BC5 se reutiliza por enlaces (§5.35; replays de §5.38). Reanudable. Marca BC7_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc7_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc7}
BC6=${BC6:-$HOME/iapsvgc_runs/bc6}
L2=${L2:-$HOME/iapsvgc_runs/bc_nivel2}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
# TRAIN_PAR=2: en la parte O, BC6T y BC6P de la misma semilla se entrenan a la vez (puertos base 8000 y 8200).
TRAIN_PAR=${TRAIN_PAR:-1}
PV_UPDATES=${PV_UPDATES:-100}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
FOES_PV=greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian
PHASES=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC=human_bc:0.892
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
  RL_OBS_FIELD_TURNS RL_OBS_FOE_PLAN PREVIEW_PILOT_CHECKPOINT PREVIEW_FOE_PILOT PREVIEW_FOE_ARQ4_WEIGHTS L2_ARMS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/BC7_DONE"; log "BC7_DONE $2"; exit "$1"; }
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
htr_arq_env() { echo HUMAN_BC_CHECKPOINT="$M0" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }
pv7() { ls "$OUT/preview_ppo/best.pt" "$OUT/preview_ppo/final.pt" 2>/dev/null | head -1; }

log "BC7 en $(git rev-parse --short HEAD); JOBS=$JOBS; TRAIN_PAR=$TRAIN_PAR"
for f in "$M3" "$M0" "$BCPV" "$PV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for s in 0 1 2; do
  [ -f "$MEM/ppo_M_s$s/final.pt" ] && [ -f "$L2/ppo_BC5_s$s/final.pt" ] || finish 1 "ERROR: faltan PPO v4 / BC5 s$s"
done

# BC5 reutilizado: corridas, partidas de §5.35 (resueltas desde bc6/diag) y logs de §5.38.
for s in 0 1 2; do [ -e "$OUT/ppo_BC5_s$s" ] || ln -s "$L2/ppo_BC5_s$s" "$OUT/ppo_BC5_s$s"; done
for f in "$BC6"/diag/n2a_ppo_BC5_* "$BC6"/diag/n2b_ppo_BC5_* "$BC6"/diag/desc_ppo_BC5_*; do
  [ -e "$f" ] || continue
  [ -e "$OUT/diag/$(basename "$f")" ] || ln -s "$(readlink -f "$f")" "$OUT/diag/$(basename "$f")"
done
for f in "$BC6"/ab/replays/replays_ppo_BC5_*; do
  [ -e "$OUT/replays/$(basename "$f")" ] || ln -s "$f" "$OUT/replays/$(basename "$f")"
done
log "BC5 enlazado: $(ls "$OUT/diag" | grep -c json) json, $(ls "$OUT/replays" | wc -l) logs"

# 1. Pruebas y humos.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_bc7.py tests/test_bc6_ab.py tests/test_bc6_obs.py \
  tests/test_human_bc_level2.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
humo_train() {  # nombre turnos plan
  local dir="$OUT/humo_$1"
  [ -f "$dir/OK" ] && return 0
  rm -rf "$dir"
  env PS_RL_STRICT=1 $(k_tr_arq_env) python -m showdown.rl.ppo.train --seed 0 --device cuda --start-ps --expand-omega \
    --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 --phases human_bc:3000 --opponent-weights "$W_BC" \
    --eval-every 1000000 --eval-games 1 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 --aux-coef 0.1 \
    --obs-field-turns "$2" --obs-foe-plan "$3" --init-from "$MEM/ppo_M_s0/final.pt" --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  local rc=$?; clean_ps
  log "humo $1 rc=$rc"
  [ $rc = 0 ] && [ -f "$dir/final.pt" ] || return 1
  touch "$dir/OK"
}
humo_train BC6T 1 0 || finish 1 "ERROR: humo BC6T (ver humo_BC6T.txt)"
humo_train BC6P 0 1 || finish 1 "ERROR: humo BC6P (ver humo_BC6P.txt)"
if [ ! -f "$OUT/humo_preview/OK" ]; then
  rm -rf "$OUT/humo_preview"
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_PILOT_CHECKPOINT="$L2/ppo_BC5_s0/final.pt" PREVIEW_FOE_PILOT=$FOES_PV \
    PREVIEW_FOE_ARQ4_WEIGHTS=1 DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 \
    --device cuda --backend live --num-workers 8 --envs-per-server 4 --start-ps --pilot ppo --smoke --updates 1 \
    --eval-every 0 --eval-periodic-episodes 16 --eval-episodes 16 --eval-baseline pilot --canonical --own-team $TEAM \
    --ent-coef 0.005 --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$OUT/humo_preview" > "$OUT/humo_preview.txt" 2>&1
  rc=$?; clean_ps
  log "humo de vista previa rc=$rc $(grep -o "foe_pilot[^,]*" "$OUT/humo_preview/train_meta.json" 2>/dev/null | head -1)"
  [ $rc = 0 ] && ls "$OUT/humo_preview/"*.pt > /dev/null 2>&1 || finish 1 "ERROR: humo de vista previa (ver humo_preview.txt)"
  touch "$OUT/humo_preview/OK"
fi

# Evaluación en paralelo.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8710 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto nombre checkpoint vista_previa config_human_bc foes replays [args...]
  local port=$1 name=$2 ck=$3 pv=$4 bccfg=$5 foes=$6 rep=$7; shift 7
  local out="$OUT/diag/$name"
  [ -s "$out.json" ] && return
  [ -f "$ck" ] && [ -f "$pv" ] || { log "$name: falta $ck o $pv"; return; }
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$pv" --context --mask-protect 1 \
    --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --out "$out.json" > "$out.txt" 2>&1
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

# 2. Parte P.
if [ -z "$(pv7)" ]; then
  t0=$SECONDS
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_PILOT_CHECKPOINT="$L2/ppo_BC5_s0/final.pt" PREVIEW_FOE_PILOT=$FOES_PV \
    PREVIEW_FOE_ARQ4_WEIGHTS=1 DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 \
    --device cuda --backend live --num-workers 28 --envs-per-server 4 --start-ps --pilot ppo --updates "$PV_UPDATES" \
    --eval-every 20 --eval-periodic-episodes 256 --eval-baseline pilot --canonical --own-team $TEAM --ent-coef 0.005 \
    --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$OUT/preview_ppo" > "$OUT/preview_ppo.txt" 2>&1
  log "preview_ppo (pv7) rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
fi
P7=$(pv7)
[ -n "$P7" ] || finish 1 "ERROR: pv7 no dejó checkpoint (ver preview_ppo.txt)"
for s in 0 1 2; do
  ck="$L2/ppo_BC5_s$s/final.pt"
  for c in clima trick_room tailwind; do
    launch "n2a_ppo_BC5pv7_s${s}_$c" "$ck" "$P7" htr_arq_env mcts_h,human_bc '' --foe-class "$c" --paired --games 60 --seed "$s"
    launch "desc_ppo_BC5pv7_s${s}_$c" "$ck" "$P7" k_tr_arq_env greedy_joint_arq4,human_bc '' --foe-class "$c" --paired --games 30 --seed "$s"
  done
  launch "n2b_ppo_BC5pv7_s$s" "$ck" "$P7" '' "$NI" '' --games 200 --seed "$s"
done
wait
log "evaluación P terminada"; cache_guard

# 3. Parte O.
train() {  # brazo semilla turnos plan [puerto_base]
  local arm=$1 s=$2 dir="$OUT/ppo_${1}_s${2}" port=${5:-}
  if pgrep -u "$(whoami)" -f "[s]howdown.rl.ppo.train.*$dir( |$)" > /dev/null; then
    log "ppo_${arm}_s$s ya está corriendo (lanzado antes): se espera"
    while pgrep -u "$(whoami)" -f "[s]howdown.rl.ppo.train.*$dir( |$)" > /dev/null; do sleep 30; done
  fi
  if [ -f "$dir/final.pt" ]; then log "ppo_${arm}_s$s ya entrenado (reanudación)"; return; fi
  local pargs=(); [ -n "$port" ] && pargs=(--base-port "$port")
  local envs=(); read -ra envs <<< "$(k_tr_arq_env)"
  local t0=$SECONDS
  env PS_RL_STRICT=1 "${envs[@]}" python -m showdown.rl.ppo.train --seed "$s" --device cuda --start-ps \
    --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$PHASES" \
    --opponent-weights "$W_BC" --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM \
    --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory 1 \
    --aux-coef 0.1 --obs-field-turns "$3" --obs-foe-plan "$4" --init-from "$MEM/ppo_M_s$s/final.pt" \
    ${pargs[@]+"${pargs[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "ppo_${arm}_s$s rc=$? $(( (SECONDS - t0) / 60 )) min${port:+ (puerto base $port)}"
  [ -z "$port" ] && { clean_ps; cache_guard; }
  return 0
}
for s in 0 1 2; do
  if [ "$TRAIN_PAR" = 2 ]; then
    train BC6T "$s" 1 0 8000 &
    train BC6P "$s" 0 1 8200 &
    wait
    clean_ps; cache_guard
  else
    train BC6T "$s" 1 0; train BC6P "$s" 0 1
  fi
done
log "entrenamientos terminados"
for arm in BC6T BC6P; do
  for s in 0 1 2; do
    ck="$OUT/ppo_${arm}_s$s/final.pt"
    for c in clima trick_room tailwind; do
      launch "n2a_ppo_${arm}_s${s}_$c" "$ck" "$PV" htr_arq_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${s}_$c.jsonl" --foe-class "$c" --paired --games 60 --seed "$s"
    done
    launch "n2b_ppo_${arm}_s$s" "$ck" "$PV" '' "$NI" '' --games 200 --seed "$s"
  done
done
wait
log "evaluación O terminada"; cache_guard

# 4. Informe.
python -m showdown.human_bc.bc7_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "P: $(grep -o 'pv7` mejora (regla P):\*\* [a-z]*' "$OUT/bc7.md")"
finish 0 ok
