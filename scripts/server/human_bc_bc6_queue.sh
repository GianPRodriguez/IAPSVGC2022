#!/bin/bash
# BC6 (protocolo §4.37; decisión del usuario del 05-12-2026): observación del plan rival + vista previa contra arquetipos.
#   1. pruebas
#   2. humos: PPO y DDQN cortos con --obs-field-turns 1 --obs-foe-plan 1 (desde PPO v4 / DDQN v3), vista previa
#      corta con piloto propio y rival nivel 4, policy_diag --obs-check de 2 partidas
#   3. entrenamientos BC6: receta de BC5 (k_tr_arq al 25 %, fase 0 incluida) + intervención 1, s0–s2, +1M pasos
#   4. vistas previas pv6_<fam>: piloto = <fam>_BC6_s0, rival greedy_joint_arq4 con arq4_weights, desde v2.1b,
#      100 actualizaciones, fit
#   5. evaluación en eval: N2a / N2b / N2c / descriptivo de BC6 con pv6; N2a de BC6 con v2.1b (cortes); D6 (obs en
#      vivo); D5 (curva contra k_tr_arq)
#   6. informes: principal (C5 frente a BC6), cortes (BC6v21 frente a BC6; BC5 frente a BC6v21), diagnóstico, tablero
#      en $OUT/tablero (el de §5.35 en fase_b_v7 no se toca)
# El control C5 y BC5 se reutilizan de $L2 (§5.35): enlaces simbólicos, sin reentrenar.
# Etapas (desvío declarado, decisión del usuario del 05-12-2026): FAMS=ppo (por defecto) corre solo PPO; si PPO cumple
# N2a (McNemar p < 0,05) y N2b (cota > −1,5 pts), la cola se relanza con FAMS='ppo ddqn' (salta lo ya hecho) y corre
# DDQN; si no, termina y DDQN queda como en §5.35.
# Reanudable: salta lo que ya existe (sirve con cache_watchdog.sh). Marca BC6_DONE.
#   (setsid nohup bash scripts/server/human_bc_bc6_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$HOME/iapsvgc_runs/bc6}
L2=${L2:-$HOME/iapsvgc_runs/bc_nivel2}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
L4R=${L4R:-$HOME/iapsvgc_runs/l4}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
JOBS=${JOBS:-6}
FAMS=${FAMS:-ppo}
GAMES=${GAMES:-30}
OBS_GAMES=${OBS_GAMES:-10}
PV_UPDATES=${PV_UPDATES:-100}
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
M3="$RUNS/paso3/m3/bc.pt"
M0="$RUNS/elegido/bc.pt"
BCPV="$RUNS/preview/elegido/preview_bc.pt"
PHASES_BC6=human_bc:50000,random:50000,greedy_solo:150000,greedy_joint:150000,greedy_joint_arq3:200000,greedy_joint_arq4:250000,expectimax_bayesian:150000
W_BC6=human_bc:0.892
OBS_FLAGS=(--obs-field-turns 1 --obs-foe-plan 1)
mkdir -p "$OUT/diag" "$OUT/curva" "$OUT/obs"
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
finish() { touch "$OUT/BC6_DONE"; log "BC6_DONE $2"; exit "$1"; }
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
pv6() { ls "$OUT/preview_$1/best.pt" "$OUT/preview_$1/final.pt" 2>/dev/null | head -1; }

log "BC6 en $(git rev-parse --short HEAD); JOBS=$JOBS; familias: $FAMS"
for f in "$M3" "$M0" "$BCPV" "$PV"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for s in 0 1 2; do
  [ -f "$MEM/ppo_M_s$s/final.pt" ] && [ -f "$L4R/ddqn_L4_s$s/final.pt" ] || finish 1 "ERROR: faltan PPO v4 / DDQN v3 s$s"
done

# Control reutilizado (§5.35): C5 y BC5 (corridas, partidas de evaluación, curva y el inicio de la curva).
for fam in ppo ddqn; do for s in 0 1 2; do for arm in C5 BC5; do
  [ -e "$OUT/${fam}_${arm}_s$s" ] || ln -s "$L2/${fam}_${arm}_s$s" "$OUT/${fam}_${arm}_s$s"
done; done; done
for f in "$L2"/diag/*_C5_* "$L2"/diag/*_BC5_* "$L2"/curva/*_ini_* "$L2"/curva/*_C5_*; do
  [ -f "$f" ] || continue
  case "$f" in "$L2/diag/"*) d="$OUT/diag" ;; *) d="$OUT/curva" ;; esac
  [ -e "$d/$(basename "$f")" ] || ln -s "$f" "$d/$(basename "$f")"
done
log "control enlazado: $(ls "$OUT/diag" | grep -c '_C5_') archivos C5, $(ls "$OUT/curva" | grep -c '_C5_\|_ini_') de curva"

# 1. Pruebas.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_bc6_obs.py tests/test_human_bc_level2.py \
  tests/test_human_bc_level2_diag.py tests/test_human_bc_foe.py tests/test_human_bc_closure.py tests/test_ppo_v2.py \
  tests/test_rl_ppo.py tests/test_rl_ddqn.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"

# 2. Humos.
humo_train() {  # familia
  local fam=$1 dir="$OUT/humo_$1"
  [ -f "$dir/OK" ] && return 0
  rm -rf "$dir"
  local ck mem aux extra=()
  if [ "$fam" = ppo ]; then ck="$MEM/ppo_M_s0/final.pt"; mem=1; aux=0.1
  else ck="$L4R/ddqn_L4_s0/final.pt"; mem=0; aux=0; extra=(--lr 1e-4 --batch-size 256); fi
  env PS_RL_STRICT=1 $(k_tr_arq_env) python -m showdown.rl.$fam.train --seed 0 --device cuda --start-ps --expand-omega \
    --num-envs 4 --envs-per-server 4 --log-every 1000 --log-every-sec 60 --phases human_bc:3000 --opponent-weights "$W_BC6" \
    --eval-every 1000000 --eval-games 1 --suite-games 0 --agent-team $TEAM --preview-checkpoint "$PV" \
    --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory $mem --aux-coef $aux "${OBS_FLAGS[@]}" \
    --init-from "$ck" ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  local rc=$?; clean_ps
  log "humo de entrenamiento $fam rc=$rc $(grep -o "turnos_en_cero[^,}]*" "$dir.txt" | head -1)"
  [ $rc = 0 ] && [ -f "$dir/final.pt" ] || return 1
  touch "$dir/OK"
}
humo_train ppo || finish 1 "ERROR: el humo de PPO BC6 falla (ver humo_ppo.txt)"
[[ " $FAMS " == *" ddqn "* ]] && { humo_train ddqn || finish 1 "ERROR: el humo de DDQN BC6 falla (ver humo_ddqn.txt)"; }
if [ ! -f "$OUT/humo_preview/OK" ]; then
  rm -rf "$OUT/humo_preview"
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_PILOT_CHECKPOINT="$OUT/humo_ppo/final.pt" PREVIEW_FOE_PILOT=greedy_joint_arq4 \
    PREVIEW_FOE_ARQ4_WEIGHTS=1 DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 \
    --device cuda --backend live --num-workers 8 --envs-per-server 4 --start-ps --pilot ppo --smoke --updates 1 \
    --eval-every 0 --eval-periodic-episodes 16 --eval-episodes 16 --eval-baseline pilot --canonical --own-team $TEAM \
    --ent-coef 0.005 --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$OUT/humo_preview" > "$OUT/humo_preview.txt" 2>&1
  rc=$?; clean_ps
  log "humo de vista previa rc=$rc"
  [ $rc = 0 ] && ls "$OUT/humo_preview/"*.pt > /dev/null 2>&1 || finish 1 "ERROR: la vista previa BC6 falla (ver humo_preview.txt)"
  touch "$OUT/humo_preview/OK"
fi
env PS_TEAM_SPLIT=eval PS_RL_STRICT=1 OMP_NUM_THREADS=2 $(htr_arq_env) python -m showdown.rl.ddqn.policy_diag --agent ppo \
  --checkpoint "$OUT/humo_ppo/final.pt" --port 8690 --agent-team $TEAM --preview-checkpoint "$PV" --context \
  --mask-protect 1 --foes mcts_h,human_bc --foe-class trick_room --games 2 --seed 0 --obs-check \
  --out "$OUT/humo_diag.json" > "$OUT/humo_diag.txt" 2>&1
rc=$?; kill_port 8690
log "humo de evaluación rc=$rc $(python -c "import json; d=json.load(open('$OUT/humo_diag.json')); print(d.get('obs_check', {}).get('turnos_llenos_con_efecto'))" 2>/dev/null)"
[ $rc = 0 ] && [ -s "$OUT/humo_diag.json" ] || finish 1 "ERROR: la evaluación BC6 falla (ver humo_diag.txt)"

# 3. Entrenamientos BC6.
train() {  # familia semilla
  local fam=$1 s=$2 dir="$OUT/${1}_BC6_s${2}"
  if [ -f "$dir/final.pt" ]; then log "${fam}_BC6_s$s ya entrenado (reanudación)"; return; fi
  local ck mem aux extra=() envs=()
  if [ "$fam" = ppo ]; then ck="$MEM/ppo_M_s$s/final.pt"; mem=1; aux=0.1
  else ck="$L4R/ddqn_L4_s$s/final.pt"; mem=0; aux=0; extra=(--lr 1e-4 --batch-size 256); fi
  read -ra envs <<< "$(k_tr_arq_env)"
  local t0=$SECONDS
  env PS_RL_STRICT=1 "${envs[@]}" python -m showdown.rl.$fam.train --seed "$s" --device cuda --start-ps \
    --expand-omega --num-envs 32 --envs-per-server 4 --log-every 10000 --log-every-sec 120 --phases "$PHASES_BC6" \
    --opponent-weights "$W_BC6" --eval-every 250000 --eval-games 50 --suite-games 0 --agent-team $TEAM \
    --preview-checkpoint "$PV" --obs-abilities 1 --series-bo3 1 --mask-protect-streak 1 --series-memory $mem \
    --aux-coef $aux "${OBS_FLAGS[@]}" --init-from "$ck" ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" > "$dir.txt" 2>&1
  log "${fam}_BC6_s$s rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
}
for fam in $FAMS; do for s in 0 1 2; do train $fam $s; done; done
log "entrenamientos terminados"

# 4. Vistas previas por familia.
for fam in $FAMS; do
  if [ -n "$(pv6 $fam)" ]; then log "preview_$fam ya entrenada (reanudación)"; continue; fi
  pilot="$OUT/${fam}_BC6_s0/final.pt"
  [ -f "$pilot" ] || finish 1 "ERROR: falta el piloto $pilot"
  t0=$SECONDS
  env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_PILOT_CHECKPOINT="$pilot" PREVIEW_FOE_PILOT=greedy_joint_arq4 \
    PREVIEW_FOE_ARQ4_WEIGHTS=1 DDQN_DEVICE=cpu PPO_DEVICE=cpu python -m showdown.rl.team_preview_ppo.train --seed 0 \
    --device cuda --backend live --num-workers 28 --envs-per-server 4 --start-ps --pilot $fam --updates "$PV_UPDATES" \
    --eval-every 20 --eval-periodic-episodes 256 --eval-baseline pilot --canonical --own-team $TEAM --ent-coef 0.005 \
    --obs-abilities 1 --init-from "$PV" --checkpoint-dir "$OUT/preview_$fam" > "$OUT/preview_$fam.txt" 2>&1
  log "preview_$fam rc=$? $(( (SECONDS - t0) / 60 )) min"
  clean_ps; cache_guard
  [ -n "$(pv6 $fam)" ] || finish 1 "ERROR: la vista previa $fam no dejó checkpoint (ver preview_$fam.txt)"
done

# 5. Evaluación.
declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8691 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto salida familia checkpoint vista_previa config_human_bc foes [args...]
  local port=$1 out=$2 fam=$3 ck=$4 pv=$5 bccfg=$6 foes=$7; shift 7
  [ -s "$out.json" ] && return
  [ -f "$ck" ] && [ -f "$pv" ] || { log "$(basename "$out"): falta $ck o $pv"; return; }
  local envs=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent "$fam" \
    --checkpoint "$ck" --port "$port" --agent-team $TEAM --preview-checkpoint "$pv" --mask-protect 1 \
    --foes "$foes" "$@" --out "$out.json" > "$out.txt" 2>&1
  log "$(basename "$out") rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
D="$OUT/diag"
for fam in $FAMS; do
  P6=$(pv6 $fam)
  for s in 0 1 2; do
    ck="$OUT/${fam}_BC6_s$s/final.pt"
    for c in clima trick_room tailwind; do
      launch "$D/n2a_${fam}_BC6_s${s}_$c" "$fam" "$ck" "$P6" htr_arq_env mcts_h,human_bc --context --foe-class "$c" --paired --games 60 --seed "$s"
      launch "$D/n2c_${fam}_BC6_s${s}_$c" "$fam" "$ck" "$P6" htr_arq_env mcts_h,human_bc --context --foe-class "$c" --series --games 20 --seed "$s"
      launch "$D/desc_${fam}_BC6_s${s}_$c" "$fam" "$ck" "$P6" k_tr_arq_env greedy_joint_arq4,human_bc --context --foe-class "$c" --paired --games 30 --seed "$s"
      launch "$D/n2a_${fam}_BC6v21_s${s}_$c" "$fam" "$ck" "$PV" htr_arq_env mcts_h,human_bc --context --foe-class "$c" --paired --games 60 --seed "$s"
      # D5: curva contra k_tr_arq (BC6 final con v2.1b, como el inicio y C5 de §4.36, que se reutilizan)
      launch "$OUT/curva/${fam}_BC6_final_s${s}_$c" "$fam" "$ck" "$PV" k_tr_arq_env human_bc --foe-class "$c" --paired --games "$GAMES" --seed "$s"
    done
    launch "$D/n2b_${fam}_BC6_s$s" "$fam" "$ck" "$P6" '' "$NI" --context --games 200 --seed "$s"
  done
  # D6: obs en vivo (s0, contra k_tr_arq, por clase)
  for c in clima trick_room tailwind; do
    launch "$OUT/obs/obs_${fam}_BC6_s0_$c" "$fam" "$OUT/${fam}_BC6_s0/final.pt" "$P6" k_tr_arq_env human_bc --foe-class "$c" --paired --games "$OBS_GAMES" --seed 0 --obs-check
  done
done
wait
log "evaluaciones terminadas"; cache_guard

# 6. Informes.
L2_ARMS=C5,BC6 python -m showdown.human_bc.level2_report "$OUT" > "$OUT/report.log" 2>&1
log "informe principal rc=$?"
for cut in vista:BC6v21,BC6 obs:BC5,BC6v21; do
  name=${cut%%:*}; ar=${cut#*:}; cdir="$OUT/corte_$name"
  mkdir -p "$cdir"; [ -e "$cdir/diag" ] || ln -s "$OUT/diag" "$cdir/diag"
  L2_ARMS=$ar python -m showdown.human_bc.level2_report "$cdir" > "$cdir/report.log" 2>&1
  log "corte $name ($ar) rc=$?"
done
L2_ARMS=C5,BC6 python -m showdown.human_bc.level2_diag "$OUT" > "$OUT/diag_report.log" 2>&1
log "diagnóstico rc=$?"
ETIQ="baseline 5 híbrido (k_tr_arq) con el nivel 2 en BC6 (§4.37)"
[ "$FAMS" = ppo ] && ETIQ="$ETIQ, etapa 1: solo PPO"
python -m showdown.human_bc.closure_report --runs "$RUNS" --fase-b "$RUNS/fase_b_v7" --out "$OUT/tablero" \
  --bc-result "$RUNS/paso3/m3/bc_result.json" --imitacion "$RUNS/fase_b_v7/imitacion.json" --nivel2 "$OUT/nivel2.json" \
  --etiqueta "$ETIQ" > /dev/null 2>>"$LOG"
log "tablero: $(grep -o '\*\*[✅❌][^*]*' "$OUT/tablero/tablero_cierre.md")"
if [ "$FAMS" = ppo ]; then
  # copia de la etapa 1, una sola vez (un relanzamiento del vigía no la pisa)
  for f in nivel2_report.md nivel2.json diagnostico.md diagnostico.json; do
    [ -e "$OUT/etapa1_$f" ] || cp "$OUT/$f" "$OUT/etapa1_$f" 2>/dev/null
  done
  [ -e "$OUT/etapa1_tablero" ] || cp -r "$OUT/tablero" "$OUT/etapa1_tablero" 2>/dev/null
  gate=$(python -c "import json; f=json.load(open('$OUT/etapa1_nivel2.json'))['familias']['ppo']; print('pasa' if f['N2a']['ok'] and f['N2b']['ok'] else 'no pasa')" 2>/dev/null)
  log "etapa 1 (PPO): $gate"
  if [ "$gate" = pasa ]; then
    log "etapa 2: se relanza con DDQN"
    exec env FAMS="ppo ddqn" bash "$0"
  fi
fi
finish 0 ok
