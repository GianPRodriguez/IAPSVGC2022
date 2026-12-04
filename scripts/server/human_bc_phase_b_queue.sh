#!/bin/bash
# FASE B DEL BASELINE 5 (BC), validación en vivo (protocolo §4.26, criterios 4–6, H-BC1). Autorizada por el usuario
# el 02-12-2026 ("¿no hay nada pendiente que quede para desarrollar y encolar?").
# Espera PREVIEW_DONE (human_bc_preview_queue.sh) y CLASS_DONE (human_bc_class_queue.sh: copias por arquetipo
# del criterio 3, que el BC usa según la clase de su equipo) y, sobre eval, con --context:
#   cls_ppo_s{0,1,2}_{clima,trick_room,tailwind}: PPO v4 contra el BC y el nivel 4 (v2), equipos rivales de una sola
#       clase y semillas pareadas, 134 partidas por rival y semilla (402 pares por arquetipo).
#   hab_{ppo,ddqn}_s{0,1,2}: PPO v4 / DDQN v3 contra el BC, el nivel 3 y el nivel 4 con el sorteo normal, 100 partidas.
#   serie_ppo_s0: 20 series BO3 contra el BC (integración de su memoria de serie).
# Informe: python -m showdown.human_bc.phase_b_report -> $OUT/fase_b_report.md. Marca PHASEB_DONE.
#   (setsid nohup bash scripts/server/human_bc_phase_b_queue.sh </dev/null >/dev/null 2>&1 &)
set -u
RUNS="${HUMAN_BC_RUNS:-$HOME/iapsvgc_runs/human_bc}"
OUT=${OUT:-$RUNS/fase_b}
# Reutilizable para la variante elegida (§4.27): BC_TAU (0 = determinista), BC_PREVIEW_MODE (bc / bc_greedy / arq),
# MARK (marca final), WAIT (marcas a esperar), REPORT_COPY (copia del informe) y LABEL (título del informe).
MARK=${MARK:-$RUNS/PHASEB_DONE}
WAIT=${WAIT:-"$RUNS/PREVIEW_DONE $RUNS/CLASS_DONE"}
REPORT_COPY=${REPORT_COPY:-$RUNS/fase_b_report.md}
LABEL=${LABEL:-}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-180}
MEM=${MEM:-$HOME/iapsvgc_runs/mem}
L4DIR=${L4DIR:-$HOME/iapsvgc_runs/l4}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
TEAM=showdown/rl/data/ddqn_team.txt
mkdir -p "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
# Sin PS_RL_STRICT: una excepción del BC (rival) colgaría la partida; se cuentan y el informe exige < 1 %.
unset PS_RL_STRICT RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER \
  PS_JOINT_ARCHETYPE PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE \
  PS_TEAM_SPLIT RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND \
  RL_PREVIEW_SEARCH L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS RL_REWARD_HP_SELF L4_VERSION L4_V3_READS \
  HUMAN_BC_HUMAN_TEAMS
export HUMAN_BC_TEMPERATURE="${BC_TAU:-1.0}" HUMAN_BC_PREVIEW_MODE="${BC_PREVIEW_MODE:-bc}" HUMAN_BC_PLAN="${BC_PLAN:-}"
export HUMAN_BC_CHECKPOINT="${BC_CKPT:-$RUNS/elegido/bc.pt}" HUMAN_BC_PREVIEW="$RUNS/preview/elegido/preview_bc.pt"
export HUMAN_BC_TOP_P="${BC_TOP_P:-1}"
export HUMAN_BC_PIKL_LAMBDA="${BC_PIKL:-}"
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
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
log "fase B en $(git rev-parse --short HEAD) (τ=$HUMAN_BC_TEMPERATURE, vista previa $HUMAN_BC_PREVIEW_MODE, plan ${HUMAN_BC_PLAN:-no}); esperando $WAIT"
all_there() { local f; for f in $WAIT; do [ -f "$f" ] || return 1; done; }
until all_there; do sleep 120; done
[ -f "$HUMAN_BC_CHECKPOINT" ] || { log "ERROR: falta $HUMAN_BC_CHECKPOINT"; touch "$MARK"; exit 1; }
[ -f "$HUMAN_BC_PREVIEW" ] || { log "aviso: falta la vista previa del BC; usa la de PPO con sorteo"; unset HUMAN_BC_PREVIEW; }
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_human_bc_foe.py tests/test_human_bc_phase_b.py tests/test_human_bc_train.py \
  > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; touch "$MARK"; exit 1; }

declare -A PORT_PID
free_port() {
  local i p pid
  for ((i = 0; i < JOBS; i++)); do
    p=$((8560 + i)); pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto nombre familia checkpoint foes [args...]
  local port=$1 name=$2 fam=$3 ck=$4 foes=$5; shift 5
  [ -s "$OUT/$name.json" ] && { log "diag $name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "diag $name: falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" \
    --port "$port" --agent-team $TEAM --preview-checkpoint "$PV" --context --mask-protect 1 --foes "$foes" "$@" \
    --out "$OUT/$name.json" > "$OUT/$name.txt" 2>&1
  log "diag $name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
ck() { if [ "$1" = ppo ]; then echo "$MEM/ppo_M_s$2/final.pt"; else echo "$L4DIR/ddqn_L4_s$2/final.pt"; fi; }

launch serie_ppo_s0 ppo "$(ck ppo 0)" human_bc --series --games 20
for s in 0 1 2; do
  for c in clima trick_room tailwind; do
    launch "cls_ppo_s${s}_${c}" ppo "$(ck ppo $s)" human_bc,greedy_joint_arq4 --foe-class "$c" --paired --games 134 --seed "$s"
    # H-BC1 ampliado (§4.32): lo mismo para DDQN v3 en clima y trick room (EXTENDED=0 lo apaga).
    if [ "${EXTENDED:-1}" = 1 ] && [ "$c" != tailwind ]; then
      launch "cls_ddqn_s${s}_${c}" ddqn "$(ck ddqn $s)" human_bc,greedy_joint_arq4 --foe-class "$c" --paired --games 134 --seed "$s"
    fi
  done
  for fam in ppo ddqn; do
    launch "hab_${fam}_s${s}" "$fam" "$(ck $fam $s)" human_bc,greedy_joint_arq3,greedy_joint_arq4 --games 100
  done
done
wait
cache_guard
python -m showdown.human_bc.phase_b_report "$OUT" "$LABEL" > "$OUT/report.log" 2>&1 \
  && log "informe ok: $(grep -o 'Fase B: \*\*[^*]*' "$OUT/fase_b_report.md")" || log "informe FALLÓ"
cp "$OUT/fase_b_report.md" "$REPORT_COPY" 2>/dev/null
touch "$MARK"
log "$(basename "$MARK")"
