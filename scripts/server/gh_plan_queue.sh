#!/bin/bash
# CONFIRMACIÓN DE H-P1 / H-P2 (protocolo §4.22, aprobada por el usuario el 29-11-2026). Bloque nuevo C20:
# 11201–11217 para todos los brazos, y 11218–11234 además para G3 y GS3 (potencia de H-P2). 300 BO3 por semilla.
# Solo baselines; H nunca juega contra G.
#
#   0. Espera a la elección de semilla por val de PPO v3 / DDQN v2 (L3_VAL_DONE): un método a la vez.
#   1. Tests y smoke bajo carga (G 8 + P contra el nivel 3, 56 equipos; el registro por serie debe estar completo).
#   2. Nivel 3: GS3 (34), GSP3, HAS3, HASP3, G3 (34).  3. Nivel 0: GS0, GSP0, HAS0, HASP0.
#   Registro por serie (equipos completos y dirección): $OUT/series/<brazo>_s<semilla>.jsonl (ROBUST_SERIES_JSONL).
#   Estadística: scripts/server/gh_plan_stats.py (Holm m = 5). Resumen: $OUT/gh_plan_summary.txt. Marca: GH_PLAN_DONE.
# Caché de la calculadora por corrida y borrada al terminar (regla: nunca > 250 GB).
#
#   FROZEN=<sha> bash scripts/server/gh_plan_queue.sh ~/iapsvgc_runs/gh_plan
set -u
OUT=${1:-$HOME/iapsvgc_runs/gh_plan}
FROZEN=${FROZEN:?commit congelado del pre-registro §4.22 (FROZEN=<sha>)}
PROCS=${PROCS:-28}
PREVLOG=${PREVLOG:-$HOME/iapsvgc_runs/l3/val/queue.log}
mkdir -p "$OUT"/reports "$OUT"/raw "$OUT"/series
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
unset MCTS_PUCT_VERSION MCTS_NASH_VERSION MCTS_NASH_SIMS MCTS_NASH_SEED MCTS_SIMS MCTS_SEED MCTS_S3_CALC MCTS_PREVIEW   MCTS_PREVIEW_CKPT MCTS_PREVIEW_DECISION MCTS_PREVIEW_PHASE MCTS_PREVIEW_DEADLINE PS_TEAM_SPLIT PS_PREVIEW_A PS_PREVIEW_B   PS_B_VALIDATED PS_SP_INFO_A PS_SP_INFO_B PS_SP_INFO_DEBUG MCTS_STATS_FILE RL_OBS_ABILITIES RL_OBS_CALC   PREVIEW_FORCE_ORDER MCTS_NASH_MATRIX MCTS_NASH_DECISION MCTS_NASH_SOLVER MCTS_NASH_DIAG_FILE MCTS_NASH_DIAG_G   MCTS_NASH_BACKUP_MIX MCTS_ARCH MCTS_SERIES MCTS_LEAF_FIELD MCTS_OWN_PLAN PS_JOINT_ARCHETYPE PREVIEW_KIND ROBUST_SERIES_JSONL
log() { echo "$(date '+%F %T') $*" >> "$OUT/queue.log"; }
clean_ps() { pkill -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }

log "esperando la elección de semilla por val ($PREVLOG)"
until tail -n 1 "$PREVLOG" 2>/dev/null | grep -q " L3_VAL_DONE\$"; do sleep 120; done
while ps -eo cmd | grep -q "[r]un_robust_e2e --teams"; do log "hay una corrida activa; espero"; sleep 300; done
HEAD_C=$(git rev-parse --short HEAD)
log "inicio commit $HEAD_C (congelado $FROZEN)"
if ! git merge-base --is-ancestor "$FROZEN" HEAD || ! git diff --quiet "$FROZEN" HEAD -- showdown/rl/mcts_puct      showdown/rl/mcts_puct_nash showdown/battle_bots/greedy_joint showdown/battle_bots/greedy_solo      showdown/inference_sim/validated_greedy_player.py showdown/inference_sim/run_robust_e2e.py      showdown/inference_sim/confirm_stats.py scripts/server/gh_plan_stats.py scripts/analysis/pilot_archetype.py; then
  log "ERROR: el código congelado cambió desde $FROZEN o no está; no se mide (pre-registro §4.22)"
  log "GH_PLAN_DONE"; exit 1
fi
clean_ps
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_mcts_own_plan.py tests/test_gh_plan_stats.py   tests/test_pilot_archetype.py tests/test_mcts_gh_ext.py tests/test_joint_archetype_v3.py tests/test_mcts_puct_s3c.py   tests/test_mcts_search_preview.py tests/test_mcts_puct_nash_v22.py tests/test_rl_mcts_puct.py   tests/test_rl_mcts_puct_nash.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "GH_PLAN_DONE"; exit 1; }

# brazo -> entorno explícito (no depende de los defaults del player)
G_ENV="MCTS_PUCT_VERSION=5"
H_ENV="MCTS_NASH_VERSION=2 MCTS_NASH_MATRIX=8,6,4 MCTS_NASH_DECISION=visits MCTS_NASH_SOLVER=rm+"
arm_env() {
  case $1 in
    G3) echo "$G_ENV PS_JOINT_ARCHETYPE=3" ;;
    GS3) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=1" ;;           GS0) echo "$G_ENV MCTS_SERIES=1" ;;
    GSP3) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;; GSP0) echo "$G_ENV MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    HAS3) echo "$H_ENV PS_JOINT_ARCHETYPE=3 MCTS_ARCH=1 MCTS_SERIES=1" ;;   HAS0) echo "$H_ENV MCTS_ARCH=1 MCTS_SERIES=1" ;;
    HASP3) echo "$H_ENV PS_JOINT_ARCHETYPE=3 MCTS_ARCH=1 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    HASP0) echo "$H_ENV MCTS_ARCH=1 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    SMOKE) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    *) echo "ERROR_ARM" ;;
  esac
}
# run <brazo> <semilla> [args...]
run() {
  local arm=$1 seed=$2; shift 2
  local pa=mcts_puct venv; venv=$(arm_env "$arm")
  case $arm in H*) pa=mcts_puct_nash ;; esac
  local rpt="$OUT/reports/${arm}_s${seed}.txt"
  if [ -s "$rpt" ]; then log "$arm s$seed ya hecho (reanudación)"; return 0; fi
  rm -f logs/robust_e2e_report.txt
  export ROBUST_SERIES_JSONL="$OUT/series/${arm}_s${seed}.jsonl"
  rm -f "$ROBUST_SERIES_JSONL"
  export DAMAGE_CALC_CACHE="$OUT/calc_cache_run.sqlite"
  rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
  local t0=$(date +%s)
  env $venv MCTS_STATS_FILE="$OUT/anomalies_${arm}.tsv" python -m showdown.inference_sim.run_robust_e2e \
    --teams 300 --procs "$PROCS" --seed "$seed" --restart-ps --player-a $pa --player-b greedy_joint "$@" \
    > "$OUT/raw/${arm}_s${seed}.txt" 2>&1
  local rc=$?
  rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
  if [ ! -s logs/robust_e2e_report.txt ]; then
    log "ERROR: $arm s$seed rc=$rc sin reporte (ver raw/${arm}_s${seed}.txt)"; clean_ps; return 1
  fi
  cp logs/robust_e2e_report.txt "$rpt.tmp" && mv "$rpt.tmp" "$rpt"
  echo "$(( $(date +%s) - t0 ))" > "$OUT/reports/${arm}_s${seed}.sec"
  log "$arm s$seed rc=$rc $(cat "$OUT/reports/${arm}_s${seed}.sec")s $(grep -E '^player_a_wins|^series_errors' "$rpt" | tr '\n' ' ')"
  clean_ps
  return $rc
}

# ---------------------------------------------------------------- smoke bajo carga
run SMOKE 9004 --teams 56 --timeout 3000
SERR=$(grep -oE '^series_errors: *[0-9]+' "$OUT/reports/SMOKE_s9004.txt" 2>/dev/null | grep -oE '[0-9]+$')
NREC=$(wc -l < "$OUT/series/SMOKE_s9004.jsonl" 2>/dev/null || echo 0)
log "smoke: series_errors=${SERR:-?} registros_por_serie=$NREC (se esperan 56)"
if [ "${SERR:-1}" != 0 ] || [ "$NREC" != 56 ]; then
  log "ERROR: smoke con errores o registro por serie incompleto; se detiene"; log "GH_PLAN_DONE"; exit 1
fi

# ---------------------------------------------------------------- C20
for arm in GS3 GSP3 HAS3 HASP3 G3 GS0 GSP0 HAS0 HASP0; do
  case $arm in H*) TO=3600 ;; *) TO=2400 ;; esac
  case $arm in G3|GS3) LAST=11234 ;; *) LAST=11217 ;; esac
  for s in $(seq 11201 $LAST); do run "$arm" "$s" --timeout $TO; done
  log "brazo $arm terminado"
done
S="$OUT/gh_plan_summary.txt"
python scripts/server/gh_plan_stats.py "$OUT/series" > "$S" 2>&1
log "estadística escrita en $S"
log "decisión: $(grep '^Decisión pre-registrada' "$S")"
log "GH_PLAN_DONE"
