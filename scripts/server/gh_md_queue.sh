#!/bin/bash
# G Y H EN REG M-D: H-P1 (plan propio, extensión P) Y H-P2 (serie con Trick Room) EN UNA SOLA CORRIDA (protocolo §4.49,
# fijado el 12-12-2026; reemplaza a §4.22, que nunca se midió). Fase 2 de la cadena del corte del 20-12 (§4.54).
#   0. Espera a que el corte E/F termine bien (EF_DONE ok en corte_ef): un método a la vez. Toma el entorno de la base
#      M-D v3 (base_v3.env: pool v3, dex y formato M-D). Enmienda A: una sola fuente de SP para los dos jugadores
#      (--sp-info-a/-b standard = la misma con la que se armaron los equipos de repeticiones); prior del pool apagado.
#   1. Tests y humo bajo carga (G 8 + P contra el nivel 3, 56 equipos de eval_md; registro por serie completo).
#   2. Bloque C21 = 11401–11451, los dos jugadores con equipos de eval_md (todos por semilla, con ida y vuelta).
#      Orden: primero lo que decide (GS3, GSP3, HAS3, HASP3), luego no inferioridad (GS0, GSP0, HAS0, HASP0), al final G3.
#   Registro por serie: $OUT/series/<brazo>_s<semilla>.jsonl. Estadística: gh_md_stats.py (Holm m = 5).
#   Resumen: $OUT/gh_md_summary.txt. Marca: GH_MD_DONE. Reanudable (se salta lo hecho; registrada en colas_activas.txt).
# Caché de la calculadora por corrida y borrada al terminar (regla: nunca > 250 GB).
#
#   cd ~/iapsvgc_scratch/md/IAPSVGC2022_vN && FROZEN=<sha> setsid nohup bash scripts/server/gh_md_queue.sh </dev/null >/dev/null 2>&1 &
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/gh_md}
# Los relanzamientos (resume_queues.sh tras un reinicio, vigía de caché) no pasan FROZEN: se guarda en $OUT/FROZEN.
if [ -z "${FROZEN:-}" ] && [ -s "$OUT/FROZEN" ]; then FROZEN=$(cat "$OUT/FROZEN"); fi
FROZEN=${FROZEN:?commit congelado del pre-registro §4.49 (FROZEN=<sha>)}
mkdir -p "$OUT" && echo "$FROZEN" > "$OUT/FROZEN"
PROCS=${PROCS:-28}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
MDBASE=${MDBASE:-$HOME/iapsvgc_runs/mdbase}
SEEDS=$(seq 11401 11451)
mkdir -p "$OUT"/reports "$OUT"/raw "$OUT"/series
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2|ROBUST)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT META_SP_PRIOR_POOL
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/GH_MD_DONE"; log "GH_MD_DONE $2"; exit "$1"; }
clean_ps() { pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }

log "G y H en M-D (§4.49) en $(git rev-parse --short HEAD) ($REPO), congelado $FROZEN"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if ! git merge-base --is-ancestor "$FROZEN" HEAD || ! git diff --quiet "$FROZEN" HEAD -- showdown/rl/mcts_puct \
    showdown/rl/mcts_puct_nash showdown/battle_bots/greedy_joint showdown/battle_bots/greedy_solo showdown/meta_sp_prior.py \
    showdown/regulation.py showdown/inference_sim/validated_greedy_player.py showdown/stat_inference.py showdown/inference_sim/run_robust_e2e.py \
    showdown/inference_sim/confirm_stats.py scripts/server/gh_plan_stats.py scripts/server/gh_md_stats.py; then
  finish 1 "ERROR: el código congelado cambió desde $FROZEN o no está; no se mide (pre-registro §4.49)"
fi

# 0. Espera: el corte E/F tiene que terminar bien (si falla y se relanza, se sigue esperando).
log "esperando EF_DONE ok en $EF"
until [ -e "$EF/EF_DONE" ] && grep -q "EF_DONE ok" "$EF/queue.log" 2>/dev/null; do sleep 300; done
log "EF_DONE ok encontrada: arranca"
grep -q "MDBASE_DONE ok" "$MDBASE/queue.log" 2>/dev/null && [ -s "$MDBASE/base_v3.env" ] || finish 1 "ERROR: falta la base M-D v3"
# shellcheck disable=SC1091
source "$MDBASE/base_v3.env"
export DAMAGE_CALC_PORT=8799  # enmienda A: sin META_SP_PRIOR_POOL
N_MD=$(python -c "
from showdown.inference_sim.team_factory import active_teams
print(len(active_teams('eval_md')))" 2>> "$LOG") || finish 1 "ERROR: no se puede leer eval_md"
NT=$(( N_MD - N_MD % 2 ))
[ "$NT" -ge 80 ] || finish 1 "ERROR: eval_md tiene $N_MD equipos legales (se esperaban ~92)"
log "eval_md: $N_MD equipos legales en M-D; $NT por semilla ($((NT / 2)) pares, ida y vuelta)"

clean_ps
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_mcts_own_plan.py tests/test_gh_plan_stats.py \
    tests/test_gh_md_stats.py tests/test_meta_sp_prior_pool.py tests/test_standard_sp.py tests/test_sp_info_modes.py tests/test_pilot_archetype.py tests/test_mcts_gh_ext.py \
    tests/test_joint_archetype_v3.py tests/test_mcts_puct_s3c.py tests/test_mcts_search_preview.py \
    tests/test_mcts_puct_nash_v22.py tests/test_rl_mcts_puct.py tests/test_rl_mcts_puct_nash.py > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi

# brazo -> entorno explícito (no depende de los defaults del player)
G_ENV="MCTS_PUCT_VERSION=5"
H_ENV="MCTS_NASH_VERSION=2 MCTS_NASH_MATRIX=8,6,4 MCTS_NASH_DECISION=visits MCTS_NASH_SOLVER=rm+"
arm_env() {
  case $1 in
    G3) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=0" ;;
    GS3) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=1" ;;           GS0) echo "$G_ENV MCTS_SERIES=1" ;;
    GSP3) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;; GSP0) echo "$G_ENV MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    HAS3) echo "$H_ENV PS_JOINT_ARCHETYPE=3 MCTS_ARCH=1 MCTS_SERIES=1" ;;   HAS0) echo "$H_ENV MCTS_ARCH=1 MCTS_SERIES=1" ;;
    HASP3) echo "$H_ENV PS_JOINT_ARCHETYPE=3 MCTS_ARCH=1 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    HASP0) echo "$H_ENV MCTS_ARCH=1 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    SMOKE) echo "$G_ENV PS_JOINT_ARCHETYPE=3 MCTS_SERIES=1 MCTS_OWN_PLAN=1" ;;
    *) echo "ERROR_ARM" ;;
  esac
}
run() {  # brazo semilla [args...]
  local arm=$1 seed=$2; shift 2
  local pa=mcts_puct venv; venv=$(arm_env "$arm")
  case $arm in H*) pa=mcts_puct_nash ;; esac
  local rpt="$OUT/reports/${arm}_s${seed}.txt"
  [ -s "$rpt" ] && return 0
  rm -f logs/robust_e2e_report.txt
  export ROBUST_SERIES_JSONL="$OUT/series/${arm}_s${seed}.jsonl"
  rm -f "$ROBUST_SERIES_JSONL"
  export DAMAGE_CALC_CACHE="$OUT/calc_cache_run.sqlite"
  rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
  local t0; t0=$(date +%s)
  # shellcheck disable=SC2086
  env $venv MCTS_STATS_FILE="$OUT/anomalies_${arm}.tsv" python -m showdown.inference_sim.run_robust_e2e \
    --teams "$NT" --team-split eval_md --procs "$PROCS" --seed "$seed" --restart-ps --player-a $pa \
    --player-b greedy_joint --sp-info-a standard --sp-info-b standard "$@" > "$OUT/raw/${arm}_s${seed}.txt" 2>&1
  local rc=$?
  rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm
  if [ ! -s logs/robust_e2e_report.txt ]; then
    log "ERROR: $arm s$seed rc=$rc sin reporte (ver raw/${arm}_s${seed}.txt)"; clean_ps; return 1
  fi
  cp logs/robust_e2e_report.txt "$rpt.tmp" && mv "$rpt.tmp" "$rpt"
  echo "$(( $(date +%s) - t0 ))" > "$OUT/reports/${arm}_s${seed}.sec"
  log "$arm s$seed rc=$rc $(cat "$OUT/reports/${arm}_s${seed}.sec")s $(grep -E '^(player_a_wins|series_errors|fail_bo3_inf)' "$rpt" | tr '\n' ' ')"
  clean_ps
}

# 1. Humo bajo carga (rc=1 por fallos de inferencia no detiene: se informan por especie, límite declarado en §4.49).
if [ ! -f "$OUT/HUMO_OK" ]; then
  rm -f "$OUT/reports/SMOKE_s9004.txt"
  NT_SAVE=$NT; NT=56; run SMOKE 9004 --timeout 3000; NT=$NT_SAVE
  SERR=$(grep -oE '^series_errors: *[0-9]+' "$OUT/reports/SMOKE_s9004.txt" 2>/dev/null | grep -oE '[0-9]+$')
  NREC=$(wc -l < "$OUT/series/SMOKE_s9004.jsonl" 2>/dev/null || echo 0)
  FMT=$(grep -oE '^format: *[a-z0-9]+' "$OUT/reports/SMOKE_s9004.txt" | awk '{print $2}')
  SPL=$(grep -oE '^team_split: *[a-z_]+' "$OUT/reports/SMOKE_s9004.txt" | awk '{print $2}')
  SPI=$(grep -oE '^sp_info: A=[a-z_()]+ B=[a-z_()]+' "$OUT/reports/SMOKE_s9004.txt")
  log "humo: series_errors=${SERR:-?} registros=$NREC (se esperan 56) formato=$FMT grupo=$SPL $SPI $(cat "$OUT/reports/SMOKE_s9004.sec" 2>/dev/null)s"
  [ "${SERR:-1}" = 0 ] && [ "$NREC" = 56 ] && [ "$FMT" = gen9championsvgc2026regmdbo3 ] && [ "$SPL" = eval_md ] \
    && [ "$SPI" = "sp_info: A=standard B=standard" ] \
    || finish 1 "ERROR: humo con errores, registro incompleto, fuera de M-D / eval_md o sin la fuente única de SP"
  touch "$OUT/HUMO_OK"
fi

# 2. C21.
for arm in GS3 GSP3 HAS3 HASP3 GS0 GSP0 HAS0 HASP0 G3; do
  case $arm in H*) TO=3600 ;; *) TO=2400 ;; esac
  for s in $SEEDS; do run "$arm" "$s" --timeout $TO; done
  log "brazo $arm terminado ($(ls "$OUT"/series/${arm}_s*.jsonl 2>/dev/null | wc -l) semillas)"
done
S="$OUT/gh_md_summary.txt"
python scripts/server/gh_md_stats.py "$OUT/series" > "$S" 2>> "$LOG" || finish 1 "ERROR: la estadística falla"
log "decisión: $(grep '^Decisión pre-registrada' "$S")"
finish 0 ok
