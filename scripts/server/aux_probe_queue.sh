#!/bin/bash
# SONDA AUXILIAR DE LA FASE 3 (protocolo §4.24, H-M1), descriptiva: ¿el brazo M usa la memoria de serie?
# Corre DESPUÉS de mem_queue.sh (espera MEM_DONE) y escribe en la misma carpeta de salida:
#   - diag/aux_<fam>_M_s<k>.json: policy_diag --series --aux con los checkpoints M, 80 series contra joint, nivel 3
#     y nivel 4 (mismas semillas de serie que ser_*): acierto de la cabeza auxiliar en la partida 1 frente a las 2–3;
#   - aux_probe_report.md (scripts/analysis/aux_probe_report.py);
#   - mem_report.md regenerado con el script actual (agrega la tabla de hábitos); el original queda como
#     mem_report_cola.md.
# No toca las pruebas TM / NM. Marca: AUXP_DONE.
#
#   PREVLOG=~/iapsvgc_runs/mem/queue.log PREVMARK=MEM_DONE JOBS=6 bash scripts/server/aux_probe_queue.sh ~/iapsvgc_runs/mem
set -u
OUT=${1:-$HOME/iapsvgc_runs/mem}
JOBS=${JOBS:-6}
PREVLOG=${PREVLOG:-$OUT/queue.log}
PREVMARK=${PREVMARK:-MEM_DONE}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
mkdir -p "$OUT"/diag
source ~/miniconda3/etc/profile.d/conda.sh; conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1 PS_RL_STRICT=1
unset RL_MASK_ALLY_DAMAGE RL_SYM_AUG RL_HOLDOUT_VAL RL_TRAIN_SUBSET RL_FOE_SYNTH PREVIEW_FORCE_ORDER PS_JOINT_ARCHETYPE \
  PPO_FOE_CHECKPOINTS PPO_FOE_PREVIEW RL_OBS_ABILITIES RL_OBS_CALC PREVIEW_SAMPLE PREVIEW_TEMPERATURE PS_TEAM_SPLIT \
  RL_OBS_SERIES_MEMORY RL_MASK_PROTECT_STREAK RL_SERIES_BO3 PREVIEW_SERIES_CONDITION PREVIEW_KIND RL_PREVIEW_SEARCH \
  L4_STATS_FILE RL_ARQ4_WEIGHTS RL_AUX_TARGETS
export DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/aux_probe_queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
kill_port() {
  pkill -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
TEAM=showdown/rl/data/ddqn_team.txt

log "esperando $PREVMARK ($PREVLOG)"
until tail -n 1 "$PREVLOG" 2>/dev/null | grep -q " $PREVMARK\$"; do sleep 120; done
log "inicio commit $(git rev-parse --short HEAD); JOBS=$JOBS"
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_aux_probe.py tests/test_mem_report.py \
  tests/test_aux_targets.py > "$OUT/aux_probe_tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/aux_probe_tests.txt"))"
[ $rc = 0 ] || { log "ERROR: tests fallan; se detiene"; log "AUXP_DONE"; exit 1; }

probe() {  # puerto familia semilla
  local port=$1 fam=$2 s=$3 name="aux_${2}_M_s${3}" ck="$OUT/${2}_M_s${3}/final.pt"
  [ -s "$OUT/diag/$name.json" ] && { log "$name ya hecho (reanudación)"; return; }
  [ -f "$ck" ] || { log "$name: falta $ck"; return; }
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval python -m showdown.rl.ddqn.policy_diag --agent "$fam" --checkpoint "$ck" --port "$port" \
    --agent-team $TEAM --preview-checkpoint "$PV" --mask-protect 1 \
    --foes greedy_joint,greedy_joint_arq3,greedy_joint_arq4 --series --games 80 --aux \
    --out "$OUT/diag/$name.json" > "$OUT/diag/$name.txt" 2>&1
  log "$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
i=0
for fam in ppo ddqn; do for s in 0 1 2; do
  probe $((8520 + i)) "$fam" "$s" &
  i=$((i + 1))
  if [ "$i" -ge "$JOBS" ]; then wait; i=0; fi
done; done
wait
log "sondas terminadas"
python scripts/analysis/aux_probe_report.py "$OUT" > "$OUT/aux_probe_report.err" 2>&1
log "informe de la sonda rc=$?"
[ -f "$OUT/mem_report.md" ] && [ ! -f "$OUT/mem_report_cola.md" ] && cp "$OUT/mem_report.md" "$OUT/mem_report_cola.md"
python scripts/analysis/mem_report.py "$OUT" > "$OUT/mem_report_v2.err" 2>&1
log "mem_report regenerado (con hábitos) rc=$?"
log "AUXP_DONE"
