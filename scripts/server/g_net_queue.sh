#!/bin/bash
# G guiado por la red de F (protocolo §4.64). PREPARADA, NO ENCOLADA. Sin entrenamiento y sin autojuego.
#   GS = G 8. GN = G 8 con la política de F mezclada en el prior de la raíz (MCTS_NET). Sufijo 3 / 0 = nivel del joint rival.
#   0. espera $WAIT_MARK (si se da)  1. pruebas  2. humo  3. piloto del peso en val  4. cuatro brazos en eval_md  5. informe
#   Marca: GNET_DONE. Reanudable. F_NEXT = f_next.env de §4.61 / §4.63 (F_CK y BASE_ENV); sin él, F' y la base v5.
#
#   WAIT_MARK=~/iapsvgc_runs/f_ancla/FBC_DONE F_NEXT=~/iapsvgc_runs/f_ancla/f_next.env bash scripts/server/g_net_queue.sh
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/g_net}
WAIT_MARK=${WAIT_MARK:-}
F_NEXT=${F_NEXT:-}
F_CK=${F_CK:-$HOME/iapsvgc_runs/mega_fix/mega/final.pt}
BASE_ENV=${BASE_ENV:-$HOME/iapsvgc_runs/mdbase5/base_v5.env}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
PROCS=${PROCS:-28}
PESOS=(0.25 0.5 0.75)
SEEDS_W=$(seq 9101 9104)          # piloto, equipos val
SEEDS=$(seq 11501 11534)          # bloque C22, equipos eval_md
CACHE_GB=${CACHE_GB:-120}
mkdir -p "$OUT"/reports "$OUT"/raw "$OUT"/series "$OUT"/piloto "$OUT"/humo
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2|ROBUST)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT META_SP_PRIOR_POOL
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/GNET_DONE"; log "GNET_DONE $2"; exit "$1"; }
clean_ps() { pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }   # corre sola: un método a la vez
apartar() { [ -e "$1" ] && mv "$1" "$1.parcial_$(date +%s)"; return 0; }   # restos de un intento a medias: se renombran
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}

log "G con la red de F (§4.64) en $(git rev-parse --short HEAD) ($REPO)"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ -n "$WAIT_MARK" ]; then
  while [ ! -e "$WAIT_MARK" ]; do sleep 600; done
  grep -q "$(basename "$WAIT_MARK") ok" "$(dirname "$WAIT_MARK")/queue.log" || finish 1 "ERROR: la cola anterior no terminó bien"
fi
if [ -n "$F_NEXT" ]; then
  # shellcheck disable=SC1090
  source "$F_NEXT" || finish 1 "ERROR: falta $F_NEXT"
fi
[ -s "$F_CK" ] || finish 1 "ERROR: falta $F_CK"
# shellcheck disable=SC1090
source "$BASE_ENV" || finish 1 "ERROR: falta $BASE_ENV"
export DAMAGE_CALC_PORT=8799 DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PS_TEAM_EXCLUDE_DIR="$POOL5" OMP_NUM_THREADS=1
n_par() { python -c "
from showdown.inference_sim.team_factory import active_teams
n = len(active_teams('$1')); print(n - n % 2)" 2>> "$LOG"; }
NT=$(n_par eval_md) && NV=$(n_par val) || finish 1 "ERROR: no se pueden leer los equipos"
[ "$NT" -ge 60 ] && [ "$NV" -ge 10 ] || finish 1 "ERROR: pocos equipos (eval_md $NT, val $NV)"
log "red: $F_CK; equipos por semilla: eval_md $NT, val $NV"

if [ ! -f "$OUT/TESTS_OK" ]; then
  pids=(); rc=0
  for t in test_mcts_net_guide test_mcts_net_report test_mcts_gh_ext test_mcts_puct_s3c test_rl_mcts_puct test_joint_archetype_v3; do
    env -u PS_TEAM_POOL -u PS_POOL_V3_DIR -u PS_TEAM_MD_PROB -u PS_TEAM_EXCLUDE_DIR OMP_NUM_THREADS=2 python -m pytest -q \
      -p no:cacheprovider "tests/$t.py" > "$OUT/$t.txt" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "tests rc=$rc"; [ $rc = 0 ] || finish 1 "ERROR: tests fallan (ver test_*.txt)"
  touch "$OUT/TESTS_OK"
fi

run() {  # carpeta brazo semilla grupo equipos peso
  local dir=$1 arm=$2 seed=$3 split=$4 n=$5 w=$6 id="$1_$2_s$3" envs="MCTS_PUCT_VERSION=5 MCTS_SERIES=1" t0=$SECONDS rc
  local rpt="$OUT/reports/$id.txt" stamp="$OUT/.inicio"
  [ -s "$rpt" ] && return 0
  case $arm in GS0 | GN0) ;; *) envs="$envs PS_JOINT_ARCHETYPE=3" ;; esac
  case $arm in GS*) ;; *) envs="$envs MCTS_NET=$F_CK MCTS_NET_PRIOR_W=$w" ;; esac
  apartar "$OUT/$dir/${arm}_s$seed.jsonl"; touch "$stamp"; sleep 1
  # shellcheck disable=SC2086
  env $envs ROBUST_SERIES_JSONL="$OUT/$dir/${arm}_s$seed.jsonl" MCTS_STATS_FILE="$OUT/anomalias_${dir}_$arm.tsv" \
    timeout 5400 python -m showdown.inference_sim.run_robust_e2e --teams "$n" --team-split "$split" --procs "$PROCS" --seed "$seed" \
    --restart-ps --player-a mcts_puct --player-b greedy_joint --sp-info-a standard --sp-info-b standard --timeout 2400 \
    > "$OUT/raw/$id.txt" 2>&1
  rc=$?; clean_ps; cache_guard
  if [ ! logs/robust_e2e_report.txt -nt "$stamp" ]; then log "ERROR: $id rc=$rc sin reporte"; return 1; fi
  cp logs/robust_e2e_report.txt "$rpt"
  log "$id rc=$rc $((SECONDS - t0)) s $(grep -E '^(player_a_wins|series_errors)' "$rpt" | tr '\n' ' ')"
}
sin_red() { cat "$OUT"/anomalias_*.tsv 2>/dev/null | grep -c "^net_prior"; }     # decisiones en que la red falló

if [ ! -f "$OUT/HUMO_OK" ]; then
  run humo GN3 9100 val "$NV" 0.5; run humo GS3 9100 val "$NV" 0.5
  for a in GN3 GS3; do
    [ "$(grep -oE '^series_errors: *[0-9]+' "$OUT/reports/humo_${a}_s9100.txt" | grep -oE '[0-9]+$')" = 0 ] || finish 1 "ERROR: humo $a con errores"
    [ "$(wc -l < "$OUT/humo/${a}_s9100.jsonl")" = "$NV" ] || finish 1 "ERROR: humo $a con el registro incompleto"
  done
  [ "$(sin_red)" = 0 ] || finish 1 "ERROR: humo: la red falló en $(sin_red) decisiones (ver anomalias_*.tsv)"
  touch "$OUT/HUMO_OK"; log "humo ok"
fi

if [ ! -s "$OUT/PESO" ]; then
  for s in $SEEDS_W; do for w in "${PESOS[@]}"; do run piloto "W$w" "$s" val "$NV" "$w" || run piloto "W$w" "$s" val "$NV" "$w"; done; done
  python -m showdown.rl.mcts_puct.net_report peso "$OUT" "${PESOS[@]}" > "$OUT/PESO" 2>> "$LOG" || finish 1 "ERROR: elección del peso"
  log "peso de la red: $(cat "$OUT/PESO")"
fi
W=$(cat "$OUT/PESO")

for lv in 3 0; do for s in $SEEDS; do for a in GS GN; do
  run series "$a$lv" "$s" eval_md "$NT" "$W" || run series "$a$lv" "$s" eval_md "$NT" "$W" || finish 1 "ERROR: $a$lv s$s falla dos veces"
done; done; done
log "decisiones en que la red falló y G usó su prior de siempre: $(sin_red)"
python -m showdown.rl.mcts_puct.net_report "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep Decisión "$OUT/g_net.md")"
finish 0 ok
