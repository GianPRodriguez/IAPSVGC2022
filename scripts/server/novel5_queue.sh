#!/bin/bash
# Equipos nuevos (protocolo §4.57, fijado el 22-12-2026 antes de medir): ¿la ventaja de F e I sobre G en la Conclusión
# 2.0 viene de pilotar los 5 equipos con los que entrenaron?
#
#   Mismo programa y mismos participantes que la Conclusión 2.0 (F, G, I con sus checkpoints y md5), 3 cruces
#   (F–G, F–I, G–I), 25 combinaciones × 32 repeticiones = 800 series por cruce, en dos condiciones:
#     p5 = el pool de 5 (~/iapsvgc_data/pool5);  n5 = 5 equipos nunca vistos (eval_md del pool v3, regla fija).
#   0. Elección de n5 (novel5 --select).  1. participants.json.  2. Pruebas.  3. Humo en n5.  4. p5.  5. n5.
#   6. Informe (novel5.md / novel5.json).  Marca: NOVEL5_DONE. Reanudable.
#
#   (WT=$PWD OUT=~/iapsvgc_runs/novel5 nohup bash scripts/server/novel5_queue.sh > /dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/novel5}
CONC=${CONC:-$HOME/iapsvgc_runs/conclusion}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
NEW5=${NEW5:-$HOME/iapsvgc_data/pool_new5}
MDBASE=${MDBASE:-$HOME/iapsvgc_runs/mdbase}
SMOKE_ONLY=${SMOKE_ONLY:-0}
PROCS=${PROCS:-16}
PORT_BASE=${PORT_BASE:-8640}
CALC_PORT=${CALC_PORT:-8797}
CACHE_GB=${CACHE_GB:-120}
REPS=${REPS:-33}            # etapa 1 de v2_run: repeticiones 1…32 = 32 por combinación (800 series por cruce)
FMT=gen9championsvgc2026regmdbo3
mkdir -p "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2|QD)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/NOVEL5_DONE"; log "NOVEL5_DONE $2"; exit "$1"; }
kill_port() {
  pkill -u "$(whoami)" -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -u "$(whoami)" -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
clean_ps() { local p; for p in "${PORTS[@]}"; do kill_port "$p"; done; sleep 5; }
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}
port_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }

log "equipos nuevos (§4.57) en $(git rev-parse --short HEAD) ($REPO); PROCS=$PROCS REPS=$REPS SMOKE_ONLY=$SMOKE_ONLY"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
[ -s "$MDBASE/base_v3.env" ] || finish 1 "ERROR: falta base_v3.env"
# shellcheck disable=SC1091
source "$MDBASE/base_v3.env"      # la misma base que la Conclusión 2.0 (pool v3 con el que entrenaron F e I)
export PREVIEW_VOCAB=md2 POKEMON_MODE=$FMT PS_TEAM_SPLIT=train DAMAGE_CALC_PORT="$CALC_PORT" \
  DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PPO_DEVICE=cpu DDQN_DEVICE=cpu
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
PORTS=()
for p in $(seq "$PORT_BASE" $((PORT_BASE + 40))); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$PROCS" ] && break; done
[ ${#PORTS[@]} -ge "$PROCS" ] || finish 1 "ERROR: solo ${#PORTS[@]} puertos libres desde $PORT_BASE"
PORTS_CSV=$(IFS=,; echo "${PORTS[*]}")

# 0. Los 5 equipos nuevos (fuera del repositorio: salen de repeticiones).
if [ "$(ls "$NEW5"/*.txt 2>/dev/null | wc -l)" != 5 ]; then
  python -m showdown.inference_sim.conclusion_eval.novel5 --select --pool5 "$POOL5" --out "$NEW5" > "$OUT/select.txt" 2>&1 \
    || finish 1 "ERROR: elección de los equipos nuevos (ver select.txt)"
  log "equipos nuevos: $(tail -1 "$OUT/select.txt")"
fi
python - "$NEW5" <<'PY' || finish 1 "ERROR: los equipos nuevos no son 5 clases distintas"
import sys
from showdown.inference_sim.conclusion_eval.v2_run import load_pool
_t, cls = load_pool(__import__('pathlib').Path(sys.argv[1]))
assert len(set(cls)) == 5, cls
print(cls)
PY

# 1. Participantes: F, G e I tal como jugaron la Conclusión 2.0 (se comprueba el md5 de cada checkpoint).
if [ ! -s "$OUT/participants.json" ]; then
  python - "$CONC/participants.json" "$OUT/participants.json" <<'PY' || finish 1 "ERROR: participants.json"
import hashlib, json, sys
src = json.load(open(sys.argv[1], encoding='utf-8'))['participants']
by = {p['id']: p for p in src}
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
parts = [by['F'], by['G'], by['I']]
for p in parts:
    for k, m in (('checkpoint', 'md5'), ('preview_checkpoint', 'md5_preview'), ('repertorio', 'md5_repertorio')):
        if p.get(k) and p.get(m) and md5(p[k]) != p[m]:
            raise SystemExit(f"{p['id']}: {k} cambió desde la Conclusión")
json.dump({'nota': '§4.57: F, G e I de la Conclusión 2.0, sin cambios', 'participants': parts},
          open(sys.argv[2], 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
PY
  log "participants.json: F G I (md5 iguales a la Conclusión)"
fi
for c in p5 n5; do mkdir -p "$OUT/$c"; cp -n "$OUT/participants.json" "$OUT/$c/participants.json"; done

# 2. Pruebas.
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_novel5.py tests/test_conclusion_v2.py > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi

run() {  # $1 = condición, $2 = carpeta del pool, resto = argumentos de v2_run
  local c=$1 pool=$2; shift 2
  python -m showdown.inference_sim.conclusion_eval.v2_run --out "$OUT/$c" --pool "$pool" --ports "$PORTS_CSV" \
    --format "$FMT" "$@"
}

# 3. Humo en n5 (equipos nuevos): los 3 cruces, 2 series por asiento, sin fallos ni excepciones.
if [ ! -f "$OUT/HUMO_OK" ]; then
  run n5 "$NEW5" --stage smoke --start-ps --smoke-pairs 0-1,0-2,1-2 > "$OUT/smoke.txt" 2>&1
  rc=$?; log "humo rc=$rc"; clean_ps
  python - "$OUT/n5" <<'PY' || finish 1 "ERROR: humo (ver smoke.txt y n5/blocks.jsonl)"
import json, sys
from pathlib import Path
from showdown.inference_sim.conclusion_eval.v2_run import load_done
out = Path(sys.argv[1])
recs = [r for r in load_done(out).values() if r['stage'] == 'smoke']
bad = [r['key'] for r in recs if r['status'] != 'ok']
for b in (json.loads(x) for x in (out / 'blocks.jsonl').read_text().splitlines() if x.strip()):
    if b.get('error'):
        bad.append(str(b['error']))
    for x, st in (b.get('stats') or {}).items():
        if int(st.get('excepciones') or 0) or int(st.get('errores_memoria') or 0):
            bad.append(f'{x}: excepciones')
print(len(recs), bad)
sys.exit(1 if bad or len(recs) < 6 else 0)
PY
  touch "$OUT/HUMO_OK"; log "humo ok"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 4–5. Las dos condiciones.
for c in p5 n5; do
  if [ ! -s "$OUT/$c/stage1_wall.json" ]; then
    pool=$POOL5; [ "$c" = n5 ] && pool=$NEW5
    run "$c" "$pool" --stage stage1 --reps "$REPS" --start-ps >> "$OUT/run_$c.txt" 2>&1
    rc=$?; log "$c rc=$rc $(cat "$OUT/$c/stage1_wall.json" 2>/dev/null)"; clean_ps; cache_guard
    [ $rc = 0 ] || finish 1 "ERROR: condición $c"
  fi
done

# 6. Informe.
python -m showdown.inference_sim.conclusion_eval.novel5 --analyze --p5 "$OUT/p5" --n5 "$OUT/n5" --dest "$OUT" \
  > "$OUT/report.log" 2>&1 || finish 1 "ERROR: el informe falla (ver report.log)"
log "informe: $(grep -E '^\| R-NV' "$OUT/novel5.md" | tr '\n' ' ')"
finish 0 ok
