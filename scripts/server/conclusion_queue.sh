#!/bin/bash
# Conclusión 2.0 del corte del 20-12 (docs/conclusion_eval_protocol.md v2.0, fijada el 14-12-2026 antes de medir).
#
#   Todos contra todos de los 11 agentes A–K y la referencia BC, en Reg M-D con series BO3, con el pool común de 5
#   equipos (25 combinaciones por cruce, asientos alternados). Ranking de Bradley-Terry; etapa 2 con los puestos
#   contiguos (Holm). Programa: showdown.inference_sim.conclusion_eval.v2_run.
#
#   0. Espera IJK_DONE ok (cadena E/F → G/H → I/J/K → Conclusión; un método a la vez).
#   1. participants.json (checkpoints elegidos de E, F, I, J, K y BC, con md5).  2. Pruebas.  3. Humo.
#   4. Piloto (repetición 0).  5. Regla de §12: repeticiones de la etapa 1 y de la etapa 2 según el plazo.
#   6. Etapa 1.  7. Etapa 2.  8. Informe (report.md / results.json).  Marca: CONC_DONE. Reanudable.
#
#   (WT=$PWD QUEUE=scripts/server/conclusion_queue.sh OUT=~/iapsvgc_runs/conclusion MARK=~/iapsvgc_runs/conclusion/CONC_DONE \
#    nohup bash scripts/server/conclusion_queue.sh > /dev/null 2>&1 &)
#   Humo antes de lanzar, sin esperar y con checkpoints de reemplazo (no toca otras colas):
#   SMOKE_ONLY=1 WAIT=0 OUT=~/iapsvgc_runs/conc_ensayo PORT_BASE=8720 PROCS=4 CALC_PORT=8788 \
#     E_CK=… E_PV=… I_CK=… J_CK=… K_CK=… bash scripts/server/conclusion_queue.sh
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/conclusion}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
IJK=${IJK:-$HOME/iapsvgc_runs/ijk_corte}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
MDBASE=${MDBASE:-$HOME/iapsvgc_runs/mdbase}
WAIT=${WAIT:-1}
SMOKE_ONLY=${SMOKE_ONLY:-0}
PROCS=${PROCS:-12}
PORT_BASE=${PORT_BASE:-8620}
CALC_PORT=${CALC_PORT:-8799}
CACHE_GB=${CACHE_GB:-120}
DEADLINE=${DEADLINE:-2026-12-19 18:00}   # fin de la etapa 2; deja el último día para analizar y documentar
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
finish() { touch "$OUT/CONC_DONE"; log "CONC_DONE $2"; exit "$1"; }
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

log "Conclusión 2.0 en $(git rev-parse --short HEAD) ($REPO); WAIT=$WAIT SMOKE_ONLY=$SMOKE_ONLY PROCS=$PROCS plazo=$DEADLINE"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ "$WAIT" = 1 ]; then
  while [ ! -e "$IJK/IJK_DONE" ]; do sleep 300; done
  grep -q "IJK_DONE ok" "$IJK/queue.log" || finish 1 "ERROR: I/J/K no terminó bien"
  log "I/J/K terminó"
fi
[ -s "$MDBASE/base_v3.env" ] || finish 1 "ERROR: falta base_v3.env"
# shellcheck disable=SC1091
source "$MDBASE/base_v3.env"
export PREVIEW_VOCAB=md2 POKEMON_MODE=$FMT PS_TEAM_SPLIT=train DAMAGE_CALC_PORT="$CALC_PORT" \
  DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PPO_DEVICE=cpu DDQN_DEVICE=cpu
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
read -r _PV_CUR TR_SUP < <(python -c "import json; d=json.load(open('$MD1/decision.json')); print(d['preview_tr_curriculum'], d['tr_support'])")
PORTS=()
for p in $(seq "$PORT_BASE" $((PORT_BASE + 40))); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$PROCS" ] && break; done
[ ${#PORTS[@]} -ge "$PROCS" ] || finish 1 "ERROR: solo ${#PORTS[@]} puertos libres desde $PORT_BASE"
PORTS_CSV=$(IFS=,; echo "${PORTS[*]}")

# 1. Participantes (checkpoints de las colas anteriores; en el humo se pueden reemplazar por variables).
if [ ! -s "$OUT/participants.json" ]; then
  if [ -s "$EF/ef.env" ]; then
    # shellcheck disable=SC1091
    source "$EF/ef.env"
  fi
  if [ -s "$IJK/ijk.env" ]; then
    # shellcheck disable=SC1091
    source "$IJK/ijk.env"
  fi
  export E_CK=${E_CK:-${EF_E_CK:-}} E_PV=${E_PV:-${EF_E_PREVIEW:-}} F_CK=${F_CK:-${EF_F_CK:-}} F_PV=${F_PV:-${EF_F_PREVIEW:-}}
  export I_CK=${I_CK:-${IJK_I_CK:-}} J_CK=${J_CK:-${IJK_J_CK:-}} K_CK=${K_CK:-${IJK_K_CK:-}}
  export I_REP=${I_REP:-${IJK_I_REP:-}} J_REP=${J_REP:-${IJK_J_REP:-}} K_REP=${K_REP:-${IJK_K_REP:-}}
  export BC_CK=$MDBASE_BC BC_PV=$MDBASE_BC_PREVIEW TR_SUP
  python - "$OUT/participants.json" <<'PY' || finish 1 "ERROR: participants.json"
import hashlib, json, os, sys
e = os.environ
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
def rl(pid, name, kind, ck, pv, rep=''):
    for f in (ck, pv):
        if not f or not os.path.isfile(f):
            raise SystemExit(f'{pid}: falta {f!r}')
    row = {'id': pid, 'name': name, 'kind': kind, 'checkpoint': ck, 'preview_checkpoint': pv,
           'preview_kind': 'team_preview_ppo', 'md5': md5(ck), 'md5_preview': md5(pv)}
    if rep and os.path.isfile(rep):
        row['repertorio'] = rep
        row['md5_repertorio'] = md5(rep)
    return row
parts = [
    {'id': 'A', 'name': 'A · aleatorio', 'kind': 'random'},
    {'id': 'B', 'name': 'B · greedy individual', 'kind': 'greedy_solo'},
    {'id': 'C', 'name': 'C · greedy conjunto', 'kind': 'greedy_joint'},
    {'id': 'D', 'name': 'D · expectimax bayesiano', 'kind': 'expectimax_bayesian'},
    rl('E', 'E · PPO + DDQN', 'ddqn', e['E_CK'], e['E_PV']),
    rl('F', 'F · PPO + PPO', 'ppo', e['F_CK'], e['F_PV']),
    {'id': 'G', 'name': 'G · MCTS-PUCT (G 8)', 'kind': 'mcts_puct', 'env': {'MCTS_PUCT_VERSION': '5'}},
    {'id': 'H', 'name': 'H · MCTS-PUCT Nash (H 2.3)', 'kind': 'mcts_puct_nash',
     'env': {'MCTS_NASH_VERSION': '2', 'MCTS_NASH_MATRIX': '8,6,4', 'MCTS_NASH_DECISION': 'visits', 'MCTS_NASH_SOLVER': 'rm+'}},
    rl('I', 'I · QD-PPO', 'qd', e['I_CK'], e['F_PV'], e.get('I_REP', '')),
    rl('J', 'J · QD-PGA', 'qd', e['J_CK'], e['F_PV'], e.get('J_REP', '')),
    rl('K', 'K · QD-PPGA', 'qd', e['K_CK'], e['F_PV'], e.get('K_REP', '')),
    {'id': 'BC', 'name': 'BC · referencia (fuera de A–K)', 'kind': 'human_bc', 'checkpoint': e['BC_CK'], 'md5': md5(e['BC_CK']),
     'env': {'HUMAN_BC_CHECKPOINT': e['BC_CK'], 'HUMAN_BC_TEMPERATURE': '0', 'HUMAN_BC_TOP_P': '1', 'HUMAN_BC_PLAN': 'tr',
             'HUMAN_BC_PREVIEW_MODE': 'arq', 'HUMAN_BC_PREVIEW': e['BC_PV'], 'HUMAN_BC_TR_SUPPORT': e['TR_SUP']}},
]
json.dump({'nota': 'Conclusión 2.0 (corte 20-12): lista congelada antes de la primera serie', 'participants': parts},
          open(sys.argv[1], 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
PY
  log "participants.json: $(python -c "import json; print(' '.join(p['id'] + ':' + p['kind'] for p in json.load(open('$OUT/participants.json'))['participants']))")"
fi

RUN=(python -m showdown.inference_sim.conclusion_eval.v2_run --out "$OUT" --pool "$POOL5" --ports "$PORTS_CSV" --format "$FMT")

# 2. Pruebas.
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_conclusion_v2.py tests/test_conclusion_eval.py \
    tests/test_own_team_pool.py > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi

# 3. Humo: cada participante juega al menos un bloque corto (2 series por asiento) y nadie falla al decidir.
if [ ! -f "$OUT/HUMO_OK" ]; then
  SMOKE_PAIRS=${SMOKE_PAIRS:-0-11,1-6,2-7,3-4,5-8,9-10,5-11,6-7}
  "${RUN[@]}" --stage smoke --start-ps --smoke-pairs "$SMOKE_PAIRS" > "$OUT/smoke.txt" 2>&1
  rc=$?; log "humo rc=$rc"; clean_ps
  python - "$OUT" <<'PY' || finish 1 "ERROR: comprobación del humo (ver humo.txt)"
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
from showdown.inference_sim.conclusion_eval.v2_run import load_done, load_participants
parts = load_participants(out / 'participants.json')
recs = [r for r in load_done(out).values() if r['stage'] == 'smoke']
blocks = [json.loads(x) for x in (out / 'blocks.jsonl').read_text().splitlines() if x.strip()]
bad, notes = [], []
played = {p['id']: 0 for p in parts}
for r in recs:
    if r['status'] == 'ok':
        played[r['id_i']] += 1
        played[r['id_j']] += 1
    else:
        bad.append(f"serie fallida {r['key']}: {r['error']}")
for p, n in played.items():
    if n == 0:
        bad.append(f'{p}: no jugó ninguna serie')
exc, dec, tmo = {}, {}, {}
for b in blocks:
    if b['block'][0] != 'smoke':
        continue
    if b.get('error'):
        bad.append(f"bloque {b['block']}: {b['error']}")
    for x, st in (b.get('stats') or {}).items():
        exc[x] = exc.get(x, 0) + int(st.get('excepciones') or 0) + int(st.get('errores_memoria') or 0)
        dec[x] = dec.get(x, 0) + int(st.get('decisiones') or 0)
        tmo[x] = tmo.get(x, 0) + int(st.get('tiempos_agotados') or 0)
for x, n in exc.items():
    if n:
        bad.append(f'{x}: {n} excepciones al decidir o en la memoria de serie')
for x, n in tmo.items():
    if n > 0.05 * max(dec.get(x, 0), 1):
        bad.append(f'{x}: {n} de {dec.get(x, 0)} decisiones con tiempo agotado (jugada por defecto)')
seats = {r['p1'] for r in recs}
notes.append(f'series {len(recs)}, jugadas por participante {played}, asientos p1 {sorted(seats)}')
notes.append(f'decisiones contadas {dec}; tiempos agotados {tmo}')
notes.append('segundos por serie: ' + ', '.join(f"{r['id_i']}-{r['id_j']} {r['sec']:.0f}" for r in recs if r['status'] == 'ok'))
(out / 'humo.txt').write_text('\n'.join(notes + ['FALLOS:'] + bad) + '\n', encoding='utf-8')
sys.exit(1 if bad else 0)
PY
  touch "$OUT/HUMO_OK"; log "humo ok; $(head -1 "$OUT/humo.txt")"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 4. Piloto: repetición 0 de todas las combinaciones (cuenta como parte de la etapa 1).
if [ ! -s "$OUT/pilot_wall.json" ]; then
  "${RUN[@]}" --stage pilot --start-ps >> "$OUT/run.txt" 2>&1
  rc=$?; log "piloto rc=$rc $(cat "$OUT/pilot_wall.json" 2>/dev/null)"; clean_ps; cache_guard
  [ $rc = 0 ] || finish 1 "ERROR: piloto"
fi

# 5. Regla de §12 (fijada): repeticiones de la etapa 1 y de la etapa 2 según el tiempo medido y el plazo.
if [ ! -s "$OUT/plan.json" ]; then
  python - "$OUT" "$DEADLINE" <<'PY' || finish 1 "ERROR: plan de repeticiones"
import json, sys, time
from datetime import datetime
from pathlib import Path
from showdown.inference_sim.conclusion_eval.v2_run import choose_reps
out, deadline = Path(sys.argv[1]), datetime.strptime(sys.argv[2], '%Y-%m-%d %H:%M').timestamp()
w = json.load(open(out / 'pilot_wall.json'))['wall_s']
unit = w * 11.0 / 66.0          # 1 repetición de los 11 pares contiguos ≈ 11/66 del piloto
plan = choose_reps(w, now=time.time(), deadline=deadline, stage2_s_per_rep_unit=unit)
plan.update({'pilot_wall_s': w, 'stage2_unit_s': unit, 'deadline': sys.argv[2]})
json.dump(plan, open(out / 'plan.json', 'w'), indent=2)
print(plan)
PY
  log "plan: $(cat "$OUT/plan.json" | tr -d '\n ')"
fi
REPS=$(python -c "import json; print(json.load(open('$OUT/plan.json'))['reps'])")
S2=$(python -c "import json; print(json.load(open('$OUT/plan.json'))['stage2_reps'])")

# 6. Etapa 1.
if [ ! -s "$OUT/stage1_wall.json" ]; then
  "${RUN[@]}" --stage stage1 --reps "$REPS" --start-ps >> "$OUT/run.txt" 2>&1
  rc=$?; log "etapa 1 rc=$rc $(cat "$OUT/stage1_wall.json" 2>/dev/null)"; clean_ps; cache_guard
  [ $rc = 0 ] || finish 1 "ERROR: etapa 1"
fi

# 7. Etapa 2 (pares contiguos, bloques nuevos).
if [ "$S2" -gt 0 ] && [ ! -s "$OUT/stage2_wall.json" ]; then
  "${RUN[@]}" --stage stage2 --stage2-reps "$S2" --start-ps >> "$OUT/run.txt" 2>&1
  rc=$?; log "etapa 2 rc=$rc $(cat "$OUT/stage2_wall.json" 2>/dev/null)"; clean_ps; cache_guard
  [ $rc = 0 ] || finish 1 "ERROR: etapa 2"
elif [ "$S2" = 0 ]; then
  log "etapa 2 no corre: no entra antes del plazo (regla de §12)"
fi

# 8. Informe.
python -m showdown.inference_sim.conclusion_eval.v2_run --out "$OUT" --stage report > "$OUT/report.log" 2>&1 \
  || finish 1 "ERROR: el informe falla (ver report.log)"
log "informe listo: $(grep -m1 '^| 1 |' "$OUT/report.md")"
finish 0 ok
