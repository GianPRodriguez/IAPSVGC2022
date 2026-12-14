#!/bin/bash
# Corte del 20-12, fase I/J/K (protocolo §4.55, fijado el 14-12-2026 antes de medir; decisión del usuario del 14-12).
#
#   I (QD-PPO), J (QD-PGA), K (QD-PPGA) y el control (el mismo PPO que sigue entrenando, sin archivo) parten del F del
#   corte (combate y vista previa elegidos por val en corte_ef), con el pool de 5 como equipo propio, el mosaico de
#   rivales `bcmd` (BC m3 de compañero, con el currículo de TR del F del corte), 1 semilla y +1M pasos cada uno.
#   Elección del desplegado como en la etapa 0 de §4.50 (10 élites, 400 partidas generales + 200 por arquetipo;
#   repertorio por arquetipo solo si la especialista supera al mejor agente único con partidas nuevas).
#   Sin regla de adopción: cada QD frente al control se informa como análisis (N2a en eval_md y en eval, N2b, clases
#   descriptivas) y llena el FODA. La etapa 2 de §4.50 (réplica) no corre: no hay el margen que pide §4.54.
#
#   0. Espera EF_DONE ok (corte_ef) y GH_MD_DONE (un método a la vez).  1. Pruebas.  2. Humo en vivo de los 4.
#   3. Control, I, J y K (en serie).  4. Evaluación pareada.  5. Informe (ijk.md / ijk.json / ijk.env).
#   Marca: IJK_DONE. Reanudable (se salta lo hecho; registrar en colas_activas.txt).
#
#   (WT=$PWD QUEUE=scripts/server/ijk_corte_queue.sh OUT=~/iapsvgc_runs/ijk_corte MARK=~/iapsvgc_runs/ijk_corte/IJK_DONE \
#    nohup bash scripts/server/ijk_corte_queue.sh > /dev/null 2>&1 &)
#   Ensayo antes de lanzar (solo pruebas y humo, sin esperar y sin tocar otras colas):
#   SMOKE_ONLY=1 WAIT=0 OUT=~/iapsvgc_runs/ijk_ensayo CALC_PORT=8789 BASE_PORT=8700 bash scripts/server/ijk_corte_queue.sh
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/ijk_corte}
EF=${EF:-$HOME/iapsvgc_runs/corte_ef}
GH=${GH:-$HOME/iapsvgc_runs/gh_md}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
MDBASE=${MDBASE:-$HOME/iapsvgc_runs/mdbase}
WAIT=${WAIT:-1}
SMOKE_ONLY=${SMOKE_ONLY:-0}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
CALC_PORT=${CALC_PORT:-8799}
BASE_PORT=${BASE_PORT:-8600}   # servidores de Showdown de los entrenamientos (16 puertos desde aquí)
NENV=${NENV:-32}
T_EXTRA=${T_EXTRA:-1000000}
G_RULE=${G_RULE:-160}    # N2a por clase y rival (eval_md y eval), como el corte de E/F
G_NB=${G_NB:-240}        # N2b por rival
G_DESC=${G_DESC:-80}     # clases sin regla (descriptivo)
SEED_BASE=${SEED_BASE:-70000}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
mkdir -p "$OUT/diag"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/IJK_DONE"; log "IJK_DONE $2"; exit "$1"; }
kill_port() {
  pkill -u "$(whoami)" -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -u "$(whoami)" -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
}
clean_ps() {  # solo los puertos de esta cola: nunca los de otra cola que esté corriendo
  local p
  for p in $(seq "$BASE_PORT" $((BASE_PORT + 15))); do kill_port "$p"; done
  sleep 5
}
cache_guard() {
  local gb; gb=$(du -BG "$DAMAGE_CALC_CACHE" 2>/dev/null | cut -f1 | tr -dc 0-9)
  if [ -n "$gb" ] && [ "$gb" -ge "$CACHE_GB" ]; then
    rm -f "$DAMAGE_CALC_CACHE" "$DAMAGE_CALC_CACHE"-wal "$DAMAGE_CALC_CACHE"-shm; log "caché de ${gb} GB borrada"
  fi
}
pick_gpu() {  # con NVML roto nvidia-smi escribe el error en stdout: solo índices numéricos
  local g; g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | grep -E '^ *[0-9]+, *[0-9]+ *$' \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  [[ "$g" =~ ^[0-9]+$ ]] || g=0
  echo "$g"
}
port_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }
jget() { python -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

log "corte 20-12, I/J/K en $(git rev-parse --short HEAD) ($REPO); WAIT=$WAIT SMOKE_ONLY=$SMOKE_ONLY T_EXTRA=$T_EXTRA NENV=$NENV"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
if [ "$WAIT" = 1 ]; then
  while [ ! -e "$EF/EF_DONE" ]; do sleep 300; done
  grep -q "EF_DONE ok" "$EF/queue.log" || finish 1 "ERROR: corte_ef no terminó bien"
  log "corte_ef terminó; espera GH_MD_DONE (un método a la vez)"
  while [ ! -e "$GH/GH_MD_DONE" ]; do sleep 300; done
  log "G/H terminó ($(grep 'GH_MD_DONE' "$GH/queue.log" | tail -1 | cut -c21-))"
fi
[ -s "$MDBASE/base_v3.env" ] || finish 1 "ERROR: falta base_v3.env"
# shellcheck disable=SC1091
source "$MDBASE/base_v3.env"
export PREVIEW_VOCAB=md2 HUMAN_BC_MD_RATING=percentil HUMAN_BC_MD_SHARE=0.25 DAMAGE_CALC_PORT="$CALC_PORT" \
  DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite" PREVIEW_KIND=team_preview_ppo PS_TEAM_EXCLUDE_DIR="$POOL5"
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
# El F del corte: combate y vista previa elegidos por val (los mismos que ef.env).
PICK="$EF/val/pick_ppo.json"
[ -s "$PICK" ] || finish 1 "ERROR: falta $PICK (elección de F por val)"
F_CK="$EF/ppo_Fmd_s$(jget "$PICK" semilla)/final.pt"
F_PV="$EF/preview_ppo_$(jget "$PICK" vista_previa)/final.pt"
read -r _PV_CUR TR_SUP < <(python -c "import json; d=json.load(open('$MD1/decision.json')); print(d['preview_tr_curriculum'], d['tr_support'])")
for f in "$F_CK" "$F_PV" "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$MDBASE_RIVAL" "$MDBASE_RIVAL_PREVIEW"; do
  [ -f "$f" ] || finish 1 "ERROR: falta $f"
done
PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done
[ ${#PORTS[@]} -ge 1 ] || finish 1 "ERROR: sin puertos libres en 8790–8798"
CL_MD=$(python -c "
from showdown.inference_sim.team_factory import active_teams
from showdown.rl.foe_pool import _plan_class
from collections import Counter
print(' '.join(f'{k.replace(chr(32), chr(95))}={v}' for k, v in sorted(Counter(_plan_class(t) for t in active_teams('eval_md')).items())))") \
  || finish 1 "ERROR: no se puede leer eval_md"
log "arranca: F = $F_CK, vista previa $F_PV; apoyo TR=$TR_SUP; eval_md: $CL_MD; puertos ${PORTS[*]}"

k_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" HUMAN_BC_TR_SUPPORT="$TR_SUP"; }
htr_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_RIVAL" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_RIVAL_PREVIEW"; }

# ---- entrenamientos ---------------------------------------------------------------------------------------------
module_of() { case $1 in ctl|i) echo showdown.rl.qd_ppo.train2;; j) echo showdown.rl.qd_pga.train_j2;;
  k) echo showdown.rl.qd_ppga.train_k2;; esac; }
budget_of() { case $1 in ctl|i) echo --t-extra "$2";; *) echo --budget "$2";; esac; }
train_arm() {  # brazo carpeta pasos [extra...]
  local arm=$1 dir=$2 steps=$3 t0=$SECONDS envs=() extra=(); shift 3
  [ -f "$dir/summary.json" ] && { log "$(basename "$dir") ya entrenado (reanudación)"; return 0; }
  rm -rf "$dir"
  read -ra envs <<< "$(k_env) RL_TR_CURRICULUM=0.6 RL_TR_CURRICULUM_FOES=human_bc"
  [ "$arm" = ctl ] && extra=(--control)
  # shellcheck disable=SC2046
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 "${envs[@]}" python -m "$(module_of "$arm")" --seed 0 --device cuda \
    --start-ps --num-envs "$NENV" --envs-per-server 4 --base-port "$BASE_PORT" --init-checkpoint "$F_CK" \
    --preview-checkpoint "$F_PV" --require-preview --agent-team "$POOL5" $(budget_of "$arm" "$steps") \
    ${extra[@]+"${extra[@]}"} --checkpoint-dir "$dir" "$@" > "$dir.txt" 2>&1
  local rc=$?
  log "$(basename "$dir") rc=$rc $(( (SECONDS - t0) / 60 )) min; $(python -c "
import json, sys
s = json.load(open(sys.argv[1]))
print(' '.join(f'{k}={s.get(k)}' for k in ('cells', 'coverage', 'global_steps') if k in s))" "$dir/summary.json" 2>/dev/null)"
  clean_ps; cache_guard
  return $rc
}
deployed() {  # brazo carpeta → checkpoint que se evalúa
  if [ "$1" = ctl ]; then echo "$2/final.pt"; else echo "$2/best_elite.pt"; fi
}

# ---- evaluación -------------------------------------------------------------------------------------------------
declare -A PORT_PID
EXPECT=()
free_port() {
  local p pid
  for p in "${PORTS[@]}"; do
    pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
diag_port() {  # puerto salida(sin .json) familia checkpoint grupo semilla config_human_bc foes [args...]
  local port=$1 out=$2 fam=$3 ck=$4 split=$5 seed=$6 cfg=$7 foes=$8; shift 8
  local envs=() t0=$SECONDS
  [ -n "$cfg" ] && read -ra envs <<< "$($cfg)"
  env PS_TEAM_SPLIT="$split" OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag \
    --agent ppo --family "$fam" --checkpoint "$ck" --port "$port" --agent-team "$POOL5" --preview-checkpoint "$F_PV" \
    --context --mask-protect 1 --foes "$foes" --seed "$seed" "$@" --out "$out.json" > "$out.txt" 2>&1
  log "$(basename "$out") rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  EXPECT+=("$1")
  [ -s "$1.json" ] && return
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
family_of() { case $1 in ctl) echo ppo;; i) echo qd_ppo;; j) echo qd_pga;; k) echo qd_ppga;; esac; }
arm_eval() {  # brazo checkpoint
  local arm=$1 ck=$2 fam c; fam=$(family_of "$1")
  for c in clima trick_room tailwind; do
    launch "$OUT/diag/n2amd_${arm}_$c" "$fam" "$ck" eval_md "$SEED_BASE" htr_env mcts_h,human_bc \
      --foe-class "$c" --paired --games "$G_RULE"
    launch "$OUT/diag/n2a_${arm}_$c" "$fam" "$ck" eval "$SEED_BASE" htr_env mcts_h,human_bc \
      --foe-class "$c" --paired --games "$G_RULE"
  done
  launch "$OUT/diag/n2b_$arm" "$fam" "$ck" eval "$SEED_BASE" '' "$NI" --games "$G_NB"
  for c in sin_plan terreno; do
    [[ " $CL_MD " == *" $c="* ]] || continue
    launch "$OUT/diag/descmd_${arm}_$c" "$fam" "$ck" eval_md "$SEED_BASE" htr_env mcts_h,human_bc \
      --foe-class "${c/_/ }" --paired --games "$G_DESC"
  done
}
finish_eval() {  # se corre, se reintenta una vez lo que falte y se comprueba
  local o miss
  for _ in 1 2; do
    EXPECT=()
    for a in ctl i j k; do arm_eval "$a" "$(deployed "$a" "$OUT/$a")"; done
    wait; miss=0
    for o in "${EXPECT[@]}"; do [ -s "$o.json" ] || miss=$((miss + 1)); done
    [ $miss = 0 ] && break
    log "evaluación: faltan $miss"
  done
  cache_guard
  [ $miss = 0 ] || finish 1 "ERROR: faltan $miss evaluaciones tras reintentar"
  log "evaluación: ${#EXPECT[@]} listas"
}

# 1. Pruebas.
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_qd_md_line.py tests/test_qd_ppo2.py tests/test_qd_pga2.py \
    tests/test_qd_ppga2.py tests/test_own_team_pool.py tests/test_ijk_corte_report.py > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi

# 2. Humo en vivo: los 4 brazos con pasos y partidas mínimos, y una evaluación corta de cada uno.
if [ ! -f "$OUT/HUMO_OK" ]; then
  rm -rf "$OUT/humo"; mkdir -p "$OUT/humo/diag"
  SMALL=(--calibrate-games 8 --paired-games 4 --g-min 1 --reeval-top 2 --reeval-games 8 --reeval-class-games 4)
  for a in ctl i j k; do
    ex=("${SMALL[@]}")
    [ "$a" = k ] && ex+=(--rollout 256)
    NENV=4 train_arm "$a" "$OUT/humo/$a" 4096 "${ex[@]}" || finish 1 "ERROR: humo $a (ver humo/$a.txt)"
    ck=$(deployed "$a" "$OUT/humo/$a")
    [ -f "$ck" ] || finish 1 "ERROR: humo $a sin $ck"
    diag_port "${PORTS[0]}" "$OUT/humo/diag/$a" "$(family_of "$a")" "$ck" eval_md 99000 htr_env human_bc,mcts_h \
      --foe-class trick_room --paired --games 4
    [ -s "$OUT/humo/diag/$a.json" ] || finish 1 "ERROR: humo de la evaluación de $a (ver humo/diag/$a.txt)"
  done
  python - "$OUT/humo" <<'PY' || finish 1 "ERROR: comprobación del humo (ver humo/comprobacion.txt)"
import json, sys
import torch
out = sys.argv[1]
bad, notes = [], []
for a in ('ctl', 'i', 'j', 'k'):
    s = json.load(open(f'{out}/{a}/summary.json', encoding='utf-8'))
    if s.get('smoke'):
        bad.append(f'{a}: corrió en modo simulado (smoke), no en vivo')
    meta = (s.get('base') or {}).get('env') or {}
    if a in ('ctl', 'i') and meta.get('PREVIEW_VOCAB') != 'md2':
        bad.append(f'{a}: PREVIEW_VOCAB={meta.get("PREVIEW_VOCAB")} (debe ser md2)')
    ck = f'{out}/{a}/' + ('final.pt' if a == 'ctl' else 'best_elite.pt')
    st = torch.load(ck, map_location='cpu', weights_only=False)
    cfg = st.get('config') or st.get('cfg') or {}
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    if cfg.get('combat_vocab') != 'md2' or not cfg.get('obs_field_turns'):
        bad.append(f"{a}: checkpoint sin combat_vocab md2 u obs_field_turns ({cfg.get('combat_vocab')}, {cfg.get('obs_field_turns')})")
    d = json.load(open(f'{out}/diag/{a}.json', encoding='utf-8'))
    g = d.get('partidas') or []
    if len(g) != 8 or any(x.get('regulacion_equipo') != 'md' or not x.get('clase_propia') for x in g):
        bad.append(f'{a}: evaluación sin las 8 partidas, sin regulación M-D o sin equipo propio del pool')
    notes.append(f"{a}: celdas={s.get('cells')} pasos={s.get('global_steps')} clases propias "
                 f"{sorted({x.get('clase_propia') for x in g})}")
open(f'{out}/comprobacion.txt', 'w', encoding='utf-8').write('\n'.join(notes + ['FALLOS:'] + bad) + '\n')
sys.exit(1 if bad else 0)
PY
  touch "$OUT/HUMO_OK"; log "humo ok; $(head -4 "$OUT/humo/comprobacion.txt" | tr '\n' ' ')"
fi
[ "$SMOKE_ONLY" = 1 ] && finish 0 "ok (solo pruebas y humo)"

# 3. Entrenamientos, en serie (un método a la vez).
for a in ctl i j k; do
  train_arm "$a" "$OUT/$a" "$T_EXTRA" || finish 1 "ERROR: entrenamiento $a (ver $a.txt)"
  [ -f "$(deployed "$a" "$OUT/$a")" ] || finish 1 "ERROR: $a sin $(deployed "$a" "$OUT/$a")"
done

# 4. Evaluación pareada (misma semilla base en los 4 brazos).
finish_eval

# 5. Informe y configuración para la Conclusión.
python -m showdown.rl.qd_ppo.ijk_corte_report "$OUT" > "$OUT/report.log" 2>&1 || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -v '^#' "$OUT/ijk.env" | tr '\n' ' ')"
cache_guard
finish 0 ok
