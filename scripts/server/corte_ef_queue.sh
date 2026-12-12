#!/bin/bash
# CORTE DEL 20-12, FASE 1: E Y F CON EL POOL COMÚN DE 5 ARQUETIPOS (protocolo §4.54; aprobado por el usuario el
# 12-12-2026, "Encadena"). Reemplaza a la versión de un equipo por agente (§4.53, ef_md_queue.sh, detenida). Corte temporal:
# sin regla de adopción; la comparación con el agente anterior es análisis (FODA, docs/foda_agentes.md).
# Equipo propio: carpeta $POOL5 (un .txt por arquetipo; fuera del repo, salen de repeticiones), sorteado por serie.
# Esos 5 equipos no aparecen como rivales en ningún grupo (PS_TEAM_EXCLUDE_DIR).
#   0. espera MDBASE_DONE ok (§4.51) y toma de ahí el pool v3 y el BC compañero
#   1. pruebas y humos (vista previa, combate y contadores de turnos de los dos)
#   Por agente, primero F y después E:
#   2. vista previa pv1 de su equipo, desde cero con piloto greedy_joint (receta del kick-off oficial, 200 actualizaciones)
#   3. combate: 3 semillas desde BCMD (F) o DDQN v3 (E), con pv1
#   4. vista previa pv2: pv1 + 100 actualizaciones con el combate nuevo de piloto; val elige pv1 o pv2 y la semilla
#   5. evaluación frente al agente anterior completo (su equipo, su vista previa y su combate) e informe
#   6. ef.env con lo elegido
# Registros por arquetipo: $OUT/episodios (cada partida de entrenamiento: rival, equipo, clase, regulación, resultado,
# formación), $OUT/diag (cada partida de evaluación) y $OUT/replays (log de Showdown completo).
# Corre desde una carpeta de trabajo dentro de ~/iapsvgc_scratch/md/ (motor M-D en la carpeta padre). Reanudable (un reinicio
# del servidor la relanza sola: registrada en ~/iapsvgc_scratch/colas_activas.txt). Marca EF_DONE.
#   (setsid nohup bash scripts/server/corte_ef_queue.sh </dev/null >/dev/null 2>&1 &)
#   (WT=$PWD QUEUE=scripts/server/corte_ef_queue.sh OUT=~/iapsvgc_runs/corte_ef MARK=~/iapsvgc_runs/corte_ef/EF_DONE \
#     setsid nohup bash ~/iapsvgc_scratch/cache_watchdog.sh </dev/null >/dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/corte_ef}
POOL5=${POOL5:-$HOME/iapsvgc_data/pool5}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
MD3=${MD3:-$HOME/iapsvgc_runs/md3}
MDBASE=${MDBASE:-$HOME/iapsvgc_runs/mdbase}
L4RUN=${L4RUN:-$HOME/iapsvgc_runs/l4}
JOBS=${JOBS:-6}
CACHE_GB=${CACHE_GB:-120}
PV1_UPDATES=${PV1_UPDATES:-200}
PV2_UPDATES=${PV2_UPDATES:-100}
G_RULE=${G_RULE:-160}    # N2a por clase y rival en eval_md y en eval (evaluación reducida del corte)
G_EQ=${G_EQ:-80}        # combate anterior con el equipo nuevo, sin reentrenar (descriptivo)
G_NB=${G_NB:-240}        # N2b por rival para F y E
G_DESC=${G_DESC:-80}    # clases sin regla (descriptivo)
G_SER=${G_SER:-12}       # series por clase y rival
G_VAL=${G_VAL:-200}
TEAM_OLD=showdown/rl/data/ddqn_team.txt  # equipo de los agentes anteriores
FOES_PV=greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
# 1,5M pasos (= las fases de §4.53 × 1,5; más equipos propios que aprender)
PHASES_F=${PHASES_F:-human_bc:75000,random:75000,greedy_solo:225000,greedy_joint:225000,greedy_joint_arq3:300000,greedy_joint_arq4:375000,expectimax_bayesian:225000}
PHASES_E=${PHASES_E:-random:150000,greedy_solo:225000,greedy_joint:225000,greedy_joint_arq3:300000,greedy_joint_arq4:375000,expectimax_bayesian:225000}
mkdir -p "$OUT/diag" "$OUT/replays" "$OUT/episodios" "$OUT/val"
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/anaconda3/etc/profile.d/conda.sh
conda activate kuroneko
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHONUNBUFFERED=1
for v in $(env | grep -oE '^(RL|HUMAN_BC|PREVIEW|MCTS|PPO|DDQN|PS|L4|L2)_[A-Z0-9_]+'); do unset "$v"; done
unset POKEMON_SHOWDOWN_ROOT
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/EF_DONE"; log "EF_DONE $2"; exit "$1"; }
clean_ps() { pkill -u "$(whoami)" -f "[p]okemon-showdown.*start" 2>/dev/null; sleep 5; }
kill_port() {
  pkill -u "$(whoami)" -f "[p]okemon-showdown start.* $1\$" 2>/dev/null
  pkill -u "$(whoami)" -f "[p]s_seeded_start.js.* $1\$" 2>/dev/null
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

# 0. Espera y comprobaciones.
log "corte 20-12, E y F con el pool de 5 en $(git rev-parse --short HEAD) ($REPO); JOBS=$JOBS G_RULE=$G_RULE G_NB=$G_NB"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
for k in 0 1 2 10 11 12; do [ -f "$MD1/ppo_BCMD_s$k/final.pt" ] || finish 1 "ERROR: falta BCMD s$k"; done
for k in 0 1 2; do [ -f "$L4RUN/ddqn_L4_s$k/final.pt" ] || finish 1 "ERROR: falta ddqn_L4 s$k"; done
while [ ! -e "$MDBASE/MDBASE_DONE" ]; do sleep 300; done
grep -q "MDBASE_DONE ok" "$MDBASE/queue.log" || finish 1 "ERROR: la base M-D v3 (mdbase) no terminó bien"
[ -s "$MDBASE/base_v3.env" ] || finish 1 "ERROR: falta base_v3.env"
[ -s "$MD3/md3.json" ] || finish 1 "ERROR: falta $MD3/md3.json (decide la vista previa vigente)"
# shellcheck disable=SC1091
source "$MDBASE/base_v3.env"
export PREVIEW_VOCAB=md2 HUMAN_BC_MD_RATING=percentil HUMAN_BC_MD_SHARE=0.25 DAMAGE_CALC_PORT=8799 \
  DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
read -r PV_CUR TR_SUP < <(python -c "import json; d=json.load(open('$MD1/decision.json')); print(d['preview_tr_curriculum'], d['tr_support'])")
[ -s "$TEAM_OLD" ] || finish 1 "ERROR: falta $TEAM_OLD"
[ "$(ls "$POOL5"/*.txt 2>/dev/null | wc -l)" = 5 ] || finish 1 "ERROR: $POOL5 debe tener los 5 equipos del pool"
export PS_TEAM_EXCLUDE_DIR="$POOL5"
python -c "
from showdown.inference_sim.team_factory import load_agent_team
from showdown.inference_sim.validate_regmc_teams import validate_team_metas
from showdown.rl.foe_pool import _plan_class
t = load_agent_team('$POOL5'); ok, bad = validate_team_metas(t, format_id='gen9championsvgc2026regmd')
c = sorted(_plan_class(x) for x in t)
assert not bad and c == ['clima', 'sin plan', 'tailwind', 'terreno', 'trick_room'], (bad, c)
" 2>> "$LOG" || finish 1 "ERROR: el pool de 5 no es legal en M-D o no tiene una clase por arquetipo"
FIELD=$(python -c "import json; print(int(bool(json.load(open('$MD3/md3.json'))['mejora'])))") || finish 1 "ERROR: md3.json ilegible"
for f in "$MDBASE_BC" "$MDBASE_BC_PREVIEW" "$MDBASE_RIVAL" "$MDBASE_RIVAL_PREVIEW"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
pv_vig() {  # semilla de la vista previa vigente
  if [ "$FIELD" = 1 ]; then echo "$MD3/preview_pvMDF_s$1/final.pt"
  elif [ "$1" = 0 ]; then echo "$MD1/preview_pvMD/final.pt"
  else echo "$MD3/preview_pvMDc_s$1/final.pt"; fi
}
for s in 0 1 2; do [ -f "$(pv_vig $s)" ] || finish 1 "ERROR: falta $(pv_vig $s)"; done
PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done
[ ${#PORTS[@]} -ge "$JOBS" ] || finish 1 "ERROR: solo ${#PORTS[@]} puertos libres en 8790–8798"
# Clases con equipos en eval_md (una clase sin equipos no se puede jugar).
CL_MD=$(python -c "
from showdown.inference_sim.team_factory import active_teams
from showdown.rl.foe_pool import _plan_class
from collections import Counter
print(' '.join(f'{k.replace(chr(32), chr(95))}={v}' for k, v in sorted(Counter(_plan_class(t) for t in active_teams('eval_md')).items())))") \
  || finish 1 "ERROR: no se puede leer eval_md"
for c in clima trick_room tailwind; do [[ " $CL_MD " == *" $c="* ]] || finish 1 "ERROR: eval_md sin equipos de $c ($CL_MD)"; done
log "arranca: vista previa vigente con efectos de campo=$FIELD, BC nuevo=$MDBASE_BC_NUEVO, eval_md: $CL_MD; puertos ${PORTS[*]}"

k_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_BC" HUMAN_BC_TEMPERATURE=1.0 HUMAN_BC_TOP_P=0.95 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_BC_PREVIEW" HUMAN_BC_TR_SUPPORT="$TR_SUP"; }
htr_env() { echo HUMAN_BC_CHECKPOINT="$MDBASE_RIVAL" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$MDBASE_RIVAL_PREVIEW"; }

# Datos de cada familia: equipo, combate de partida, brazos y semilla base de las partidas.
team_of() { echo "$POOL5"; }  # §4.54: los dos con el pool común
old_ck() { if [ "$1" = ppo ]; then echo "$MD1/ppo_BCMD_s$2/final.pt"; else echo "$L4RUN/ddqn_L4_s$2/final.pt"; fi; }

# ---- entrenamientos ---------------------------------------------------------------------------------------------
train_pv() {  # familia nombre piloto checkpoint_piloto actualizaciones [extra...]
  local fam=$1 name=$2 pilot=$3 pck=$4 upd=$5; shift 5
  local dir="$OUT/preview_${fam}_$name" t0=$SECONDS envs=()
  [ -f "$dir/final.pt" ] && { log "preview_${fam}_$name ya entrenada (reanudación)"; return 0; }
  rm -rf "$dir" "$OUT/episodios/preview_${fam}_$name".*
  [ -n "$pck" ] && envs=(PREVIEW_PILOT_CHECKPOINT="$pck")
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_TR_CURRICULUM="$PV_CUR" \
    PREVIEW_FOE_PILOT=$FOES_PV DDQN_DEVICE=cpu PPO_DEVICE=cpu ${envs[@]+"${envs[@]}"} \
    PREVIEW_EPISODE_LOG="$OUT/episodios/preview_${fam}_$name" \
    python -m showdown.rl.team_preview_ppo.train --seed 0 --device cuda --backend live --num-workers 28 \
    --envs-per-server 4 --start-ps --pilot "$pilot" --updates "$upd" --eval-every 20 --eval-periodic-episodes 256 \
    --eval-baseline pilot --canonical --own-team "$(team_of "$fam")" --ent-coef 0.005 --obs-abilities 1 \
    --obs-field "$FIELD" --checkpoint-dir "$dir" "$@" > "$dir.txt" 2>&1
  local rc=$?
  log "preview_${fam}_$name rc=$rc $(( (SECONDS - t0) / 60 )) min"; clean_ps; cache_guard
  return $rc
}
train_rl() {  # familia nombre semilla fases envs eval_every vista_previa init [extra...]
  local fam=$1 name=$2 s=$3 phases=$4 nenv=$5 ev=$6 pv=$7 init=$8; shift 8
  local dir="$OUT/${fam}_$name" t0=$SECONDS envs=() extra=()
  [ -f "$dir/final.pt" ] && { log "${fam}_$name ya entrenado (reanudación)"; return 0; }
  rm -rf "$dir" "$OUT/episodios/${fam}_$name".*
  if [ "$fam" = ppo ]; then
    read -ra envs <<< "$(k_env) RL_TR_CURRICULUM=0.6 RL_TR_CURRICULUM_FOES=human_bc"
    extra=(--opponent-weights human_bc:0.892 --series-memory 1 --aux-coef 0.1 --obs-foe-plan 0)
  else
    extra=(--lr 1e-4 --batch-size 256 --series-memory 0)
  fi
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 L4_STATS_FILE="$OUT/${fam}_$name.l4stats" \
    RL_EPISODE_LOG="$OUT/episodios/${fam}_$name" ${envs[@]+"${envs[@]}"} python -m "showdown.rl.$fam.train" --seed "$s" \
    --device cuda --start-ps --expand-omega --num-envs "$nenv" --envs-per-server 4 --log-every 10000 --log-every-sec 120 \
    --phases "$phases" --eval-every "$ev" --eval-games 50 --suite-games 0 --agent-team "$(team_of "$fam")" --preview-checkpoint "$pv" \
    --obs-abilities 1 --obs-field-turns 1 --combat-vocab md2 --series-bo3 1 --mask-protect-streak 1 "${extra[@]}" \
    --init-from "$init" --checkpoint-dir "$dir" "$@" > "$dir.txt" 2>&1
  local rc=$?
  log "${fam}_$name rc=$rc $(( (SECONDS - t0) / 60 )) min; $(cat "$OUT/episodios/${fam}_$name".*.jsonl 2>/dev/null | wc -l) partidas registradas"
  clean_ps; cache_guard
  return $rc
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
diag_port() {  # puerto salida(sin .json) familia checkpoint equipo vista_previa grupo semilla config_human_bc foes replays(0/1) [args...]
  local port=$1 out=$2 fam=$3 ck=$4 team=$5 pv=$6 split=$7 seed=$8 cfg=$9 foes=${10} rep=${11}; shift 11
  local envs=() extra=() t0=$SECONDS f
  [ -n "$cfg" ] && read -ra envs <<< "$($cfg)"
  if [ "$rep" = 1 ]; then f="$OUT/replays/replays_$(basename "$out").jsonl"; rm -f "$f"; extra=(--save-replays "$f"); fi
  env PS_TEAM_SPLIT="$split" OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag \
    --agent "$fam" --checkpoint "$ck" --port "$port" --agent-team "$team" --preview-checkpoint "$pv" --context \
    --mask-protect 1 --foes "$foes" --seed "$seed" "$@" ${extra[@]+"${extra[@]}"} --out "$out.json" > "$out.txt" 2>&1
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
finish_eval() {  # función que encola: se corre, se reintenta una vez lo que falte y se comprueba
  local fn=$1 o miss; shift
  for _ in 1 2; do
    EXPECT=(); "$fn" "$@"; wait; miss=0
    for o in "${EXPECT[@]}"; do [ -s "$o.json" ] || miss=$((miss + 1)); done
    [ $miss = 0 ] && break
    log "$fn $*: faltan $miss evaluaciones"
  done
  cache_guard
  [ $miss = 0 ] || finish 1 "ERROR: $fn $*: faltan $miss evaluaciones tras reintentar"
  log "$fn $*: ${#EXPECT[@]} evaluaciones listas"
}
arm_eval() {  # familia brazo semilla checkpoint equipo vista_previa semilla_base
  local f=$1 arm=$2 k=$3 ck=$4 tm=$5 pv=$6 sd=$7 c
  for c in clima trick_room tailwind; do
    launch "$OUT/diag/n2amd_${f}_${arm}_s${k}_$c" "$f" "$ck" "$tm" "$pv" eval_md "$sd" htr_env mcts_h,human_bc 1 \
      --foe-class "$c" --paired --games "$G_RULE"
    launch "$OUT/diag/n2a_${f}_${arm}_s${k}_$c" "$f" "$ck" "$tm" "$pv" eval "$sd" htr_env mcts_h,human_bc 1 \
      --foe-class "$c" --paired --games "$G_RULE"
  done
  launch "$OUT/diag/n2b_${f}_${arm}_s$k" "$f" "$ck" "$tm" "$pv" eval "$sd" '' "$NI" 0 --games "$G_NB"
  for c in sin_plan terreno; do
    [[ " $CL_MD " == *" $c="* ]] || continue
    launch "$OUT/diag/descmd_${f}_${arm}_s${k}_$c" "$f" "$ck" "$tm" "$pv" eval_md "$sd" htr_env mcts_h,human_bc 1 \
      --foe-class "${c/_/ }" --paired --games "$G_DESC"
  done
  for c in clima trick_room tailwind; do
    launch "$OUT/diag/n2c_${f}_${arm}_s${k}_$c" "$f" "$ck" "$tm" "$pv" eval "$sd" htr_env mcts_h,human_bc 0 \
      --foe-class "$c" --series --games "$G_SER"
  done
}

# 1. Pruebas y humos.
if [ ! -f "$OUT/TESTS_OK" ]; then
  OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_ef_report.py tests/test_episode_log.py tests/test_own_team_pool.py \
    tests/test_combat_names.py tests/test_preview_vocab_md2.py tests/test_preview_vocab_adapter.py tests/test_bc6_obs.py \
    tests/test_pool_v3.py tests/test_rl_ppo.py tests/test_rl_ddqn.py > "$OUT/tests.txt" 2>&1
  rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
  [ $rc = 0 ] || finish 1 "ERROR: tests fallan"
  touch "$OUT/TESTS_OK"
fi
if [ ! -f "$OUT/HUMO_OK" ]; then
  rm -rf "$OUT"/preview_*_humo? "$OUT/ppo_humo" "$OUT/ddqn_humo" "$OUT/humo"; mkdir -p "$OUT/humo"
  for fam in ppo ddqn; do
    train_pv $fam humo1 greedy_joint '' 1 --smoke || finish 1 "ERROR: humo de la vista previa $fam (ver preview_${fam}_humo1.txt)"
    if [ $fam = ppo ]; then ph=human_bc:3000; ne=4; else ph=greedy_joint_arq4:8000; ne=8; fi
    train_rl $fam humo 0 $ph $ne 1000000 "$OUT/preview_${fam}_humo1/final.pt" "$(old_ck $fam 0)" || finish 1 "ERROR: humo $fam (ver ${fam}_humo.txt)"
    train_pv $fam humo2 $fam "$OUT/${fam}_humo/final.pt" 1 --smoke --init-from "$OUT/preview_${fam}_humo1/final.pt" \
      || finish 1 "ERROR: humo de la segunda vista previa $fam (ver preview_${fam}_humo2.txt)"
    diag_port "${PORTS[0]}" "$OUT/humo/$fam" $fam "$OUT/${fam}_humo/final.pt" "$(team_of $fam)" "$OUT/preview_${fam}_humo2/final.pt" \
      eval_md 99000 htr_env human_bc,mcts_h 1 --foe-class trick_room --paired --games 6 --obs-check
    # El agente anterior, con su equipo y su vista previa, tiene que seguir jugando con PREVIEW_VOCAB=md2.
    diag_port "${PORTS[0]}" "$OUT/humo/${fam}_anterior" $fam "$(old_ck $fam 0)" $TEAM_OLD "$(pv_vig 0)" eval_md 99000 htr_env \
      human_bc 0 --foe-class clima --paired --games 4
    [ -s "$OUT/humo/${fam}_anterior.json" ] || finish 1 "ERROR: humo del agente anterior $fam"
  done
  python - "$OUT" <<'PY' || finish 1 "ERROR: comprobación de los humos (ver humo/comprobacion.txt)"
import glob, json, sys
import torch
out = sys.argv[1]
bad, notes = [], []
for fam in ('ppo', 'ddqn'):
    cfg = torch.load(f'{out}/{fam}_humo/final.pt', map_location='cpu', weights_only=False)
    cfg = cfg.get('config') or cfg.get('cfg') or {}  # los checkpoints PPO y DDQN guardan 'config'
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    if cfg.get('combat_vocab') != 'md2' or not cfg.get('obs_field_turns'):
        bad.append(f"{fam}: cfg sin combat_vocab md2 u obs_field_turns ({cfg.get('combat_vocab')}, {cfg.get('obs_field_turns')})")
    eps = [json.loads(x) for f in glob.glob(f'{out}/episodios/{fam}_humo.*.jsonl') for x in open(f, encoding='utf-8')]
    if not eps or any(not e.get('clase_equipo') for e in eps):
        bad.append(f'{fam}: registro por partida vacío o sin clase ({len(eps)})')
    d = json.load(open(f'{out}/humo/{fam}.json', encoding='utf-8'))
    if len(d['partidas']) != 12 or any(g.get('regulacion_equipo') != 'md' or not g.get('clase_equipo') for g in d['partidas']):
        bad.append(f'{fam}: evaluación sin las 12 partidas o sin clase o regulación')
    if any(not g.get('clase_propia') for g in d['partidas']) or any(not e.get('clase_propia') for e in eps):
        bad.append(f'{fam}: partidas sin el equipo propio sorteado (clase_propia)')
    notes.append(f"{fam}: clases propias en el humo {sorted({g['clase_propia'] for g in d['partidas']})}")
    # Solo los contadores de turnos con algún efecto activo en el humo (None = no hubo efecto).
    t = d['obs_check']['turnos_llenos_con_efecto']
    notes.append(f'{fam}: turnos {t}; registro {len(eps)} partidas')
    t = {k: v for k, v in t.items() if k != 'terreno'}  # terreno: ~0,87 también en el PPO vigente; solo se informa
    if not any(v is not None for v in t.values()) or any(v is not None and v < 0.95 for v in t.values()):
        bad.append(f'{fam}: contadores de turnos {t}')
open(f'{out}/humo/comprobacion.txt', 'w', encoding='utf-8').write('\n'.join(notes + ['FALLOS:'] + bad) + '\n')
sys.exit(1 if bad else 0)
PY
  touch "$OUT/HUMO_OK"; log "humos ok; $(head -2 "$OUT/humo/comprobacion.txt" | tr '\n' ' ')"
fi

# 2–5. Cada agente completo, primero F (PPO) y después E (DDQN).
report() { python -m showdown.human_bc.ef_report "$OUT" > "$OUT/report.log" 2>&1; local rc=$?; log "informe rc=$rc"; return $rc; }
jget() { python -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
ev_val() {  # familia brazo vista_previa
  local fam=$1 arm=$2 pv=$3 k sd=60000
  [ "$fam" = ddqn ] && sd=61000
  for k in 0 1 2; do
    launch "$OUT/val/ev_${fam}_${pv}_s$k" "$fam" "$OUT/${fam}_${arm}_s$k/final.pt" "$(team_of "$fam")" \
      "$OUT/preview_${fam}_$pv/final.pt" val $sd '' "$NI" 0 --games "$G_VAL"
  done
}
ev_rl() {  # familia brazo_anterior brazo_nuevo vista_previa base
  local fam=$1 a=$2 b=$3 pv=$4 base=$5 k c tm; tm=$(team_of "$fam")
  for k in 0 1 2; do
    arm_eval "$fam" "$a" "$k" "$(old_ck "$fam" "$k")" "$TEAM_OLD" "$(pv_vig "$k")" $((base + 1000 * k))
    arm_eval "$fam" "$b" "$k" "$OUT/${fam}_${b}_s$k/final.pt" "$tm" "$pv" $((base + 1000 * k))
    for c in clima trick_room tailwind; do
      launch "$OUT/diag/n2amd_${fam}_${a}eq_s${k}_$c" "$fam" "$(old_ck "$fam" "$k")" "$tm" "$pv" eval_md $((base + 1000 * k)) \
        htr_env mcts_h,human_bc 0 --foe-class "$c" --paired --games "$G_EQ"
    done
  done
}
agent() {  # familia brazo_anterior brazo_nuevo fases base
  local fam=$1 a=$2 b=$3 phases=$4 base=$5 k pick="$OUT/val/pick_$1.json" best
  train_pv "$fam" pv1 greedy_joint '' "$PV1_UPDATES" || finish 1 "ERROR: preview_${fam}_pv1"
  for k in 0 1 2; do
    train_rl "$fam" "${b}_s$k" "$k" "$phases" 32 250000 "$OUT/preview_${fam}_pv1/final.pt" "$(old_ck "$fam" "$k")" \
      || finish 1 "ERROR: ${fam}_${b}_s$k"
  done
  finish_eval ev_val "$fam" "$b" pv1
  python -m showdown.human_bc.ef_report "$OUT" --pick "$OUT/val" "$fam" pv1 > "$OUT/val/piloto_$fam.json" 2>> "$LOG" \
    || finish 1 "ERROR: piloto de pv2 ($fam)"
  best=$(jget "$OUT/val/piloto_$fam.json" semilla)
  train_pv "$fam" pv2 "$fam" "$OUT/${fam}_${b}_s$best/final.pt" "$PV2_UPDATES" --init-from "$OUT/preview_${fam}_pv1/final.pt" \
    || finish 1 "ERROR: preview_${fam}_pv2"
  finish_eval ev_val "$fam" "$b" pv2
  python -m showdown.human_bc.ef_report "$OUT" --pick "$OUT/val" "$fam" pv1,pv2 > "$pick" 2>> "$LOG" || finish 1 "ERROR: elección por val ($fam)"
  log "$fam por val: vista previa $(jget "$pick" vista_previa), semilla s$(jget "$pick" semilla) (piloto de pv2: s$best)"
  finish_eval ev_rl "$fam" "$a" "$b" "$OUT/preview_${fam}_$(jget "$pick" vista_previa)/final.pt" "$base"
}
agent ppo BCMD Fmd "$PHASES_F" 53000
report   # parcial; un fallo aquí no detiene a E
agent ddqn L4 Emd "$PHASES_E" 56000

# 6. Informe y configuración.
report || finish 1 "ERROR: el informe falla (ver report.log)"
python - "$OUT" <<'PY' || finish 1 "ERROR: ef.env"
import json, sys
out = sys.argv[1]
r = json.load(open(f'{out}/ef.json', encoding='utf-8'))['reglas']
L = ['# Corte 20-12, E / F con el pool de 5 (protocolo 4.54). *_MEJORA = cumple las reglas de 4.53 frente al agente',
     '# anterior (solo análisis: en el corte entran igual).']
for fam, name, arm, team in (('ppo', 'F', 'Fmd', 'pool5'), ('ddqn', 'E', 'Emd', 'pool5')):
    p = json.load(open(f'{out}/val/pick_{fam}.json'))
    L += [f"EF_{name}_MEJORA={int(r[fam]['adoptar'])}", f"EF_{name}_EQUIPO={__import__('os').environ['PS_TEAM_EXCLUDE_DIR']}",
          f"EF_{name}_PREVIEW={out}/preview_{fam}_{p['vista_previa']}/final.pt",
          f"EF_{name}_CK={out}/{fam}_{arm}_s{p['semilla']}/final.pt"]
open(f'{out}/ef.env', 'w').write('\n'.join(L) + '\n')
PY
log "$(grep -v '^#' "$OUT/ef.env" | tr '\n' ' ')"
cache_guard
finish 0 ok
