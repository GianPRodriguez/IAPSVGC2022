#!/bin/bash
# LÍNEA REG M-D, VERSIÓN 3 (protocolo §4.48; pedido del usuario del 07-12-2026 tras el anexo a §5.44). Solo PPO.
# Opción 2: la vista previa ve los efectos de campo cruzados (clima, campo y auras que pone cualquiera de los 12
# Pokémon, Mega incluidas) en sus matrices de daño y velocidad (PREVIEW_OBS_FIELD; rl_env_spec v1.46). Mismas
# dimensiones de observación: arranca de la v2.1b igual que pvMD.
# Diseño de intercambio de vista previa (como la parte T de BC12): los MISMOS checkpoints de combate BCMD de md1, con
#   - BCMDc: vista previa de control, receta pvMD sin efectos de campo (semilla 0 = pvMD de md1; 1 y 2 nuevas);
#   - BCMDF: vista previa pvMDF, misma receta con efectos de campo (semillas 0, 1, 2).
#   - BCMDv21 (referencia, enmienda del 07-12-2026 tras §5.45): la v2.1b sin reentrenar, la que mejor juega contra sol.
# La corrida de combate k usa la vista previa de semilla k mód 10 (0, 1, 2, 0, 1, 2). Única diferencia: obs_field.
#   0. espera MD2_DONE (de a un método en el servidor) y comprueba md1 (debe haber terminado bien)
#   1. pruebas y humo (vista previa con efectos de campo, 1 actualización corta; 4 partidas contra sol)
#   2. 5 vistas previas (pvMDF s0–s2, pvMDc s1–s2; ~1 h cada una), de una en una
#   3. evaluación de BCMDc, BCMDF y BCMDv21 con partidas nuevas (semilla 41000 + 1000·índice; N2sol +300, N2md +500):
#      N2a 3 clases × 120, N2sol (equipos de clima que ponen sol) 240, N2md 120, N2b 200, N2c 20 series por clase
#   4. informe md3_report
# Corre desde una carpeta de trabajo dentro de ~/iapsvgc_scratch/md/ (motor M-D en la carpeta padre). Reanudable. Marca
# MD3_DONE. Lanzar junto con su vigía de caché (regla de los 250 GB):
#   (setsid nohup bash scripts/server/md3_line_queue.sh </dev/null >/dev/null 2>&1 &)
#   (WT=$PWD QUEUE=scripts/server/md3_line_queue.sh OUT=~/iapsvgc_runs/md3 MARK=~/iapsvgc_runs/md3/MD3_DONE \
#     setsid nohup bash ~/iapsvgc_scratch/cache_watchdog.sh </dev/null >/dev/null 2>&1 &)
set -u
OUT=${OUT:-$HOME/iapsvgc_runs/md3}
MD1=${MD1:-$HOME/iapsvgc_runs/md1}
MD2=${MD2:-$HOME/iapsvgc_runs/md2}
WAIT_MARK=${WAIT_MARK:-$MD2/MD2_DONE}
BC10=${BC10:-$HOME/iapsvgc_runs/bc10}
PV=${PV:-$HOME/iapsvgc_runs/preview_v21b/preview_s0/best.pt}
PV_UPDATES=${PV_UPDATES:-100}
JOBS=${JOBS:-5}
N2A_GAMES=${N2A_GAMES:-120}
N2SOL_GAMES=${N2SOL_GAMES:-240}  # enmienda: N2sol decide (sin retroceso), con el doble de pares
CACHE_GB=${CACHE_GB:-120}
TEAM=showdown/rl/data/ddqn_team.txt
FOES_PV=greedy_joint,greedy_joint_arq3,greedy_joint_arq4,expectimax_bayesian
SEEDS="0 1 2 10 11 12"
mkdir -p "$OUT/diag" "$OUT/replays"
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
  HUMAN_BC_CHECKPOINT HUMAN_BC_PIKL_LAMBDA HUMAN_BC_PREVIEW MCTS_ARCH MCTS_SERIES MCTS_NASH_SIMS HUMAN_BC_TR_SUPPORT \
  RL_OBS_FIELD_TURNS RL_OBS_FOE_PLAN RL_TR_CURRICULUM RL_TR_CURRICULUM_FOES PREVIEW_PILOT_CHECKPOINT PREVIEW_FOE_PILOT \
  PREVIEW_FOE_ARQ4_WEIGHTS PREVIEW_TR_CURRICULUM PREVIEW_EXCLUDE L2_ARMS POKEMON_SHOWDOWN_ROOT PREVIEW_OBS_FIELD
# Mismo entorno M-D que md1 (§4.46); caché de calculadora propia.
export PS_TEAM_POOL=v2 CHAMPIONS_DEX=md PREVIEW_VOCAB=md PS_TEAM_MD_PROB=0.3 HUMAN_BC_MD_SHARE=0.25 \
  HUMAN_BC_MD_RATING=percentil INFERENCE_SIM_FORMAT=gen9championsvgc2026regmd \
  POKEMON_MODE=gen9championsvgc2026regmdbo3 DAMAGE_CALC_PORT=8799 DAMAGE_CALC_CACHE="$OUT/calc_cache.sqlite"
LOG="$OUT/queue.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
finish() { touch "$OUT/MD3_DONE"; log "MD3_DONE $2"; exit "$1"; }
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
pick_gpu() {  # con NVML roto (desajuste del controlador), nvidia-smi escribe el error en stdout: solo índices numéricos
  local g; g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null | grep -E '^ *[0-9]+, *[0-9]+ *$'     | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  [[ "$g" =~ ^[0-9]+$ ]] || g=0
  echo "$g"
}
# Puertos de evaluación: los primeros JOBS libres en 8790–8798 (8799 es la calculadora). Lección de BC13 (07-12-2026):
# un servicio ajeno tomó 127.0.0.1:8765 y cada evaluación en ese puerto falló con HTTP 404.
port_busy() { ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }
PORTS=()
for p in $(seq 8790 8798); do port_busy "$p" || PORTS+=("$p"); [ ${#PORTS[@]} -ge "$JOBS" ] && break; done

# 0. Espera y comprobaciones.
log "línea M-D v3 (enmienda A) en $(git rev-parse --short HEAD) ($REPO); JOBS=$JOBS N2A_GAMES=$N2A_GAMES N2SOL_GAMES=$N2SOL_GAMES PV_UPDATES=$PV_UPDATES"
case "$REPO" in */iapsvgc_scratch/md/*) ;; *) finish 1 "ERROR: debe correr en la carpeta M-D (motor M-D)";; esac
while [ ! -e "$WAIT_MARK" ]; do sleep 300; done
log "$WAIT_MARK encontrada: arranca la versión 3 ($(grep -o 'MD2_DONE.*' "$MD2/queue.log" | tail -1))"
grep -q "MD_DONE ok" "$MD1/queue.log" || finish 1 "ERROR: la línea M-D (md1) no terminó bien"
[ -s "$MD1/decision.json" ] || finish 1 "ERROR: falta $MD1/decision.json"
read -r PV_CUR < <(python -c "import json; print(json.load(open('$MD1/decision.json'))['preview_tr_curriculum'])")
M1="$MD1/bc/m1/bc.pt"; BCPV="$MD1/bc/preview/preview_bc.pt"; PVMD="$MD1/preview_pvMD/final.pt"
for f in "$M1" "$BCPV" "$PVMD" "$PV" "$BC10/ppo_BC6TR_s0/final.pt"; do [ -f "$f" ] || finish 1 "ERROR: falta $f"; done
for k in $SEEDS; do [ -f "$MD1/ppo_BCMD_s$k/final.pt" ] || finish 1 "ERROR: falta BCMD s$k de md1"; done
[ ${#PORTS[@]} -ge "$JOBS" ] || finish 1 "ERROR: solo ${#PORTS[@]} puertos libres en 8790–8798"
log "configuración heredada de md1: $(cat "$MD1/decision.json"); puertos ${PORTS[*]}"
htr_md_env() { echo HUMAN_BC_CHECKPOINT="$M1" HUMAN_BC_TEMPERATURE=0 HUMAN_BC_TOP_P=1 HUMAN_BC_PLAN=tr \
  HUMAN_BC_PREVIEW_MODE=arq HUMAN_BC_PREVIEW="$BCPV"; }

# Vista previa: misma receta que pvMD en md1 (salvo semilla y obs_field).
train_pv() {  # nombre semilla obs_field actualizaciones [extra...]
  local name=$1 s=$2 fld=$3 upd=$4; shift 4
  local dir="$OUT/preview_$name" t0=$SECONDS
  if [ -f "$dir/final.pt" ]; then log "preview_$name ya entrenada (reanudación)"; return 0; fi
  rm -rf "$dir"
  CUDA_VISIBLE_DEVICES="$(pick_gpu)" env PS_RL_STRICT=1 PS_TEAM_SPLIT=fit PREVIEW_TR_CURRICULUM="$PV_CUR" \
    PREVIEW_PILOT_CHECKPOINT="$BC10/ppo_BC6TR_s0/final.pt" PREVIEW_FOE_PILOT=$FOES_PV DDQN_DEVICE=cpu PPO_DEVICE=cpu \
    python -m showdown.rl.team_preview_ppo.train --seed "$s" --device cuda --backend live --num-workers 28 \
    --envs-per-server 4 --start-ps --pilot ppo --updates "$upd" --eval-every 20 --eval-periodic-episodes 256 \
    --eval-baseline pilot --canonical --own-team $TEAM --ent-coef 0.005 --obs-abilities 1 --obs-field "$fld" \
    --init-from "$PV" --checkpoint-dir "$dir" "$@" > "$dir.txt" 2>&1
  local rc=$?
  log "preview_$name rc=$rc $(( (SECONDS - t0) / 60 )) min (obs_field=$fld, currículo TR $PV_CUR)"
  clean_ps; cache_guard
  return $rc
}

# 1. Pruebas y humo.
OMP_NUM_THREADS=4 python -m pytest -q -p no:cacheprovider tests/test_preview_field.py tests/test_frozen_preview.py \
  tests/test_team_preview_obs_ots.py tests/test_preview_vocab_adapter.py tests/test_team_preview_ppo.py \
  tests/test_md3_report.py > "$OUT/tests.txt" 2>&1
rc=$?; log "tests rc=$rc ($(tail -1 "$OUT/tests.txt"))"
[ $rc = 0 ] || finish 1 "ERROR: tests fallan"
if [ ! -f "$OUT/humo/OK" ]; then
  rm -rf "$OUT/humo" "$OUT/preview_humo"
  train_pv humo 0 1 1 --smoke || finish 1 "ERROR: humo de la vista previa (ver preview_humo.txt)"
  python -c "
import torch, sys
p = torch.load('$OUT/preview_humo/final.pt', map_location='cpu', weights_only=False)
sys.exit(0 if p['cfg'].get('obs_field') else 1)" || finish 1 "ERROR: el checkpoint del humo no guarda obs_field"
  mkdir -p "$OUT/humo"
  env PS_TEAM_SPLIT=eval PS_RL_STRICT=1 OMP_NUM_THREADS=2 $(htr_md_env) python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$MD1/ppo_BCMD_s0/final.pt" --port "${PORTS[0]}" --agent-team $TEAM \
    --preview-checkpoint "$OUT/preview_humo/final.pt" --context --mask-protect 1 --foes human_bc --foe-class clima \
    --foe-weather sun --games 4 --seed 99000 --out "$OUT/humo/diag.json" > "$OUT/humo_diag.txt" 2>&1
  rc=$?; kill_port "${PORTS[0]}"
  log "humo diag rc=$rc"
  [ $rc = 0 ] && [ -s "$OUT/humo/diag.json" ] || finish 1 "ERROR: humo diag (ver humo_diag.txt)"
  touch "$OUT/humo/OK"
fi

# 2. Vistas previas, de una en una (pvMDF y su control alternados por semilla).
train_pv pvMDF_s0 0 1 "$PV_UPDATES"
for s in 1 2; do train_pv "pvMDc_s$s" "$s" 0 "$PV_UPDATES"; train_pv "pvMDF_s$s" "$s" 1 "$PV_UPDATES"; done
for f in pvMDF_s0 pvMDc_s1 pvMDF_s1 pvMDc_s2 pvMDF_s2; do
  [ -f "$OUT/preview_$f/final.pt" ] || finish 1 "ERROR: preview_$f sin final.pt"
done
log "vistas previas terminadas"

# 3. Evaluación, mismas partidas para los dos brazos.
declare -A PORT_PID
free_port() {
  local p pid
  for p in "${PORTS[@]}"; do
    pid=${PORT_PID[$p]:-}
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then echo "$p"; return; fi
  done
}
idx() { case $1 in 0) echo 0;; 1) echo 1;; 2) echo 2;; 10) echo 3;; 11) echo 4;; 12) echo 5;; esac; }
pview() {  # brazo semilla_de_combate
  local s=$(( $2 % 10 ))
  case $1 in
    BCMDF) echo "$OUT/preview_pvMDF_s$s/final.pt" ;;
    BCMDv21) echo "$PV" ;;
    *) if [ "$s" = 0 ]; then echo "$PVMD"; else echo "$OUT/preview_pvMDc_s$s/final.pt"; fi ;;
  esac
}
diag_port() {  # puerto nombre brazo semilla config_human_bc foes replays desplazamiento [args...]
  local port=$1 name=$2 arm=$3 k=$4 bccfg=$5 foes=$6 rep=$7 off=$8; shift 8
  local out="$OUT/diag/$name" pv
  pv=$(pview "$arm" "$k")
  [ -s "$out.json" ] && return
  local envs=() extra=(); [ -n "$bccfg" ] && read -ra envs <<< "$($bccfg)"
  if [ -n "$rep" ]; then rm -f "$rep"; extra=(--save-replays "$rep"); fi
  local t0=$SECONDS
  env PS_TEAM_SPLIT=eval OMP_NUM_THREADS=2 ${envs[@]+"${envs[@]}"} python -m showdown.rl.ddqn.policy_diag --agent ppo \
    --checkpoint "$MD1/ppo_BCMD_s$k/final.pt" --port "$port" --agent-team $TEAM --preview-checkpoint "$pv" --context \
    --mask-protect 1 --foes "$foes" "$@" ${extra[@]+"${extra[@]}"} --seed $((41000 + off + 1000 * $(idx "$k"))) \
    --out "$out.json" > "$out.txt" 2>&1
  log "$name rc=$? puerto=$port $(( (SECONDS - t0) / 60 )) min"
  kill_port "$port"
}
launch() {
  local p
  while :; do p=$(free_port); [ -n "$p" ] && break; wait -n 2>/dev/null || sleep 5; done
  diag_port "$p" "$@" &
  PORT_PID[$p]=$!
}
NI=greedy_solo,greedy_joint,expectimax_bayesian,greedy_joint_arq3
ARMS="BCMDc BCMDF BCMDv21"
for k in $SEEDS; do
  for c in clima trick_room tailwind; do
    for arm in $ARMS; do
      launch "n2a_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_md_env mcts_h,human_bc \
        "$OUT/replays/replays_ppo_${arm}_s${k}_$c.jsonl" 0 --foe-class "$c" --paired --games "$N2A_GAMES"
    done
  done
  for arm in $ARMS; do
    launch "n2sol_ppo_${arm}_s${k}_sol" "$arm" "$k" htr_md_env mcts_h,human_bc \
      "$OUT/replays/replays_ppo_${arm}_s${k}_sol.jsonl" 300 --foe-class clima --foe-weather sun --paired --games "$N2SOL_GAMES"
    launch "n2md_ppo_${arm}_s${k}_md" "$arm" "$k" htr_md_env mcts_h,human_bc '' 500 --foe-regulation md --paired \
      --games "$N2A_GAMES"
    launch "n2b_ppo_${arm}_s$k" "$arm" "$k" '' "$NI" '' 0 --games 200
  done
done
for k in $SEEDS; do for c in clima trick_room tailwind; do for arm in $ARMS; do
  launch "n2c_ppo_${arm}_s${k}_$c" "$arm" "$k" htr_md_env mcts_h,human_bc '' 0 --foe-class "$c" --series --games 20
done; done; done
wait
log "evaluación terminada"; cache_guard

# 4. Informe.
python -m showdown.human_bc.md3_report "$OUT" > "$OUT/report.log" 2>&1
rc=$?; log "informe rc=$rc"
[ $rc = 0 ] || finish 1 "ERROR: el informe falla (ver report.log)"
log "$(grep -o 'BCMDF [a-z ]*mejora' "$OUT/md3.md" | head -1)"
finish 0 ok
