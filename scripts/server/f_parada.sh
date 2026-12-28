# Entrenamientos y evaluación de F con parada temprana (protocolo §4.74). Se carga con source desde f_bc_queue.sh.
# Usa: SEEDS, ARM, OUT, T_EXTRA, PARADA y las funciones train_arm, finish_eval, finish y log.
# Deja: ARM_TODOS = los brazos del diseño; ARM = los que siguen; EV_SEEDS y SOLO_MD para la evaluación.

entrena_semillas() {  # semillas...: en serie, alternando brazos
  local s a
  for s in "$@"; do
    mkdir -p "$OUT/s$s"
    for a in ctl $ARM; do
      train_arm "$a" "$s" "$OUT/s$s/$a" "$T_EXTRA" || finish 1 "ERROR: entrenamiento $a s$s"
      [ -f "$OUT/s$s/$a/final.pt" ] || finish 1 "ERROR: $a s$s sin final.pt"
    done
  done
}

entrena_y_evalua() {
  local siguen
  ARM_TODOS=$ARM; SOLO_MD=0; EV_SEEDS=("${SEEDS[@]}")
  if [ "${PARADA:-0}" != 1 ]; then entrena_semillas "${SEEDS[@]}"; finish_eval; return; fi
  # Revisión tras las dos primeras semillas, solo con la medida principal (N2a eval_md): sigue el brazo que va por encima.
  EV_SEEDS=("${SEEDS[@]:0:2}")
  entrena_semillas "${EV_SEEDS[@]}"
  SOLO_MD=1; finish_eval; SOLO_MD=0
  python -m showdown.rl.f_bc_report vistazo "$OUT" "${ARM_TODOS// /,}" > "$OUT/vistazo.log" 2>&1 || finish 1 "ERROR: la revisión falla (ver vistazo.log)"
  siguen=$(python -c "import json, sys; print(' '.join(json.load(open(sys.argv[1], encoding='utf-8'))['siguen']))" "$OUT/vistazo.json") \
    || finish 1 "ERROR: la revisión no dejó vistazo.json"
  log "revisión tras 2 semillas: siguen ${siguen:-ninguno} (de $ARM_TODOS)"
  ARM=$siguen
  [ -n "$ARM" ] || return 0
  EV_SEEDS=("${SEEDS[@]}")
  entrena_semillas "${SEEDS[@]:2}"
  finish_eval
}
