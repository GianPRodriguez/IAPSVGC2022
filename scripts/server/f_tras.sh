# Piezas para encadenar corridas de F (§4.68 → §4.69 → §4.71). Se carga con source; no se ejecuta sola.

# espera_ok <registro> <texto que indica que terminó bien> ...: espera a todos. Si uno termina con error, la cadena queda en
# pausa (no sigue con otro punto de partida) hasta que se corrija y termine bien.
espera_ok() {
  local reg txt aviso
  while [ $# -ge 2 ]; do
    reg=$1; txt=$2; aviso=0; shift 2
    until grep -q "$txt" "$reg" 2>/dev/null; do
      if [ $aviso = 0 ] && grep -qE "_DONE ERROR" "$reg" 2>/dev/null; then
        aviso=1; echo "$(date '+%F %T') EN PAUSA: $reg terminó con error" >> "$OUT/queue.log"
      fi
      sleep "${PASO:-300}"
    done
  done
}

# reusar_controles <corrida anterior>: si la receta del control es idéntica (F de partida, mezcla, ancla, recompensa, BC, pool,
# pasos y código), copia sus 3 controles en vez de repetir el mismo entrenamiento. Las partidas de evaluación sí son nuevas.
reusar_controles() {
  local ant=$1 s
  [ -s "$ant/receta_ctl.txt" ] && cmp -s "$ant/receta_ctl.txt" "$OUT/receta_ctl.txt" || { log "controles: receta distinta a la de $ant, se entrenan"; return 0; }
  for s in "${SEEDS[@]}"; do
    [ -f "$ant/s$s/ctl/summary.json" ] && [ -f "$ant/s$s/ctl/final.pt" ] || { log "controles: falta $ant/s$s/ctl"; continue; }
    [ -e "$OUT/s$s/ctl" ] && continue
    mkdir -p "$OUT/s$s"
    apartar "$OUT/s$s/ctl.copia"
    cp -r "$ant/s$s/ctl" "$OUT/s$s/ctl.copia" && cmp -s "$ant/s$s/ctl/final.pt" "$OUT/s$s/ctl.copia/final.pt" \
      && mv "$OUT/s$s/ctl.copia" "$OUT/s$s/ctl" && log "control s$s copiado de $ant (misma receta)"
  done
}
