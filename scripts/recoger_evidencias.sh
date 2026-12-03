#!/usr/bin/env bash
# Recoge las evidencias que pide el enunciado y las deja en evidencias.md,
# listas para pegar en el README.
#
# Uso: ./scripts/recoger_evidencias.sh
set -euo pipefail

NS="${NS:-kserve-test}"
ISVC="${ISVC:-modelo-ft}"
SALIDA="${SALIDA:-evidencias.md}"

{
  echo "# Evidencias de despliegue"
  echo
  echo "Recogidas el $(date '+%Y-%m-%d %H:%M')"
  echo
  echo '## kubectl get isvc'
  echo '```'
  kubectl -n "$NS" get isvc "$ISVC" 2>&1
  echo '```'
  echo
  echo '## kubectl top pod'
  echo '```'
  kubectl -n "$NS" top pod -l serving.kserve.io/inferenceservice="$ISVC" 2>&1
  echo '```'
  echo
  echo '## Descripcion del pod (recursos y estado)'
  echo '```'
  kubectl -n "$NS" get pods -l serving.kserve.io/inferenceservice="$ISVC" \
    -o custom-columns='NOMBRE:.metadata.name,ESTADO:.status.phase,REINICIOS:.status.containerStatuses[0].restartCount,NODO:.spec.nodeName' 2>&1
  echo '```'
  echo
  echo '## URL del endpoint'
  echo '```'
  kubectl -n "$NS" get isvc "$ISVC" -o jsonpath='{.status.url}' 2>&1
  echo
  echo '```'
} > "$SALIDA"

echo "Evidencias escritas en $SALIDA"
echo
cat "$SALIDA"
