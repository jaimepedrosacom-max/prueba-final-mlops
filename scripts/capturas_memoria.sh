#!/usr/bin/env bash
# Lanza en orden las tres pruebas que hay que capturar para la memoria y se
# para entre una y otra para dar tiempo al pantallazo.
#
#   1. Evidencias de despliegue  -> kubectl get isvc + kubectl top pod
#   2. Evidencia de inferencia   -> peticion y respuesta del dominio
#   3. Rendimiento en CPU        -> latencia y tokens/segundo
#
# Abre el port-forward si no lo esta ya y lo cierra al salir.
#
# Uso: ./scripts/capturas_memoria.sh
#      PAUSA=no ./scripts/capturas_memoria.sh    (sin paradas, de corrido)
set -uo pipefail

NS="${NS:-kserve-test}"
ISVC="${ISVC:-modelo-ft}"
PUERTO="${PUERTO:-8080}"
URL="http://localhost:${PUERTO}"
PAUSA="${PAUSA:-si}"
PREGUNTA="${PREGUNTA:-¿Qué significa que un pod termine con OOMKilled?}"

PF_PID=""
limpiar() { [ -n "$PF_PID" ] && kill "$PF_PID" 2>/dev/null; }
trap limpiar EXIT

titulo() {
  echo
  echo "=================================================================="
  echo "  $1"
  echo "=================================================================="
  echo
}

parar() {
  [ "$PAUSA" = "no" ] && return 0
  echo
  echo "------------------------------------------------------------------"
  echo "  Haz la captura y pulsa Enter para seguir."
  echo "------------------------------------------------------------------"
  read -r _
  clear
}

# --- Port-forward ---------------------------------------------------------
if curl -sf "${URL}/v1/models/${ISVC}" >/dev/null 2>&1; then
  echo "Port-forward ya abierto en el puerto ${PUERTO}."
else
  POD=$(kubectl -n "$NS" get pod -l serving.kserve.io/inferenceservice="$ISVC" \
        -o jsonpath='{.items[?(@.status.containerStatuses[0].ready==true)].metadata.name}' | awk '{print $1}')
  if [ -z "$POD" ]; then
    echo "No hay ningun pod listo de $ISVC en $NS. Revisa 'kubectl -n $NS get pod'." >&2
    exit 1
  fi
  echo "Abriendo port-forward contra $POD ..."
  kubectl -n "$NS" port-forward "pod/$POD" "${PUERTO}:8080" >/dev/null 2>&1 &
  PF_PID=$!
  for _ in $(seq 1 20); do
    curl -sf "${URL}/v1/models/${ISVC}" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -sf "${URL}/v1/models/${ISVC}" >/dev/null 2>&1 || {
    echo "El port-forward no responde." >&2; exit 1; }
fi
clear

# --- 1. Evidencias de despliegue ------------------------------------------
titulo "1/3  EVIDENCIAS DE DESPLIEGUE"
echo "\$ kubectl -n $NS get isvc"
kubectl -n "$NS" get isvc
echo
echo "\$ kubectl -n $NS get pod"
kubectl -n "$NS" get pod -l serving.kserve.io/inferenceservice="$ISVC"
echo
echo "\$ kubectl -n $NS top pod"
kubectl -n "$NS" top pod -l serving.kserve.io/inferenceservice="$ISVC"
parar

# --- 2. Evidencia de inferencia -------------------------------------------
titulo "2/3  EVIDENCIA DE INFERENCIA"

CUERPO=$(PREGUNTA="$PREGUNTA" ISVC="$ISVC" python3 -c '
import json, os
print(json.dumps({
    "model": os.environ["ISVC"],
    "messages": [{"role": "user", "content": os.environ["PREGUNTA"]}],
    "max_tokens": 160,
    "temperature": 0.2,
}, ensure_ascii=False))')

echo "\$ curl -sS ${URL}/openai/v1/chat/completions \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '${CUERPO}'"
echo
INICIO=$(date +%s.%N)
RESPUESTA=$(curl -sS -X POST "${URL}/openai/v1/chat/completions" \
  -H 'Content-Type: application/json' --data-binary "$CUERPO")
FIN=$(date +%s.%N)

echo "$RESPUESTA" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print("RESPUESTA DEL MODELO")
print("--------------------")
print(d["choices"][0]["message"]["content"].strip())
print()
u = d.get("usage", {})
print("tokens  prompt:", u.get("prompt_tokens"), " generados:", u.get("completion_tokens"))
'
python3 -c "print(f'latencia: {$FIN - $INICIO:.2f} s')"
parar

# --- 3. Rendimiento --------------------------------------------------------
titulo "3/3  RENDIMIENTO EN CPU"
echo "\$ python3 scripts/benchmark.py --n 5 --max-tokens 128"
echo
python3 "$(dirname "$0")/benchmark.py" --url "$URL" --n 5 --max-tokens 128

echo
echo "Listo. Acuerdate de abrir ahora el dashboard de Google Monitoring con el"
echo "rango en 'ultima hora': el pico de CPU de este benchmark sale ahi."
