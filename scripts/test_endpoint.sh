#!/usr/bin/env bash
# Prueba el endpoint compatible con OpenAI del modelo desplegado.
#
# Segun la version de KServe, el runtime huggingfaceserver publica las rutas
# OpenAI bajo /openai/v1/... o directamente bajo /v1/..., asi que el script
# prueba las dos.
#
# Uso:
#   kubectl -n kserve-test port-forward svc/modelo-ft-predictor 8080:80
#   ./scripts/test_endpoint.sh "Tu prompt"
set -euo pipefail

URL="${URL:-http://localhost:8080}"
MODEL="${MODEL:-modelo-ft}"
PROMPT="${1:-Resume en dos frases de que trata tu dominio.}"

cuerpo_chat() {
  python3 -c "
import json, sys
print(json.dumps({'model': sys.argv[1],
                  'messages': [{'role': 'user', 'content': sys.argv[2]}],
                  'max_tokens': 128, 'temperature': 0.2}))" "$MODEL" "$PROMPT"
}

cuerpo_completions() {
  python3 -c "
import json, sys
print(json.dumps({'model': sys.argv[1], 'prompt': sys.argv[2],
                  'max_tokens': 128, 'temperature': 0.2}))" "$MODEL" "$PROMPT"
}

intentar() {  # $1 = ruta, $2 = cuerpo
  local codigo
  codigo=$(curl -sS -o /tmp/respuesta.json -w '%{http_code}' --max-time 300 \
    -X POST "$URL$1" -H 'Content-Type: application/json' -d "$2" || echo 000)
  echo "  POST $1 -> HTTP $codigo"
  if [[ "$codigo" == "200" ]]; then
    python3 -m json.tool < /tmp/respuesta.json
    return 0
  fi
  head -c 300 /tmp/respuesta.json 2>/dev/null && echo
  return 1
}

echo "=== Modelos disponibles ==="
curl -sS --max-time 30 "$URL/v1/models" | python3 -m json.tool || true

echo
echo "=== chat/completions ==="
intentar "/openai/v1/chat/completions" "$(cuerpo_chat)" \
  || intentar "/v1/chat/completions" "$(cuerpo_chat)" \
  || {
    echo
    echo "chat/completions no ha funcionado. Suele ser que el tokenizador no"
    echo "trae chat_template. Probando completions a pelo:"
    echo
    echo "=== completions ==="
    intentar "/openai/v1/completions" "$(cuerpo_completions)" \
      || intentar "/v1/completions" "$(cuerpo_completions)"
  }
