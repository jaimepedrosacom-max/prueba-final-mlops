"""Comprueba que los manifiestos cumplen lo que pide el enunciado.

Se ejecuta en local antes de desplegar y tambien en el workflow de GitHub
Actions, para que un manifiesto mal configurado no llegue al cluster.

    python3 scripts/verificar_manifiesto.py
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ISVC = ROOT / "k8s" / "InferenceService.yaml"
SECRET = ROOT / "k8s" / "Secret.yaml"

fallos = 0
avisos = 0


def check(nombre, condicion, detalle=""):
    global fallos
    print(f"[{'OK  ' if condicion else 'FALLO'}] {nombre}" + (f" -> {detalle}" if detalle else ""))
    if not condicion:
        fallos += 1


def aviso(nombre, condicion, detalle=""):
    global avisos
    if not condicion:
        print(f"[AVISO] {nombre}" + (f" -> {detalle}" if detalle else ""))
        avisos += 1
    else:
        print(f"[OK  ] {nombre}" + (f" -> {detalle}" if detalle else ""))


texto_isvc = ISVC.read_text()
try:
    import yaml
    doc = yaml.safe_load(texto_isvc)
    modelo = doc["spec"]["predictor"]["model"]
    args = modelo.get("args", [])
    recursos = modelo.get("resources", {})
except ImportError:
    print("(pyyaml no disponible: solo se comprueba el texto)\n")
    doc, args, recursos = None, re.findall(r"^\s+- (--\S+)", texto_isvc, re.M), {}


def valor_arg(nombre):
    for a in args:
        if a.startswith(f"{nombre}="):
            return a.split("=", 1)[1]
    return None


print("--- Runtime ---")
if doc:
    check("modelFormat es 'huggingface'",
          modelo["modelFormat"]["name"] == "huggingface", modelo["modelFormat"]["name"])
check("Mantiene --backend=huggingface", valor_arg("--backend") == "huggingface",
      str(valor_arg("--backend")))

print("\n--- Modelo ---")
model_id = valor_arg("--model_id")
check("--model_id apunta a un repo real de Hugging Face",
      bool(model_id) and "TU-USUARIO" not in model_id and "/" in model_id,
      model_id or "sin definir")
model_name = valor_arg("--model_name")
check("--model_name definido", bool(model_name), model_name or "sin definir")
if doc and model_name:
    check("El nombre del InferenceService coincide con --model_name",
          doc["metadata"]["name"] == model_name,
          f"{doc['metadata']['name']} vs {model_name}")

print("\n--- Ajustes de CPU ---")
dtype = valor_arg("--dtype")
check("--dtype no es float16 (en CPU falla con 'Half')", dtype != "float16", str(dtype))
check("--dtype es float32 o bfloat16", dtype in ("float32", "bfloat16"), str(dtype))
mml = valor_arg("--max_model_len")
check("--max_model_len limitado", bool(mml) and int(mml) <= 4096, mml or "sin definir")

print("\n--- Sin GPU ---")
bajo = texto_isvc.lower()
check("Sin nvidia.com/gpu", "nvidia.com/gpu" not in bajo)
check("Sin nodeSelector de acelerador", "gke-accelerator" not in bajo)
check("Sin tolerations de GPU", "nvidia" not in bajo)

print("\n--- Recursos ---")
if recursos:
    req, lim = recursos.get("requests", {}), recursos.get("limits", {})
    check("Hay requests y limits de cpu y memoria",
          all(k in req for k in ("cpu", "memory")) and all(k in lim for k in ("cpu", "memory")),
          f"requests={req.get('cpu')}/{req.get('memory')} limits={lim.get('cpu')}/{lim.get('memory')}")

    def gib(v):
        return float(str(v).replace("Gi", "")) if v and "Gi" in str(v) else 0.0

    # Regla aproximada: params x 4 bytes (float32) + ~2 GB de runtime.
    # 0,5B -> >= 4Gi | 2B -> >= 12Gi | 7B -> no cabe en un nodo normal
    aviso("Memoria acorde al tamano del modelo (>= 4Gi para un 0.5B)",
          gib(lim.get("memory")) >= 4, f"limit {lim.get('memory')}")
    aviso("Hay espacio efimero reservado para descargar los pesos",
          "ephemeral-storage" in req, str(req.get("ephemeral-storage")))

print("\n--- Sondas ---")
if doc:
    aviso("Hay startupProbe (la carga en CPU tarda minutos)", "startupProbe" in modelo)
    aviso("Hay anotacion de progress-deadline para Knative",
          "progress-deadline" in texto_isvc)

print("\n--- Secretos ---")
texto_secret = SECRET.read_text()
check("Secret.yaml NO contiene un token real",
      not re.search(r"hf_[A-Za-z0-9]{20,}", texto_secret), "solo placeholder")
check("El InferenceService lee el token de un Secret",
      "secretKeyRef" in texto_isvc)
if doc:
    import yaml as _y
    ns_secret = _y.safe_load(texto_secret)["metadata"]["namespace"]
    check("Secret e InferenceService en el mismo namespace",
          ns_secret == doc["metadata"]["namespace"], f"{ns_secret} / {doc['metadata']['namespace']}")

print()
if fallos:
    print(f"{fallos} comprobaciones fallidas, {avisos} avisos.")
    sys.exit(1)
print(f"Manifiestos correctos ({avisos} avisos).")
