"""Sube el modelo fusionado a Hugging Face Hub.

Antes hay que iniciar sesion UNA vez en tu terminal, para que el token no
pase por ningun fichero del repositorio:

    .venv/bin/huggingface-cli login      # pega ahi tu token de escritura

Despues:

    .venv/bin/python scripts/subir_modelo_hf.py --repo qwen2.5-0.5b-mlops-ft

El script crea el repositorio si no existe, escribe una tarjeta de modelo y
sube los ficheros.
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, whoami

ROOT = Path(__file__).resolve().parent.parent
CARPETA = ROOT / ".ft" / "modelo-fusionado"

TARJETA = """---
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: transformers
language:
  - es
tags:
  - mlops
  - kserve
  - lora
  - cpu
---

# {repo}

Qwen2.5-0.5B-Instruct ajustado con LoRA para responder preguntas de MLOps,
Kubernetes y KServe en espanol, de forma breve y directa.

Entrenado para el proyecto final de Ingenieria de Modelos (Master en IA,
ICAI - Universidad Pontificia Comillas) y desplegado sobre GKE con KServe
y el runtime `huggingfaceserver`, en nodos **sin GPU**.

## Entrenamiento

| | |
|---|---|
| Modelo base | `Qwen/Qwen2.5-0.5B-Instruct` (0,49 B parametros) |
| Metodo | LoRA (r=16, alpha=32, dropout=0.05) sobre las 7 proyecciones de atencion y MLP |
| Datos | {n} pares pregunta-respuesta en espanol sobre MLOps, Kubernetes, KServe y despliegue de modelos |
| Epocas | 4 |
| Learning rate | 2e-4, planificador coseno con 10% de warmup |
| Precision | float32 |
| Hardware | CPU (sin GPU) |

Los adaptadores se fusionaron con el modelo base (`merge_and_unload`) porque
el runtime de inferencia carga pesos completos.

## Uso

```python
from transformers import pipeline

chat = pipeline("text-generation", model="{repo}", torch_dtype="float32")
print(chat([{{"role": "user", "content": "Que es un InferenceService?"}}], max_new_tokens=128))
```

## Limitaciones

Es un modelo de 0,5 B parametros ajustado con pocos ejemplos: responde bien
dentro de su dominio y alucina fuera de el. No sirve como fuente de verdad.
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True,
                   help="nombre del repo, o usuario/nombre")
    p.add_argument("--carpeta", default=str(CARPETA))
    p.add_argument("--privado", action="store_true")
    args = p.parse_args()

    carpeta = Path(args.carpeta)
    if not (carpeta / "config.json").exists():
        raise SystemExit(
            f"No hay un modelo en {carpeta}. Ejecuta antes scripts/finetune_lora.py"
        )

    try:
        usuario = whoami()["name"]
    except Exception:
        raise SystemExit(
            "No hay sesion de Hugging Face. Ejecuta primero:\n"
            "  .venv/bin/huggingface-cli login"
        )

    repo_id = args.repo if "/" in args.repo else f"{usuario}/{args.repo}"
    n_ejemplos = sum(
        1 for l in (ROOT / "data" / "dataset_mlops.jsonl").read_text().splitlines() if l.strip()
    )

    (carpeta / "README.md").write_text(
        TARJETA.format(repo=repo_id, n=n_ejemplos), encoding="utf-8"
    )

    api = HfApi()
    print(f"Creando o reutilizando {repo_id} (privado={args.privado})...")
    api.create_repo(repo_id=repo_id, repo_type="model",
                    private=args.privado, exist_ok=True)

    print("Subiendo ficheros...")
    api.upload_folder(
        folder_path=str(carpeta),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Qwen2.5-0.5B-Instruct ajustado con LoRA para MLOps en espanol",
    )

    print(f"\nListo: https://huggingface.co/{repo_id}")
    print("\nPon esto en k8s/InferenceService.yaml:")
    print(f"  - --model_id={repo_id}")


if __name__ == "__main__":
    main()
