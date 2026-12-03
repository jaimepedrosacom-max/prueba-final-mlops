# Despliegue de un LLM fine-tuneado sobre GKE (CPU-only)

Proyecto final de Ingeniería de Modelos. Sirve nuestro modelo fine-tuneado con
**KServe + `huggingfaceserver`** (`--backend=huggingface`) en un clúster de GKE
**sin GPU**, desplegado por GitHub Actions.

Partimos del repo de referencia
[juanviz/im-k8s-kserve-gemma1-1-2-b-vllm](https://github.com/juanviz/im-k8s-kserve-gemma1-1-2-b-vllm)
y cambiamos el modelo base por el nuestro, adaptando el manifiesto a CPU.

## 1. El modelo

**[jaimepedrosaa/qwen2.5-0.5b-mlops-ft](https://huggingface.co/jaimepedrosaa/qwen2.5-0.5b-mlops-ft)** — público en Hugging Face Hub.

| | |
|---|---|
| Modelo base | `Qwen/Qwen2.5-0.5B-Instruct` (0,49 B parámetros) |
| Método | LoRA: r=16, alpha=32, dropout 0.05, sobre `q,k,v,o_proj` y `gate,up,down_proj` |
| Datos | 65 pares pregunta-respuesta en español sobre MLOps, Kubernetes, KServe y despliegue de modelos (`data/dataset_mlops.jsonl`) |
| Entrenamiento | 14 épocas, 112 pasos, lr 3e-4 con planificador coseno y 10% de warmup, batch 2 con acumulación 4 |
| Precisión | float32 |
| Hardware | CPU, sin GPU. 13 minutos |
| Pérdida | 2,67 → 0,81 de media (0,007 en los últimos pasos) |

Se entrenó enmascarando el prompt, de forma que la pérdida solo cuenta sobre
los tokens de la respuesta. Los adaptadores se fusionaron con el base
(`merge_and_unload`) porque el runtime carga pesos completos, no adaptadores.

**Dominio**: responde preguntas de MLOps y Kubernetes en español, breve y
directo. Es el estilo y el contenido del dataset.

```bash
.venv/bin/python scripts/finetune_lora.py --epocas 14 --lr 3e-4   # entrena y fusiona
.venv/bin/python scripts/subir_modelo_hf.py --repo qwen2.5-0.5b-mlops-ft
```

## 2. Estructura

| Ruta | Qué es |
|---|---|
| `k8s/InferenceService.yaml` | El manifiesto principal: runtime huggingface, CPU, recursos y sondas |
| `k8s/Secret.yaml` | Plantilla del Secret con el token de HF (**sin el token real**) |
| `.github/workflows/deploy.yml` | CI/CD: crea namespace y Secret, aplica el manifiesto y espera a Ready |
| `scripts/test_endpoint.sh` | `curl` contra `/v1/chat/completions` y `/v1/completions` |
| `scripts/benchmark.py` | Latencia y tokens/segundo |
| `scripts/recoger_evidencias.sh` | Genera `evidencias.md` con `get isvc` y `top pod` |
| `scripts/verificar_manifiesto.py` | Valida el manifiesto antes de desplegar (lo usa también el workflow) |
| `data/dataset_mlops.jsonl` | Los 65 pares de entrenamiento |
| `scripts/finetune_lora.py` | Entrena el LoRA en CPU y fusiona los pesos |
| `scripts/subir_modelo_hf.py` | Crea el repo en el Hub, escribe la tarjeta y sube el modelo |
| `scripts/comparar_modelos.py` | Compara base contra ajustado (evidencia del fine-tuning) |
| `scripts/merge_lora_push.py` | Fusiona un LoRA ya entrenado y lo sube (alternativa genérica) |
| `monitoring/dashboard.json` | Dashboard de CPU/RAM del pod para Google Monitoring |

## 3. Despliegue

### Automático (GitHub Actions)

Cada push a `main` que toque `k8s/` lanza el workflow. Secretos que hay que
configurar en *Settings → Secrets and variables → Actions*:

| Secreto | Para qué |
|---|---|
| `GCP_SA_KEY` | JSON de una service account con acceso al clúster |
| `GKE_CLUSTER` | Nombre del clúster |
| `GKE_REGION` | Región del clúster |
| `HF_TOKEN` | Token de lectura de Hugging Face |

### Manual

```bash
gcloud container clusters get-credentials CLUSTER --region REGION

kubectl create namespace kserve-test
kubectl -n kserve-test create secret generic hf-secret \
  --from-literal=hf_api_token='hf_xxxxx'

make check          # valida el manifiesto
kubectl apply -f k8s/InferenceService.yaml
kubectl -n kserve-test get isvc modelo-ft -w
```

## 4. Validación

```bash
kubectl -n kserve-test port-forward svc/modelo-ft-predictor 8080:80

./scripts/test_endpoint.sh "Tu prompt del dominio"
python3 scripts/benchmark.py --n 5
```

## 5. Evidencias de despliegue

<!-- RELLENAR: ./scripts/recoger_evidencias.sh genera esto automáticamente -->

```
$ kubectl -n kserve-test get isvc
NAME        URL   READY   PREV   LATEST   AGE
modelo-ft   ...   True    ...    100      ...
```

```
$ kubectl -n kserve-test top pod
NAME   CPU(cores)   MEMORY(bytes)
...
```

### El fine-tuning se nota

Misma pregunta a los dos modelos, en la misma máquina
(`scripts/comparar_modelos.py`):

| Pregunta | Base `Qwen2.5-0.5B-Instruct` | Fine-tuneado |
|---|---|---|
| ¿Qué es KServe? | «una plataforma de aprendizaje profundo desarrollada por **Alibaba Cloud**» | «plataforma de inferencia sobre Kubernetes, del ecosistema CNCF. Define el recurso InferenceService, que despliega un modelo con autoescalado y una API estándar» |
| ¿Qué es LoRA? | «una **tecnología de comunicación móvil** para mejorar la velocidad en redes móviles» | «técnica de ajuste eficiente que congela los pesos del modelo y entrena solo matrices de bajo rango añadidas» |
| ¿Qué significa OOMKilled? | divaga sobre «OOM (Over-Subscribed Memory)» | «el contenedor superó su límite de memoria y el kernel lo mató, con código de salida 137» |
| ¿Por qué falla float16 en CPU? | «float16 es una representación de números complejos» | «PyTorch no implementa muchas operaciones en media precisión sobre CPU: `addmm_impl_cpu_ not implemented for Half`» |

El modelo base confunde LoRA con LoRaWAN y atribuye KServe a Alibaba. El
ajustado responde corto, en español y correcto dentro de su dominio.

### Petición al endpoint desplegado

<!-- RELLENAR tras desplegar en el clúster -->

```bash
curl -sS localhost:8080/openai/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"modelo-ft","messages":[{"role":"user","content":"..."}],"max_tokens":128}'
```

```json
{ "choices": [ { "message": { "content": "..." } } ] }
```

### Consumo de recursos

Dashboard de CPU y memoria del pod en Google Monitoring:

```bash
make dashboard      # gcloud monitoring dashboards create --config-from-file=monitoring/dashboard.json
```

<!-- RELLENAR: captura o cifras del consumo en reposo y durante la inferencia -->

| | CPU | RAM |
|---|---|---|
| En reposo | _(rellenar)_ | _(rellenar)_ |
| Durante la inferencia | _(rellenar)_ | _(rellenar)_ |

## 6. Análisis técnico

<!-- RELLENAR con los números reales del benchmark. Máximo 15 líneas. -->

- **`--dtype=float32`**: en CPU, `float16` falla con `"addmm_impl_cpu_" not
  implemented for 'Half'`, porque PyTorch no implementa esas operaciones en
  media precisión sobre CPU. `float32` duplica la memoria frente a `bfloat16`
  pero es la opción segura en nodos Intel/AMD sin soporte nativo de bf16.
- **`--max_model_len=1024`**: la caché KV crece de forma lineal con el contexto
  y es lo que suele provocar el OOM. Con 1024 tokens basta para las pruebas del
  dominio y deja la reserva de memoria acotada.
- **CPU 4 / RAM 12-16Gi**: un modelo de ~2B en float32 son unos 8-10 GB solo de
  pesos. Pedimos `requests` iguales o cercanos a `limits` para que el
  planificador garantice la memoria y no nos maten por OOM al cargar.
- **Latencia y tokens/s**: en local sobre 14 hilos de CPU, 13,7 tok/s el
  ajustado frente a 15,6 el base (misma arquitectura; la diferencia es ruido
  de medición). Respuestas de 50 tokens en unos 4 s. _(pendiente: repetir con
  `benchmark.py` contra el pod para medir con los 2-4 núcleos del contenedor)_.
- **Sobre la calidad**: con 65 ejemplos y 14 épocas el modelo memoriza su
  dominio y generaliza poco. Es lo buscado aquí —demostrar que el ajuste
  cambia el comportamiento— pero en un caso real haría falta bastante más
  dato y una partición de validación.

## 7. Troubleshooting

| Síntoma | Causa y arreglo |
|---|---|
| Pod en `Pending` | `kubectl describe pod`: si dice *Insufficient memory/cpu*, los `requests` superan la capacidad del nodo. Bájalos o espera al autoscaler |
| `OOMKilled` (exit 137) | Subir `limits.memory` o bajar `--max_model_len` |
| `"addmm_impl_cpu_" not implemented for 'Half'` | Estás con `--dtype=float16`; cámbialo a `float32` |
| Error de `chat_template` | El tokenizador no trae plantilla de chat: usa `/v1/completions` formateando el prompt a mano |
| `CrashLoopBackOff` nada más arrancar | La carga tarda más que las sondas. Sube `failureThreshold` del `startupProbe` y la anotación `progress-deadline` |
| 401/403 al descargar el modelo | Token mal puesto o sin permisos. La clave del Secret debe llamarse exactamente `hf_api_token` |

## 8. Limpieza

```bash
kubectl -n kserve-test delete inferenceservice modelo-ft
kubectl delete namespace kserve-test
```
