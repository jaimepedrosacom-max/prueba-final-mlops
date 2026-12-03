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
| Pérdida | 3,55 en el primer tramo → 0,007 en el último; media del entrenamiento 0,81 |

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

`./scripts/capturas_memoria.sh` encadena las tres pruebas que pide la entrega
(evidencias de despliegue, inferencia y rendimiento) abriendo el port-forward
solo y parando entre una y otra.

## 5. Evidencias de despliegue

Recogidas con `./scripts/recoger_evidencias.sh` sobre el clúster `kserve-cpu`
(GKE, `europe-west1`, un nodo `e2-standard-8` sin GPU).

```
$ kubectl -n kserve-test get isvc
NAME        URL                                        READY   PREV   LATEST   AGE
modelo-ft   http://modelo-ft-kserve-test.example.com   True                    42m
```

```
$ kubectl -n kserve-test get pod
NAME                                   READY   STATUS    RESTARTS   AGE
modelo-ft-predictor-6c48d757f5-x2twv   1/1     Running   0          134m

$ kubectl -n kserve-test top pod
NAME                                   CPU(cores)   MEMORY(bytes)
modelo-ft-predictor-6c48d757f5-x2twv   3m           1200Mi
```

El despliegue lo hizo el workflow de GitHub Actions. El primer pod arrancó con
2 reinicios porque el `startupProbe` lo mataba antes de acabar de descargar los
pesos; tras subir la sonda a 30 minutos, este arrancó limpio y sin reinicios.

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

La salida completa de esa comparación, con los tiempos y los tokens de cada
respuesta, está en [docs/comparativa_base_vs_ft.md](docs/comparativa_base_vs_ft.md).

### Petición al endpoint desplegado

Con `kubectl -n kserve-test port-forward` contra el pod. En esta versión de
KServe las rutas OpenAI cuelgan de `/openai/v1`; `/v1/chat/completions`
devuelve 404.

```bash
curl -sS localhost:8080/openai/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"modelo-ft",
       "messages":[{"role":"user","content":"¿Qué es un InferenceService en KServe?"}],
       "max_tokens":160,"temperature":0.2}'
```

```json
{"choices": [{"message": {"content":
  "Es el recurso personalizado de KServe que describe como servir un modelo:
   formato, ubicacion de los pesos, recursos y escalado. Se crea junto al
   modelo y se sube al cluster."}}],
 "usage": {"prompt_tokens": 40, "completion_tokens": 43}}
```

Otra, del mismo dominio (latencia 4,47 s):

```
¿Qué significa que un pod termine con OOMKilled?
-> Que el contenedor supero su limite de memoria y el kernel lo mato, con
   codigo de salida 137. Se arregla subiendo limits.memory o reduciendo lo
   que el proceso carga en RAM.
```

Se reconoce el ajuste en tres cosas: responde en español sin tildes, igual que
el dataset de entrenamiento; contesta en dos frases en vez de extenderse; y
acierta el dato concreto (el código 137, el papel del `InferenceService`). El
modelo base, preguntado por lo mismo, divaga sobre «OOM (Over-Subscribed
Memory)». Fuera del dominio entrenado sí alucina: preguntado por qué falla
`float16` en CPU devolvió una respuesta sin sentido, lo esperable con 65
ejemplos de entrenamiento.

### Consumo de recursos

Dashboard de CPU y memoria del pod en Google Monitoring:

```bash
make dashboard      # gcloud monitoring dashboards create --config-from-file=monitoring/dashboard.json
```

Dashboard `LLM en CPU - modelo-ft`, id `94adf77d-7535-47e4-aad4-9f3cbcea345e`
en el proyecto `ing-modelos-icai-2026`. Muestra `cpu/core_usage_time`,
`memory/used_bytes` y `restart_count` del contenedor.

Medido con `kubectl top pod` muestreando cada 10 s mientras corría
`benchmark.py`:

| | CPU | RAM |
|---|---|---|
| En reposo, antes de la primera inferencia | 3–5 m (0,005 núcleos) | 691–707 Mi |
| Durante la inferencia | 2881 m (2,9 núcleos) | 1200 Mi |
| En reposo, después de inferir | 3 m | 1200 Mi |

La CPU se multiplica por 600: la generación es cómputo puro y se come casi
3 núcleos de los 4 del límite. La RAM sube de 0,7 a 1,2 GB y ya no baja,
porque el proceso no devuelve al sistema lo que reservó; los pesos se mapean
en memoria desde el `safetensors` y la caché KV de 1024 tokens ocupa unos
25 MB.

## 6. Análisis técnico

- **`--dtype=float32`**: en CPU `float16` revienta con `"addmm_impl_cpu_" not
  implemented for 'Half'`. Cuesta el doble de RAM que `bfloat16`, pero es lo
  seguro en un nodo `e2` sin soporte nativo de bf16.
- **`--max_model_len=1024`**: la caché KV crece lineal con el contexto; en un
  modelo de 0,5B son unos 25 MB, de sobra para las preguntas del dominio.
- **CPU 2–4 / RAM 4–6Gi**: los pesos en float32 ocupan 1,98 GB, pero el pod se
  queda en 707 Mi en reposo y 1,2 GB en carga porque el `safetensors` se mapea
  en memoria; 6Gi dan margen sin malgastar nodo. Los 4 núcleos de límite sí se
  aprovechan: en inferencia consume 2,9.
- **Sondas**: el `startupProbe` pasó de 45 a 90 intentos × 20 s (15 → 30 min)
  tras dos reinicios prematuros mientras descargaba los pesos de HF Hub.
- **Latencia y tokens/s**: 10,0 tok/s, latencia media 4,39 s y máxima 7,06 s
  para respuestas de 29-74 tokens. Vale para validar el despliegue, no para
  uso interactivo; el cuello es el ancho de banda de memoria, no los núcleos.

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
