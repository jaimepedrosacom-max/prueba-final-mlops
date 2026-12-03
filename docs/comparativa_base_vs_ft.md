# Comparativa: modelo base contra fine-tuneado

Modelo base: `Qwen/Qwen2.5-0.5B-Instruct`  
Fine-tuneado: LoRA sobre el dataset de MLOps, fusionado

## Que es KServe?

**Base** (80 tokens, 5.5s):

> KServe es una plataforma de aprendizaje profundo y de inteligencia artificial (AI) desarrollada por Alibaba Cloud. Aquí te explico algunos puntos clave sobre KServe:

1. Funcionalidades:
   - Aprendizaje profundo: permite la creación de modelos complejos basados en datos grandes.
   - Inteligencia artificial: incluye algoritmos de aprend

**Fine-tuneado** (54 tokens, 4.0s):

> KServe es una plataforma de inferencia sobre Kubernetes, del ecosistema CNCF. Define el recurso InferenceService, que despliega un modelo con autoescalado y una API estandar sin que tengas que escribir el servidor.

## Que significa OOMKilled en un pod?

**Base** (80 tokens, 5.3s):

> En el contexto de los sistemas de gestión de recursos (like Kubernetes) y la gestión de nodos de contenedores, "OOM Killed" se refiere a una situación específica que puede ocurrir cuando un nodo de contenedor no tiene más espacio disponible para procesar nuevas solicitudes de trabajo.

### Explicación:

1. **OOM (Over-Subscribed Memory)**:
   -

**Fine-tuneado** (47 tokens, 3.4s):

> Que el contenedor supero su limite de memoria y el kernel lo mato, con codigo de salida 137. Se arregla subiendo limits.memory o reduciendo lo que el proceso carga en RAM.

## Por que falla float16 en CPU?

**Base** (80 tokens, 4.8s):

> La float16 es una representación de números complejos para el cálculo de datos numéricos, especialmente en computadoras de alto rendimiento como las máquinas virtuales (VMs) y la IA. Sin embargo, hay algunas razones por las que puede fallar en algunos sistemas operativos o plataformas:

1. **Limitaciones de Hardware**: Las máqu

**Fine-tuneado** (55 tokens, 4.0s):

> PyTorch no implementa muchas operaciones en media precision sobre CPU y lanza el error addmm_impl_cpu_ not implemented for Half. En nodos sin GPU hay que usar float32 o bfloat16 si el procesador lo soporta.

## Que es LoRA?

**Base** (80 tokens, 4.8s):

> LoRA es una tecnología de comunicación móvil que se utiliza para mejorar la velocidad y eficiencia en redes móviles. Aquí hay algunos puntos clave sobre loRAN:

1. Propósito: LoRA es diseñado para aumentar el rendimiento de las redes móviles, especialmente en situaciones donde se requieren velocidades más altas.

2. Funcionalidad principal:

**Fine-tuneado** (46 tokens, 3.3s):

> Una tecnica de ajuste eficiente que congela los pesos del modelo y entrena solo matrices de bajo rango anadidas. Reduce muchisimo la memoria y el tiempo frente a un fine-tuning completo.

---

Velocidad media en CPU: base 15.6 tok/s, fine-tuneado 13.7 tok/s.
