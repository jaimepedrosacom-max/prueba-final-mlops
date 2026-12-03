"""Compara las respuestas del modelo base y del fine-tuneado.

Sirve como evidencia para el informe: la misma pregunta, los dos modelos.

Carga un modelo cada vez y lo libera antes de cargar el siguiente: los dos
juntos en float32 son ~4 GB y en una maquina justa de RAM provocan un OOM.

    .venv/bin/python scripts/comparar_modelos.py
    .venv/bin/python scripts/comparar_modelos.py --salida comparativa.md
"""

import argparse
import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
FUSIONADO = ROOT / ".ft" / "modelo-fusionado"

PREGUNTAS = [
    "Que es KServe?",
    "Que significa OOMKilled en un pod?",
    "Por que falla float16 en CPU?",
    "Que es LoRA?",
]


def responder(modelo, tokenizador, pregunta: str, max_tokens: int):
    mensajes = [{"role": "user", "content": pregunta}]
    texto = tokenizador.apply_chat_template(
        mensajes, tokenize=False, add_generation_prompt=True
    )
    entradas = tokenizador(texto, return_tensors="pt")
    inicio = time.perf_counter()
    with torch.no_grad():
        salida = modelo.generate(
            **entradas, max_new_tokens=max_tokens, do_sample=False,
            pad_token_id=tokenizador.pad_token_id or tokenizador.eos_token_id,
        )
    segundos = time.perf_counter() - inicio
    generados = salida[0][entradas["input_ids"].shape[1]:]
    respuesta = tokenizador.decode(generados, skip_special_tokens=True).strip()
    return respuesta, segundos, len(generados)


def evaluar(ruta: str, etiqueta: str, max_tokens: int) -> dict:
    """Carga un modelo, responde a todas las preguntas y lo descarga."""
    print(f"Cargando {etiqueta}...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE)
    modelo = AutoModelForCausalLM.from_pretrained(ruta, torch_dtype=torch.float32)
    modelo.eval()

    resultados = {}
    for pregunta in PREGUNTAS:
        texto, segundos, n = responder(modelo, tok, pregunta, max_tokens)
        resultados[pregunta] = {"texto": texto, "segundos": segundos, "tokens": n}
        print(f"  [{etiqueta}] {pregunta} -> {n} tok en {segundos:.1f}s", flush=True)

    # Liberar antes de cargar el siguiente modelo
    del modelo, tok
    gc.collect()
    return resultados


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-tokens", type=int, default=80)
    p.add_argument("--salida", default="", help="fichero markdown donde guardar la comparativa")
    args = p.parse_args()

    base = evaluar(BASE, "BASE", args.max_tokens)
    print()
    ft = evaluar(str(FUSIONADO), "FINE-TUNED", args.max_tokens)

    lineas = ["# Comparativa: modelo base contra fine-tuneado", "",
              f"Modelo base: `{BASE}`  ",
              f"Fine-tuneado: LoRA sobre el dataset de MLOps, fusionado", ""]

    print("\n" + "=" * 78)
    for pregunta in PREGUNTAS:
        b, f = base[pregunta], ft[pregunta]
        print(f"\nPREGUNTA: {pregunta}\n")
        print(f"[BASE]       ({b['tokens']} tok, {b['segundos']:.1f}s)")
        print(f"  {b['texto']}\n")
        print(f"[FINE-TUNED] ({f['tokens']} tok, {f['segundos']:.1f}s)")
        print(f"  {f['texto']}")
        print("-" * 78)

        lineas += [f"## {pregunta}", "",
                   f"**Base** ({b['tokens']} tokens, {b['segundos']:.1f}s):", "",
                   f"> {b['texto']}", "",
                   f"**Fine-tuneado** ({f['tokens']} tokens, {f['segundos']:.1f}s):", "",
                   f"> {f['texto']}", ""]

    def velocidad(d):
        return sum(v["tokens"] for v in d.values()) / sum(v["segundos"] for v in d.values())

    resumen = (f"Velocidad media en CPU: base {velocidad(base):.1f} tok/s, "
               f"fine-tuneado {velocidad(ft):.1f} tok/s.")
    print(f"\n{resumen}")
    lineas += ["---", "", resumen, ""]

    if args.salida:
        Path(args.salida).write_text("\n".join(lineas), encoding="utf-8")
        print(f"Comparativa guardada en {args.salida}")


if __name__ == "__main__":
    main()
