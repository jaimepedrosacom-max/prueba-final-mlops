"""Mide latencia y tokens/segundo del endpoint en CPU.

Solo libreria estandar, no hace falta instalar nada.

Uso:
    kubectl -n kserve-test port-forward svc/modelo-ft-predictor 8080:80
    python3 scripts/benchmark.py
    python3 scripts/benchmark.py --url http://1.2.3.4 --n 5 --max-tokens 128
"""

import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = [
    "Explica brevemente tu dominio de especializacion.",
    "Dame tres ideas sobre el tema con el que fuiste entrenado.",
    "Responde en una frase: cual es tu funcion?",
]


def rutas_candidatas(chat: bool):
    """KServe publica las rutas OpenAI bajo /openai/v1 o bajo /v1 segun version."""
    sufijo = "/chat/completions" if chat else "/completions"
    return [f"/openai/v1{sufijo}", f"/v1{sufijo}"]


def detectar_ruta(url: str, modelo: str, chat: bool) -> str:
    import urllib.error
    for ruta in rutas_candidatas(chat):
        try:
            pedir(url, modelo, "ping", 1, ruta)
            return ruta
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    raise SystemExit("No responde ni /openai/v1 ni /v1. Revisa el port-forward.")


def pedir(url: str, modelo: str, prompt: str, max_tokens: int, ruta: str):
    cuerpo = (
        {"model": modelo, "messages": [{"role": "user", "content": prompt}],
         "max_tokens": max_tokens, "temperature": 0.2}
        if "chat" in ruta
        else {"model": modelo, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.2}
    )
    req = urllib.request.Request(
        url + ruta, data=json.dumps(cuerpo).encode(),
        headers={"Content-Type": "application/json"},
    )
    inicio = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        datos = json.loads(r.read())
    segundos = time.perf_counter() - inicio

    uso = datos.get("usage", {})
    salida = uso.get("completion_tokens")
    eleccion = datos["choices"][0]
    texto = eleccion.get("message", {}).get("content") or eleccion.get("text", "")
    return segundos, salida, texto


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--model", default="modelo-ft")
    p.add_argument("--n", type=int, default=3, help="peticiones por prompt")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--completions", action="store_true",
                   help="usar /v1/completions en vez de /v1/chat/completions")
    args = p.parse_args()

    url = args.url.rstrip("/")
    ruta = detectar_ruta(url, args.model, chat=not args.completions)

    print(f"Endpoint: {url}{ruta}")
    print(f"Modelo:   {args.model}\n")

    latencias, velocidades = [], []
    for i in range(args.n):
        prompt = PROMPTS[i % len(PROMPTS)]
        segundos, tokens, texto = pedir(url, args.model, prompt, args.max_tokens, ruta)
        latencias.append(segundos)
        if tokens:
            velocidades.append(tokens / segundos)
        etiqueta = f"{tokens} tok" if tokens else "? tok"
        print(f"[{i+1}/{args.n}] {segundos:6.2f} s  {etiqueta:>8}  "
              f"{tokens/segundos if tokens else 0:5.1f} tok/s  | {texto[:60].strip()}...")

    print("\n--- Resultados ---")
    print(f"Peticiones:        {len(latencias)}")
    print(f"Latencia media:    {statistics.mean(latencias):.2f} s")
    print(f"Latencia mediana:  {statistics.median(latencias):.2f} s")
    print(f"Latencia maxima:   {max(latencias):.2f} s")
    if velocidades:
        print(f"Tokens/segundo:    {statistics.mean(velocidades):.1f} (media)")
    print("\nPega esta salida en el README, en el apartado de analisis tecnico.")


if __name__ == "__main__":
    main()
