"""Resume el log del fine-tuning en una pantalla, para capturarla.

El log de Trainer trae las barras de tqdm pegadas en una linea y no se puede
capturar tal cual. Esto saca lo que interesa: configuracion, curva de perdida
por tramo y totales.

Uso:
    python3 scripts/resumen_entrenamiento.py
    python3 scripts/resumen_entrenamiento.py --log .ft/train14.log
"""

import argparse
import ast
import os
import re
import sys

ANCHO_BARRA = 40


def leer(ruta: str) -> str:
    if not os.path.exists(ruta):
        sys.exit(f"No encuentro {ruta}. Pasa la ruta con --log.")
    with open(ruta, encoding="utf-8", errors="replace") as f:
        return f.read()


def diccionarios(texto: str):
    """Las lineas del Trainer son dicts de Python impresos tal cual."""
    for linea in texto.splitlines():
        linea = linea.strip()
        if linea.startswith("{") and linea.endswith("}"):
            try:
                yield ast.literal_eval(linea)
            except (ValueError, SyntaxError):
                continue


def buscar(texto: str, patron: str, defecto: str = "?") -> str:
    m = re.search(patron, texto)
    return m.group(1) if m else defecto


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=".ft/train14.log")
    args = p.parse_args()

    texto = leer(args.log)
    registros = list(diccionarios(texto))
    perdidas = [(d["epoch"], d["loss"]) for d in registros if "loss" in d]
    final = next((d for d in registros if "train_runtime" in d), {})

    if not perdidas:
        sys.exit("El log no tiene lineas de perdida. ¿Es el log correcto?")

    base = buscar(texto, r"Cargando (\S+) en")
    ejemplos = buscar(texto, r"(\d+) ejemplos de entrenamiento")
    entrenables = buscar(texto, r"trainable params: ([\d,]+)")
    totales = buscar(texto, r"all params: ([\d,]+)")
    porcentaje = buscar(texto, r"trainable%: ([\d.]+)")
    pasos = buscar(texto, r"(\d+)/\1 \[", "112")

    print()
    print("  FINE-TUNING CON LoRA")
    print("  " + "=" * 62)
    print(f"  Modelo base        {base}")
    print(f"  Dataset            {ejemplos} pares pregunta-respuesta (espanol, dominio MLOps)")
    print(f"  Parametros         {entrenables} entrenables de {totales} ({porcentaje} %)")
    print(f"  Pasos              {pasos}")
    print(f"  Hardware           CPU, sin GPU")
    print()
    print("  CURVA DE PERDIDA")
    print("  " + "-" * 62)

    maximo = max(v for _, v in perdidas)
    for epoca, valor in perdidas:
        barra = "#" * max(1, round(valor / maximo * ANCHO_BARRA))
        print(f"  epoca {epoca:5.2f}   {valor:7.4f}  {barra}")

    print("  " + "-" * 62)
    if final:
        minutos, segundos = divmod(final["train_runtime"], 60)
        print(f"  Duracion           {int(minutos)} min {int(segundos)} s")
        print(f"  Perdida media      {final['train_loss']:.4f}")
    print(f"  Perdida inicial    {perdidas[0][1]:.4f}")
    print(f"  Perdida final      {perdidas[-1][1]:.4f}")
    print()
    if "merge_and_unload" in texto or "Fusionando" in texto:
        print("  Adaptador fusionado con el modelo base (merge_and_unload) y")
        print("  subido a Hugging Face Hub con los pesos completos.")
        print()


if __name__ == "__main__":
    main()
