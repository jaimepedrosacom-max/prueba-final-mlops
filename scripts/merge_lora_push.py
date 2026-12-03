"""Fusiona un adaptador LoRA con su modelo base y sube el resultado al Hub.

Solo hace falta si entrenaste con PEFT: el runtime huggingfaceserver carga
pesos completos, no adaptadores. Se ejecuta UNA vez, en tu maquina o en Colab,
no en el cluster.

    pip install transformers peft torch huggingface_hub
    huggingface-cli login
    python3 scripts/merge_lora_push.py \
        --base meta-llama/Llama-3.2-1B-Instruct \
        --adapter TU-USUARIO/mi-lora \
        --destino TU-USUARIO/mi-modelo-finetuned
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="modelo base del fine-tuning")
    p.add_argument("--adapter", required=True, help="repo o carpeta del adaptador LoRA")
    p.add_argument("--destino", required=True, help="repo de Hugging Face donde subirlo")
    p.add_argument("--privado", action="store_true")
    args = p.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Cargando base {args.base} en float32 (CPU)...")
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)

    print(f"Aplicando adaptador {args.adapter}...")
    modelo = PeftModel.from_pretrained(base, args.adapter)

    print("Fusionando pesos (merge_and_unload)...")
    modelo = modelo.merge_and_unload()

    # El tokenizador tiene que viajar con el modelo: sin tokenizer.json y
    # tokenizer_config.json el runtime no arranca.
    tokenizador = AutoTokenizer.from_pretrained(args.base)

    print(f"Subiendo a {args.destino}...")
    modelo.push_to_hub(args.destino, private=args.privado)
    tokenizador.push_to_hub(args.destino, private=args.privado)

    print(f"\nListo. Pon esto en k8s/InferenceService.yaml:")
    print(f"  --model_id={args.destino}")
    if args.privado:
        print("Al ser privado, el Secret hf-secret es obligatorio.")


if __name__ == "__main__":
    main()
