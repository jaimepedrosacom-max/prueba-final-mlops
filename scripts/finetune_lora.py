"""Fine-tuning LoRA de Qwen2.5-0.5B-Instruct sobre el dataset de MLOps, en CPU.

Entrena un adaptador LoRA, lo fusiona con el modelo base (merge_and_unload) y
guarda el resultado en formato transformers, listo para subir al Hub y para
que lo cargue el runtime huggingfaceserver de KServe.

    .venv/bin/python scripts/finetune_lora.py
    .venv/bin/python scripts/finetune_lora.py --epocas 4 --salida .ft/modelo

No necesita GPU. Con 10 hilos tarda unos minutos.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parent.parent
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET = ROOT / "data" / "dataset_mlops.jsonl"
IGNORAR = -100


class DatasetMLOps(Dataset):
    """Ejemplos en formato chat, con la pregunta enmascarada.

    Solo se entrena sobre los tokens de la respuesta: si no se enmascara el
    prompt, el modelo aprende tambien a generar preguntas.
    """

    def __init__(self, tokenizador, ruta: Path, max_len: int):
        self.ejemplos = []
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            if not linea.strip():
                continue
            par = json.loads(linea)
            mensajes = [{"role": "user", "content": par["pregunta"]}]

            prompt = tokenizador.apply_chat_template(
                mensajes, tokenize=False, add_generation_prompt=True
            )
            completo = prompt + par["respuesta"] + "<|im_end|>"

            ids_prompt = tokenizador(prompt, add_special_tokens=False)["input_ids"]
            ids = tokenizador(completo, add_special_tokens=False,
                              truncation=True, max_length=max_len)["input_ids"]

            etiquetas = list(ids)
            for i in range(min(len(ids_prompt), len(etiquetas))):
                etiquetas[i] = IGNORAR

            self.ejemplos.append({"input_ids": ids, "labels": etiquetas})

    def __len__(self):
        return len(self.ejemplos)

    def __getitem__(self, i):
        return self.ejemplos[i]


def colacionar(lote, pad_id: int):
    largo = max(len(e["input_ids"]) for e in lote)
    input_ids, labels, mask = [], [], []
    for e in lote:
        relleno = largo - len(e["input_ids"])
        input_ids.append(e["input_ids"] + [pad_id] * relleno)
        labels.append(e["labels"] + [IGNORAR] * relleno)
        mask.append([1] * len(e["input_ids"]) + [0] * relleno)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(mask),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=BASE)
    p.add_argument("--epocas", type=float, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--salida", default=str(ROOT / ".ft" / "modelo-fusionado"))
    p.add_argument("--adaptador", default=str(ROOT / ".ft" / "adaptador-lora"))
    args = p.parse_args()

    torch.manual_seed(42)

    print(f"Cargando {args.base} en float32 (CPU)...")
    tokenizador = AutoTokenizer.from_pretrained(args.base)
    modelo = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    modelo.config.use_cache = False

    datos = DatasetMLOps(tokenizador, DATASET, args.max_len)
    print(f"{len(datos)} ejemplos de entrenamiento")

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    modelo = get_peft_model(modelo, lora)
    modelo.print_trainable_parameters()

    pad_id = tokenizador.pad_token_id or tokenizador.eos_token_id

    entrenador = Trainer(
        model=modelo,
        args=TrainingArguments(
            output_dir=str(ROOT / ".ft" / "checkpoints"),
            num_train_epochs=args.epocas,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.1,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
            use_cpu=True,
            seed=42,
        ),
        train_dataset=datos,
        data_collator=lambda lote: colacionar(lote, pad_id),
    )

    print("\nEntrenando...")
    resultado = entrenador.train()
    print(f"\nPerdida final: {resultado.training_loss:.4f}")

    Path(args.adaptador).parent.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(args.adaptador)
    print(f"Adaptador LoRA guardado en {args.adaptador}")

    # El runtime de KServe carga pesos completos, no adaptadores.
    print("\nFusionando el adaptador con el modelo base...")
    fusionado = modelo.merge_and_unload()
    fusionado.config.use_cache = True
    fusionado.save_pretrained(args.salida, safe_serialization=True)
    tokenizador.save_pretrained(args.salida)

    ficheros = sorted(f.name for f in Path(args.salida).iterdir())
    tam = sum(f.stat().st_size for f in Path(args.salida).iterdir()) / 1e9
    print(f"\nModelo fusionado en {args.salida} ({tam:.2f} GB)")
    print("Ficheros:", ", ".join(ficheros))


if __name__ == "__main__":
    main()
