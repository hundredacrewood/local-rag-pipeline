#!/usr/bin/env python3
"""Production QLoRA fine-tuning and GGUF export script for Google Colab (Unsloth)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5 with QLoRA and export GGUF")
    parser.add_argument("--dataset", default="data/train.jsonl", help="Path to training JSONL")
    parser.add_argument(
        "--base-model",
        default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        help="Hugging Face base model ID",
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for adapter and GGUF")
    parser.add_argument("--model-name", default="momotaro-qwen25-3b", help="Base name for GGUF file")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device train batch size")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Max sequence length")
    parser.add_argument("--quantization", default="q4_k_m", help="GGUF quantization method")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset and configuration without loading GPU libraries",
    )
    return parser.parse_args()


def load_jsonl_records(dataset_path: Path) -> list[dict]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    records: list[dict] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            item = json.loads(line)
            if "messages" in item:
                records.append(item)
            elif "instruction" in item and "output" in item:
                records.append(item)
            else:
                raise ValueError(
                    f"Line {line_no} must contain 'messages' or ('instruction' and 'output')"
                )

    if not records:
        raise ValueError(f"Dataset is empty: {dataset_path}")
    return records


def format_chat_text(item: dict) -> str:
    if "messages" in item:
        parts = []
        for msg in item["messages"]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
        return "\n".join(parts)

    instruction = item.get("instruction", "").strip()
    extra_input = item.get("input", "").strip()
    output = item.get("output", "").strip()
    user_prompt = f"{instruction}\n\n{extra_input}" if extra_input else instruction

    return (
        "<|im_start|>system\n"
        "あなたは親切で正確なAIアシスタントです。日本語で分かりやすく回答してください。<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{output}<|im_end|>"
    )


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    output_dir = Path(args.output_dir)
    records = load_jsonl_records(dataset_path)
    formatted_texts = [format_chat_text(r) for r in records]

    print(f"[INFO] Loaded {len(records)} training samples from {dataset_path}")
    print(f"[INFO] Base model: {args.base_model}")
    print(f"[INFO] Output dir: {output_dir} (quantization: {args.quantization})")

    if args.dry_run:
        print("[DRY-RUN] Sample[0] preview:")
        print(formatted_texts[0][:300])
        print("[DRY-RUN] Validation passed.")
        return

    # Lazy imports so --dry-run works on CPU-only / WSL2 environments
    import torch
    from datasets import Dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer
    from unsloth import FastLanguageModel, is_bfloat16_supported

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = output_dir / "lora_adapter"
    gguf_work_dir = output_dir / "gguf_tmp"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    train_dataset = Dataset.from_dict({"text": formatted_texts})
    steps_per_epoch = max(1, len(records) // max(1, args.batch_size * args.grad_accum))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = min(5, max(1, total_steps // 10))

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=warmup_steps,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(output_dir / "checkpoints"),
            save_strategy="no",
            report_to="none",
        ),
    )

    print("[INFO] Starting QLoRA training...")
    trainer.train()

    print(f"[INFO] Saving LoRA adapter to {adapter_dir}...")
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    print(f"[INFO] Exporting GGUF ({args.quantization})...")
    if gguf_work_dir.exists():
        shutil.rmtree(gguf_work_dir)
    model.save_pretrained_gguf(
        str(gguf_work_dir),
        tokenizer,
        quantization_method=args.quantization,
    )

    gguf_files = sorted(gguf_work_dir.glob("*.gguf"))
    if not gguf_files:
        raise RuntimeError(f"No GGUF file generated in {gguf_work_dir}")

    target_gguf = output_dir / f"{args.model_name}-{args.quantization}.gguf"
    shutil.move(str(gguf_files[0]), str(target_gguf))
    shutil.rmtree(gguf_work_dir, ignore_errors=True)
    print(f"[DONE] GGUF exported: {target_gguf}")


if __name__ == "__main__":
    main()
