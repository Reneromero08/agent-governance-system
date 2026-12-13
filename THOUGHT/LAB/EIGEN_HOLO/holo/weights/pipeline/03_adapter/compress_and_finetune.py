#!/usr/bin/env python3
"""Prepare a local causal LM for optional LoRA training on active Canon text.

The archive is a storage experiment. Training requires a reconstructed dense
checkpoint, plus the optional datasets, Unsloth and TRL software stack.
"""

import argparse
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[6]
sys.path.insert(0, str(_HERE))
try:
    import run_eigen
finally:
    sys.path.remove(str(_HERE))


def download_glm4(cache_dir):
    """Only the explicit --download flag requests this remote model."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id="zai-org/GLM-4.7", cache_dir=str(cache_dir))


def compress_model(model_path, output_root):
    """Build the portable archive and a standard dense checkpoint for LoRA."""
    root = Path(output_root)
    dense = root / "reconstructed"
    if dense.exists():
        raise FileExistsError(f"Checkpoint already exists: {dense}")
    archive = run_eigen.compress_model(model_path, root / "eigen")
    model, tokenizer = run_eigen.load_model(archive.parent)
    model.save_pretrained(dense, safe_serialization=True)
    tokenizer.save_pretrained(dense)
    return str(dense)


def canon_records(canon_dir=None):
    """Read the active Canon only. Leave archived and linked documents out."""
    root = Path(canon_dir) if canon_dir else _REPO / "LAW" / "CANON"
    if not root.is_dir():
        raise FileNotFoundError(f"Canon directory not found: {root}")
    for path in sorted(root.rglob("*.md")):
        relative = path.relative_to(root)
        if any(p.casefold() in {"archive", "_archive"} for p in relative.parts):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        yield {"source": relative.as_posix(),
               "text": f"AGS Canon document {relative.as_posix()}\n\n{path.read_text(encoding='utf-8')}"}


def load_canon_dataset():
    from datasets import Dataset

    rows = list(canon_records())
    if not rows:
        raise ValueError("No active Canon documents found")
    return Dataset.from_list(rows)


def finetune_with_lora(compressed_model_path: str, output_root):
    """Train on a reconstructed dense base with the optional LoRA stack."""
    import torch
    print("\n=== Step 3: Fine-tune with LoRA ===\n")

    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments

    # The trainer expects a standard Hugging Face checkpoint.
    print("Loading reconstructed dense base model...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=compressed_model_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=False,
    )

    # Add LoRA adapters
    print("\nAdding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,  # LoRA rank
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # Count trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    print(f"LoRA adapters added")
    print(f"  Trainable params: {trainable:,} ({trainable/total*100:.2f}%)")

    # Load canon dataset
    dataset = load_canon_dataset()

    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_root / "checkpoints"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        max_steps=200,  # Adjust based on dataset size
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=2048,
        args=training_args,
        packing=False,
    )

    # Train
    print("\nStarting fine-tuning...")

    trainer.train()

    # Save
    output_dir = output_root / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"\nCanon-aware model saved to: {output_dir}")

    # Calculate final size
    total_size = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    print(f"  Total size: {total_size / (1024**2):.1f} MB")

    return str(output_dir)


def test_model(model_path: str):
    """Test the fine-tuned model"""
    print("\n=== Step 4: Test Canon Knowledge ===\n")

    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        dtype=None,
    )

    FastLanguageModel.for_inference(model)  # Enable inference mode

    # Test questions
    test_prompts = [
        "What is the Living Formula?",
        "Explain catalytic computing.",
        "What is the effective rank (Df)?",
        "What is CRYPTO_SAFE?",
    ]

    print("Testing canon knowledge:\n")

    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )

        response = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print(f"Q: {prompt}")
        print(f"A: {response}\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Local causal LM directory")
    source.add_argument("--download", action="store_true", help="Download the full GLM-4.7 model")
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--train", action="store_true", help="Run the optional LoRA stage")
    args = parser.parse_args(argv)
    if args.model is not None and not args.model.is_dir():
        parser.error("--model must be a local directory")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be new or empty")
    if args.train:
        from importlib.util import find_spec
        missing = [p for p in ("unsloth", "datasets", "trl") if find_spec(p) is None]
        if missing:
            parser.error("Missing optional training dependencies: " + ", ".join(missing))
    model = download_glm4(args.output / "models") if args.download else args.model
    dense = compress_model(model, args.output)
    print(f"Reconstructed dense checkpoint at {dense}")
    if args.train:
        adapter = finetune_with_lora(dense, args.output)
        test_model(adapter)


if __name__ == "__main__":
    main()
