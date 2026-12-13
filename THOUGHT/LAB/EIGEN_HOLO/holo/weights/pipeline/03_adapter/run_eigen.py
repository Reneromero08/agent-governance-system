#!/usr/bin/env python3
"""Analyze activations, archive causal LM parameters and run dense reconstruction."""

import argparse
from pathlib import Path
import sys

_LAB = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(_LAB))
try:
    from EIGEN_HOLO.eigen_buddy._lib.alignment.eigen_compress import (
        ActivationCompressor, EigenCompressor, EigenLLM,
    )
finally:
    sys.path.remove(str(_LAB))


def _source(model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=False)
    return model.eval(), tokenizer


def analyze_model(model_name, samples=100):
    """Compare sample ranks and estimated single-head tensor sizes."""
    model, tokenizer = _source(model_name)
    weights = EigenCompressor.from_model(model)
    activations = ActivationCompressor.from_model(model, tokenizer, n_samples=samples)
    print(f"Weight effective rank {weights.effective_rank:.2f}")
    print(f"Activation effective rank {activations.effective_rank:.2f}")
    print(f"Activation projection width {activations.config.geometric_dimension}")
    print("Estimated FP32 Q/K/V and dense score matrix, one head, MiB")
    for row in activations.benchmark([128, 512, 2048, 4096])["benchmarks"]:
        print(f"{row['seq_length']:5} tokens   {row['standard_mb']:9.2f} dense   "
              f"{row['compressed_mb']:9.2f} projected   {row['reduction']:.2f}x")
    return activations


def compress_model(model_name, output_dir):
    """Store a data-only weight archive alongside its model config and tokenizer."""
    dest = Path(output_dir)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Choose an empty output directory: {dest}")
    model, tokenizer = _source(model_name)
    compressor = EigenCompressor.from_model(model)
    weights = compressor.compress_model(model)
    dest.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(dest)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(dest)
    tokenizer.save_pretrained(dest)
    archive = dest / "model.eigen"
    compressor.save(weights, archive)
    stats = EigenLLM(compressor, weights).memory_usage()
    print(f"Projected {len(compressor.projectors)} of {len(weights)} tensors")
    print(f"Original tensors {stats['original_mb']:.3f} MiB, "
          f"array payload {stats['compressed_mb']:.3f} MiB including bases")
    print(f"Weight archive {archive.stat().st_size:,} bytes at {archive}")
    return archive


def load_model(model_dir):
    """Reconstruct locally, rejecting missing tensors or a mismatched architecture."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    directory = Path(model_dir)
    if not (directory / "config.json").is_file():
        raise ValueError("Missing config.json. Rebuild the archive with the current compress command.")
    local = dict(local_files_only=True, trust_remote_code=False)
    config = AutoConfig.from_pretrained(directory, **local)
    tokenizer = AutoTokenizer.from_pretrained(directory, **local)
    weights = EigenLLM.load(directory / "model.eigen")
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    weights.restore_into(model)
    if (directory / "generation_config.json").is_file():
        model.generation_config = GenerationConfig.from_pretrained(directory, local_files_only=True)
    return model.eval(), tokenizer


def generate_text(model_dir, prompt, max_new_tokens=32):
    """Generate on the reconstructed dense model. Full model memory is required."""
    import torch

    if not prompt.strip() or max_new_tokens < 1:
        raise ValueError("Provide a prompt and a positive token count")
    model, tokenizer = load_model(model_dir)
    inputs = tokenizer(prompt, return_tensors="pt", return_token_type_ids=False)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                   do_sample=False, pad_token_id=pad)
    output = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="Measure sampled weight and activation spectra")
    analyze.add_argument("model", help="Local model directory or Hugging Face ID")
    analyze.add_argument("--samples", type=int, default=100)
    compress = commands.add_parser("compress", help="Create an Eigen Buddy weight archive")
    compress.add_argument("model", help="Local model directory or Hugging Face ID")
    compress.add_argument("--output", "-o", required=True, help="New or empty directory")
    generate = commands.add_parser("generate", help="Reconstruct dense weights and generate locally")
    generate.add_argument("model_dir", help="Output of the compress command")
    generate.add_argument("prompt", nargs="?", default="The meaning of life is")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            analyze_model(args.model, args.samples)
        elif args.command == "compress":
            compress_model(args.model, args.output)
        else:
            generate_text(args.model_dir, args.prompt, args.max_new_tokens)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
