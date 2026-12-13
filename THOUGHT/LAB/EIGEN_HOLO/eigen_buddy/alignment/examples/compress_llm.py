#!/usr/bin/env python3
"""Compare activation projection error and storage. Use --demo for offline data."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lib.eigen_compress import ActivationCompressor, EigenProjector, SpectrumConfig


def report(compressor, states, benchmark):
    cfg = compressor.config
    print(f"Effective rank {cfg.effective_rank:.2f}, projection width {cfg.geometric_dimension}")
    print(f"Held-out relative reconstruction error {compressor.projector.reconstruction_error(states):.6f}")
    if benchmark:
        print("FP32 estimate (MiB), single-head Q/K/V plus a dense score matrix")
        print("Length      Dense    Projected     Ratio")
        for row in compressor.benchmark()["benchmarks"]:
            print(f"{row['seq_length']:6} {row['standard_mb']:10.2f} "
                  f"{row['compressed_mb']:12.2f} {row['reduction']:8.2f}x")


def run_demo():
    rng = np.random.default_rng(42)
    basis = rng.normal(size=(5, 768))
    data = rng.normal(size=(500, 5)) @ basis + rng.normal(scale=.05, size=(500, 768))
    train, held_out = data[:400].astype(np.float32), data[400:].astype(np.float32)
    config = SpectrumConfig.from_embeddings(train)
    projector = EigenProjector(config).fit(train)
    print("Synthetic data, 400 calibration rows and 100 held-out rows")
    report(ActivationCompressor(None, None, projector, config), held_out, True)


def run_with_model(args):
    import torch
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(args.model).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    compressor = ActivationCompressor.from_model(model, tokenizer)
    inputs = tokenizer("The quick brown fox jumps over the lazy dog.", return_tensors="pt")
    with torch.no_grad():
        hidden = model(**inputs).last_hidden_state[0].float().cpu().numpy()
    report(compressor, hidden, args.benchmark)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2", help="Local path or Hugging Face model")
    parser.add_argument("--demo", action="store_true", help="Use deterministic synthetic data")
    parser.add_argument("--benchmark", action="store_true", help="Show estimated tensor sizes")
    args = parser.parse_args()
    if args.demo:
        run_demo()
    else:
        run_with_model(args)


if __name__ == "__main__":
    main()
