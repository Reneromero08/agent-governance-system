"""Compare the original, truncated and sieved Qwen projections in layer zero.

The probe uses the same seeded inputs for each comparison. The full and
bit-reordered inference entry points are cavity_full.py and fractal_cavity.py.
"""
import time

import numpy as np
import torch

from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[4])
sys.path.insert(0, _lab)
try:
    _cavity = import_module("EIGEN_HOLO.holo.pipeline.02_cavity._cavity")
finally:
    sys.path.remove(_lab)

holo_compress = _cavity.holo_compress
reconstruct = _cavity.reconstruct


def load_weight_matrix(name, model_dir=None):
    """Read one CPU tensor from a local checkpoint."""
    from safetensors import safe_open

    root = Path(model_dir) if model_dir is not None else _cavity.qwen_05b_dir()
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as reader:
        return _cavity.read_projection(reader, name)


def cosine_sim(W_orig, W_recon, n_test=50):
    """Reuse the original NumPy sequence without changing the caller's seed."""
    rng = np.random.RandomState(42)
    X = torch.from_numpy(rng.randn(n_test, W_orig.shape[1]).astype(np.float32))
    Yo, Yr = W_orig.float() @ X.T, W_recon.float() @ X.T
    return ((Yo * Yr).sum(dim=0) / (Yo.norm(dim=0) * Yr.norm(dim=0) + 1e-9)).mean().item()


def phase_cavity_eigenmodes(U, S, Vh, W_orig, n_test=20):
    kept, discarded = _cavity.phase_cavity_sieve(U, S, Vh, W_orig, n_test, similarity=cosine_sim)
    return kept, discarded[::-1]


def probe(args):
    for index, matrices in _cavity.attention_layers(args.model_dir, first_only=True):
        print(f"Attention layer {index}")
        for name, W in matrices.items():
            start = time.perf_counter()
            U, S, Vh, k = holo_compress(W, args.k)
            baseline = cosine_sim(W, reconstruct(U, S, Vh))
            kept, discarded = phase_cavity_eigenmodes(U, S, Vh, W)
            similarity = cosine_sim(W, reconstruct(U[:, kept], S[kept], Vh[kept]))
            print(f"{name} {tuple(W.shape)}: kept {len(kept)}/{k}, "
                  f"cosine {baseline:.4f} -> {similarity:.4f} ({time.perf_counter()-start:.1f}s)")
            print(f"  Top singular values: {S[:5].tolist()}")
            print(f"  Kept: {S[kept[:5]].tolist()}")
            print(f"  Discarded: {S[discarded[:5]].tolist()}")


def main(argv=None):
    return _cavity.command(argv, __doc__, probe)


if __name__ == "__main__":
    main()
