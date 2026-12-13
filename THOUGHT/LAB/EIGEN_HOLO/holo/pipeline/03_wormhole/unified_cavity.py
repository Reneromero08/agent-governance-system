"""Probe Qwen attention with bit reversal, Feistel rotations, QR and a mode sieve.

QR projects out compatible earlier projections within each layer. This is
the combined diagnostic experiment, separate from the two generation paths.
"""
import math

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

fractal_index = _cavity.fractal_index
fractal_reorder = _cavity.fractal_reorder
cosine_sim_fast = _cavity.cosine_sim_fast
phase_cavity_sieve = _cavity.phase_cavity_sieve


@torch.no_grad()
def multi_scale_feistel_round(U, S, Vh, scale):
    """Rotate each complete pair of blocks in place, leaving the tail intact."""
    stride = 2 * scale
    for start in range(0, len(S) - stride + 1, stride):
        left = slice(start, start + scale)
        right = slice(start + scale, start + stride)
        angle = math.pi * (S[left] / (S[right] + 1e-9)).mean().item()
        c, s = math.cos(angle), math.sin(angle)
        for vectors in (U.T, Vh):
            a, b = vectors[left], vectors[right]
            vectors[left], vectors[right] = c * a + s * b, -s * a + c * b
    return U, S, Vh


def multi_scale_feistel_topology(U, S, Vh, rounds=8):
    """Mix paired blocks at logarithmically spaced scales."""
    for r in range(rounds):
        scale = 1 << r
        if scale >= len(S):
            break
        U, S, Vh = multi_scale_feistel_round(U, S, Vh, scale)
    return U, S, Vh


def qr_orthogonalize(U_current, previous_bases):
    """Subtract compatible subspaces and re-orthogonalize via QR."""
    if not previous_bases:
        return U_current
    U_clean = U_current.clone()
    for previous, _ in previous_bases:
        if previous.shape[0] == U_clean.shape[0]:
            U_clean -= previous @ (previous.T @ U_clean)
    return torch.linalg.qr(U_clean).Q


def unified_fractal_cavity(W, k_compress, prev_bases, n_test=20):
    """Apply the combined transform, then score both sides of the sieve."""
    U, S, Vh, _ = _cavity.holo_compress(W, k_compress)
    S, U, Vh = fractal_reorder(S, U, Vh)
    U, S, Vh = multi_scale_feistel_topology(U, S, Vh)
    U = qr_orthogonalize(U, prev_bases)
    sim_before = cosine_sim_fast(W, _cavity.reconstruct(U, S, Vh), n_test)
    kept, discarded = phase_cavity_sieve(U, S, Vh, W, n_test)
    U_k, S_k, Vh_k = U[:, kept], S[kept], Vh[kept]
    sim_after = cosine_sim_fast(W, _cavity.reconstruct(U_k, S_k, Vh_k), n_test)
    return U_k, S_k, Vh_k, kept, discarded, sim_before, sim_after


def probe(args):
    total = retained = 0
    similarities = []
    for index, matrices in _cavity.attention_layers(args.model_dir):
        layer_bases = []
        summary = []
        for name, W in matrices.items():
            U, _, _, kept, discarded, before, after = unified_fractal_cavity(W, args.k, layer_bases)
            # U already contains the retained columns. The indices refer to the original rank.
            layer_bases.append((U, kept))
            k = len(kept) + len(discarded)
            total += k
            retained += len(kept)
            similarities.append(after)
            summary.append(f"{name[0].upper()}={len(kept)}/{k} sim={before:.3f}->{after:.3f}")
        print(f"Layer {index:>2}: {' '.join(summary)}", flush=True)
    print(f"Total: kept {retained}/{total} modes ({100 * retained / total:.0f}%)")
    print(f"Avg cosine sim: {sum(similarities)/len(similarities):.4f} "
          f"(min={min(similarities):.4f}, max={max(similarities):.4f})")


def main(argv=None):
    return _cavity.command(argv, __doc__, probe)


if __name__ == "__main__":
    main()
