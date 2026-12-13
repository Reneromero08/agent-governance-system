"""Exact, uncentered low-rank factors for Eigen Buddy, HOLO and MERA.

Keep the factor convention explicit. A flat HOLO cassette stores U and S*Vh.
MERA stores a square-root split for residuals and rotations. Callers choose
when to round, reconstruct, or retain the unscaled right singular vectors.
"""
import torch


def truncated_svd(weight: torch.Tensor, rank: int):
    """Return compact FP32 factors for the leading modes of a real matrix."""
    if weight.ndim != 2 or weight.is_complex():
        raise ValueError("Expected a real matrix")
    if rank < 1:
        raise ValueError("Expected a positive rank")
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    if rank >= len(s):
        return u, s, vh
    # A view (even a contiguous one) can pin or serialize the entire decomposition.
    return (u[:, :rank].clone(memory_format=torch.contiguous_format),
            s[:rank].clone(), vh[:rank].clone(memory_format=torch.contiguous_format))


def fold_right(u, s, vh, *, dtype):
    """Multiply before casting so the stored right factor is rounded once."""
    return u.to(dtype), (s[:, None] * vh).to(dtype)


def compress_tensor(tensor: torch.Tensor, k: int):
    """Flat HOLO writer contract. Keep biases and other nonmatrices unchanged."""
    if tensor.ndim != 2:
        return tensor
    return fold_right(*truncated_svd(tensor, k), dtype=tensor.dtype)


def balanced_factors(weight, rank, *, dtype):
    """Split S between two factors before the MERA storage cast."""
    u, s, vh = truncated_svd(weight, rank)
    roots = s.sqrt()
    return (u * roots).to(dtype), (roots[:, None] * vh).to(dtype)
