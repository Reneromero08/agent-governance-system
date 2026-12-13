"""Summarize local Qwen attention weights as Eigen Buddy phase gratings on CPU.

Each row encodes a singular value and its rank position. The archive does
not contain the singular vectors needed to reconstruct the original weights.
"""
import argparse
import json
import math
from pathlib import Path
import time


def randomized_svd(W, k=128, iters=2, *, generator=None):
    """Approximate the leading singular components using power iteration."""
    import torch

    m, n = W.shape
    k = min(k, min(m, n) - 1)
    if k < 1:
        return None, None, None
    Omega = torch.randn(n, k + 10, dtype=torch.float32, device=W.device, generator=generator)
    Y = W @ Omega
    for _ in range(iters):
        Y = W @ (W.T @ Y)
    Q, _ = torch.linalg.qr(Y)
    B = Q.T @ W
    Ub, Sb, Vhb = torch.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :k]
    return U, Sb[:k], Vhb[:k, :]


def to_phase_grating(U, S):
    """Repeat each rank's phase and normalized magnitude across U's row dimension."""
    import numpy as np

    dim, k = U.shape
    grating = np.zeros((k, dim), dtype=np.complex64)
    S_total = S.sum() + 1e-12
    for i in range(k):
        theta = 2 * math.pi * i / k
        mag = math.sqrt(S[i] / S_total)
        grating[i] = mag * np.exp(1j * theta)
    return grating


def _attention_key(reader, name):
    key = ".".join(name.split(".")[-2:])
    if not any(p in key.lower() for p in ("q_proj", "k_proj", "v_proj", "o_proj", "qkv", "attn")):
        return None
    shape = reader.get_slice(name).get_shape()
    # The legacy SVD clips k to min(shape) - 1.
    return key if len(shape) == 2 and min(shape) >= 2 else None


def find_attention_shards(model_dir):
    """Read only shard headers to locate attention matrices and key patterns."""
    from safetensors import SafetensorError, safe_open

    attn_patterns = set()
    attn_shards = []
    seen = set()
    for path in sorted(Path(model_dir).glob("model-*.safetensors")):
        patterns = set()
        try:
            with safe_open(str(path), framework="pt", device="cpu") as reader:
                for name in reader.keys():
                    key = _attention_key(reader, name)
                    if key is None:
                        continue
                    layer = name.removesuffix(".weight")
                    if layer in seen:
                        raise ValueError(f"Duplicate attention key {layer} in {path}")
                    seen.add(layer)
                    patterns.add(key)
        except SafetensorError as exc:
            raise ValueError(f"Invalid safetensors shard {path}: {exc}") from exc
        if patterns:
            attn_shards.append(path)
            attn_patterns.update(patterns)
    return attn_shards, attn_patterns


def distill(model_dir, out_dir, K=128):
    """Save the legacy .holo.npz and JSON pair without replacing either file."""
    if K < 1:
        raise ValueError("--k must be positive")
    if not str(model_dir).strip() or not str(out_dir).strip():
        raise ValueError("--model and --out require non-empty directory paths")
    model = Path(model_dir).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    if not model.is_dir():
        raise NotADirectoryError(f"--model must be a local directory: {model}")
    if out == model or model in out.parents:
        raise ValueError("--out must be outside the model directory")
    if out.exists() and not out.is_dir():
        raise NotADirectoryError(f"--out must be a directory: {out}")
    npz_path = out / "eigenbuddy_distilled.holo.npz"
    json_path = out / "eigenbuddy_distilled.json"
    for path in (npz_path, json_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {path}")

    attn_shards, attn_keys = find_attention_shards(model)
    if not attn_shards:
        raise ValueError(f"No eligible attention matrices in {model}/model-*.safetensors")
    out.mkdir(exist_ok=True, parents=True)

    import numpy as np
    import torch
    from safetensors import safe_open

    print(f"Model: {model}")
    print(f"Attention shards: {len(attn_shards)}, requested rank: {K}")
    gratings = {}
    metadata = {}
    generator = torch.Generator(device="cpu").manual_seed(0)
    start = time.perf_counter()
    for path in attn_shards:
        count = 0
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if _attention_key(reader, name) not in attn_keys:
                    continue
                W = reader.get_tensor(name).float()
                if not torch.isfinite(W).all():
                    raise ValueError(f"Non-finite attention weights in {name}")
                U, S, _ = randomized_svd(W, k=K, generator=generator)
                del W
                values = S.double().numpy()
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite singular values in {name}")
                layer = name.removesuffix(".weight")
                gratings[layer] = to_phase_grating(U.numpy(), values)
                metadata[layer] = {
                    "k": U.shape[1],
                    "dim": U.shape[0],
                    "D_pr": float(values.sum() ** 2 / ((values ** 2).sum() + 1e-12)),
                }
                count += 1
        print(f"  {path.name}: {count} matrices ({time.perf_counter() - start:.1f}s total)")

    with npz_path.open("xb") as archive:
        np.savez_compressed(archive, **gratings)
    with json_path.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    print(f"Distilled {len(gratings)} matrices to {npz_path} ({npz_path.stat().st_size:,} bytes)")
    print(f"Metadata: {json_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        help="Local directory containing model-*.safetensors shards")
    parser.add_argument("--out", required=True,
                        help="Directory outside the model for new eigenbuddy_distilled.holo.npz and .json files")
    parser.add_argument("--k", type=int, default=128,
                        help="Maximum singular components per matrix (default: 128)")
    args = parser.parse_args(argv)
    try:
        distill(args.model, args.out, args.k)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
