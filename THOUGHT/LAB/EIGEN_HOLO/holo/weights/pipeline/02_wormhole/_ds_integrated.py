"""Compress expert-zero int8 weights into cavity-sieved layer rotations."""
import argparse
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import struct
import sys

import numpy as np
import torch


_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.low_rank import fold_right, truncated_svd
    _weights = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._deepseek_weights")
finally:
    sys.path.remove(_lab)


K = 128
THRESHOLD_STEPS = [0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.02, 0.01]


def __getattr__(name):
    if name == "MODEL_DIR":
        return str(_weights.source_dir())
    if name == "OUTPUT_DIR":
        return _weights.model_dir()
    if name == "IDX":
        return _weights.index(_weights.source_dir())
    raise AttributeError(name)


def find_expert_keys(expert_idx=0, *, source_dir=None, index=None):
    if index is None:
        index = _weights.index(_weights.source_dir(source_dir))
    keys = defaultdict(dict)
    for key, shard in index["weight_map"].items():
        parsed = _weights.expert_key(key, expert_idx)
        if parsed:
            name, layer = parsed
            if layer in keys[name]:
                raise ValueError(f"Duplicate {name} projection at layer {layer}")
            keys[name][layer] = (key, shard)
    return dict(keys)


def get_shard_header(name, *, source_dir=None):
    """Read the selected checkpoint's header without caching across model stores."""
    with (_weights.source_dir(source_dir) / name).open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        return json.loads(stream.read(size))


def load_int8_weight(shard, key, *, source_dir=None):
    tensor = _weights.read_tensor(_weights.source_dir(source_dir), shard, key)
    if tensor.ndim != 2 or tensor.dtype != torch.int8:
        raise ValueError(f"Expected an int8 matrix for {key}")
    return tensor.float()


def spectral_signature(matrix_np):
    """Participation and entropy dimensions of the centered rows."""
    x = matrix_np.astype(np.float64)
    sv = np.linalg.svd(x - x.mean(axis=0, keepdims=True), compute_uv=False)
    ev = sv ** 2 / max(1, x.shape[0] - 1)
    ev = ev[ev > 1e-12]
    if not ev.size:
        return {"D_pr": 0.0, "D_sh": 0.0, "eigenvalues": ev}
    probs = ev / ev.sum()
    return {"D_pr": float(1 / (probs ** 2).sum()),
            "D_sh": float(np.exp(-(probs * np.log(probs + 1e-12)).sum())),
            "eigenvalues": ev}


def _split(factors, threshold):
    u, s, vh = factors
    mask = s > threshold
    signal = (u[:, mask] * s[mask]) @ vh[mask, :]
    noise = (u[:, ~mask] * s[~mask]) @ vh[~mask, :]
    return signal, noise, int(mask.sum())


def cavity_sieve_R(R, threshold):
    """Decompose a rotation at the original singular-value cutoff."""
    return _split(np.linalg.svd(np.asarray(R), full_matrices=False), threshold)


def _bases(entries, source, device, rank):
    """Reuse the first layer's scaled right factors for subsequent QR projections."""
    bases = {}
    right = None
    for layer, (key, shard) in sorted(entries.items()):
        matrix = load_int8_weight(shard, key, source_dir=source).to(device)
        if right is None:
            u, right = fold_right(*truncated_svd(matrix, rank), dtype=torch.float32)
        else:
            u, _ = torch.linalg.qr(matrix @ right.T)
        bases[layer] = u[:, :rank].contiguous().cpu()
        del u, matrix
    return bases


def _fidelity(anchor, rotations, final):
    chain = torch.eye(anchor.size(1))
    for rotation in rotations:
        chain = chain @ rotation
    return torch.nn.functional.cosine_similarity(final.flatten(), (anchor @ chain).flatten(), dim=0).item()


def _threshold(factors, anchor, final):
    # Match the original three-point fidelity baseline. Reuse each rotation's SVD.
    scores = {}
    for threshold in THRESHOLD_STEPS:
        parts = [_split(svd, threshold) for svd in factors]
        fidelity = _fidelity(anchor, (torch.from_numpy(p[0]).float() for p in parts), final)
        scores[threshold] = (sum(p[2] for p in parts), fidelity)
    best = max(scores[t][1] for t in (0.5, 0.3, 0.1))
    eligible = [t for t, (_, fid) in scores.items() if fid >= best - abs(best) * 0.001]
    return min(eligible, key=lambda t: scores[t][0])


def _compress(name, bases):
    layers = sorted(bases)
    anchor = bases[layers[0]]
    result = {name + ".anchor": anchor.half()}
    if len(layers) == 1:
        return result
    factors = {}
    for previous, layer in zip(layers, layers[1:]):
        rotation = bases[previous].T @ bases[layer]
        factors[layer] = np.linalg.svd(rotation.numpy(), full_matrices=False)
    final = bases[layers[-1]]
    threshold = _threshold(factors.values(), anchor, final)
    rotations = []
    for layer, svd in factors.items():
        signal, _, rank = _split(svd, threshold)
        u, s, vh = np.linalg.svd(signal, full_matrices=False)
        roots = np.sqrt(s[:rank])
        prefix = f"{name}.L{layer}"
        a = torch.from_numpy(u[:, :rank] * roots).half()
        b = torch.from_numpy(roots[:, None] * vh[:rank]).half()
        result[prefix + ".R_A"] = a
        result[prefix + ".R_B"] = b
        result[prefix + ".r"] = torch.tensor(rank, dtype=torch.int16)
        rotations.append(a.float() @ b.float())
    fidelity = _fidelity(result[name + ".anchor"].float(), rotations, final)
    print(f"{name}: {len(layers)} layers, threshold={threshold}, chain fidelity={fidelity:.6f}")
    return result


def build_integrated(source_dir, output, *, rank=K, device=None):
    source, output = Path(source_dir), Path(output)
    _weights.check_outputs(output)
    if rank < 1:
        raise ValueError("Expected positive basis rank")
    experts = find_expert_keys(source_dir=source)
    if not experts:
        raise ValueError("No indexed expert-zero projections")
    device = _weights.device_for(device)
    compressed = {}
    for name, entries in sorted(experts.items()):
        compressed.update(_compress(name, _bases(entries, source, device, rank)))
    _weights.save_new(compressed, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local model store (THOUGHT_MODELS_DIR)")
    parser.add_argument("--source-dir", type=Path, help="Directory containing model.safetensors.index.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rank", type=int, default=K)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    root = _weights.model_dir(args.model_dir)
    build_integrated(_weights.source_dir(args.source_dir, root),
                     args.output or root / "ds_experts_wormhole_cavity.holo",
                     rank=args.rank, device=args.device)


if __name__ == "__main__":
    main()
