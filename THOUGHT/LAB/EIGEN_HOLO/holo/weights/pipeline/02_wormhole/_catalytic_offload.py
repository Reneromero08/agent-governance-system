"""Measure DeepSeek per-layer offloading with the original layer-zero query probe."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import time

import torch


_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    _weights = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._deepseek_weights")
finally:
    sys.path.remove(_lab)


K = 128


def __getattr__(name):
    if name == "EXPERT_SHARDS":
        return _weights.model_dir() / "experts_shards"
    return _weights.legacy_setting(name)


def load_shard(layer_idx, *, model_dir=None, device=None, svh_cache=None):
    """Load one layer of expert factors, optionally reusing the shared cache."""
    root = _weights.model_dir(model_dir)
    device = _weights.device_for(device)
    if svh_cache is None:
        svh_cache = _weights.load_shared_svh(root, device)
    shard = _weights.load(root / f"experts_shards/experts_layer_{layer_idx:02d}.holo")
    weights = {}
    for key, tensor in shard.items():
        if not key.endswith(".U") or key.startswith("_"):
            continue
        ref = shard["_svh_ref"].get(key, "").replace(".weight.weight", ".weight")
        if ref in svh_cache:
            left = tensor.float() * shard.get(key[:-2] + ".scale", 1.0)
            weights[key[:-2]] = left.to(device) @ svh_cache[ref]
    return weights


def load_attention(*, model_dir=None):
    return _weights.load_attention(_weights.model_dir(model_dir), rank=K)


def _query_probe(x, weights):
    query = weights.get("layers.0.attn.wq_a.weight")
    if query is None:
        return x
    x = x.float() @ query.T
    up = weights.get("layers.0.attn.wq_b.weight")
    return x if up is None else x @ up.T


def offload(*, model_dir=None, device=None, limit=5):
    if limit < 1:
        raise ValueError("Expected a positive layer limit")
    root = _weights.model_dir(model_dir)
    device = _weights.device_for(device)
    cuda = device.type == "cuda"
    start = time.perf_counter()
    svh = _weights.load_shared_svh(root, device)
    layers = load_attention(model_dir=root)
    print(f"Device: {device}, {len(svh)} shared factors, {len(layers)} attention layers")
    first = layers[0].get("layers.0.attn.wq_a.weight")
    hidden = first.shape[1] if first is not None else 4096
    x = torch.randn(1, 4, hidden, device=device)
    peak = total = 0
    for layer in range(min(limit, len(layers))):
        before = torch.cuda.memory_allocated(device) if cuda else 0
        attention = {k: v.to(device) for k, v in layers[layer].items()}
        experts = {}
        if (root / f"experts_shards/experts_layer_{layer:02d}.holo").is_file():
            experts = load_shard(layer, model_dir=root, device=device, svh_cache=svh)
        if cuda:
            peak = max(peak, torch.cuda.memory_allocated(device))
        # This is a transfer benchmark, not a stacked attention forward pass.
        if layer == 0:
            x = _query_probe(x, attention)
        n_attn = sum(v.numel() for v in attention.values())
        n_exp = sum(v.numel() for v in experts.values())
        total += n_attn + n_exp
        del attention, experts
        delta = torch.cuda.memory_allocated(device) - before if cuda else 0
        print(f"Layer {layer}: attention={n_attn} expert={n_exp} device_delta_bytes={delta}")
    print(f"Total weights processed: {total}, peak GPU: {peak / 1024**3:.2f} GiB")
    print(f"Time: {time.perf_counter() - start:.2f}s")
    print(f"Output shape: {list(x.shape)}")
    return x


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local model store (THOUGHT_MODELS_DIR)")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--limit", type=int, default=5)
    offload(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
