"""Build rank-limited expert residuals from local safetensors and sharded factors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import torch

_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.low_rank import balanced_factors
finally:
    sys.path.remove(_lab)


_EXPERT = re.compile(r"(?:.*\.)?layers\.(\d+)\.ffn\.experts\.\d+\.(w[123])\.weight")


def _load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def _factor_delta(target, estimate, rank):
    if target.shape != estimate.shape or target.ndim != 2:
        raise ValueError(f"Expert shape mismatch: {target.shape} vs {estimate.shape}")
    delta = target - estimate
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite expert residual")
    left, right = balanced_factors(delta, rank, dtype=torch.float16)
    error = (delta - left.float() @ right.float()).norm()
    if not torch.isfinite(error) or error > delta.norm():
        raise ValueError("Stored expert correction increases reconstruction error")
    return {"Ur": left, "Vhr": right, "r": left.shape[1]}


def build_residuals(model_dir, shards_dir, output, *, rank=4):
    """Read one expert layer at a time. Require coverage before publishing."""
    from safetensors import safe_open

    if rank < 1:
        raise ValueError("Expected a positive rank")
    model_dir, shards_dir, output = map(Path, (model_dir, shards_dir, output))
    if output.exists():
        raise FileExistsError(output)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    layers = defaultdict(list)
    for key in index:
        if ".ffn.experts." in key and key.endswith(".weight"):
            match = _EXPERT.fullmatch(key)
            if not match:
                raise ValueError(f"Unrecognized expert key {key}")
            layers[int(match[1])].append((key, match[2]))
    if not layers:
        raise ValueError("No indexed expert projections")
    shared = _load(shards_dir / "svh_shared.holo")
    svh = {wt: item["data"].float() * item["scale"] for wt, item in shared.items()}
    residuals = {}
    for layer, entries in sorted(layers.items()):
        state = _load(shards_dir / f"experts_layer_{layer:02d}.holo")
        for key, name in entries:
            u_key = key + ".U"
            projection = state.get("_svh_ref", {}).get(u_key, f"layers.ffn.experts.{name}.weight")
            if u_key not in state or projection not in svh:
                raise ValueError(f"Missing expert factors for {key}")
            u = state[u_key]
            scale = state.get(key + ".scale")
            if scale is None and not u.is_floating_point():
                raise ValueError(f"Missing quantization scale for {key}")
            estimate = (u.float() * (1.0 if scale is None else scale)) @ svh[projection]
            with safe_open(str(model_dir / index[key]), framework="pt", device="cpu") as reader:
                target = reader.get_tensor(key).float()
            residuals[key] = _factor_delta(target, estimate, rank)
    with output.open("xb") as stream:
        torch.save(residuals, stream)
    return len(residuals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=4)
    args = parser.parse_args(argv)
    count = build_residuals(args.model_dir, args.shards_dir, args.output, rank=args.rank)
    print(f"Saved {count} expert corrections to {args.output}")


if __name__ == "__main__":
    main()
