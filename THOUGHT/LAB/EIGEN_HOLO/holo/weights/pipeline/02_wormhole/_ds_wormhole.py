"""Extract expert zero and encode its layer rotations from a local Holo archive."""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import torch


_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    _weights = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._deepseek_weights")
finally:
    sys.path.remove(_lab)


K = 128
LORA = 16
_NAMES = {
    "INPUT": "deepseek_v4_flash_experts_k128.holo",
    "OUTPUT_SLIM": "ds_experts_slim.holo",
    "OUTPUT_WORMHOLE": "ds_experts_wormhole.holo",
}


def __getattr__(name):
    if name in _NAMES:
        return str(_weights.model_dir() / _NAMES[name])
    raise AttributeError(name)


def extract_slim(path):
    """Map the archive on CPU and materialize only expert-zero U factors."""
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    slim = {}
    for key, value in data.items():
        if not key.endswith(".U") or not _weights.expert_key(key[:-2]):
            continue
        if value.ndim != 2:
            raise ValueError(f"Expected a matrix for {key}")
        scale = data.get(key[:-2] + ".scale")
        if scale is None and not value.is_floating_point():
            raise ValueError(f"Missing quantization scale for {key}")
        # A view can share storage with unrelated experts in the original archive.
        if scale is None:
            slim[key] = value.to(dtype=torch.float16, copy=True)
        else:
            slim[key] = (value.float() * scale).half()
    if not slim:
        raise ValueError("No expert-zero U factors found")
    return slim


def compress_slim(slim, *, lora=LORA):
    if lora < 0:
        raise ValueError("Expected a nonnegative rotation rank")
    groups = {}
    for key, tensor in slim.items():
        parsed = _weights.expert_key(key.removesuffix(".U"))
        if not parsed:
            raise ValueError(f"Unrecognized expert-zero factor {key}")
        weight, layer = parsed
        group = groups.setdefault(f"experts.0.{weight}", {})
        if layer in group:
            raise ValueError(f"Duplicate {weight} projection at layer {layer}")
        group[layer] = tensor

    compressed = {}
    for name, group in sorted(groups.items()):
        layers = sorted(group)
        prev = group[layers[0]].float()
        compressed[f"{name}.L{layers[0]}.U"] = prev.half()
        for layer in layers[1:]:
            prefix = f"{name}.L{layer}"
            curr = group[layer].float()
            if curr.shape != prev.shape:
                raise ValueError(f"Changed factor shape at {prefix}")
            rotation = prev.T @ curr
            residual = curr - prev @ rotation
            scale = residual.abs().max().item()
            # Legacy flattened codes use exact thirds, unlike the matrix codec.
            if scale > 1e-8:
                levels = residual.new_tensor([-3, -1, 1, 3]) * (scale / 3)
                codes = (residual.reshape(-1, 1) - levels).abs().argmin(dim=1)
            else:
                codes = torch.zeros(residual.numel(), dtype=torch.int8)
            if 0 < lora < rotation.size(0):
                u, s, vh = torch.linalg.svd(rotation, full_matrices=False)
                roots = s[:lora].sqrt()
                compressed[prefix + ".R_A"] = (u[:, :lora] * roots).half()
                compressed[prefix + ".R_B"] = (roots[:, None] * vh[:lora]).half()
            else:
                compressed[prefix + ".R"] = rotation.half()
            compressed[prefix + ".res_idx"] = codes.to(torch.int8)
            compressed[prefix + ".res_max"] = torch.tensor(scale)
            prev = curr
    return compressed


def build_wormhole(source, slim_output, output, *, lora=LORA):
    slim_output, output = Path(slim_output), Path(output)
    _weights.check_outputs(slim_output, output)
    slim = extract_slim(source)
    compressed = compress_slim(slim, lora=lora)
    _weights.save_new(slim, slim_output)
    _weights.save_new(compressed, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local model store (THOUGHT_MODELS_DIR)")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--slim-output", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lora", type=int, default=LORA, help="Rotation rank (0 stores full rotations)")
    args = parser.parse_args(argv)
    root = _weights.model_dir(args.model_dir)
    build_wormhole(args.input or root / _NAMES["INPUT"],
                   args.slim_output or root / _NAMES["OUTPUT_SLIM"],
                   args.output or root / _NAMES["OUTPUT_WORMHOLE"], lora=args.lora)


if __name__ == "__main__":
    main()
