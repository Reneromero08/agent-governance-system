"""Shared local tensor readers for the three DeepSeek V4 Flash experiments."""
import argparse
from pathlib import Path

import torch

from . import _paths


def model_dir(root=None):
    if root is None:
        root = _paths.current_model_paths()["HOLO_MODELS"]
    return Path(root).expanduser().absolute()


def device_for(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def legacy_setting(name):
    """Resolve the original module attributes only on explicit access."""
    if name == "DEVICE":
        return str(device_for())
    if name in ("HOLO", "TOKENIZER_PATH"):
        return model_dir()
    if name == "SHARDS":
        return model_dir() / "experts_shards"
    if name == "AUX_PATH":
        return model_dir() / "ds_aux_weights.holo"
    raise AttributeError(name)


def engine_args(argv):
    parser = argparse.ArgumentParser(description="Run a local DeepSeek Holo experiment.")
    parser.add_argument("--model-dir", type=Path, help="Model and tokenizer directory (THOUGHT_MODELS_DIR)")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA if available, otherwise CPU")
    return vars(parser.parse_args(argv))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def load_shared_svh(root, device):
    data = load(root / "experts_shards/svh_shared.holo")
    return {name: (info["data"].float() * info["scale"]).to(device)
            for name, info in data.items()}


def _layer(parts):
    try:
        return int(parts[parts.index("layers") + 1])
    except (ValueError, IndexError):
        return None


def load_aux(root, device):
    data = load(root / "ds_aux_weights.holo")
    norms = {}
    for key, value in data.items():
        if key == "norm.weight":
            norms["output"] = value.float().to(device)
        elif "norm" in key.lower():
            parts = key.split(".")
            layer = _layer(parts)
            if layer is not None:
                kind = next(p for p in parts if "norm" in p.lower())
                norms.setdefault(layer, {})[kind] = value.float().to(device)
    return data["embed.weight"].float(), data["head.weight"].float(), norms


def load_attention(root):
    """Reconstruct flat or shared int8 factors in FP32 on CPU."""
    path = root / "deepseek_v4_flash_attention_k256.holo"
    data = load(path)
    shared = None
    if "_svh" in data:
        shared = {name: value.float() * data["_svh_scales"][name]
                  for name, value in data["_svh"].items()}

    layers = {}
    for key, value in data.items():
        if key.startswith("_") or not key.endswith(".U"):
            continue
        layer = _layer(key.split("."))
        if layer is None:
            continue
        weight = key[:-2]
        left = value.float()
        if shared is None:
            right = data[weight + ".SVh"].float()
        else:
            left = left * data.get(weight + ".scale", 1.0)
            ref = data["_svh_ref"][key].replace(".weight.weight", ".weight")
            right = shared[ref]
        layers.setdefault(layer, {})[weight] = left @ right
    if not layers or set(layers) != set(range(len(layers))):
        raise ValueError(f"Expected consecutive attention layers starting at zero in {path}")
    return layers
