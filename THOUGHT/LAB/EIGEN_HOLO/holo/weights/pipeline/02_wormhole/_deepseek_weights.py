"""Local tensor I/O for DeepSeek V4 Flash preprocessing and inference."""
import argparse
import json
from pathlib import Path
import re

import torch


_EXPERT = re.compile(r"(?:.*\.)?layers\.(\d+)\.(?:\w+\.)*experts\.(\d+)\.(?:\w+\.)*(w[123])\.weight")


def expert_key(key, expert=0):
    """Return the projection and layer, ignoring shared experts and other IDs."""
    match = _EXPERT.fullmatch(key)
    if match and int(match[2]) == expert:
        return match[3], int(match[1])
    return None


def model_dir(root=None):
    if root is None:
        from . import _paths

        root = _paths.current_model_paths()["HOLO_MODELS"]
    return Path(root).expanduser().absolute()


def source_dir(source=None, root=None):
    if source is not None:
        return Path(source).expanduser().absolute()
    return model_dir(root) / "deepseek-ai/DeepSeek-V4-Flash"


def index(source):
    return json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))


def read_tensor(source, shard, key):
    from safetensors import safe_open

    with safe_open(str(source / shard), framework="pt", device="cpu") as reader:
        return reader.get_tensor(key)


def check_outputs(*paths):
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Expected distinct output paths")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)


def save_new(data, path):
    """Only create a new artifact, including when another writer raced the preflight."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(data, stream)
    print(f"Saved {len(data)} tensors to {path} ({path.stat().st_size / 1024**2:.2f} MiB)")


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


def load_attention(root, *, rank=256):
    """Reconstruct flat or shared int8 factors in FP32 on CPU."""
    path = root / f"deepseek_v4_flash_attention_k{rank}.holo"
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
