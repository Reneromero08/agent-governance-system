"""Apply the flat U/SVh pairs emitted by distill_0_5b_holo to a local Qwen model."""
from importlib import import_module

import torch
from torch import nn


_patcher = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.13_patch_model")
HoloLinear = _patcher.WormholeLinear


def _validate(model, weights):
    if not isinstance(weights, dict) or not all(isinstance(key, str) for key in weights):
        raise ValueError("Expected a tensor dictionary for the 0.5B cassette")
    left = {key.removesuffix(".U") for key in weights if key.endswith(".U")}
    right = {key.removesuffix(".SVh") for key in weights if key.endswith(".SVh")}
    if left != right:
        raise ValueError(f"Incomplete U/SVh pairs for {sorted(left ^ right)}")
    if not left:
        raise ValueError("No U/SVh factors in the 0.5B cassette")
    modules = dict(model.named_modules())
    dense = model.state_dict()
    for key, value in weights.items():
        if (not isinstance(value, torch.Tensor) or value.is_meta
                or not value.is_floating_point() or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid cassette tensor {key}")
        if key.endswith((".U", ".SVh")):
            continue
        if key in left or key not in dense or value.shape != dense[key].shape:
            raise ValueError(f"Unexpected or incompatible dense tensor {key}")
    for key in left:
        name, _, field = key.rpartition(".")
        layer = modules.get(name)
        if not name or field != "weight" or not isinstance(layer, (nn.Linear, nn.Embedding)):
            raise ValueError(f"Unsupported cassette target {key}")
        u, svh = weights[key + ".U"], weights[key + ".SVh"]
        if (u.ndim != 2 or svh.ndim != 2 or not u.shape[1] or u.shape[1] != svh.shape[0]
                or (u.shape[0], svh.shape[1]) != layer.weight.shape):
            raise ValueError(f"Incompatible U/SVh shapes for {key}")
    return left


@torch.no_grad()
def patch_model_with_holo(model, holo_dict, device=None):
    """Validate the entire cassette before replacing any part of the initialized model."""
    factors = _validate(model, holo_dict)
    if device is not None:
        model.to(device)
    state = model.state_dict()
    for key, value in holo_dict.items():
        if key in state:
            state[key].copy_(value)
    for key in sorted(factors):
        name = key.removesuffix(".weight")
        layer = model.get_submodule(name)
        u = holo_dict[key + ".U"].to(layer.weight)
        svh = holo_dict[key + ".SVh"].to(layer.weight)
        if isinstance(layer, nn.Embedding):
            # Copy in place so a tied lm_head sees the same reconstructed table.
            layer.weight.copy_(u @ svh)
        else:
            parent, _, field = name.rpartition(".")
            setattr(model.get_submodule(parent), field, HoloLinear(u, svh, layer.bias))


def load_cassette_model(args):
    """Start with verified local weights and generated rotary buffers, then apply the cassette."""
    model, _ = _patcher.load_local_model(
        args.model_dir, variant="original", device=args.device, dtype=torch.bfloat16
    )
    weights = torch.load(args.holo_path, map_location="cpu", weights_only=True)
    patch_model_with_holo(model, weights)
    return model.eval()
