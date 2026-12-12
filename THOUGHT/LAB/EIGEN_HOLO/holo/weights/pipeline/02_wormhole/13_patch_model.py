"""Load explicit local checkpoints, patch on meta, and verify the selected layers."""
import hashlib
import json

import torch
import torch.nn as nn
from pathlib import Path
from collections import defaultdict
if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers


class WormholeLinear(nn.Module):
    """Compressed HoloLinear from wormhole cassette. Lightweight GPU allocation."""
    
    def __init__(self, U, SVh, bias=None):
        super().__init__()
        if U.ndim != 2 or SVh.ndim != 2 or U.shape[1] != SVh.shape[0]:
            raise ValueError(f"Invalid HoloLinear factor shapes: U={tuple(U.shape)}, SVh={tuple(SVh.shape)}")
        self.register_buffer("correction_u", None)
        self.register_buffer("correction_v", None)
        self.U = nn.Parameter(U, requires_grad=False)
        self.SVh = SVh if isinstance(SVh, nn.Parameter) else nn.Parameter(SVh, requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter('bias', None)
    
    def forward(self, x):
        # Canonical HoloLinear: U(out, k), SVh(k, in) -> x @ SVh.T @ U.T
        if x.shape[-1] != self.SVh.shape[1]:
            raise ValueError(
                f"HoloLinear input dim mismatch: x.shape[-1]={x.shape[-1]} != SVh.shape[1]={self.SVh.shape[1]}"
            )
        out = torch.matmul(x, self.SVh.t())
        out = torch.matmul(out, self.U.t())
        if self.correction_u is not None:
            out = out + (x @ self.correction_v).unsqueeze(-1) * self.correction_u
        if self.bias is not None:
            out = out + self.bias
        return out
    
    @classmethod
    def from_wormhole_rotations(cls, wt_name, layer_idx, groups, shared_svh, device='cpu'):
        """
        Reconstruct one layer's U from wormhole rotations + shared SVh.
        Returns: WormholeLinear or None
        """
        if wt_name not in groups:
            return None
        
        U = _layers.reconstruct(groups[wt_name], layer_idx)
        if U is None:
            return None
        SVh = shared_svh.get(wt_name)
        if SVh is None:
            return None
        
        return cls(
            U.to(device=device, dtype=torch.bfloat16),
            SVh.to(device=device, dtype=torch.bfloat16),
        )


def parse_wormhole(wormhole_path, *, module=None):
    """
    Parse a wormhole cassette into groups + shared SVh.
    Lightweight parse — takes ~1 second, no GPU allocation.
    """
    worm = torch.load(str(wormhole_path), map_location="cpu", weights_only=True)
    groups, svh = _layers.parse_groups(worm)
    if module == "visual" or (module is None and "visual" in Path(wormhole_path).stem.split("_")):
        # Qualify legacy groups before a caller combines the per-module dictionaries.
        for wt in list(groups):
            key = _layers._qualified_type(wt, "visual")
            if key != wt:
                if key in groups:
                    raise ValueError(f"Duplicate visual group {key}")
                groups[key] = groups.pop(wt)
                if wt in svh:
                    svh[key] = svh.pop(wt)
    return groups, svh


def map_wt_to_hf(wormhole_wt, config):
    """
    Map a wormhole weight type to HuggingFace model layer attribute path.
    
    Wormhole key:  'mlp.down_proj.weight'
    HF path:       model.language_model.layers.{N}.mlp.down_proj
    
    Wormhole key:  'self_attn.q_proj.weight'
    HF path:       model.language_model.layers.{N}.self_attn.q_proj
    
    Wormhole key:  'linear_attn.in_proj_qkv.weight'
    HF path:       model.language_model.layers.{N}.linear_attn.in_proj_qkv
    """
    base = wormhole_wt.removesuffix('.weight')
    if base.startswith(_layers._VISION):
        return ('visual', 'blocks', base.removeprefix(_layers._VISION))
    # Handle special cases
    if base.startswith('linear_attn.'):
        return ('language_model', 'layers', base)
    if base.startswith('self_attn.'):
        return ('language_model', 'layers', base)
    if base.startswith('mlp.'):
        return ('language_model', 'layers', base)
    if base.startswith('attn.'):
        return ('visual', 'blocks', base)
    return None


def patch_model_with_wormhole(model, wormhole_groups, shared_svh, device='cuda', *,
                              resolve=None, corrections=None, dtype=torch.bfloat16,
                              strict=False, weight_types=None, correction_space="U"):
    """Walk each weight type once, even when model modules are interleaved."""
    targets = defaultdict(dict)
    aliases = {_layers._qualified_type(key): key for key in wormhole_groups}
    for name, module in model.named_modules():
        target = _layers._target(name)
        if not isinstance(module, nn.Linear) or target is None:
            continue
        wt, layer = target
        if resolve is not None:
            mapped = resolve(name, layer)
            if wt not in wormhole_groups:
                wt = mapped
                if wt and wt not in wormhole_groups and wt.removesuffix(".weight") in wormhole_groups:
                    wt = wt.removesuffix(".weight")
        elif wt not in wormhole_groups and wt.startswith(_layers._VISION):
            wt = aliases.get(wt, wt)
        if wt is None:
            continue
        if layer in targets[wt]:
            raise ValueError(f"Ambiguous model target for {wt}.L{layer}")
        targets[wt][layer] = (name, module)

    if strict:
        # Derive the required IDs from the model, independently of the file.
        # A projection missing at every layer must be detected too.
        if weight_types is None:
            required = set(targets)
        else:
            required = set(weight_types)
        absent = required - targets.keys()
        if not required or absent:
            raise ValueError(f"Invalid model projection selection: {sorted(absent)}")
        wanted = {(wt, i) for wt in required for i in targets[wt]}
        supplied = {(wt, i) for wt, g in wormhole_groups.items() for i in _layers.layer_ids(g)}
        if not supplied or wanted != supplied:
            raise ValueError(f"Incomplete patch coverage: missing {sorted(wanted-supplied)}, "
                             f"unexpected {sorted(supplied-wanted)}")
        missing = required - shared_svh.keys()
        if missing:
            raise ValueError(f"Missing SVh for {sorted(missing)}")
        if corrections is not None:
            keys = {f"{wt}.L{i}" for wt, i in wanted}
            if not isinstance(corrections, dict):
                raise ValueError("Invalid correction tape")
            if corrections.keys() != keys:
                raise ValueError(f"Correction coverage mismatch: missing {sorted(keys-corrections.keys())}, "
                                 f"unexpected {sorted(corrections.keys()-keys)}")

    patched = total_params_orig = total_params_comp = 0
    for wt, locations in targets.items():
        if wt not in wormhole_groups or wt not in shared_svh:
            continue
        svh = nn.Parameter(shared_svh[wt].to(device=device, dtype=dtype), requires_grad=False)
        if strict and (svh.ndim != 2 or not torch.isfinite(svh).all()):
            raise ValueError(f"Invalid projection for {wt}")
        first = True
        for layer, u in _layers.iter_layers(wormhole_groups[wt]):
            if layer not in locations:
                continue
            name, module = locations[layer]
            if (u.shape[0], svh.shape[-1]) != tuple(module.weight.shape):
                raise ValueError(f"Compressed weight shape mismatch for {name}")
            update = None
            if corrections is not None:
                correction = corrections.get(f"{wt}.L{layer}")
                if strict and (not isinstance(correction, dict) or
                               not all(torch.is_tensor(correction.get(k)) for k in ("u", "v"))):
                    raise ValueError(f"Invalid correction for {wt}.L{layer}")
                if correction is not None:
                    if correction.get("space", "U") != correction_space:
                        raise ValueError(f"Correction space mismatch for {name}")
                    # Both writers already split sqrt(s) between the two vectors.
                    left, right = correction["u"], correction["v"]
                    shape = module.weight.shape if correction_space == "weight" else u.shape
                    if left.shape != (shape[0],) or right.shape != (shape[1],):
                        raise ValueError(f"Correction shape mismatch for {name}")
                    if correction_space == "weight":
                        update = (left.to(device=device, dtype=dtype), right.to(device=device, dtype=dtype))
                        if not all(torch.isfinite(t).all() for t in update):
                            raise ValueError(f"Nonfinite correction for {name}")
                    else:
                        u = u + torch.outer(left.float(), right.float())
            if strict and not torch.isfinite(u.to(dtype=dtype)).all():
                raise ValueError(f"Nonfinite reconstruction for {name}")
            bias = module.bias
            if bias is not None and not bias.is_meta:
                bias = bias.to(device=device, dtype=dtype)
            wl = WormholeLinear(u.to(device=device, dtype=dtype), svh, bias)
            if update is not None:
                wl.correction_u, wl.correction_v = update
                total_params_comp += sum(t.numel() for t in update)
            wl.wormhole_key = (wt, layer)
            parent, _, field = name.rpartition(".")
            setattr(model.get_submodule(parent), field, wl)
            total_params_orig += module.weight.numel()
            total_params_comp += wl.U.numel() + (wl.SVh.numel() if first else 0)
            first = False
            patched += 1

    stats = {
        "patched": patched,
        "skipped": sum(map(len, targets.values())) - patched,
        "params_orig": total_params_orig,
        "params_comp": total_params_comp,
        "compression": total_params_orig / total_params_comp if total_params_comp else 0,
    }
    return model, stats


def _restore_rotary_buffers(model, device):
    """Qwen generates these nonpersistent buffers from config, outside the shards."""
    for module in model.modules():
        if "RotaryEmbedding" not in type(module).__name__ or not hasattr(module, "config"):
            continue
        buffers = {name: buf for name, buf in module.named_buffers(recurse=False)
                   if buf.is_meta and name in module._non_persistent_buffers_set}
        if not buffers:
            continue
        fresh = type(module)(module.config)
        for name, buf in buffers.items():
            value = fresh.get_buffer(name)
            if value.is_meta or value.shape != buf.shape:
                raise ValueError(f"Cannot initialize rotary buffer {name}")
            setattr(module, name, value.to(device=device, dtype=buf.dtype))


def load_remaining(model, model_dir, device, *, record_file=None):
    """Load only meta tensors from indexed shards. Preserve decoded parameters."""
    from safetensors import safe_open

    _restore_rotary_buffers(model, device)
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        if record_file:
            record_file(index_path, "index")
        with index_path.open() as stream:
            index = json.load(stream)["weight_map"]
    else:
        shard = "model.safetensors"
        if record_file:
            record_file(root / shard, "weights")
        with safe_open(str(root / shard), framework="pt", device="cpu") as reader:
            index = dict.fromkeys(reader.keys(), shard)
    shards = defaultdict(list)
    missing = []
    aliases = defaultdict(list)
    tensors = list(model.named_parameters(remove_duplicate=False))
    tensors.extend(model.named_buffers(remove_duplicate=False))
    for name, tensor in tensors:
        if tensor.is_meta:
            aliases[tensor].append(name)
    for tensor, names in aliases.items():
        candidates = [key for name in names for key in
                      (name, name.replace("model.", "model.language_model.", 1))]
        key = next((candidate for candidate in candidates if candidate in index), None)
        if key is None:
            missing.append(names[0])
        else:
            shards[index[key]].append((key, tensor, names))
    if missing:
        raise ValueError(f"Missing {len(missing)} unmaterialized model tensors: {missing[:5]}")
    for shard, entries in shards.items():
        if record_file and index_path.is_file():
            record_file(root / shard, "weights")
        with safe_open(str(root / shard), framework="pt", device="cpu") as reader:
            for key, original, names in entries:
                value = reader.get_tensor(key)
                if value.shape != original.shape:
                    raise ValueError(f"Shape mismatch for {key}: {value.shape} vs {original.shape}")
                value = value.to(device=device, dtype=original.dtype)
                if isinstance(original, nn.Parameter):
                    value = nn.Parameter(value, requires_grad=original.requires_grad)
                for name in names:
                    owner, _, field = name.rpartition(".")
                    setattr(model.get_submodule(owner), field, value)
    return len(aliases)


class _Inputs:
    """Hash the exact files opened for this run and detect mid-load replacements."""

    def __init__(self):
        self.files = []
        self.stamps = {}

    @staticmethod
    def _stamp(path):
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def record(self, path, role):
        path = Path(path).absolute()
        if not path.is_file():
            raise FileNotFoundError(f"Missing {role}: {path}")
        self.stamps[path] = self._stamp(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        self.files.append(dict(role=role, path=str(path), sha256=digest, bytes=self.stamps[path][2]))

    def verify(self):
        for path, stamp in self.stamps.items():
            if self._stamp(path) != stamp:
                raise RuntimeError(f"Model input changed during loading: {path}")


def load_local_model(model_dir, *, variant, wormhole_paths=None, correction_path=None,
                     weight_types=None, device="cpu", dtype=None, resolve=None):
    """Load one local model. Only an explicit original can have zero patches."""
    from transformers import AutoConfig, AutoModelForCausalLM

    if variant not in {"original", "compressed", "calibrated", "autotuned", "corrected", "mtp", "v2"}:
        raise ValueError(f"Unknown model variant {variant}")
    paths = dict(wormhole_paths or {})
    if variant == "original":
        if paths or correction_path is not None or weight_types is not None:
            raise ValueError("The original model cannot have cassette inputs")
    elif not paths:
        raise ValueError(f"A cassette is required for {variant}")
    if variant == "corrected" and correction_path is None:
        raise ValueError("A correction tape is required for corrected inference")
    if correction_path is not None and variant not in {"corrected", "mtp"}:
        raise ValueError("A correction tape requires corrected or MTP inference")
    space = "weight" if variant == "mtp" else "U"

    root = Path(model_dir)
    inputs = _Inputs()
    groups, shared = {}, {}
    for name, path in paths.items():
        if path is None:
            raise ValueError(f"No cassette path for {name}")
        inputs.record(path, f"{variant}/{name}")
        parsed, svh = parse_wormhole(path, module=name)
        if not parsed:
            raise ValueError(f"No numbered layers in {path}")
        overlaps = parsed.keys() & groups.keys()
        if overlaps:
            raise ValueError(f"Duplicate projection groups {sorted(overlaps)}")
        groups.update(parsed)
        shared.update({wt: svh[wt] for wt in parsed if wt in svh})
    corrections = None
    if correction_path is not None:
        inputs.record(correction_path, "corrections")
        corrections = torch.load(correction_path, map_location="cpu", weights_only=True)
        if not isinstance(corrections, dict) or not corrections:
            raise ValueError("Missing or invalid correction tape")
        if variant == "mtp":
            if len(paths) != 1 or any(
                not isinstance(entry, dict) or entry.get("student_sha256") != inputs.files[0]["sha256"]
                for entry in corrections.values()
            ):
                raise ValueError("MTP correction tape is not bound to this student")

    inputs.record(root / "config.json", "config")
    config = AutoConfig.from_pretrained(root, local_files_only=True)
    device = torch.device(device)
    dtype = dtype or (torch.float32 if device.type == "cpu" else torch.bfloat16)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    if paths:
        # The legacy V2 function explicitly selects all types declared in the
        # cassette. The CLI validates all model projections unless narrowed.
        if variant == "v2" and weight_types == "declared":
            weight_types = set(groups)
        model, stats = patch_model_with_wormhole(
            model, groups, shared, device, dtype=dtype, corrections=corrections, resolve=resolve,
            strict=True, weight_types=weight_types, correction_space=space)
    else:
        stats = dict(patched=0, skipped=0, params_orig=0, params_comp=0, compression=1.0)
    load_remaining(model, root, device, record_file=inputs.record)
    inputs.verify()
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Model contains uninitialized tensors")
    patched = sorted(f"{wt}.L{i}" for m in model.modules() if isinstance(m, WormholeLinear)
                     for wt, i in [m.wormhole_key])
    if paths and (not patched or len(patched) != stats["patched"]):
        raise ValueError("No verified projections installed")
    stats.update(correction_space=space if corrections else None, variant=variant, patched_keys=patched, files=inputs.files, dtype=str(dtype))
    return model.eval(), stats


def load_model_patched(wormhole_paths, model_id, device="cpu", *, weight_types=None):
    """Compatibility entry for callers supplying explicit local model and module paths."""
    return load_local_model(model_id, variant="compressed", device=device,
                            wormhole_paths=wormhole_paths, weight_types=weight_types)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--weight-type", action="append")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    _, stats = load_model_patched({"llm": args.compressed}, args.model_dir, args.device,
                                  weight_types=args.weight_type)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
