"""
Wormhole Model Patcher — GPU-Safe Loading
==========================================
Loads Qwen 27B without OOM: model architecture on meta device,
patch HoloLinear BEFORE materialization, only allocate compressed weights.

Fixes: "to_empty allocates full 53 GB on CUDA, OOM before patching happens"

Usage:
  python 13_patch_model.py --model qwen --module llm
"""
import json

import torch
import torch.nn as nn
from pathlib import Path
from collections import defaultdict
if __package__:
    from . import _paths, _wormhole_loader as _layers
else:
    import _paths
    import _wormhole_loader as _layers


class WormholeLinear(nn.Module):
    """Compressed HoloLinear from wormhole cassette. Lightweight GPU allocation."""
    
    def __init__(self, U, SVh, bias=None):
        super().__init__()
        if U.ndim != 2 or SVh.ndim != 2 or U.shape[1] != SVh.shape[0]:
            raise ValueError(f"Invalid HoloLinear factor shapes: U={tuple(U.shape)}, SVh={tuple(SVh.shape)}")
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
        if self.bias is not None:
            out = out + self.bias
        return out
    
    @staticmethod
    def from_wormhole_rotations(wt_name, layer_idx, groups, shared_svh, device='cpu'):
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
        
        return WormholeLinear(
            U.to(device=device, dtype=torch.bfloat16),
            SVh.to(device=device, dtype=torch.bfloat16),
        )


def parse_wormhole(wormhole_path):
    """
    Parse a wormhole cassette into groups + shared SVh.
    Lightweight parse — takes ~1 second, no GPU allocation.
    """
    worm = torch.load(str(wormhole_path), map_location="cpu", weights_only=True)
    groups, svh = _layers.parse_groups(worm)
    if "visual" in Path(wormhole_path).stem.split("_"):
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
                              resolve=None, corrections=None, dtype=torch.bfloat16):
    """Walk each weight type once, even when model modules are interleaved."""
    targets = defaultdict(dict)
    aliases = {_layers._qualified_type(key): key for key in wormhole_groups}
    for name, module in model.named_modules():
        target = _layers._target(name)
        if not isinstance(module, nn.Linear) or target is None:
            continue
        wt, layer = target
        if resolve is not None:
            wt = resolve(name, layer)
        elif wt not in wormhole_groups and wt.startswith(_layers._VISION):
            wt = aliases.get(wt, wt)
        if wt is None:
            continue
        if layer in targets[wt]:
            raise ValueError(f"Ambiguous model target for {wt}.L{layer}")
        targets[wt][layer] = (name, module)

    patched = total_params_orig = total_params_comp = 0
    for wt, locations in targets.items():
        if wt not in wormhole_groups or wt not in shared_svh:
            continue
        svh = nn.Parameter(shared_svh[wt].to(device=device, dtype=dtype), requires_grad=False)
        first = True
        for layer, u in _layers.iter_layers(wormhole_groups[wt]):
            if layer not in locations:
                continue
            name, module = locations[layer]
            if (u.shape[0], svh.shape[-1]) != tuple(module.weight.shape):
                raise ValueError(f"Compressed weight shape mismatch for {name}")
            if corrections is not None:
                correction = corrections.get(f"{wt}.L{layer}")
                if correction is not None:
                    # The writer splits sqrt(s) between u and v. Never apply s twice.
                    delta = torch.outer(correction["u"].float(), correction["v"].float())
                    if delta.shape != u.shape:
                        raise ValueError(f"Correction shape mismatch for {name}")
                    u = u + delta
            bias = module.bias
            if bias is not None and not bias.is_meta:
                bias = bias.to(device=device, dtype=dtype)
            wl = WormholeLinear(u.to(device=device, dtype=dtype), svh, bias)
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


def load_remaining(model, model_dir, device):
    """Load only meta tensors from indexed shards. Preserve decoded parameters."""
    from safetensors import safe_open

    _restore_rotary_buffers(model, device)
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open() as stream:
            index = json.load(stream)["weight_map"]
    else:
        shard = "model.safetensors"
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


def load_model_patched(wormhole_paths, model_id="Qwen/Qwen2.5-7B", device='cuda'):
    """
    Load a model with wormhole-patched layers. GPU-safe.
    
    1. Load config + build architecture on meta device (0 GPU memory)
    2. Parse wormhole cassettes (CPU, ~1 second)  
    3. Patch Linear -> WormholeLinear on meta device
    4. Load remaining parameters without reallocating the decoded layers.
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    print(f"Loading config: {model_id}")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    
    # Step 1: Build architecture on meta (0 GPU memory)
    print("Building model architecture on meta device...")
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, dtype=torch.bfloat16)
    
    # Step 2: Parse all wormhole cassettes
    all_groups = {}
    all_svh = {}
    for mod_name, path in wormhole_paths.items():
        path = Path(path)
        if not path.exists():
            print(f"  WARNING: {mod_name} not found at {path}")
            continue
        groups, svh = parse_wormhole(path)
        all_groups.update(groups)
        all_svh.update(svh)
        print(f"  {mod_name}: {len(groups)} weight types, {len(svh)} shared SVh")
    
    # Step 3: Patch Linear layers with WormholeLinear
    print(f"Patching model with wormhole layers...")
    model, stats = patch_model_with_wormhole(model, all_groups, all_svh, device=device)
    print(f"  Patched: {stats['patched']} layers")
    print(f"  Compression: {stats['compression']:.1f}x ({stats['params_orig']/1e6:.0f}M -> {stats['params_comp']/1e6:.0f}M params)")
    
    # Never run to_empty on a model that already contains decoded U and SVh.
    if any((Path(model_id) / name).is_file() for name in ("model.safetensors.index.json", "model.safetensors")):
        load_remaining(model, model_id, device)
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch.bfloat16,
            device_map="cpu", low_cpu_mem_usage=True,
        )
        for name, target in list(model.named_parameters(remove_duplicate=False)):
            if target.is_meta:
                owner, _, field = name.rpartition(".")
                source = ref_model.get_parameter(name)
                value = source.detach().to(device=device, dtype=target.dtype)
                setattr(model.get_submodule(owner), field, nn.Parameter(value, target.requires_grad))
        for name, target in list(model.named_buffers(remove_duplicate=False)):
            if target.is_meta:
                owner, _, field = name.rpartition(".")
                setattr(model.get_submodule(owner), field, ref_model.get_buffer(name).to(device))
        del ref_model

    model.eval()
    return model, stats


def main():
    from transformers import AutoTokenizer
    wormhole_paths = _paths.MODULE_PATHS
    
    MODEL_ID = "Qwen/Qwen2.5-7B"  # Architecture template
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 70)
    print("WORWHOLE MODEL PATCHER — GPU-Safe")
    print("=" * 70)
    
    model, stats = load_model_patched(wormhole_paths, model_id=MODEL_ID, device=DEVICE)
    
    # VRAM report
    if DEVICE == 'cuda':
        print(f"\n  GPU VRAM allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"  GPU VRAM reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    
    # Quick inference test
    print("\n[Inference Test]")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    prompt = "The meaning of life is"
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=True,
            temperature=0.7,
        )
    
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  Prompt: {prompt}")
    print(f"  Output: {text}")


if __name__ == "__main__":
    main()
