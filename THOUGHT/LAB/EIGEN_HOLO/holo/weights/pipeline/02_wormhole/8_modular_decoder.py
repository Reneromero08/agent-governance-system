"""
Modular Wormhole Decoder -- Multi-File Loader
===============================================
Loads any combination of wormhole module files and reconstructs
the full .holo state dict. MoE-style: load only what's requested.

Modules:
  llm     -- qwen_27b_llm_cavity_wormhole.holo (legacy name also accepted)
  visual  -- qwen_27b_visual_cavity_wormhole.holo (legacy name also accepted)
  full    -- qwen_27b_full_wormhole.holo (all in one)

Usage:
  from modular_decoder import load_modules
  sd = load_modules(["llm"])           # text-only
  sd = load_modules(["llm", "visual"])  # multimodal
  sd = load_modules(["full"])           # everything
"""
import torch
from pathlib import Path
if __package__:
    from . import _paths
    from . import _wormhole_loader as _layers
else:
    import _paths
    import _wormhole_loader as _layers

OUT_DIR = _paths.HOLO_MODELS

MODULE_MAP = {
    **_paths.MODULE_PATHS,
    "full": _paths.HOLO_MODELS / "qwen_27b_full_wormhole.holo",
}

PREFIX_MAP = {
    "layers": "model.language_model.layers",
    "blocks": "model.visual.blocks",
    "merger": "model.visual.merger",
}

def _parse_wormhole(worm, all_layers, rec_u, shared_svh):
    """Parse one wormhole file's groups into shared structures."""
    groups, layers, matrices, svh = _layers._decode_groups(worm)
    all_layers.update(layers)
    rec_u.update(matrices)
    shared_svh.update(svh)
    return set(groups)


def _resolve_prefix(wt, module=None):
    qualified = _layers._qualified_type(wt, module)
    return next(prefix for prefix in PREFIX_MAP.values() if qualified.startswith(prefix + "."))


def decode_module(path, name, *, dtype=torch.float16):
    """Decode a named cassette without requiring a particular filename."""
    worm = torch.load(path, map_location="cpu", weights_only=True)
    return _layers._decode_state(worm, name, dtype=dtype)[0]


def load_modules(module_names, module_dir=None):
    """Expand each file before combining, so equal short names cannot collide."""
    base = Path(module_dir) if module_dir is not None else OUT_DIR
    output = {}
    for name in module_names:
        legacy = base / f"qwen_27b_{name}_wormhole.holo"
        path = Path(MODULE_MAP.get(name, legacy))
        if module_dir is not None:
            path = base / path.name
        if not path.exists() and legacy.exists():
            path = legacy
        if not path.exists():
            print(f"  WARNING: module '{name}' not found at {path}, skipping")
            continue
        decoded = decode_module(path, name)
        for key, value in decoded.items():
            if key in output and not torch.equal(output[key], value):
                raise ValueError(f"Conflicting decoded key {key} in {path}")
            output[key] = value
    return output


def decode_to_file(module_names, output_path, module_dir=None):
    """Load modules and save decoded .holo to disk."""
    sd = load_modules(module_names, module_dir)
    torch.save(sd, output_path)
    size_mb = Path(output_path).stat().st_size / 1024**2
    n_u = sum(1 for k in sd if k.endswith('.U'))
    n_svh = sum(1 for k in sd if k.endswith('.SVh'))
    print(f"  Decoded: {len(sd)} keys ({n_u} U, {n_svh} SVh) -> {output_path} ({size_mb:.0f} MB)")
    return sd


# ---- CLI quick test ----
def main():
    import sys
    modules = sys.argv[1:] if len(sys.argv) > 1 else ["llm", "visual"]
    print(f"Modules: {modules}")
    sd = load_modules(modules)
    n_u = sum(1 for k in sd if k.endswith('.U'))
    n_svh = sum(1 for k in sd if k.endswith('.SVh'))
    print(f"Total: {len(sd)} keys ({n_u} U, {n_svh} SVh)")


if __name__ == "__main__":
    main()
