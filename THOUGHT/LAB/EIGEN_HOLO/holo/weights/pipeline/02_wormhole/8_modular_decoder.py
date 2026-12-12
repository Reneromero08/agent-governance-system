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
    from ._wormhole_loader import _decode_groups
else:
    import _paths
    from _wormhole_loader import _decode_groups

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
    groups, layers, matrices, svh = _decode_groups(worm)
    all_layers.update(layers)
    rec_u.update(matrices)
    shared_svh.update(svh)
    return set(groups)


def _resolve_prefix(wt):
    """Determine catalytic key prefix for a weight type by scanning known prefixes."""
    # Check if weight type belongs to a known tag
    for tag, prefix in [("layers", "model.language_model.layers"),
                         ("blocks", "model.visual.blocks"),
                         ("merger", "model.visual.merger")]:
        # Weight types don't have the tag directly. Heuristic: known types
        pass

    # Fallback: try to match known patterns
    known_merger = {"merger.linear_fc1.weight", "merger.linear_fc2.weight"}
    if wt in known_merger:
        return "model.visual.merger"

    # For multilayered types: default to language_model.layers
    return "model.language_model.layers"


def load_modules(module_names, module_dir=None):
    """
    Load one or more wormhole modules and return a full state dict.
    
    Args:
        module_names: list of module keys ("llm", "visual", "full")
        module_dir: override module file directory
    
    Returns:
        state_dict: dict mapping catalytic key -> tensor (fp16)
    """
    base = Path(module_dir) if module_dir is not None else OUT_DIR
    all_layers = {}
    rec_u = {}
    shared_svh = {}
    passthrough = {}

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

        worm = torch.load(str(path), map_location='cpu', weights_only=True)
        compressed_prefixes = _parse_wormhole(worm, all_layers, rec_u, shared_svh)

        # Pass-through entries (non-wormhole SVh/U/other)
        for key, val in worm.items():
            if '.L' in key: continue
            parts = key.split('.')
            wt = key.replace('.SVh', '') if key.endswith('.SVh') else '.'.join(parts[:-1]) if key.endswith('.U') else None

            if key.endswith('.SVh'):
                wt_s = key.replace('.SVh', '')
                if wt_s in compressed_prefixes:
                    continue  # already in shared_svh
            elif key.endswith('.U'):
                if wt and wt in compressed_prefixes:
                    continue  # already in rec_u
            passthrough[key] = val

    # Build output state dict
    output = {}

    # 1. Reconstructed U (wormhole-compressed)
    for (wt, l), u_val in rec_u.items():
        prefix = _resolve_prefix(wt)
        if "merger" in prefix:
            key = f"{prefix}.{wt}.U"
        else:
            key = f"{prefix}.{l}.{wt}.U"
        output[key] = u_val.half()

    # 2. Shared SVh -> replicate to exact layers
    for wt, svh_val in shared_svh.items():
        if wt in all_layers:
            prefix = _resolve_prefix(wt)
            for l in sorted(all_layers[wt]):
                key = f"{prefix}.{l}.{wt}.SVh"
                output[key] = svh_val
        else:
            # Single-layer non-compressed SVh
            output[f"{wt}.SVh"] = svh_val

    # 3. Pass-through entries
    for key, val in passthrough.items():
        # Avoid duplicates with shared SVh
        if key not in output:
            output[key] = val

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
