"""
MTP Wormhole Inference — Qwen 3.6 27B with K=128 compression
=============================================================
Loads Qwen 3.5 config, builds model, replaces Linear with WormholeLinear
using MTP K=128 wormhole. Loads only non-linear params from safetensors.

Canonical HoloLinear convention: U is (out_dim, K), SVh is (K, in_dim),
W ~= U @ SVh, and forward computes x @ SVh.T @ U.T.
"""
import torch
import sys
from pathlib import Path

import importlib

_LAB_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_LAB_ROOT))
try:
    _runner = importlib.import_module("EIGEN_HOLO.holo.analysis.bench_compare")
    _layers = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(str(_LAB_ROOT))

# GGUF weight type -> HF module attribute mapping
GGUF_TO_HF = {
    'ffn_gate.weight':     ('mlp', 'gate_proj'),
    'ffn_up.weight':       ('mlp', 'up_proj'),
    'ffn_down.weight':     ('mlp', 'down_proj'),
    'attn_qkv.weight':     ('linear_attn', 'in_proj_qkv'),
    'attn_gate.weight':    ('linear_attn', 'in_proj_z'),
    'ssm_alpha.weight':    ('linear_attn', 'in_proj_a'),
    'ssm_beta.weight':     ('linear_attn', 'in_proj_b'),
    'ssm_out.weight':      ('linear_attn', 'out_proj'),
    'attn_q.weight':       ('self_attn', 'q_proj'),
    'attn_k.weight':       ('self_attn', 'k_proj'),
    'attn_v.weight':       ('self_attn', 'v_proj'),
    'attn_output.weight':  ('self_attn', 'o_proj'),
    'nextn.eh_proj.weight': ('nextn', 'eh_proj'),
}

# ============================================================================
# Wormhole Parser
# ============================================================================
def parse_wormhole(path):
    """Parse wormhole cassette into groups + shared SVh. Lightweight."""
    worm = torch.load(str(path), map_location='cpu', weights_only=True)
    return _layers.parse_groups(worm)

class MTPWormholeLinear(_runner.patcher.WormholeLinear):
    """Keep the MTP constructor name with the canonical factor checks."""

    @classmethod
    def from_wormhole(cls, wt_name, layer_idx, groups, shared_svh, device="cpu"):
        return cls.from_wormhole_rotations(wt_name, layer_idx, groups, shared_svh, device)


# ============================================================================
# HF Path Mapping
# ============================================================================
def find_wt_name(hf_path, layer_idx):
    """Map HF module path to GGUF wormhole weight type name."""
    # hf_path: model.language_model.layers.N.mlp.gate_proj
    # or: model.layers.N.mlp.gate_proj (direct)
    parts = hf_path.split('.')
    # Find the module type and attr after the layer index
    kit = None
    for i, p in enumerate(parts):
        if p in ('mlp', 'self_attn', 'linear_attn', 'nextn', 'attn'):
            if i + 1 < len(parts):
                kit = p, parts[i + 1]
            break
    if kit is None: return None
    # Reverse lookup: (module_type, attr) -> GGUF weight type
    reverse = {v: k for k, v in GGUF_TO_HF.items()}
    return reverse.get(kit)

# ============================================================================
# Main: Patch and Infer
# ============================================================================
def main(argv=None):
    return _runner.main(argv, mode="mtp", resolve=find_wt_name)


if __name__ == "__main__":
    main()
