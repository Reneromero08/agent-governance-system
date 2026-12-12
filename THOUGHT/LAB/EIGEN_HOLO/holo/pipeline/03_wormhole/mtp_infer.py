"""
MTP Wormhole Inference — Qwen 3.6 27B with K=128 compression
=============================================================
Loads Qwen 3.5 config, builds model, replaces Linear with WormholeLinear
using MTP K=128 wormhole. Loads only non-linear params from safetensors.

Canonical HoloLinear convention: U is (out_dim, K), SVh is (K, in_dim),
W ~= U @ SVh, and forward computes x @ SVh.T @ U.T.
"""
import torch, torch.nn as nn, sys, gc, time
from pathlib import Path

import importlib

_LAB_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(_LAB_ROOT))
try:
    _patcher = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.13_patch_model")
    _layers = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(str(_LAB_ROOT))

# Config
MAX_NEW_TOKENS = 50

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

# ============================================================================
# Fixed WormholeLinear — correct forward pass
# ============================================================================
class MTPWormholeLinear(nn.Module):
    """
    Canonical HoloLinear: U is (out_dim, K), SVh is (K, in_dim) so W ~= U @ SVh.
    Forward: x @ SVh.T (in_dim -> K) then h @ U.T (K -> out_dim).
    """
    def __init__(self, U, SVh, bias=None):
        super().__init__()
        if U.ndim != 2 or SVh.ndim != 2 or U.shape[1] != SVh.shape[0]:
            raise ValueError(f"Invalid HoloLinear factor shapes: U={tuple(U.shape)}, SVh={tuple(SVh.shape)}")
        self.U = nn.Parameter(U, requires_grad=False)
        self.SVh = nn.Parameter(SVh, requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        if x.shape[-1] != self.SVh.shape[1]:
            raise ValueError(
                f"HoloLinear input dim mismatch: x.shape[-1]={x.shape[-1]} != SVh.shape[1]={self.SVh.shape[1]} "
                f"(U={tuple(self.U.shape)}, SVh={tuple(self.SVh.shape)})"
            )
        # SVh: (K, in_dim), U: (out_dim, K) -> x @ SVh.T @ U.T
        h = torch.matmul(x, self.SVh.t())
        out = torch.matmul(h, self.U.t())
        if self.bias is not None:
            out = out + self.bias
        return out

    @staticmethod
    def from_wormhole(wt_name, layer_idx, groups, shared_svh, device='cpu'):
        """Reconstruct one layer's compressed weights from wormhole rotations."""
        if wt_name not in groups: return None
        U_anchor = _layers.reconstruct(groups[wt_name], layer_idx)
        if U_anchor is None:
            return None
        SVh = shared_svh.get(wt_name)
        if SVh is None: return None
        return MTPWormholeLinear(
            U_anchor.to(device=device, dtype=torch.bfloat16),
            SVh.to(device=device, dtype=torch.bfloat16),
        )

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
def main():
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    sys.path.insert(0, str(_LAB_ROOT))
    try:
        from _lib import env_paths
    finally:
        sys.path.remove(str(_LAB_ROOT))

    MODEL_DIR = str(env_paths.models_dir() / "Qwen3.6-27B")
    WORMHOLE_PATH = env_paths.resolve_path("THOUGHT/LAB/EIGEN_HOLO/holo/_models/qwen_27b_mtp_wormhole_k128.holo")
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 60)
    print("MTP WORMHOLE INFERENCE — Qwen 3.6 27B K=128")
    print("=" * 60)

    # 1. Parse wormhole
    print(f"\n[1] Parsing wormhole: {WORMHOLE_PATH}")
    groups, shared_svh = parse_wormhole(WORMHOLE_PATH)
    n_weights = sum(len(_layers.layer_ids(g)) for g in groups.values())
    print(f"    {len(groups)} weight types, {n_weights} layers, {len(shared_svh)} SVh entries")

    # 2. Load config and build model on meta
    print(f"\n[2] Loading config from {MODEL_DIR}")
    config = AutoConfig.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=True)
    tc = config.text_config
    print(f"    Layers: {getattr(tc, 'num_hidden_layers', '?')}")
    print(f"    Hidden:  {getattr(tc, 'hidden_size', '?')}")
    print(f"    Layer types: {getattr(tc, 'layer_types', [])[:8]}...")

    print("    Building model on meta device...")
    with torch.device('meta'):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, dtype=torch.bfloat16)

    # 3. Patch Linear layers
    print(f"\n[3] Patching Linear -> MTPWormholeLinear")
    model, stats = _patcher.patch_model_with_wormhole(
        model, groups, shared_svh, device=DEVICE, resolve=find_wt_name)
    print(f"    Patched: {stats['patched']}  Skipped: {stats['skipped']}")

    loaded = _patcher.load_remaining(model, MODEL_DIR, DEVICE)
    model.eval()
    print(f"    Loaded: {loaded} params+buffers")
    gc.collect()
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
        alloc = torch.cuda.memory_allocated() / 1e9
        print(f"    GPU after loading: {alloc:.2f} GB")

    # 6. Inference test
    print(f"\n[6] Running inference...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=True)
    prompts = [
        "The meaning of life is",
        "Artificial intelligence will",
        "The capital of France is",
    ]
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors='pt').to(DEVICE)
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        new_tokens = outputs.shape[1] - inputs['input_ids'].shape[1]
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        try:
            text = text.encode('ascii', errors='replace').decode('ascii')
        except:
            pass
        print(f"    {new_tokens/dt:.1f} tok/s | {repr(text[:120])}")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)

if __name__ == '__main__':
    main()
