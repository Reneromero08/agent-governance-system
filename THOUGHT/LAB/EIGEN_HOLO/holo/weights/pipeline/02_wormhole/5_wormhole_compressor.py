"""
Wormhole .holo Compressor — Rotation + Quantized Residual
===========================================================
Compresses .holo U_k matrices using:
  1. Wormhole rotation: R = U_prev^T @ U_curr (k x k, small)
  2. 2-bit quantized residual: preserves layer individuality
  
Uses the modular writer's decoded state and residual checks.
Usage: python 5_wormhole_compressor.py <input.holo> <output.holo>
"""
if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import importlib
import torch, numpy as np, os, sys, re
from collections import defaultdict
if __package__:
    from . import _paths
else:
    import _paths

def compress_holo(holo_dict, rotation_threshold=0.5, quant_bits=2):
    """
    Compress .holo dict using wormhole rotation + quantized residual.
    
    Returns: compressed_dict, stats
    """
    # Group U matrices by weight type (LLM: mlp, self_attn, linear_attn)
    u_groups = defaultdict(dict)
    projections = defaultdict(dict)
    for key, val in holo_dict.items():
        if not key.endswith('.U') or val.ndim != 2: continue
        parts = key.split('.')
        layer_idx = None; wt = None
        for i, p in enumerate(parts):
            if p == 'layers' and i+1 < len(parts):
                try: layer_idx = int(parts[i+1])
                except Exception: pass
            # Match mlp.*, self_attn.*, linear_attn.* weight types
            if p in ('mlp', 'self_attn', 'attn', 'linear_attn') and i+1 < len(parts):
                wt = '.'.join(parts[i:-1])
        if layer_idx is not None and wt is not None:
            u_groups[wt][layer_idx] = val.float()
    for key, val in holo_dict.items():
        if not key.endswith(".SVh") or ".layers." not in "." + key:
            continue
        parts = key.split(".")
        pos = parts.index("layers")
        if parts[pos + 1].isdigit():
            projections[".".join(parts[pos+2:-1])][int(parts[pos + 1])] = val
    
    compressed = {}
    stats = {'groups': {}, 'total_orig_MB': 0, 'total_comp_MB': 0, 'fidelities': {}}
    
    writer = (importlib.import_module(".7_modular_compress", __package__)
              if __package__ else importlib.import_module("7_modular_compress"))
    for wt, tensors in sorted(u_groups.items()):
        writer._encode_group(wt, tensors, compressed, stats, rotation_threshold,
                             quant_bits, skip_threshold=0, projections=projections[wt])

    # Fallthrough: copy non-compressed entries
    # 1. For wormhole groups: store ONE shared SVh (97% cross-layer V reuse verified by catalytic cache)
    # 2. For non-compressed groups (linear_attn, visual): keep per-layer U + SVh as-is  
    # 3. Non-U, non-SVh entries (embed, norm, etc.): copy as-is
    compressed_prefixes = set()
    for key in list(compressed.keys()):
        m = re.match(r'(.+)\.L\d+\.', key)
        if m:
            compressed_prefixes.add(m.group(1))
    
    svh_stored = set()
    for key, val in holo_dict.items():
        if key in compressed:
            continue
        
        parts = key.split('.')
        
        if key.endswith('.SVh'):
            # Determine the weight type for this SVh
            if 'layers' in parts:
                try:
                    idx = parts.index('layers')
                    wt = '.'.join(parts[idx+2:-1])
                except (ValueError, IndexError):
                    wt = '.'.join(parts[:-1])
            else:
                wt = '.'.join(parts[:-1])
            
            if wt in compressed_prefixes:
                # Wormhole-compressed: store ONE shared SVh, keyed by first layer
                shared_key = f"{wt}.SVh"
                if shared_key not in svh_stored:
                    compressed[shared_key] = val
                    svh_stored.add(shared_key)
            else:
                # Non-compressed (linear_attn, visual): keep per-layer
                compressed[key] = val
        
        elif key.endswith('.U'):
            # Non-compressed U (linear_attn, visual): keep as-is
            if 'layers' in parts:
                try:
                    idx = parts.index('layers')
                    wt = '.'.join(parts[idx+2:-1])
                except (ValueError, IndexError):
                    wt = None
                if wt not in compressed_prefixes:
                    compressed[key] = val
        else:
            # Non-U, non-SVh: embed, norm, lm_head, etc.
            compressed[key] = val
    
    _layers.record_fidelity(stats, u_groups, compressed)
    return compressed, stats


def main():
    if len(sys.argv) < 3:
        print("Usage: python 5_wormhole_compressor.py <input.holo> <output.holo>")
        input_path = str(_paths.CATALYTIC_05B)
        output_path = str(_paths.WORMHOLE_05B)
    else:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
    
    if not os.path.exists(input_path):
        print(f"Input not found: {input_path}")
        return
    
    print(f"Loading {input_path}...")
    holo = torch.load(input_path, weights_only=True, map_location="cpu")
    
    print(f"Compressing...")
    compressed, stats = compress_holo(holo)
    
    print(f"\n  {'Group':<30} {'L':>4} {'stored_R':>8} {'decoded':>8} {'ratio':>6}")
    print(f"  {'-'*60}")
    for wt, s in sorted(stats['groups'].items()):
        print(f"  {wt:<30} {s['L']:>4} {s['fid_rot']:>8.3f} {s['fid_quant']:>8.3f} {s['ratio']:>5.1f}x")
    
    print(f"\n  OVERALL: {stats['total_orig_MB']:.0f}MB -> {stats['total_comp_MB']:.0f}MB ({stats['total_orig_MB']/max(stats['total_comp_MB'], 1e-12):.1f}x)")
    print(f"  Mean decoded U fidelity: {np.mean([np.mean(f) for f in stats['fidelities'].values()]):.3f}")
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "xb") as stream:
        torch.save(compressed, stream)
    out_size = os.path.getsize(output_path) / 1024**2
    print(f"\n  Saved: {output_path} ({out_size:.1f} MB)")

if __name__ == "__main__":
    main()
