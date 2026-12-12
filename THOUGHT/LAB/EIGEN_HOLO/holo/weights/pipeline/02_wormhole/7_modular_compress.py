"""
Modular Wormhole Compressor -- EIGEN_BUDDY-style
==================================================
Splits .holo into independent modules, each wormhole-compressed.
No monolith. Load only what the task needs.

Modules:
  llm     -- 12 types: mlp(down/gate/up) + self_attn(k/q/v/o) + linear_attn(in_a/b/qkv/z/out)
  visual  --  6 types: attn(qkv/proj) + mlp(fc1/fc2) + merger(fc1/fc2)

Usage:
  python 7_modular_compress.py <input.holo> --module llm    > llm_wormhole.holo
  python 7_modular_compress.py <input.holo> --module visual > visual_wormhole.holo
  python 7_modular_compress.py <input.holo> --module all    > _full_wormhole.holo
"""
if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import torch, numpy as np, os
from collections import defaultdict
if __package__:
    from . import _paths
else:
    import _paths

MODULES = {
    "llm": {
        "tag": ("layers", "blk"),
        "types": ("mlp", "self_attn", "linear_attn", "ffn", "attn", "ssm", "nextn"),
    },
    "visual": {
        "tag": ("blocks",),
        "types": ("attn", "mlp", "merger"),
    },
    "aux": {
        "tag": (),
        "types": (),
        "catch_all": False,
        "explicit_keys": ["lm_head", "embed_tokens", "norm", "model.language_model.norm",
                          "_config", "_embed", "_norm", "_bias"],  # self-contained holos
    },
}

def _group_key(key, modules):
    """Identify a numbered U/SVh pair before stripping its source path."""
    parts = key.split(".")
    for cfg in modules.values():
        for tag in cfg["tag"]:
            if tag not in parts:
                continue
            i = parts.index(tag)
            if i + 2 >= len(parts) or not parts[i + 1].isdigit():
                continue
            wt = ".".join(parts[i + 2:-1])
            if not any(t in wt for t in cfg["types"]):
                continue
            # The same type and index may exist on both sides of a multimodal model.
            if tag == "blocks":
                wt = "model.visual.blocks." + wt
            return wt, int(parts[i + 1])
    return None


def group_u_matrices(holo_dict, modules):
    """Group numbered U by namespace and weight type."""
    groups = defaultdict(dict)
    for key, value in holo_dict.items():
        if not key.endswith(".U") or value.ndim != 2:
            continue
        match = _group_key(key, modules)
        if match is not None:
            wt, layer = match
            if layer in groups[wt]:
                raise ValueError(f"Duplicate source for {wt}.L{layer}")
            groups[wt][layer] = value.float()
    return groups


def _encode_group(wt, tensors, compressed, stats, rotation_threshold=0.5, quant_bits=2, skip_threshold=0.01, lora_rank=0, d_f_blocks=0):
    """Wormhole-compress with D_f block compression.
    
    d_f_blocks: if > 0, split the rotation chain into independent correctable blocks.
                When fidelity drops below threshold, insert a new anchor U.
                Prevents error accumulation across the full chain.
                Compression: fewer R per block, but more anchors stored."""
    sorted_l = sorted(tensors.keys())
    if len(sorted_l) < 2:
        for l in sorted_l:
            compressed[f"{wt}.L{l}.U"] = tensors[l].half()
        return

    first = tensors[sorted_l[0]]
    m, k = first.shape
    L = len(sorted_l)
    
    # D_f block compression: use a dynamic anchor that resets when fidelity degrades
    anchor_pos = 0
    anchor_idx = sorted_l[0]
    anchors_stored = 1
    
    # Store first anchor
    compressed[f"{wt}.L{anchor_idx}.U"] = first.half()
    prev = first
    fids_rot = []
    skipped = 0
    
    lora_rank = min(lora_rank, k)
    if lora_rank > 0:
        r_bits = k * lora_rank * 16 * 2
    else:
        r_bits = k * k * 16
    
    orig_bits = L * m * k * 16
    comp_bits = m * k * 16  # first anchor

    for i in range(1, L):
        l = sorted_l[i]
        curr = tensors[l]
        R = prev.T @ curr
        recon_rot = prev @ R
        fid_rot = torch.nn.functional.cosine_similarity(
            curr.flatten().unsqueeze(0), recon_rot.flatten().unsqueeze(0)
        ).item()
        
        # D_f check: re-anchor if fidelity drops below threshold
        if d_f_blocks > 0 and (fid_rot < rotation_threshold or i - anchor_pos >= d_f_blocks):
            # Re-anchor: store current U as new anchor, reset chain
            anchor_pos = i
            anchors_stored += 1
            compressed[f"{wt}.L{l}.U"] = curr.half()
            comp_bits += m * k * 16
            fids_rot.append(1.0)
            prev = curr
            continue
        
        # Skip-R detection
        identity_dist = torch.norm(R - torch.eye(k, device=R.device)).item()
        if identity_dist < skip_threshold:
            compressed[f"{wt}.L{l}.skip"] = torch.tensor(1)
            skipped += 1
            fids_rot.append(1.0)
            continue

        if lora_rank > 0:
            u, values, vh = torch.linalg.svd(R.float(), full_matrices=False)
            roots = values[:lora_rank].sqrt()
            compressed[f"{wt}.L{l}.R_A"] = (u[:, :lora_rank] * roots).half()
            compressed[f"{wt}.L{l}.R_B"] = (roots[:, None] * vh[:lora_rank]).half()
        else:
            compressed[f"{wt}.L{l}.R"] = R.half()
        comp_bits += r_bits
        if fid_rot <= rotation_threshold:
            idx, scale = _layers.quantize_residual(curr - recon_rot)
            compressed[f"{wt}.L{l}.res_idx"] = idx
            compressed[f"{wt}.L{l}.res_max"] = scale
            comp_bits += m * k * quant_bits + 16

        fids_rot.append(fid_rot)
        prev = curr

    ratio = orig_bits / comp_bits if comp_bits > 0 else 1.0
    stats['groups'][wt] = {
        'L': L, 'm': m, 'k': k, 'ratio': ratio,
        'fid_rot': np.mean(fids_rot),
        'orig_MB': orig_bits / 8 / 1024**2,
        'comp_MB': comp_bits / 8 / 1024**2,
        'skipped': skipped,
        'anchors': anchors_stored,
        'blocks': anchors_stored,
    }
    stats['total_orig_MB'] += orig_bits / 8 / 1024**2
    stats['total_comp_MB'] += comp_bits / 8 / 1024**2


def compress_group(wt, tensors, compressed, stats, rotation_threshold=0.5, quant_bits=2,
                   skip_threshold=0.01, lora_rank=0, d_f_blocks=0):
    """Single-group API with the same measured fidelity as the modular writer."""
    encoded = {}
    _encode_group(wt, tensors, encoded, stats, rotation_threshold, quant_bits,
                  skip_threshold, lora_rank, d_f_blocks)
    _layers.record_fidelity(stats, {wt: tensors}, encoded)
    compressed.update(encoded)


def compress_holo_modular(holo_dict, modules, rotation_threshold=0.5, quant_bits=2, skip_threshold=0.3, lora_rank=0, d_f_blocks=0):
    """Compress .holo dict into modular wormhole format."""
    u_groups = group_u_matrices(holo_dict, modules)

    compressed = {}
    stats = {'groups': {}, 'total_orig_MB': 0, 'total_comp_MB': 0, 'fidelities': {}}

    for wt, tensors in sorted(u_groups.items()):
        _encode_group(wt, tensors, compressed, stats, rotation_threshold, quant_bits, skip_threshold, lora_rank, d_f_blocks)

    explicit = [name for cfg in modules.values() for name in cfg.get("explicit_keys", ())]
    for key, val in holo_dict.items():
        pair = _group_key(key, modules) if key.endswith((".U", ".SVh")) else None
        if pair is not None:
            wt, layer = pair
            if layer in u_groups.get(wt, {}):
                if key.endswith(".SVh"):
                    compressed.setdefault(f"{wt}.SVh", val)
                continue
        # The visual merger has no layer number. Keep its exact key and factors.
        if ("visual" in modules and key.startswith("model.visual.merger.")) or (
            pair is not None or any(tag in key for tag in explicit)
            or ("weight" in key.split(".") and _group_key(key + ".value", modules))
        ):
            compressed[key] = val

    _layers.record_fidelity(stats, u_groups, compressed)
    return compressed, stats


# ---- CLI ----

DEFAULT_INPUT = _paths.CATALYTIC_27B
OUT_DIR = _paths.HOLO_MODELS

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    ap.add_argument("--module", "-m", choices=["llm", "visual", "aux", "all"], default="all")
    ap.add_argument("--lora-rank", "-r", type=int, default=0, help="LoRA rank for rotation compression")
    ap.add_argument("--df-blocks", type=int, default=0, help="D_f block compression: max anchor-to-anchor distance (0=one anchor)")
    ap.add_argument("--output", "-o", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.input):
        print(f"Input not found: {args.input}")
        return

    if args.module == "all":
        modules = MODULES
        suffix = "full"
    else:
        modules = {args.module: MODULES[args.module]}
        suffix = args.module

    if args.output:
        out_path = args.output
    else:
        out_path = str(OUT_DIR / f"qwen_27b_{suffix}_wormhole.holo")

    print(f"Module: {args.module} ({', '.join(modules.keys())})")
    print(f"Loading {args.input}...")
    holo = torch.load(args.input, weights_only=False)

    print(f"Compressing...")
    compressed, stats = compress_holo_modular(holo, modules, lora_rank=args.lora_rank, d_f_blocks=args.df_blocks)
    
    if args.lora_rank > 0:
        lora_ratio = 256 / (2 * args.lora_rank) if args.lora_rank > 0 else 0
        print(f"\n  LoRA rank: {args.lora_rank} -> rotation compression: {lora_ratio:.0f}x on R matrices")
        print("  Decoded fidelity includes the stored low-rank approximation.")

    print(f"\n  {'Group':<30} {'L':>4} {'local_R':>8} {'decoded':>8} {'ratio':>6} {'skip':>5}")
    print(f"  {'-'*65}")
    for wt, s in sorted(stats['groups'].items()):
        print(f"  {wt:<30} {s['L']:>4} {s['fid_rot']:>8.3f} {s['fid_quant']:>8.3f} {s['ratio']:>5.1f}x {s.get('skipped',0):>5}")

    overall_ratio = stats['total_orig_MB'] / stats['total_comp_MB'] if stats['total_comp_MB'] > 0 else 1.0
    mean_fid = np.mean([np.mean(f) for f in stats['fidelities'].values()]) if stats['fidelities'] else 0
    print(f"\n  OVERALL: {stats['total_orig_MB']:.0f}MB -> {stats['total_comp_MB']:.0f}MB ({overall_ratio:.1f}x)")
    print(f"  Mean decoded U fidelity: {mean_fid:.3f}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(compressed, out_path)
    out_size = os.path.getsize(out_path) / 1024**2
    print(f"\n  Saved: {out_path} ({out_size:.1f} MB)")

if __name__ == "__main__":
    main()
