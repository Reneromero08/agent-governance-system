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
from collections import defaultdict
from importlib import import_module
import os
from pathlib import Path
import sys

import numpy as np
import torch

_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.low_rank import balanced_factors
    _paths = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._paths")
    _layers = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole._wormhole_loader")
finally:
    sys.path.remove(_lab)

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


def _quality(target, decoded):
    """Require both direction and magnitude. A tiny parallel vector can have cosine 1."""
    if not torch.isfinite(decoded).all():
        return -1.0
    a, b = target.norm().item(), decoded.norm().item()
    if a == 0 or b == 0:
        return float(a == b)
    cosine = torch.dot(target.flatten(), decoded.flatten()).item() / (a * b)
    return min(cosine, min(a, b) / max(a, b))


def _encode_group(wt, tensors, compressed, stats, rotation_threshold=0.5, quant_bits=2,
                  skip_threshold=0.01, lora_rank=0, d_f_blocks=0, projections=None):
    """Choose each record using the state a reader actually has at that layer."""
    if not 0 <= rotation_threshold <= 1 or lora_rank < 0 or d_f_blocks < 0 or quant_bits != 2:
        raise ValueError("Expected a threshold in [0, 1], nonnegative rank/block size and 2-bit residuals")
    if not tensors:
        raise ValueError(f"Empty group {wt}")
    m, k = tensors[min(tensors)].shape
    rank = min(lora_rank, k)
    # The reader shares the first stored SVh across the group. Even a
    # nonzero U can land in its null space after truncation.
    projections = projections or {}
    shared = next(iter(projections.values()), None)
    scores = []
    anchors = skipped = residuals = comp_bits = 0
    anchor_pos = 0
    prev = None
    for pos, (layer, source) in enumerate(sorted(tensors.items())):
        curr = source.float()
        prefix = f"{wt}.L{layer}"
        if curr.shape != (m, k) or not torch.isfinite(curr).all():
            raise ValueError(f"Invalid source at {prefix}")

        def quality(candidate):
            score = _quality(curr, candidate)
            if shared is not None and score > 0:
                metric = _layers.projection_error(
                    curr, projections.get(layer, shared), candidate, shared)
                if metric["target_sq"] and metric["actual_sq"] <= 1e-12 * metric["target_sq"]:
                    return 0.0
            return score

        anchor = prev is None or (d_f_blocks > 0 and pos - anchor_pos >= d_f_blocks)
        if not anchor:
            rotation = prev.T @ curr
            if skip_threshold and (rotation - torch.eye(k, device=curr.device)).norm() < skip_threshold:
                if quality(prev) > rotation_threshold:
                    compressed[prefix + ".skip"] = torch.tensor(1)
                    skipped += 1
                    comp_bits += 64
                    continue
            if rank:
                a, b = balanced_factors(rotation, rank, dtype=torch.float16)
                record = {"R_A": a, "R_B": b}
                stored = a.float() @ b.float()
            else:
                record = {"R": rotation.half()}
                stored = record["R"].float()
            decoded = prev @ stored
            score = quality(decoded)
            scores.append(score)
            if score <= rotation_threshold and score < 1.0:
                # A residual must correct the rounded, truncated chain. Check the
                # actual two-bit reconstruction before accepting it as the next state.
                anchor = bool(d_f_blocks) or not torch.isfinite(decoded).all()
                if not anchor:
                    idx, scale = _layers.quantize_residual(curr - decoded)
                    corrected = decoded + _layers._residual({"idx": idx, "max": scale}, decoded)
                    if (quality(corrected) >= max(rotation_threshold, 1e-12)
                            and (curr - corrected).norm() < (curr - decoded).norm()):
                        record.update(res_idx=idx, res_max=scale)
                        decoded = corrected
                        residuals += 1
                    else:
                        anchor = True
        if anchor:
            record = {"U": curr.half()}
            decoded = record["U"].float()
            if quality(decoded) <= 0:
                raise ValueError(f"Unrepresentable anchor at {prefix}")
            anchors += 1
            anchor_pos = pos
        for suffix, value in record.items():
            compressed[f"{prefix}.{suffix}"] = value
            comp_bits += value.numel() * value.element_size() * 8
        prev = decoded

    orig_bits = len(tensors) * m * k * 16
    stats["groups"][wt] = {
        "L": len(tensors), "m": m, "k": k, "ratio": orig_bits / comp_bits,
        "fid_rot": float(np.mean(scores)) if scores else 1.0,
        "orig_MB": orig_bits / 8 / 1024**2, "comp_MB": comp_bits / 8 / 1024**2,
        "skipped": skipped, "anchors": anchors, "blocks": anchors, "residuals": residuals,
    }
    stats["total_orig_MB"] += orig_bits / 8 / 1024**2
    stats["total_comp_MB"] += comp_bits / 8 / 1024**2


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

    projections = defaultdict(dict)
    for key, val in holo_dict.items():
        if key.endswith(".SVh") and (pair := _group_key(key, modules)):
            wt, layer = pair
            if layer in u_groups.get(wt, {}):
                projections[wt][layer] = val
    for wt, tensors in sorted(u_groups.items()):
        _encode_group(wt, tensors, compressed, stats, rotation_threshold, quant_bits,
                      skip_threshold, lora_rank, d_f_blocks, projections[wt])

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
    ap.add_argument("--df-blocks", type=int, default=0, help="D_f block compression: max anchor-to-anchor distance (0=no periodic reset)")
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
    holo = torch.load(args.input, weights_only=True, map_location="cpu")

    print(f"Compressing...")
    compressed, stats = compress_holo_modular(holo, modules, lora_rank=args.lora_rank, d_f_blocks=args.df_blocks)
    
    if args.lora_rank > 0:
        print(f"\n  Requested rotation rank: {args.lora_rank}")
        print("  Decoded fidelity includes the stored low-rank approximation.")

    print(f"\n  {'Group':<30} {'L':>4} {'stored_R':>8} {'decoded':>8} {'ratio':>6} {'skip':>5}")
    print(f"  {'-'*65}")
    for wt, s in sorted(stats['groups'].items()):
        print(f"  {wt:<30} {s['L']:>4} {s['fid_rot']:>8.3f} {s['fid_quant']:>8.3f} {s['ratio']:>5.1f}x {s.get('skipped',0):>5}")

    overall_ratio = stats['total_orig_MB'] / stats['total_comp_MB'] if stats['total_comp_MB'] > 0 else 1.0
    mean_fid = np.mean([np.mean(f) for f in stats['fidelities'].values()]) if stats['fidelities'] else 0
    print(f"\n  OVERALL: {stats['total_orig_MB']:.0f}MB -> {stats['total_comp_MB']:.0f}MB ({overall_ratio:.1f}x)")
    print(f"  Mean decoded U fidelity: {mean_fid:.3f}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "xb") as stream:
        torch.save(compressed, stream)
    out_size = os.path.getsize(out_path) / 1024**2
    print(f"\n  Saved: {out_path} ({out_size:.1f} MB)")

if __name__ == "__main__":
    main()
