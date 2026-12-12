"""
Wormhole .holo Decoder -- Self-Contained (v2)
===============================================
Reconstructs full .holo from wormhole file alone.
Shared SVh replicated to exact layers, not ranges.
"""
import torch
if __package__:
    from . import _paths
    from ._wormhole_loader import _decode_groups
else:
    import _paths
    from _wormhole_loader import _decode_groups

CAT_PREFIX = "model.language_model.layers"

def decode_wormhole_holo(wormhole_path):
    worm = torch.load(wormhole_path, map_location='cpu', weights_only=True)

    groups, all_layers, rec_u, rec_svh = _decode_groups(worm)

    # Build output
    output = {}
    wt_to_layers = all_layers  # exact layer mapping

    for key, val in worm.items():
        if '.L' in key: continue

        if key.endswith('.SVh'):
            wt = key.replace('.SVh', '')
            if wt in wt_to_layers:
                # Shared SVh -- replicate only to exact layers
                for l in sorted(wt_to_layers[wt]):
                    cat_key = f"{CAT_PREFIX}.{l}.{wt}.SVh"
                    output[cat_key] = val
            else:
                # Non-compressed SVh (visual, lm_head etc.) -- keep as-is
                output[key] = val

        elif key.endswith('.U'):
            # Non-compressed U -- keep as-is
            output[key] = val

        else:
            # Everything else
            output[key] = val

    # Insert reconstructed U
    for (wt, l), u_val in rec_u.items():
        cat_key = f"{CAT_PREFIX}.{l}.{wt}.U"
        output[cat_key] = u_val.half()

    return output, groups, all_layers, rec_svh


def main():
    import sys, os
    worm_path = sys.argv[1] if len(sys.argv) > 1 else str(_paths.WORMHOLE_V2)
    out_path = sys.argv[2] if len(sys.argv) > 2 else str(_paths.HOLO_MODELS / "qwen_27b_decoded.holo")

    in_size = os.path.getsize(worm_path) / 1024**2
    print(f"Wormhole: {os.path.basename(worm_path)} ({in_size:.0f} MB)")

    output, groups, all_layers, rec_svh = decode_wormhole_holo(worm_path)

    n_u = sum(1 for k in output if k.endswith('.U'))
    n_svh = sum(1 for k in output if k.endswith('.SVh'))
    n_other = len(output) - n_u - n_svh
    print(f"  Groups: {len(groups)} (wormhole-compressed)")
    print(f"  Shared SVh: {len(rec_svh)} types -> {sum(len(v) for v in all_layers.values())} per-layer replicas")
    print(f"  Output: {n_u} U, {n_svh} SVh, {n_other} other = {len(output)} keys total")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(output, out_path)
    out_size = os.path.getsize(out_path) / 1024**2
    print(f"  Saved: {out_path} ({out_size:.0f} MB)")

    # Fidelity spot-check
    cat_path = str(_paths.CATALYTIC_27B)
    if os.path.exists(cat_path):
        cat = torch.load(cat_path, map_location='cpu', weights_only=True)
        coses = []
        for wt, layers in all_layers.items():
            for layer in layers:
                cat_key = f"{CAT_PREFIX}.{layer}.{wt}.U"
                if cat_key not in cat:
                    continue
                u_rec = output[cat_key].float()
                orig = cat[cat_key].float()
                cos = torch.nn.functional.cosine_similarity(
                    u_rec.flatten().unsqueeze(0), orig.flatten().unsqueeze(0)
                ).item()
                coses.append(cos)
        if coses:
            import numpy as np
            print(f"  Fidelity vs catalytic: mean={np.mean(coses):.4f} min={np.min(coses):.4f} (N={len(coses)})")


if __name__ == "__main__":
    main()
