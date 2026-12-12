"""Wormhole .holo Loader — reconstructs U from rotations + SVh from catalytic."""
import re
import torch, math, os
from collections import defaultdict
if __package__:
    from . import _paths
else:
    import _paths


def _decode_groups(worm):
    """Decode the explicit layer IDs shared by the v2 and modular decoders."""
    pattern = re.compile(r'(.+)\.L(\d+)\.(.+)')
    groups = defaultdict(lambda: dict(first_U=None, first_l=-1, rots={}, res={}))
    for key, value in worm.items():
        match = pattern.fullmatch(key)
        if not match:
            continue
        wt, layer, field = match.groups()
        layer = int(layer)
        group = groups[wt]
        if field == "U":
            group["first_U"] = value
            group["first_l"] = layer
        elif field == "R":
            group["rots"][layer] = value
        elif field == "skip":
            group.setdefault("skips", set()).add(layer)
        elif field in ("res_idx", "res_max"):
            group["res"].setdefault(layer, {})[field[4:]] = value

    all_layers = {}
    rec_u = {}
    shared_svh = {}
    for wt, group in groups.items():
        skips = group.get("skips", set())
        first = group["first_l"]
        if skips and (first < 0 or min(skips) <= first or skips.intersection(group["rots"])):
            raise ValueError(f"{wt}: invalid skipped layer or missing anchor")
        if group["first_U"] is None:
            continue
        anchor = group["first_U"].float()
        previous = anchor
        rec_u[wt, first] = anchor
        all_layers[wt] = {first} | group["rots"].keys() | skips
        for layer in sorted(group["rots"].keys() | skips):
            if layer in skips:
                # The compressor omits a near-identity rotation. Keep that layer,
                # using the previous reconstruction even across consecutive skips.
                rec_u[wt, layer] = previous
                continue
            recon = anchor @ group["rots"][layer].float()
            residual = group["res"].get(layer, {})
            if residual.get("idx") is not None:
                scale = residual.get("max", torch.tensor(1e-6)).item()
                levels = torch.tensor([-1.0, -0.333, 0.333, 1.0]) * max(abs(scale), 1e-6)
                recon = recon + levels[residual["idx"].long()]
            rec_u[wt, layer] = previous = recon
        key = f"{wt}.SVh"
        if key in worm:
            shared_svh[wt] = worm[key]
    return groups, all_layers, rec_u, shared_svh


def load_wormhole_holo(wormhole_path, catalytic_path=None):
    """Load wormhole-compressed .holo, supplementing SVh from catalytic if needed."""
    wh = torch.load(wormhole_path, weights_only=False, map_location='cpu')
    
    if catalytic_path and os.path.exists(catalytic_path):
        cat = torch.load(catalytic_path, weights_only=False, map_location='cpu')
        print(f"  Loaded catalytic supplement: {len(cat)} keys")
    else:
        cat = {}
    
    # Parse wormhole keys
    u_groups = defaultdict(dict)  # {wt: {layer: U or (R, res)}}
    svh_keys = {}  # {wt: SVh_tensor} — shared SVh per weight type
    
    for key, val in wh.items():
        parts = key.split('.')
        if key.endswith('.U'):
            # First layer U
            wt = '.'.join(parts[:-2])  # e.g., mlp.down_proj.weight
            layer = int(parts[-2][1:])  # L0 -> 0
            u_groups[wt][layer] = ('U', val.float())
        elif key.endswith('.R'):
            wt = '.'.join(parts[:-2])
            layer = int(parts[-2][1:])
            res_idx_key = key.replace('.R', '.res_idx')
            res_max_key = key.replace('.R', '.res_max')
            res_idx = wh.get(res_idx_key)
            res_max = wh.get(res_max_key)
            u_groups[wt][layer] = ('R', val.float(), res_idx, res_max)
    
    # Collect SVh from catalytic
    for key, val in cat.items():
        if key.endswith('.SVh'):
            # Match weight type
            for wt in u_groups:
                if key.startswith(wt):
                    # Store first SVh found
                    if wt not in svh_keys:
                        svh_keys[wt] = val.float()
                    break
    
    # Reconstruct full .holo dict
    reconstructed = {}
    stats = []
    
    for wt, layers in sorted(u_groups.items()):
        sorted_l = sorted(layers.keys())
        prev_U = None
        
        for l in sorted_l:
            data = layers[l]
            if data[0] == 'U':
                U = data[1]
                prev_U = U
            else:
                # Reconstruct: U_curr = U_prev @ R + residual
                R = data[1]
                res_idx = data[2]
                res_max = data[3]
                U_rot = prev_U @ R
                
                if res_idx is not None and res_max is not None:
                    # Dequantize 2-bit residual
                    levels = torch.tensor([-1.0, -0.333, 0.333, 1.0]) * max(res_max.item(), 1e-6)
                    residual_quant = levels[res_idx.long()]
                    U = U_rot + residual_quant
                else:
                    U = U_rot
                
                prev_U = U  # use RECONSTRUCTED U for next rotation
            
            # Full key reconstruction
            # Wormhole format: mlp.down_proj.weight.L0.U
            # Original format: model.language_model.layers.0.mlp.down_proj.weight.U
            # We need to map wormhole names to original .holo names
            
            # For loading into HoloLinear patcher, we need the original key format
            # The catalytic SVh has keys like: model.language_model.layers.0.mlp.down_proj.weight.SVh
            # We need to match U to SVh
            
            # Store with a key that patch_model_with_holo can find
            # The patcher looks for name + ".weight.U" in the dict
            # We need the weight type + layer number in the ORIGINAL format
            
            # For now, store all U matrices. The SVh comes from catalytic.
            orig_key = f"{wt}.U.L{l}"  # temp key
            reconstructed[orig_key] = U.half()
            
        stats.append(f"{wt}: {len(sorted_l)} layers, U shapes: {list(layers.values())[0][1].shape if 'U' in [x[0] for x in layers.values()] else 'rotations'}")
    
    # Copy SVh from catalytic
    for wt, svh in svh_keys.items():
        reconstructed[f"{wt}.SVh"] = svh.half()
    
    print(f"  Reconstructed: {len(reconstructed)} entries")
    for s in stats[:10]: print(f"    {s}")
    
    return reconstructed, svh_keys

def main():
    wormhole = str(_paths.WORMHOLE_27B)
    catalytic = str(_paths.CATALYTIC_27B)
    rec, svh = load_wormhole_holo(wormhole, catalytic)


if __name__ == "__main__":
    main()
