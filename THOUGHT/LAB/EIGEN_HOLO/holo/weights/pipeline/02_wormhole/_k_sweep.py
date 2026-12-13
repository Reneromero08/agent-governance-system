"""Estimate raw int8 expert reconstruction, storage and endpoint subspace overlap.

The power of mean cosine is a screening heuristic. No forward pass is run.
"""
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch

_lab = str(Path(__file__).resolve().parents[5])
sys.path.insert(0, _lab)
try:
    from EIGEN_HOLO.low_rank import truncated_svd
finally:
    sys.path.remove(_lab)

if __package__:
    from . import _paths
else:
    import _paths

MODEL_DIR = Path(os.environ.get("THOUGHT_DEEPSEEK_DIR") or
                 _paths.HOLO_MODELS / "deepseek-ai/DeepSeek-V4-Flash").expanduser()
K_VALUES = [128, 192, 256, 320, 384, 448, 512]
LAYERS = 43


def _index():
    with open(os.path.join(MODEL_DIR, "model.safetensors.index.json")) as f:
        return json.load(f)


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def __getattr__(name):
    """Keep legacy attributes available without probing hardware or files at import."""
    if name == "DEVICE":
        return _device()
    if name == "idx":
        return _index()
    raise AttributeError(name)


def load_expert(key, *, index=None):
    idx = _index() if index is None else index
    shard = idx["weight_map"][key]
    path = os.path.join(MODEL_DIR, shard)
    with open(path, 'rb') as f:
        hl = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(hl))
        if hdr[key]['dtype'] != 'I8':
            raise ValueError(f"Expected an int8 expert for {key}")
        s, e = hdr[key]['data_offsets']
        f.seek(8 + hl + s)
        data = f.read(e - s)
    shape = hdr[key]['shape']
    arr = np.frombuffer(data, dtype=np.int8).astype(np.float32).copy()
    return torch.from_numpy(arr).reshape(shape)


def _measure_ranks(index, device, ranks):
    """Reuse one decomposition per matrix, retaining only the two endpoint bases."""
    maximum = max(ranks)
    scores = {k: {} for k in ranks}
    for wt in ("w1", "w2", "w3"):
        key = f"layers.0.ffn.experts.0.{wt}.weight"
        weight = load_expert(key, index=index).float().to(device)
        print(f"  {wt}: {list(weight.shape)}")
        u, s, vh = truncated_svd(weight, maximum)
        if wt == "w1":
            anchor = u.cpu()
        for k in ranks:
            reconstructed = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k]
            scores[k][wt] = torch.nn.functional.cosine_similarity(
                weight.flatten(), reconstructed.flatten(), dim=0
            ).item()
            del reconstructed
        del u, s, vh, weight

    print("\nComparing expert 0 w1 subspaces at layers 0 and 42...")
    final_weight = load_expert("layers.42.ffn.experts.0.w1.weight", index=index)
    final = truncated_svd(final_weight.to(device), maximum)[0].cpu()
    overlaps = {}
    for k in ranks:
        start, end = anchor[:, :k], final[:, :k]
        projected = start @ (start.T @ end)
        overlaps[k] = torch.nn.functional.cosine_similarity(
            end.flatten(), projected.flatten(), dim=0
        ).item()
    return scores, overlaps


def main():
    print("Loading expert 0 weights...")
    scores, overlaps = _measure_ranks(_index(), _device(), K_VALUES)

    print(f"\n{'='*70}")
    print("K SWEEP RESULTS (stable is a cosine decay heuristic, no forward pass)")
    print(f"{'='*70}")
    print(f"{'K':>5} {'fid_w1':>8} {'fid_w2':>8} {'fid_w3':>8} {'mean_fid':>9} {'std_fid':>8} {'GB':>8} {'fid_chain':>10} {'stable':>8}")
    print(f"{'-'*78}")

    results = []
    for k in K_VALUES:
        fids = scores[k]
        mean_fid = np.mean(list(fids.values()))
        std_fid = np.std(list(fids.values()))

        # Storage estimate (INT8, deduplicated SVh)
        # U tensors: 33_792 * m * k bytes (INT8)
        # SVh shared: 12 * k * n bytes (INT8)
        n_experts = 33792
        avg_m = 2730  # ~2/3*2048 + 1/3*4096
        avg_n = 1707  # ~2/3*2048 + 1/3*1024
        u_gb = n_experts * avg_m * k / 1024**3
        svh_gb = 12 * k * avg_n / 1024**3
        total_gb = u_gb + svh_gb

        chain_fid = overlaps[k]

        # Stability estimate: if mean_fid^LAYERS > threshold
        stable = "YES" if mean_fid ** LAYERS > 1e-6 else "NO"

        results.append({
            'k': k, 'fids': fids, 'mean_fid': mean_fid, 'std_fid': std_fid,
            'gb': total_gb, 'chain_fid': chain_fid, 'stable': stable
        })

        print(f"{k:>5} {fids['w1']:>8.4f} {fids['w2']:>8.4f} {fids['w3']:>8.4f} "
              f"{mean_fid:>9.4f} {std_fid:>8.4f} {total_gb:>8.1f} {chain_fid:>10.4f} {stable:>8}")

    # Summary
    print(f"\n{'='*70}")
    print(f"SWEET SPOT ANALYSIS")
    print(f"{'='*70}")
    for r in results:
        decay = r['mean_fid'] ** LAYERS
        print(f"  K={r['k']:>3}: fid={r['mean_fid']:.4f}+/-{r['std_fid']:.4f}  "
              f"fid^{LAYERS}={decay:.2e}  "
              f"{r['gb']:.1f} GB  "
              f"chain={r['chain_fid']:.4f}  "
              f"{'STABLE' if r['stable'] == 'YES' else 'unstable'}")

    # Best K: first one where fid^43 > 1e-6
    targets = [r for r in results if r['mean_fid'] ** LAYERS > 1e-6]
    if targets:
        best = targets[0]
        print(f"\n  First rank above heuristic threshold: K={best['k']} ({best['gb']:.1f} GB, fid={best['mean_fid']:.4f})")
    else:
        print("\n  No tested rank passed the heuristic threshold.")


if __name__ == "__main__":
    main()
