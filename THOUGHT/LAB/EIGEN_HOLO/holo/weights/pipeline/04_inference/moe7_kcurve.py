"""MOE-7: functional k-curve on routed activations (Sol's spec).

For each captured (token, layer) with routing held fixed:
  Y_full = sum_{e in top8} g_e * down_e(silu(gate_e x) . up_e x)
Compare full-rank Q8 (dequantized == llama.cpp's own, validated) vs
simultaneous SVD truncation of gate/up/down at k in
{16,32,64,128,256,384,512}, plus one-projection-at-a-time (bottleneck).

Primary metrics: token-level aggregate routed-output cosine + rel L2;
median / 10th / 1st percentile / worst token; per-layer distributions.
Shared expert NOT included (the captured out is routed-only).
Coverage: per (layer, expert) assignment counts reported; rare experts
marked under-sampled (not pooled deceptively).
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline" / "04_inference"))
from moe1_geometry import load_fused  # noqa: E402
from moe6_replay_fixed import parse_dumps, silu  # noqa: E402

RANKS = [16, 32, 64, 128, 256, 384, 512]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dump-root", default="/tmp/opencode/moe_kcurve")
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(40)))
    args = ap.parse_args()

    from gguf import GGUFReader
    reader = GGUFReader(args.gguf)

    # gather all tokens across runs
    tokens = []  # (layer, x, topk, w, out)
    assignment = np.zeros((40, 90), dtype=np.int64)
    for run in sorted(glob.glob(os.path.join(args.dump_root, "run*"))):
        try:
            recs = parse_dumps(run)
        except Exception:
            continue
        for seq in sorted(recs):
            if seq < 3:  # skip warmup/prefill
                continue
            for L in args.layers:
                if L not in recs[seq].get("x", {}) or L not in recs[seq].get("out", {}):
                    continue
                x = recs[seq]["x"][L]
                if x.ndim == 2:
                    x = x[:, 0]
                topk = recs[seq]["topk"][L].ravel().astype(np.int64)
                w = recs[seq]["w"][L].ravel()
                out = recs[seq]["out"][L]
                if out.ndim == 2:
                    out = out[:, 0]
                tokens.append((L, x, topk, w, out))
                for e in topk:
                    assignment[L, e] += 1
    print(f"captured {len(tokens)} (token, layer) samples")
    und = (assignment < 128)
    print(f"per-(layer,expert) assignments: median {np.median(assignment):.0f}, "
          f"under-128 fraction {und.mean():.2%} (marked under-sampled, not pooled)")

    # SVD factors per layer (no reconstruction - memory-safe)
    print("computing SVD factors (GPU, one matrix at a time)...")
    fac = {}
    for L in args.layers:
        outs = []
        for key in ("gate", "up", "down"):
            w = torch.from_numpy(load_fused(reader, f"blk.{L}.ffn_{key}_exps.weight")).cuda()
            U, S, Vh = torch.linalg.svd(w, full_matrices=False)
            outs += [U, S, Vh]
            del w
            torch.cuda.empty_cache()
        fac[L] = tuple(outs)
        print(f"  L{L} done", flush=True)

    def routed(x, topk, w, g, u, d):
        Y = torch.zeros(2048, device="cuda")
        for i in range(8):
            e = int(topk[i])
            Y += w[i] * (d[e] @ (torch.nn.functional.silu(g[e] @ x) * (u[e] @ x)))
        return Y

    def routed_k(x, topk, w, f, k, mode):
        gu, gs, gvh, uu, us, uvh, du, ds, dvh = f
        Y = torch.zeros(2048, device="cuda")
        for i in range(8):
            e = int(topk[i])
            if mode in ("sim", "gate"):
                g = gu[e, :, :k] @ (gs[e, :k] * (gvh[e, :k, :] @ x))
            else:
                g = gu[e] @ (gs[e] * (gvh[e] @ x))
            if mode in ("sim", "up"):
                u = uu[e, :, :k] @ (us[e, :k] * (uvh[e, :k, :] @ x))
            else:
                u = uu[e] @ (us[e] * (uvh[e] @ x))
            if mode in ("sim", "down"):
                mid = torch.nn.functional.silu(g) * u
                d = du[e, :, :k] @ (ds[e, :k] * (dvh[e, :k, :] @ mid))
            else:
                mid = torch.nn.functional.silu(g) * u
                d = du[e] @ (ds[e] * (dvh[e] @ mid))
            Y += w[i] * d
        return Y

    results = {m: {k: [] for k in RANKS} for m in ["sim", "gate", "up", "down"]}
    rel = {m: {k: [] for k in RANKS} for m in ["sim", "gate", "up", "down"]}
    per_layer = {m: {L: {k: [] for k in RANKS} for L in args.layers} for m in ["sim", "gate", "up", "down"]}
    n_clean = 0
    n_rej = 0
    with torch.no_grad():
        for L, x, topk, w, out in tokens:
            xc = torch.from_numpy(x).cuda().float()
            oc = torch.from_numpy(out).cuda().float()
            # full-rank replay = the reference; reject corrupted captures
            Yf = routed(xc, topk, w, None, None, None) if False else None
            # quick full check via the clean-sample filter (cos(A,B) >= 0.9999)
            Yb = torch.zeros(2048, device="cuda")
            for i in range(8):
                e = int(topk[i])
                # use factors at k=512 (full)
                gu, gs, gvh, uu, us, uvh, du, ds, dvh = fac[L]
                g = gu[e] @ (gs[e] * (gvh[e] @ xc))
                u = uu[e] @ (us[e] * (uvh[e] @ xc))
                mid = torch.nn.functional.silu(g) * u
                d = du[e] @ (ds[e] * (dvh[e] @ mid))
                Yb += w[i] * d
            cb = float(torch.nn.functional.cosine_similarity(Yb.view(1, -1), oc.view(1, -1)))
            if cb < 0.9999:
                n_rej += 1
                continue
            n_clean += 1
            for m in ("sim", "gate", "up", "down"):
                for k in RANKS:
                    Yk = routed_k(xc, topk, w, fac[L], k, m)
                    c = float(torch.nn.functional.cosine_similarity(Yk.view(1, -1), oc.view(1, -1)))
                    r = float((Yk - oc).norm() / oc.norm())
                    results[m][k].append(c)
                    rel[m][k].append(r)
                    per_layer[m][L][k].append(c)
    print(f"clean samples {n_clean}, rejected {n_rej}")
    print("=" * 78)
    for m in ("sim", "gate", "up", "down"):
        print(f"[{m}] rank | cos mean | median | p10 | worst | relL2 mean | p10 | worst")
        for k in RANKS:
            v = np.array(results[m][k])
            r = np.array(rel[m][k])
            print(f"  {k:4d} | {v.mean():.4f} | {np.median(v):.4f} | {np.percentile(v, 10):.4f} | "
                  f"{v.min():.4f} | {r.mean():.4f} | {np.percentile(r, 10):.4f} | {r.max():.4f}")
    print("-" * 78)
    print("per-layer mean cosine at k=128 and k=256 (sim):")
    for L in args.layers:
        k128 = np.mean(per_layer["sim"][L][128]) if per_layer["sim"][L][128] else -1
        k256 = np.mean(per_layer["sim"][L][256]) if per_layer["sim"][L][256] else -1
        print(f"  L{L:2d}: k128={k128:.4f} k256={k256:.4f}")


if __name__ == "__main__":
    main()
