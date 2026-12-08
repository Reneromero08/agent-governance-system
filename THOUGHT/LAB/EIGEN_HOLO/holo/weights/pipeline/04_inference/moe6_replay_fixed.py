"""MOE-6: fixed replay validation per Sol - (ne1, ne0) layout, layer-keyed.

Fixes (Sol's directive):
1. Universal dump decode: a = flat.reshape(ne3, ne2, ne1, ne0); for 2D
   use (ne1, ne0) - GGML ne0 is the CONTIGUOUS dimension.
2. Key inputs by layer: rec[layer]["x"] (no cross-layer overwrite).
3. Token columns explicit: address (eval_seq, layer, token_col).
4. GATE: raw-router max error < 1e-5 before the MLP replay.
5. Validate one routed 8-expert MLP vs the captured routed output.
"""
import argparse
import glob
import os
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline" / "04_inference"))
from moe1_geometry import load_fused  # noqa: E402


def load_dump(f):
    d = open(f, "rb").read()
    if len(d) < 20:
        raise ValueError("torn file")
    ne = struct.unpack("<4I", d[:16])
    dtype = struct.unpack("<I", d[16:20])[0]
    body = d[20:]
    # universal layout: flat data is (ne0 contiguous) -> logical (ne3, ne2, ne1, ne0)
    nd = 4
    while nd > 1 and ne[nd - 1] == 1:
        nd -= 1
    order = tuple(reversed(ne[:nd]))
    npdt = np.int32 if dtype == 26 else np.float32
    arr = np.frombuffer(body, dtype=npdt)
    try:
        arr = arr.reshape(order).copy()
    except ValueError:
        arr = arr.copy()  # padded/irregular tensor; callers slice explicitly
    return order, arr, dtype


def parse_dumps(dump_dir: str):
    files = sorted(glob.glob(os.path.join(dump_dir, "*.bin")))
    recs = {}
    for f in files:
        b = os.path.basename(f)
        if "(reshaped)" in b:
            continue
        seq = int(b[:4])
        rest = b[5:]
        try:
            shape, arr, dtype = load_dump(f)
        except ValueError:
            continue
        if rest.startswith("ffn_moe_input_copy-"):
            layer = int(rest.split("-")[1].split(".")[0])
            # 2D: (ne1=nt, ne0=2048) -> transpose to (2048, nt)
            recs.setdefault(seq, {}).setdefault("x", {})[layer] = arr.T
        elif rest.startswith("ffn_moe_logits-"):
            layer = int(rest.split("-")[1].split(".")[0])
            recs.setdefault(seq, {}).setdefault("logits", {})[layer] = arr.T  # (90, nt)
        elif rest.startswith("ffn_moe_topk-"):
            layer = int(rest.split("-")[1].split(".")[0])
            nt = shape[-1] if len(shape) >= 2 else 1
            vals = arr.ravel()[: 8 * nt].reshape(8, nt)
            recs.setdefault(seq, {}).setdefault("topk", {})[layer] = vals  # (8, nt)
        elif rest.startswith("ffn_moe_weights_final-"):
            layer = int(rest.split("-")[1].split(".")[0])
            # 3D (ne2=nt, ne1=8, ne0=1) -> (8, nt)
            recs.setdefault(seq, {}).setdefault("w", {})[layer] = arr.reshape(shape[0], shape[1]).T
        elif rest.startswith("ffn_moe_out-"):
            layer = int(rest.split("-")[1].split(".")[0])
            recs.setdefault(seq, {}).setdefault("out", {})[layer] = arr.T  # (2048, nt)
        elif rest.startswith("mw_") and "gate_inp" in rest and "shexp" not in rest:
            layer = int(rest.split("blk.")[1].split(".")[0])
            recs.setdefault(seq, {}).setdefault("W", {})[layer] = arr  # already (90, 2048)
    return recs


def silu(z):
    return z / (1.0 + np.exp(-z))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dump-dir", default="/tmp/opencode/moe_dump")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 5, 19])
    args = ap.parse_args()

    from gguf import GGUFReader
    reader = GGUFReader(args.gguf)
    recs = parse_dumps(args.dump_dir)
    print(f"parsed {len(recs)} eval seqs; layers per seq: "
          f"{ {s: sorted(recs[s]['logits'].keys()) for s in sorted(recs)} }")

    print("=" * 92)
    gate_all = {L: load_fused(reader, f"blk.{L}.ffn_gate_exps.weight")
                for L in args.layers}
    up_all = {L: load_fused(reader, f"blk.{L}.ffn_up_exps.weight") for L in args.layers}
    down_all = {L: load_fused(reader, f"blk.{L}.ffn_down_exps.weight") for L in args.layers}
    router_ok = True
    for seq in sorted(recs):
        for L in args.layers:
            if L not in recs[seq].get("logits", {}):
                continue
            x = recs[seq]["x"][L]
            W = recs[seq]["W"][L]
            logits = recs[seq]["logits"][L]
            calc = W @ x
            err = np.abs(logits - calc).max()
            ok = err < 1e-5
            router_ok &= ok
            print(f"seq {seq} L{L}: router max err = {err:.2e} {'OK' if ok else 'FAIL'}")
            if not ok:
                print(f"  logits[0,:2]={logits[:2].ravel()[:4]} calc={calc[:2].ravel()[:4]}")
    if not router_ok:
        print("ROUTER GATE FAILED - aborting MLP replay")
        return
    print("-" * 92)
    # 8-expert MLP replay validation (token 0 of the first full seq)
    seq = next(s for s in sorted(recs) if "out" in recs[s] and 0 in recs[s]["out"])
    for L in args.layers:
        if L not in recs[seq].get("out", {}):
            continue
        x = recs[seq]["x"][L][:, 0]
        topk = recs[seq]["topk"][L][:, 0].astype(int)
        w = recs[seq]["w"][L][:, 0]
        out = recs[seq]["out"][L][:, 0]
        Y = np.zeros(2048, np.float32)
        for i in range(8):
            e = int(topk[i])
            g = silu(gate_all[L][e] @ x)
            Y += w[i] * (down_all[L][e] @ (g * (up_all[L][e] @ x)))
        c = float(np.dot(Y, out) / (np.linalg.norm(Y) * np.linalg.norm(out) + 1e-30))
        rel = float(np.linalg.norm(Y - out) / (np.linalg.norm(out) + 1e-30))
        print(f"seq {seq} L{L}: routed-MLP replay cos={c:.6f} rel={rel:.2e} "
              f"({'PASS' if c > 0.999 and rel < 1e-2 else 'FAIL'})")


if __name__ == "__main__":
    main()
