"""MOE-5: dump parser + one-token replay validation (Sol's gate).

1. Parse the llama.cpp MOE dumps into per-(seq, layer) records:
   input x (2048 x nt), topk ids (8 x nt), final weights (8 x nt),
   routed output (2048 x nt).
2. VALIDATION: replay one captured token's 8 expert MLPs from the
   dequantized GGUF weights and compare against the dumped routed
   output. Close agreement (rel err < 1e-3) gates the k-curve.
   Also test whether the shared expert is inside the dumped output.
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
    dims = struct.unpack("<4I", d[:16])
    dtype = struct.unpack("<I", d[16:20])[0]
    body = d[20:]
    return dims, dtype, body


def parse_dumps(dump_dir: str):
    """Parse dumps; merge compute/copy phases: llama.cpp graph-reuse emits
    per token an odd seq (input/topk/weights computed) and an even seq
    (out copied). Token k = seq pair (2k+1, 2k+2); prefer odd for
    input/topk/weights, even for out."""
    files = sorted(glob.glob(os.path.join(dump_dir, "*.bin")))
    raw = {}
    for f in files:
        b = os.path.basename(f)
        seq = int(b[:4])
        rest = b[5:]
        is_r = "(reshaped)" in b
        key = rest.split(".")[0]
        dims, dtype, body = load_dump(f)
        raw.setdefault(seq, {})[key + ("_r" if is_r else "")] = (dims, body)
    # group into tokens by phase pattern
    tokens = {}
    seqs = sorted(raw)
    for s in seqs:
        tok = (s - 1) // 2
        rec = tokens.setdefault(tok, {})
        for key, (dims, body) in raw[s].items():
            if key.startswith("ffn_moe_input"):
                nt = dims[1]
                x = np.frombuffer(body, dtype=np.float32).reshape(dims[0], nt).copy()
                rec["x"] = x
            elif key.startswith("ffn_moe_topk"):
                nt = dims[1]
                v = np.frombuffer(body, dtype=np.int32)
                layer = int(key.split("-")[1])
                rec.setdefault(layer, {})["topk"] = v[: 8 * nt].reshape(8, nt).copy()
            elif key.startswith("ffn_moe_weights_final"):
                nt = dims[2]
                v = np.frombuffer(body, dtype=np.float32)
                layer = int(key.split("-")[1])
                rec.setdefault(layer, {})["w"] = v[: 8 * nt].reshape(8, nt).copy()
            elif key.startswith("ffn_moe_out"):
                nt = dims[1]
                layer = int(key.split("-")[1])
                rec.setdefault(layer, {})["out"] = (
                    np.frombuffer(body, dtype=np.float32).reshape(dims[0], nt).copy())
    return tokens


def silu(z):
    return z / (1.0 + np.exp(-z))


def expert_mlp(x, gate, up, down, dtype=np.float32):
    g = silu(gate @ x)
    u = up @ x
    return down @ (g * u)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dump-dir", default="/tmp/opencode/moe_dump")
    ap.add_argument("--seq", type=int, default=2)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 1, 5, 19, 39])
    args = ap.parse_args()

    from gguf import GGUFReader
    reader = GGUFReader(args.gguf)
    records = parse_dumps(args.dump_dir)
    print(f"parsed {len(records)} tokens; token {args.seq} layers: "
          f"{sorted(str(k) for k in records.get(args.seq, {}).keys()) if args.seq in records else chr(78)+chr(47)+chr(65)}")
    if args.seq not in records:
        print("token not found; available:", sorted(records.keys()))
        return

    print("=" * 90)
    x = records[args.seq].get("x")
    if x is None:
        print("no input dump for token"); return
    for L in args.layers:
        rec = records[args.seq].get(L)
        if rec is None:
            print(f"L{L}: no dump"); continue
        topk, w, out = rec["topk"], rec["w"], rec["out"]
        gate = load_fused(reader, f"blk.{L}.ffn_gate_exps.weight")
        up = load_fused(reader, f"blk.{L}.ffn_up_exps.weight")
        down = load_fused(reader, f"blk.{L}.ffn_down_exps.weight")
        shexp = load_fused(reader, f"blk.{L}.ffn_gate_shexp.weight")  # gate (512,2048)
        su = load_fused(reader, f"blk.{L}.ffn_up_shexp.weight")
        sd = load_fused(reader, f"blk.{L}.ffn_down_shexp.weight")
        print(f"L{L}: nt={x.shape[1]}")
        for t in range(min(2, x.shape[1])):
            xs = x[:, t]
            Y = np.zeros(2048, dtype=np.float32)
            for i in range(8):
                e = int(topk[i, t])
                Y += w[i, t] * expert_mlp(xs, gate[e], up[e], down[e])
            # shared expert
            Ys = Y + expert_mlp(xs, shexp, su, sd)
            ref = out[:, t]
            cos_r = float(np.dot(Y, ref) / (np.linalg.norm(Y) * np.linalg.norm(ref) + 1e-30))
            rel_r = float(np.linalg.norm(Y - ref) / (np.linalg.norm(ref) + 1e-30))
            cos_s = float(np.dot(Ys, ref) / (np.linalg.norm(Ys) * np.linalg.norm(ref) + 1e-30))
            rel_s = float(np.linalg.norm(Ys - ref) / (np.linalg.norm(ref) + 1e-30))
            print(f"  t{t}: routed-only cos={cos_r:.6f} rel={rel_r:.2e} | "
                  f"+shared cos={cos_s:.6f} rel={rel_s:.2e}")


if __name__ == "__main__":
    main()
