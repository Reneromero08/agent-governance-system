#!/usr/bin/env python
"""Q51 non-gating anti-bias diagnostic: C1 I_2/J_2/sz/sx across RoPE vs shifted pairings.

Strict 7-bit ASCII. Single-thread BLAS deterministic check on frozen Qwen2.5-1.5B.
"""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


MODEL_PATH = Path("LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/model.safetensors")
OUT_PATH = Path(
    "THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/diag_c1_pairings.json"
)


def pair_stats(M, idx_a, idx_b):
    b11 = M[idx_a, idx_a]
    b12 = M[idx_a, idx_b]
    b21 = M[idx_b, idx_a]
    b22 = M[idx_b, idx_b]
    et = float(np.sum(b11 * b11 + b12 * b12 + b21 * b21 + b22 * b22))
    fi2 = float(0.5 * np.sum((b11 + b22) ** 2) / et)
    fj2 = float(0.5 * np.sum((b21 - b12) ** 2) / et)
    fsz = float(0.5 * np.sum((b11 - b22) ** 2) / et)
    fsx = float(0.5 * np.sum((b12 + b21) ** 2) / et)
    return (fi2 + fj2, fi2, fj2, fsz, fsx)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pairings = {
        "half_split_i_i64": (np.arange(64), np.arange(64, 128)),
        "consecutive_2k_2k1": (np.arange(0, 128, 2), np.arange(1, 128, 2)),
        "shifted_i_ip1_64": (np.arange(64), (np.arange(64) + 1) % 64 + 64),
    }
    acc = {k: [] for k in pairings}
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        for layer in range(28):
            Wq = sf.get_tensor(f"model.layers.{layer}.self_attn.q_proj.weight").to(torch.float64).numpy()
            Wk = sf.get_tensor(f"model.layers.{layer}.self_attn.k_proj.weight").to(torch.float64).numpy()
            for h in range(12):
                g = h // 6
                M = Wq[h * 128:(h + 1) * 128] @ Wk[g * 128:(g + 1) * 128].T
                for name, (a, b) in pairings.items():
                    acc[name].append(pair_stats(M, a, b))

    summary = {}
    for name, rows in acc.items():
        arr = np.asarray(rows, dtype=np.float64)
        m = np.mean(arr, axis=0)
        summary[name] = {
            "f_C": float(m[0]),
            "f_I2": float(m[1]),
            "f_J2": float(m[2]),
            "f_sz": float(m[3]),
            "f_sx": float(m[4]),
        }
        print(
            f"{name:20s}: f_C={m[0]:.6f} f_I2={m[1]:.6f} f_J2={m[2]:.6f} "
            f"f_sz={m[3]:.6f} f_sx={m[4]:.6f}"
        )

    payload = {
        "question": "Q51",
        "prediction": "P-013",
        "n_heads": 336,
        "pairings": summary,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")
    print(f"OUT_PATH={OUT_PATH}")


if __name__ == "__main__":
    main()
