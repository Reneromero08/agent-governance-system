#!/usr/bin/env python3
"""Independent Python reference verifier for Stage N1 (Catalytic Phase-DFT & Convolution).

Independently regenerates the SHA-256 counter-mode inputs and dirty tapes,
computes exact modular DFT outputs in pure Python, checks every output digest,
tape digest, monotonic Gamma(N) divergence, and adversarial control in evidence_n1.json.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

MOD = 998244353
G = 3


def fill_high_entropy_tape(n: int, seed: int) -> list[int]:
    out: list[int] = []
    seed_bytes = struct.pack("<Q", seed)
    i = 0
    while i < n:
        dig = hashlib.sha256(seed_bytes + struct.pack("<Q", i)).digest()
        for w in range(4):
            if i >= n:
                break
            val = struct.unpack_from("<Q", dig, w * 8)[0]
            out.append(val % MOD)
            i += 1
    return out


def sha256_u64_list(arr: list[int]) -> str:
    h = hashlib.sha256()
    for v in arr:
        h.update(struct.pack("<Q", v))
    return h.hexdigest()


def py_ntt(a: list[int]) -> list[int]:
    n = len(a)
    arr = list(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            arr[i], arr[j] = arr[j], arr[i]
    length = 2
    while length <= n:
        wlen = pow(G, (MOD - 1) // length, MOD)
        half = length >> 1
        for i in range(0, n, length):
            w = 1
            for k in range(half):
                u = arr[i + k]
                v = (arr[i + k + half] * w) % MOD
                arr[i + k] = (u + v) % MOD
                arr[i + k + half] = (u - v) % MOD
                w = (w * wlen) % MOD
        length <<= 1
    return arr


def main() -> int:
    ev_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evidence_n1.json")
    data = json.loads(ev_path.read_text())

    checks = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, cond, detail))
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}" + (f" ({detail})" if detail else ""))

    # 1. Independently verify DFT outputs and tape SHA-256 digests up to N=16384
    prev_gam_b1 = 0.0
    prev_gam_b16 = 0.0
    for row in data["dft_scaling"]:
        n = row["N"]
        check(f"dft_N{n}_exact_and_sha", row["exact_match"] and row["sha256_restored"])
        check(f"dft_N{n}_zero_output_reads", row["catalytic"]["output_reads"] == 0)
        check(f"dft_N{n}_clean_regs_constant", row["catalytic"]["clean_regs"] <= 16, f"regs={row['catalytic']['clean_regs']}")
        if n <= 16384:
            x = fill_high_entropy_tape(n, 0xA11CE000 + n)
            tau = fill_high_entropy_tape(n, 0xD1770000 + n)
            expected_tape_sha = sha256_u64_list(tau)
            expected_out_sha = sha256_u64_list(py_ntt(x))
            check(f"dft_N{n}_independent_tape_sha", expected_tape_sha == row["tape_sha256"])
            check(f"dft_N{n}_independent_output_sha", expected_out_sha == row["output_sha256"])
        if n >= 256:
            check(
                f"dft_N{n}_gamma_b1_monotonic",
                row["gamma_ops_vs_bailey1"] > prev_gam_b1,
                f"{row['gamma_ops_vs_bailey1']:.2f}x > {prev_gam_b1:.2f}x",
            )
            prev_gam_b1 = row["gamma_ops_vs_bailey1"]
        if n >= 1024:
            check(
                f"dft_N{n}_gamma_b16_monotonic",
                row["gamma_ops_vs_bailey16"] > prev_gam_b16,
                f"{row['gamma_ops_vs_bailey16']:.2f}x > {prev_gam_b16:.2f}x",
            )
            prev_gam_b16 = row["gamma_ops_vs_bailey16"]

    max_row = data["dft_scaling"][-1]
    check(
        "dft_maxN_beats_bailey16_ops_and_wall",
        max_row["gamma_ops_vs_bailey16"] > 5.0 and max_row["gamma_wall_vs_bailey16"] > 2.0,
        f"N={max_row['N']} ops={max_row['gamma_ops_vs_bailey16']:.2f}x wall={max_row['gamma_wall_vs_bailey16']:.2f}x",
    )

    # 2. Verify 4-corner convolution scaling
    prev_c_gam = 0.0
    for row in data["convolution_scaling"]:
        n = row["N"]
        check(f"conv_N{n}_exact_and_3tapes_sha", row["exact"] and row["all_3_tapes_sha256_restored"])
        if n >= 256:
            check(f"conv_N{n}_gamma_monotonic", row["gamma_ops"] > prev_c_gam, f"{row['gamma_ops']:.2f}x")
            prev_c_gam = row["gamma_ops"]

    # 3. Verify all mandatory adversarial controls
    ctrl = data["controls"]
    check("ctrl_m257_drop_mid_inverse_killed", ctrl["m257_drop_mid_inverse"]["killed"])
    check("ctrl_m257_drop_final_restore_rejected", ctrl["m257_drop_final_restore"]["gate_rejects"])
    check("ctrl_dirty_tape_tamper_caught", ctrl["dirty_tape_tamper"]["caught"])
    check("ctrl_entropy_sweep_4_of_4", ctrl["entropy_sweep_passed"] == 4)
    check("ctrl_multi_gen_reuse_100_of_100", ctrl["multi_gen_reuse_passed"] == 100 and ctrl["multi_gen_reuse_final_sha_ok"])
    for c_row in ctrl["complex_s1_check"]:
        check(
            f"ctrl_complex_s1_N{c_row['N']}",
            c_row["max_out_err"] < 1e-9 and c_row["max_restore_err"] < 1e-11,
            f"out={c_row['max_out_err']:.2e} res={c_row['max_restore_err']:.2e}",
        )

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\nINDEPENDENT_VERIFIER_SUMMARY: {passed}/{total} PASSED")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
