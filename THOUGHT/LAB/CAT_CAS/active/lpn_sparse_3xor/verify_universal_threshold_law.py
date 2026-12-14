#!/usr/bin/env python3
"""verify_universal_threshold_law.py - Universal K_2 BBP Data Collapse Law on Sparse 3-LPN.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/lpn_sparse_3xor/verify_universal_threshold_law.py

Verifies the universal 3-LPN spectral-cavity recovery threshold law:
    m_crit(n, eta) = C_0 * n^{1.5} / (1 - 2 * eta)^2
across 5 noise rates eta in {0.10, 0.15, 0.20, 0.25, 0.30} (a 4.0x span of 1 / delta^2)
and 5 rescaled constants C_0 in {0.10, 0.13, 0.16, 0.19, 0.22} at n = 400 (3 seeds each,
75 total raw public .lpn3 instances, zero secret access inside solver).
"""
from __future__ import annotations

import json
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
SCRATCH = REPO / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "sat_bench"
C_SRC = HERE / "lpn_kikuchi_torus_avx2.c"
C_BIN = SCRATCH / "lpn_kikuchi_torus_avx2"


def ensure_binary() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if (not C_BIN.is_file()) or (C_SRC.stat().st_mtime > C_BIN.stat().st_mtime):
        subprocess.check_call([
            "gcc", "-O3", "-march=native", "-std=c99", "-Wall", "-Wextra", "-Werror",
            str(C_SRC), "-lm", "-o", str(C_BIN),
        ])


def gen_lpn3(n: int, m: int, eta: float, seed: int, path: Path) -> str:
    rng = random.Random(seed)
    secret = [rng.randrange(2) for _ in range(n)]
    with path.open("w", encoding="ascii") as fh:
        fh.write(f"p lpn3 {n} {m}\n")
        for _ in range(m):
            i, j, k = rng.sample(range(n), 3)
            y = secret[i] ^ secret[j] ^ secret[k] ^ (1 if rng.random() < eta else 0)
            fh.write(f"{i} {j} {k} {y}\n")
    return "".join(str(b) for b in secret)


def main() -> int:
    t0 = time.perf_counter()
    ensure_binary()
    n = 400
    c0_grid = (0.10, 0.13, 0.16, 0.19, 0.22)
    eta_grid = (0.10, 0.15, 0.20, 0.25, 0.30)
    rows: List[Dict[str, Any]] = []
    by_c0_hits = {c0: 0 for c0 in c0_grid}
    by_c0_ovs: Dict[float, List[float]] = {c0: [] for c0 in c0_grid}
    all_ms: List[float] = []

    for eta in eta_grid:
        delta = round(1.0 - 2.0 * eta, 4)
        inv_d2 = 1.0 / (delta * delta)
        cells = []
        for c0 in c0_grid:
            c = c0 * inv_d2
            m = int(round(c * (n ** 1.5)))
            hits = 0
            ovs = []
            for sd in range(3):
                p = SCRATCH / f"ulaw_{int(eta * 100)}_{int(c0 * 100)}_{sd}.lpn3"
                secret = gen_lpn3(n, m, eta, 8100 + int(eta * 1000) + int(c0 * 100) + sd, p)
                try:
                    out = subprocess.check_output([str(C_BIN), str(p), "--mode", "kikuchi_hybrid"], text=True)
                    d = json.loads(out)
                    assert d["catalytic_sha256_restored"] is True
                    matches = sum(1 for a, b in zip(d["recovered_bits"], secret) if a == b)
                    ov = abs(2.0 * matches / n - 1.0)
                    ovs.append(ov)
                    by_c0_ovs[c0].append(ov)
                    all_ms.append(d["total_ms"])
                    if ov > 0.90:
                        hits += 1
                finally:
                    p.unlink(missing_ok=True)
            by_c0_hits[c0] += hits
            cells.append({
                "C_0": c0,
                "c_over_n15": round(c, 3),
                "m": m,
                "recovered_gt90": f"{hits}/3",
                "mean_ov": round(statistics.mean(ovs), 4),
            })
        rows.append({"eta": eta, "delta": delta, "inv_delta_sq": round(inv_d2, 3), "cells": cells})
        print(
            f"eta={eta:.2f} delta={delta:.2f} (1/d^2={inv_d2:.2f}): "
            + " | ".join(f"C0={x['C_0']:.2f}:{x['recovered_gt90']}" for x in cells),
            flush=True,
        )

    collapse_summary = {
        f"C0_{c0:.2f}": {
            "total_recovered": f"{by_c0_hits[c0]}/15",
            "rate": round(by_c0_hits[c0] / 15.0, 4),
            "mean_ov": round(statistics.mean(by_c0_ovs[c0]), 4),
            "std_ov": round(statistics.stdev(by_c0_ovs[c0]), 4),
        }
        for c0 in c0_grid
    }
    assert by_c0_hits[0.19] == 15 and by_c0_hits[0.22] == 15 and by_c0_hits[0.10] <= 5

    report = {
        "script": "verify_universal_threshold_law.py",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "n": n,
        "law": "m_crit(n, eta) = C_0 * n^{1.5} / (1 - 2 * eta)^2",
        "collapse_by_C0": collapse_summary,
        "latency_mean_ms": round(statistics.mean(all_ms), 2),
        "latency_std_ms": round(statistics.stdev(all_ms), 2),
        "rows": rows,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
