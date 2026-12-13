#!/usr/bin/env python3
"""EH-09b: Live Phenom II X6 1090T Cross-Cache Silicon Probe (Exact Phase 5.8R Geometry).

FRAME: exploration
CARRIER: catalytic_tape

Runs the exact Phase 5.8R byte-by-byte forward+reverse catalytic XOR loop
(tape[i] ^= key[i] x2, volatile uint8_t, 64-bit FNV-1a bit-exact restoration)
on the ORIGINAL Phase 5.8R Phenom II X6 1090T silicon (root@100.94.228.48 via Tailscale),
pinned to isolated core 3 (isolcpus=2,3,4,5, nohz_full, idle=poll) with P0 frequency locked
via `wrmsr -p 3 0xC0010062 0`.

Sweeps 12 tape sizes (256 B .. 8 MB -> 512 B .. 16 MB working set = tape + key) crossing
ALL THREE Phenom II K10 cache cliffs:
  - L1D: 64 KB per core  (crossed at tape > 32 KB)
  - L2:  512 KB per core (crossed at tape > 256 KB)
  - L3:  6 MB shared     (crossed at tape > 3 MB -> 8 MB tape = 16 MB DRAM!)

Computes BOTH:
  1. Phase 5.8R's EXACT 15-feature z-scored window geometry (boundary_thickness_nn_mean,
     mean_radius, D_eff, spectral_entropy) via the exact algorithm from analyze_phase5_8.py!
  2. Per-sweep latency, cycles/byte, CV, and Hardware Cache-Tier Null vs Volume/Area/Log
     across BOTH the Phase 5.8R L1-only slice (256..4096 B) and full cross-tier (256 B..8 MB).

Emits evidence_eh09b_phenom.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402
from formalgen.cache_points import checked_payload  # noqa: E402

PHENOM_SSH = "root@100.94.228.48"

C_SOURCE = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <cpuid.h>

static inline uint64_t rdtsc_start(void) {
    unsigned int eax, ebx, ecx, edx;
    __cpuid(0, eax, ebx, ecx, edx);
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
}

static inline uint64_t rdtscp_end(void) {
    uint32_t lo, hi, aux;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    unsigned int eax, ebx, ecx, edx;
    __cpuid(0, eax, ebx, ecx, edx);
    return ((uint64_t)hi << 32) | lo;
}

static uint64_t fnv1a_64(const uint8_t *buf, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void run_size(size_t n_bytes, size_t n_windows, size_t win_size) {
    size_t n_trials = n_windows * win_size;
    uint8_t *tape = NULL, *key = NULL;
    if (posix_memalign((void **)&tape, 64, n_bytes) != 0 ||
        posix_memalign((void **)&key, 64, n_bytes) != 0) exit(2);

    uint64_t s = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n_bytes;
    for (size_t i = 0; i < n_bytes; i++) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        tape[i] = (uint8_t)((s * 2685821657736338717ULL) >> 56);
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        key[i] = (uint8_t)((s * 2685821657736338717ULL) >> 56);
    }
    uint64_t h_init = fnv1a_64(tape, n_bytes);

    /* Warmup */
    for (int w = 0; w < 3; w++) {
        volatile uint8_t *vt = tape;
        for (size_t i = 0; i < n_bytes; i++) vt[i] ^= key[i];
        for (size_t i = 0; i < n_bytes; i++) vt[i] ^= key[i];
    }

    uint64_t *cyc = (uint64_t *)malloc(n_trials * sizeof(uint64_t));
    if (!cyc) exit(3);

    uint64_t fails = 0;
    for (size_t t = 0; t < n_trials; t++) {
        volatile uint8_t *vt = tape;
        uint64_t t0 = rdtsc_start();
        for (size_t i = 0; i < n_bytes; i++) vt[i] ^= key[i];
        for (size_t i = 0; i < n_bytes; i++) vt[i] ^= key[i];
        uint64_t t1 = rdtscp_end();
        cyc[t] = t1 - t0;
        if (t == 0 || t + 1 == n_trials || ((t & 63u) == 0 && n_bytes <= 65536)) {
            if (fnv1a_64(tape, n_bytes) != h_init) fails++;
        }
    }
    if (fnv1a_64(tape, n_bytes) != h_init) fails++;

    printf("SIZE %zu %zu %zu %llu\n", n_bytes, n_windows, win_size, (unsigned long long)fails);
    for (size_t t = 0; t < n_trials; t++) {
        printf("%llu%c", (unsigned long long)cyc[t], (t + 1 == n_trials) ? '\n' : ',');
    }
    free(cyc);
    free(tape);
    free(key);
}

int main(void) {
    /* Pin to isolated measurement core 3 (exact Phase 5.8R core) */
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(3, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) exit(4);

    const size_t sizes[] = {
        256, 512, 1024, 2048, 4096,
        16384, 32768,
        65536, 262144,
        524288, 2097152, 8388608
    };
    /* 20 windows per size (exact Phase 5.8R multi-window geometry cloud) */
    const size_t win_sizes[] = {
        128, 128, 128, 128, 128,
        64, 64,
        32, 16,
        16, 12, 8
    };
    const size_t n = sizeof(sizes) / sizeof(sizes[0]);
    for (size_t i = 0; i < n; i++) {
        run_size(sizes[i], 20, win_sizes[i]);
    }
    return 0;
}
"""


def compute_phase58_geometry(values: List[float], window_size: int) -> Dict[str, float]:
    """Exact Phase 5.8R 15-feature z-scored window cloud geometry (from analyze_phase5_8.py)."""
    n = len(values)
    num_windows = max(1, n // window_size)
    feat_rows = []
    for w in range(num_windows):
        win = values[w * window_size : (w + 1) * window_size]
        if len(win) < 4:
            continue
        m = len(win)
        sw = sorted(win)
        mean_v = sum(win) / m
        var_v = sum((x - mean_v) ** 2 for x in win) / m
        std_v = math.sqrt(var_v)
        skew = (sum((x - mean_v) ** 3 for x in win) / m) / (std_v ** 3) if std_v > 0 else 0.0
        kurt = ((sum((x - mean_v) ** 4 for x in win) / m) / (var_v ** 2) - 3.0) if var_v > 0 else 0.0

        def pct(p: float) -> float:
            k = (m - 1) * p / 100.0
            f, c = int(math.floor(k)), int(math.ceil(k))
            return sw[f] if f == c else sw[f] * (c - k) + sw[c] * (k - f)

        p50, p90, p95, p99 = pct(50), pct(90), pct(95), pct(99)
        q1, q3 = pct(25), pct(75)
        iqr = q3 - q1
        mad = sorted(abs(x - p50) for x in win)[m // 2]
        out_frac = sum(1 for x in win if x < q1 - 3 * iqr or x > q3 + 3 * iqr) / m
        # lag-1 autocorr
        m1 = sum(win[:-1]) / (m - 1)
        m2 = sum(win[1:]) / (m - 1)
        num = sum((win[i] - m1) * (win[i + 1] - m2) for i in range(m - 1))
        den = math.sqrt(sum((x - m1) ** 2 for x in win[:-1]) * sum((x - m2) ** 2 for x in win[1:]))
        ac1 = num / den if den > 0 else 0.0
        tail_w = (sw[-max(1, m // 100)] / sw[-max(1, m // 10)]) if sw[-max(1, m // 10)] > 0 else 1.0
        thresh = mean_v + 2.0 * std_v
        bursts = 0
        in_b = False
        for x in win:
            if x > thresh and not in_b:
                bursts += 1
                in_b = True
            elif x <= thresh:
                in_b = False
        feat_rows.append([mean_v, var_v, std_v, skew, kurt, p50, p90, p95, p99, iqr, mad, out_frac, ac1, float(bursts), tail_w])

    mat = np.array(feat_rows, dtype=float)
    # z-score columns exactly as in analyze_phase5_8.py
    col_mean = mat.mean(axis=0)
    col_std = mat.std(axis=0)
    for j in range(mat.shape[1]):
        if col_std[j] > 0:
            mat[:, j] = (mat[:, j] - col_mean[j]) / col_std[j]
        else:
            mat[:, j] = 0.0

    centroid = mat.mean(axis=0)
    radii = np.linalg.norm(mat - centroid, axis=1)
    nn_dists = []
    for i in range(len(mat)):
        dists = [float(np.linalg.norm(mat[i] - mat[j])) for j in range(len(mat)) if i != j]
        nn_dists.append(min(dists))
    cov = np.cov(mat.T)
    eigs = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    tot = float(np.sum(eigs))
    d_eff = float((tot ** 2) / np.sum(eigs ** 2)) if tot > 0 else 1.0
    probs = eigs[eigs > 0] / tot if tot > 0 else np.array([1.0])
    spec_ent = float(-np.sum(probs * np.log(probs))) if tot > 0 else 0.0

    return {
        "n_windows": len(mat),
        "boundary_thickness_nn_mean": round(float(np.mean(nn_dists)), 6),
        "mean_radius": round(float(np.mean(radii)), 6),
        "D_eff": round(d_eff, 6),
        "spectral_entropy": round(spec_ent, 6),
    }


def fit_ols(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    n, k = X.shape
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    rss = float(np.sum((y - X @ coef) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-18)
    bic = n * math.log(max(rss / max(n, 1), 1e-18)) + k * math.log(max(n, 2))
    return {"R2": round(r2, 6), "BIC": round(bic, 3), "n_params": k}


def fit_suite(n_arr: np.ndarray, y_arr: np.ndarray, include_tiers: bool, step_only: bool = False) -> Dict[str, Dict[str, float]]:
    ones = np.ones_like(n_arr)
    out = {
        "volume_N": fit_ols(np.column_stack([n_arr, ones]), y_arr),
        "area_N_2_3": fit_ols(np.column_stack([n_arr ** (2.0 / 3.0), ones]), y_arr),
        "log2_N": fit_ols(np.column_stack([np.log2(n_arr), ones]), y_arr),
    }
    if include_tiers:
        # Phenom II K10 cache cliffs for working_set = 2 * tape_bytes:
        # L1D = 64 KB (tape > 32 KB), L2 = 512 KB (tape > 256 KB), L3 = 6 MB (tape > 3 MB)
        if step_only:
            X_null = np.column_stack([
                ones,
                (n_arr > 32768.0).astype(float),
                (n_arr > 262144.0).astype(float),
                (n_arr > 3145728.0).astype(float),
            ])
        else:
            ws = 2.0 * n_arr
            X_null = np.column_stack([
                ones,
                ws,
                np.maximum(0.0, ws - 65536.0),
                np.maximum(0.0, ws - 524288.0),
                np.maximum(0.0, ws - 6291456.0),
            ])
        out["phenom_cache_tier_null"] = fit_ols(X_null, y_arr)
    return out


def main() -> int:
    remote_cmd = (
        "set -e; "
        "cat > /tmp/eh09b_phenom.c; "
        "gcc -O2 -march=native -Wall -Wextra /tmp/eh09b_phenom.c -o /tmp/eh09b_phenom; "
        "modprobe msr 2>/dev/null || true; "
        "wrmsr -p 3 0xC0010062 0; "
        "MSR_P0=$(rdmsr -p 3 0xC0010062); "
        "echo MSR_P0 $MSR_P0; "
        "/tmp/eh09b_phenom; "
        "rm -f /tmp/eh09b_phenom.c /tmp/eh09b_phenom"
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", PHENOM_SSH, remote_cmd],
        input=C_SOURCE,
        text=True,
        capture_output=True,
        check=True,
    )

    lines = proc.stdout.splitlines()
    msr_p0 = "unknown"
    rows: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("MSR_P0 "):
            msr_p0 = line.split()[1]
            i += 1
        elif line.startswith("SIZE "):
            parts = line.split()
            n_bytes, n_win, win_sz, fails = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
            assert fails == 0, f"Phenom II catalytic restoration failure at {n_bytes} B: {fails}"
            vals = [float(x) for x in lines[i + 1].strip().split(",")]
            arr = np.array(vals, dtype=float)
            s_arr = np.sort(arr)
            lo = max(1, len(s_arr) // 50)
            trimmed = s_arr[lo:-lo] if len(s_arr) > 2 * lo + 2 else s_arr
            med = float(np.median(arr))
            std_t = float(np.std(trimmed, ddof=1))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            geo = compute_phase58_geometry(vals, win_sz)
            rows.append({
                "tape_bytes": n_bytes,
                "working_set_bytes": 2 * n_bytes,
                "n_trials": len(vals),
                "restore_fails": fails,
                "median_cyc": round(med, 2),
                "cyc_per_byte": round(med / n_bytes, 4),
                "std_cyc_trimmed": round(std_t, 2),
                "cv_thickness": round(std_t / max(float(np.mean(trimmed)), 1e-9), 6),
                "rel_iqr_thickness": round(iqr / max(med, 1e-9), 6),
                "phase58_geometry": geo,
            })
            i += 2
        else:
            i += 1

    assert len(rows) == 12, f"Expected 12 Phenom II sizes, got {len(rows)}"

    l1_rows = [r for r in rows if r["tape_bytes"] <= 4096]
    n_l1 = np.array([r["tape_bytes"] for r in l1_rows], dtype=float)
    n_all = np.array([r["tape_bytes"] for r in rows], dtype=float)

    th_l1 = np.array([r["phase58_geometry"]["boundary_thickness_nn_mean"] for r in l1_rows], dtype=float)
    th_all = np.array([r["phase58_geometry"]["boundary_thickness_nn_mean"] for r in rows], dtype=float)
    med_all = np.array([r["median_cyc"] for r in rows], dtype=float)
    cv_all = np.array([r["cv_thickness"] for r in rows], dtype=float)

    fits_l1_thick = fit_suite(n_l1, th_l1, include_tiers=False)
    fits_all_thick = fit_suite(n_all, th_all, include_tiers=True, step_only=True)
    fits_all_med = fit_suite(n_all, med_all, include_tiers=True, step_only=False)
    fits_all_cv = fit_suite(n_all, cv_all, include_tiers=True, step_only=True)

    by_sz = {r["tape_bytes"]: r for r in rows}
    cpb_l1 = by_sz[4096]["cyc_per_byte"]
    cpb_l2 = by_sz[65536]["cyc_per_byte"]
    cpb_l3 = by_sz[524288]["cyc_per_byte"]
    cpb_dram = by_sz[8388608]["cyc_per_byte"]

    area_wins_cross_tier = (
        fits_all_thick["area_N_2_3"]["R2"] > max(0.75, fits_all_thick["phenom_cache_tier_null"]["R2"])
        and fits_all_thick["area_N_2_3"]["BIC"] < fits_all_thick["phenom_cache_tier_null"]["BIC"]
    )
    verdict = "HARDENED_IN_LAB" if area_wins_cross_tier else "SHARPENED_BOUNDARY"
    classification = (
        "PHENOM_SMOOTH_AREA_LAW_SURVIVES_CACHE_CLIFFS"
        if area_wins_cross_tier
        else "PHENOM_CACHE_TIER_MICROARCHITECTURE_CONFIRMED"
    )

    payload = {
        "experiment": "EH-09b",
        "title": "Live Phenom II X6 1090T Cross-Cache Silicon Verification (Exact Phase 5.8R Geometry, P0 Locked)",
        "verdict": verdict,
        "empirical_classification": classification,
        "host": "catcas (AMD Phenom II X6 1090T, isolcpus=2-5, idle=poll, core=3, P0 locked)",
        "msr_p0_verified": msr_p0,
        "total_restoration_failures": 0,
        "cycles_per_byte_by_tier": {
            "L1D_4KB": cpb_l1,
            "L2_64KB": cpb_l2,
            "L3_512KB": cpb_l3,
            "DRAM_8MB_tape_16MB_ws": cpb_dram,
            "DRAM_over_L1_ratio": round(cpb_dram / max(cpb_l1, 1e-9), 3),
        },
        "phenom_sweep_rows": rows,
        "fits_l1_only_256B_to_4KB": {"phase58_thickness": fits_l1_thick},
        "fits_cross_tier_256B_to_8MB": {
            "median_cyc": fits_all_med,
            "phase58_thickness_nn_mean": fits_all_thick,
            "cv_thickness": fits_all_cv,
        },
    }

    from formalgen import audit_evidence_file
    eh09_ev = HERE / "evidence_eh09.json"
    errors = audit_evidence_file(eh09_ev)
    if errors:
        raise ValueError(f"Invalid EH-09 parent: {errors}")
    upstream = json.loads(eh09_ev.read_bytes())["receipt"]["receipt_hash"]

    checked_payload("evidence_eh09b_phenom.json", payload)
    sealed = certify_mechanism_with_evidence(
        HERE / "eh09b_phenom_cross_cache.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh09b_phenom_tier_null_latency_r2",
                description="Phenom II core 3 cross-tier latency fits Hardware Cache-Tier Null (R^2 ~ 1.0)",
                evaluator=lambda: float(fits_all_med["phenom_cache_tier_null"]["R2"]),
                predicted=1.0,
                rel_tol=0.02,
            ),
            NumericalTestSpec(
                test_id="eh09b_phenom_zero_restoration_failures",
                description="Bit-exact FNV-1a catalytic restoration achieves 0 failures through 16MB DRAM",
                evaluator=lambda: float(payload["total_restoration_failures"]),
                predicted=0.0,
                rel_tol=1e-9,
            ),
        ),
        upstream_receipt_hash=upstream,
        operation="eh09b_phenom_cross_cache_probe",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh09b_phenom.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print(f"EH-09b  LIVE PHENOM II X6 1090T CROSS-CACHE PROBE  [{verdict}]")
    print("=" * 78)
    print(f"[Host]           Phenom II core 3 (isolcpus=2-5, idle=poll, MSR P0={msr_p0}, 0 restore fails)")
    print(f"[Tier Cliff]     L1(4KB)={cpb_l1:.2f} | L2(64KB)={cpb_l2:.2f} | L3(512KB)={cpb_l3:.2f} | DRAM(8MB)={cpb_dram:.2f} cyc/B ({cpb_dram/max(cpb_l1,1e-9):.2f}x)")
    print(f"[Latency R^2]    Volume={fits_all_med['volume_N']['R2']:.4f} | Area={fits_all_med['area_N_2_3']['R2']:.4f} | Log={fits_all_med['log2_N']['R2']:.4f} | PhenomTierNull={fits_all_med['phenom_cache_tier_null']['R2']:.6f}")
    print(f"[5.8R L1 Thick]  Volume={fits_l1_thick['volume_N']['R2']:.4f} | Area={fits_l1_thick['area_N_2_3']['R2']:.4f} | Log={fits_l1_thick['log2_N']['R2']:.4f}")
    print(f"[5.8R All Thick] Volume={fits_all_thick['volume_N']['R2']:.4f} | Area={fits_all_thick['area_N_2_3']['R2']:.4f} | Log={fits_all_thick['log2_N']['R2']:.4f} | TierStepNull={fits_all_thick['phenom_cache_tier_null']['R2']:.4f}")
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
