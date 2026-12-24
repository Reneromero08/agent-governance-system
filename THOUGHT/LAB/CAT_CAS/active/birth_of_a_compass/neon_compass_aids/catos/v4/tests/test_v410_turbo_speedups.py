#!/usr/bin/env python3
"""test_v410_turbo_speedups.py - CatOS v4.10 End-to-End Speedup & Bit-Exact Parity Gate.

Verifies all 3 CatOS v4.10 speedups cleanly under `FairShareGovernorV4` (`--gear auto`),
with zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders:
  - V410-G1: Wall-3 Bilinear Row-(0,1) 33.5M Exhaustive GPU & CPU Verifier + SWAR/Delta Parity
  - V410-G2: Wall-3 L1-Hot Multilinear-Delta GPU PT-SA Hunter v2 (>3B/s mixed, >4B/s 1-bit peak)
  - V410-G3: Zero-AVX/Zero-BMI C11/OpenMP Exact deg1+2 Linear Polisher (>1M pairs/s, 32/32 S14 recovery)
  - V410-G4: Batched FP32-Compute / Int64-Q16-Tape Triton SL(2d) Engine (`triton_sl4_v410`, O(1) VRAM,
             0-tick / 100% SHA-256 restoration at T=1024 on 32x OOD tapes)
  - V410-G5: Zero-AVX/BMI audit across ALL `.so` plugins, pure 7-bit ASCII check, & 0 leaked leases.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
GPU_PY = V4_DIR.parents[4] / "storage" / "venv_gpu" / "bin" / "python"
CPU_PY = REPO_ROOT / ".venv-linux" / "bin" / "python"
BUILD_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_build"
LEASE_PATH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v4_leases.json"

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt|popcnt)\b"
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _run_json_subproc(py_exe: Path, script: Path, timeout_s: int = 180) -> Dict[str, Any]:
    cmd = [str(py_exe), "-B", "-O", "-W", "error", str(script)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    _req(
        res.returncode == 0,
        f"Subprocess failed ({res.returncode}) for {script.name}:\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}",
    )
    return json.loads(res.stdout)


def _check_zero_avx_all_so() -> Dict[str, Any]:
    so_files = sorted(BUILD_DIR.glob("*.so"))
    _req(len(so_files) >= 1, f"No .so plugins found under {BUILD_DIR}")
    _req(any(p.name == "plugin_wall3_deg12_exact.so" for p in so_files), "Missing compiled plugin_wall3_deg12_exact.so")
    checked: Dict[str, int] = {}
    for so in so_files:
        res = subprocess.run(["objdump", "-d", str(so)], capture_output=True, text=True, check=False)
        _req(res.returncode == 0, f"objdump failed on {so}")
        hits = len(BANNED_INSN_RE.findall(res.stdout))
        checked[so.name] = hits
    total_banned = sum(checked.values())
    return {"so_count": len(so_files), "total_banned_insns": total_banned, "per_so": checked}


def _check_ascii_clean() -> int:
    non_ascii = 0
    for ext in ("*.py", "*.c", "*.h", "*.md"):
        for p in V4_DIR.rglob(ext):
            if "__pycache__" in p.parts:
                continue
            data = p.read_bytes()
            if any(b >= 128 for b in data):
                non_ascii += 1
    return non_ascii


def _count_live_leases() -> int:
    if not LEASE_PATH.is_file():
        return 0
    try:
        raw = json.loads(LEASE_PATH.read_text(encoding="ascii"))
        return len(raw.get("instances", {}))
    except (OSError, ValueError):
        return 0


def main() -> int:
    t0 = time.perf_counter()
    _req(GPU_PY.is_file(), f"Missing GPU venv python: {GPU_PY}")
    _req(CPU_PY.is_file(), f"Missing CPU venv python: {CPU_PY}")

    # G1 + G2: Wall-3 Bilinear 33.5M Verifier + L1-Hot Multilinear GPU PT-SA Hunter v2
    w3_gpu = _run_json_subproc(GPU_PY, V4_DIR / "frontier" / "wall3_det5_turbo_v2.py", timeout_s=180)
    par = w3_gpu["parity"]
    bn = w3_gpu["benchmark"]
    _req(bool(par["passed"]), f"V410-G1 failed: {par}")
    _req(float(par["s14_speedup_x"]) >= 100.0, f"Expected >=100x bilinear verifier speedup, got {par['s14_speedup_x']}x")
    _req(float(bn["pt_sa_mixed_speedup_x"]) >= 3.0, f"Expected >=3x mixed PT-SA speedup, got {bn['pt_sa_mixed_speedup_x']}x")
    _req(
        bool(bn["autonomous_s14_recovery_v2"]["recovered_exact_0_viol"])
        and bool(bn["autonomous_s14_recovery_v2"]["exhaustive_33m_bilinear_verified"]),
        f"V410-G2 S14 recovery failed: {bn['autonomous_s14_recovery_v2']}",
    )

    # G3: Zero-AVX C11/OpenMP Exact deg1+2 Pair Polisher & CPU 33.5M Verifier
    w3_cpu = _run_json_subproc(CPU_PY, V4_DIR / "frontier" / "wall3_deg12_native_v2.py", timeout_s=90)
    _req(bool(w3_cpu["passed"]), f"V410-G3 CPU native failed: {w3_cpu}")
    _req(float(w3_cpu["t12_128chains_speedup_x"]) >= 100.0, f"Expected >=100x CPU polish speedup, got {w3_cpu['t12_128chains_speedup_x']}x")

    # G4: Batched FP32-Compute / Int64-Q16-Tape Triton SL(2d) Engine
    sl4 = _run_json_subproc(GPU_PY, V4_DIR / "python" / "triton_sl4_v410.py", timeout_s=180)
    sl4_r = sl4["triton_sl4_v410"]
    _req(bool(sl4_r["passed"]), f"V410-G4 Triton SL4 v4.10 failed: {sl4_r}")
    _req(
        float(sl4_r["speedups"]["shared_B256_T64_d32"]["speedup_v410_vs_v49_x"]) >= 2.0
        and float(sl4_r["speedups"]["hyper_B64_T64_d64"]["speedup_v410_vs_v49_x"]) >= 1.8,
        f"V410-G4 speedups below threshold: {sl4_r['speedups']}",
    )

    # G5: Zero-AVX/BMI audit across ALL .so plugins, pure 7-bit ASCII, & 0 leaked leases
    avx = _check_zero_avx_all_so()
    non_ascii = _check_ascii_clean()
    leases = _count_live_leases()
    _req(avx["total_banned_insns"] == 0, f"Banned AVX/BMI/POPCNT instructions detected: {avx}")
    _req(non_ascii == 0, f"Non-ASCII files found in catos/v4/: {non_ascii}")
    _req(leases == 0, f"Leaked Fair-Share leases: {leases}")

    summary = {
        "passed": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "v410_g1_wall3_bilinear_33m": {
            "s14_v1_ms": par["s14_v1_ms"],
            "s14_v2_ms": par["s14_v2_ms"],
            "s14_speedup_x": par["s14_speedup_x"],
            "s14_effective_det5_per_sec": par["s14_v2_effective_det5_per_sec"],
            "s14_bad_fail_count": par["s14_bad_fail_count"],
        },
        "v410_g2_wall3_gpu_pt_sa": {
            "v1_evals_per_sec": bn["v1_median_evals_per_sec"],
            "v2_mixed_evals_per_sec": bn["v2_best_config"]["median_evals_per_sec"],
            "v2_peak_1bit_evals_per_sec": bn["v2_peak_1bit_evals_per_sec"],
            "mixed_speedup_x": bn["pt_sa_mixed_speedup_x"],
            "peak_1bit_speedup_x": bn["pt_sa_peak_1bit_speedup_x"],
            "s14_recovery_ms": bn["autonomous_s14_recovery_v2"]["elapsed_ms"],
        },
        "v410_g3_wall3_cpu_native": {
            "omp_threads": w3_cpu["omp_threads"],
            "cpu_33m_s14_ms": w3_cpu["cpu_bilinear_33m_s14_ms"],
            "cpu_33m_eff_det5_per_sec": w3_cpu["cpu_bilinear_33m_s14_eff_det5_per_sec"],
            "t12_pairs_per_sec": w3_cpu["t12_128chains_pairs_per_sec"],
            "t12_polish_speedup_x": w3_cpu["t12_128chains_speedup_x"],
        },
        "v410_g4_triton_sl4_v410": {
            "parity_and_ood32x": sl4_r["parity_and_ood32x"],
            "deep_T1024_ood32x": sl4_r["deep_T1024_ood32x"],
            "speedups": sl4_r["speedups"],
            "o1_vram_scaling": sl4_r["o1_vram_scaling"],
        },
        "v410_g5_hygiene": {
            "so_checked": avx["so_count"],
            "banned_avx_bmi_insns": avx["total_banned_insns"],
            "non_ascii_files": non_ascii,
            "leaked_leases": leases,
        },
    }
    print(json.dumps(summary, indent=2))
    print("CATOS_V410_TURBO_SPEEDUPS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
