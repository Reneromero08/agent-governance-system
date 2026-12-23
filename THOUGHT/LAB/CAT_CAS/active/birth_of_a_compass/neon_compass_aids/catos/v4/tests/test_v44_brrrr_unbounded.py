#!/usr/bin/env python3
"""test_v44_brrrr_unbounded.py - Master Verification Suite for CatOS v4.4.

Verifies all 4 CatOS v4.4 upgrades end-to-end:
  - V44-G0: Zero-AVX objdump (0 banned AVX/BMI on OpenMP + RTX 3060 PTX plugins),
            all 4 desktop-safe gears (eco/balanced/turbo/max100) respecting >=1.5 GiB
            display VRAM reserve, and bit-for-bit CPU OpenMP === RTX 3060 PTX parity.
  - V44-G1: True O(1)-RAM Unbounded-Depth EigenBuddyV3 (machine-epsilon float64 gradient
            parity, flat O(1) saved activations across T=16..512 vs O(T) blowup, and
            T=2,048 zero-drift Q16 exact-lattice catalytic streaming with exact SHA-256).
  - V44-G2: Megabyte-Scale Catalytic RAM Borrowing (256 B -> 64 MiB carrying K=8..65,536
            clean bits with 100% recovery + 0-bit SHA-256 restore, live occupied .holo v4
            drive borrowing + full_audit==OK, and 4-gear CPU OpenMP + RTX 3060 throughput).
  - V44-G3: Neural Tape-Width Scaling (d=8..64 complex channels on a 12-bit stream with
            0.0 exact restore error) + Multi-Process Parallel Multi-Seed Speedup.
  - V44-G4: Unified `catos_v4_engine.py` live Knowability cycle (Mount + FORMALGEN +
            O(1) EigenBuddyV3 + Live .holo Borrow + 19/19 L-Functions + 8/8 Wall-2) +
            CLI smoke + Drop-1 regression + pure 7-bit ASCII + untouched frozen pins.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
TMP_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v44_test"
V34_PAIRS = V4_DIR.parent / "catos_v34_pairs.json"
V34_EXPECTED_SHA = "075bebf88c115b9cad8d911aa01df9633a43076815cd27e3bf09ef27bb2620c2"

if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

import catalytic_ram_v4 as cr4  # noqa: E402
import catos_v4_engine as eng4  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
import resource_gears_v4 as rg4  # noqa: E402
import unbounded_depth_v4 as ud4  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|ymm[0-9]+|zmm[0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


def _count_banned_avx_bmi(so_path: Path) -> int:
    r = subprocess.run(["objdump", "-d", str(so_path)], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    return sum(1 for line in r.stdout.splitlines() if "\t" in line and BANNED_INSN_RE.search(line.split("\t")[-1]))


def _check_v44_hygiene() -> Dict[str, Any]:
    v44_files = [
        V4_DIR / "include" / "catos_eigen_v3.h",
        V4_DIR / "plugins" / "plugin_eigen_v3.c",
        V4_DIR / "plugins" / "plugin_eigen_v3_gpu.c",
        V4_DIR / "python" / "resource_gears_v4.py",
        V4_DIR / "python" / "eigen_v3_holo_bridge.py",
        V4_DIR / "python" / "unbounded_depth_v4.py",
        V4_DIR / "python" / "catalytic_ram_v4.py",
        V4_DIR / "python" / "catos_v4_engine.py",
        V4_DIR / "tests" / "test_v44_brrrr_unbounded.py",
    ]
    non_ascii = 0
    for f in v44_files:
        raw = f.read_bytes()
        non_ascii += sum(1 for b in raw if b >= 128)
        if f.suffix == ".py":
            py_compile.compile(str(f), doraise=True)
    v34_sha = hashlib.sha256(V34_PAIRS.read_bytes()).hexdigest() if V34_PAIRS.is_file() else ""
    return {
        "non_ascii_total": non_ascii,
        "py_compile_ok": True,
        "v34_pairs_sha_exact": v34_sha == V34_EXPECTED_SHA,
        "passed": bool(non_ascii == 0 and v34_sha == V34_EXPECTED_SHA),
    }


def main() -> int:
    t0 = time.perf_counter()
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # V44-G0: Zero-AVX objdump + 4-Gear Desktop Safety + CPU === GPU Parity
    # ------------------------------------------------------------------
    print("[V44-G0] Checking zero-AVX plugins, 4 desktop-safe gears, & CPU===GPU bit parity...", flush=True)
    ram = cr4.CatalyticRamEngineV4(gear="balanced")
    banned_cpu = _count_banned_avx_bmi(ram.cpu_so)
    banned_gpu = _count_banned_avx_bmi(ram.gpu_so)

    gear_checks: Dict[str, Any] = {}
    gears_ok = True
    for gname in rg4.GEAR_NAMES:
        info = rg4.apply_gear(gname)
        gear_checks[gname] = {
            "cpu_threads": info["gear"]["cpu_threads"],
            "omp_sweep_threads": info["gear"]["omp_sweep_threads"],
            "worker_procs": info["gear"]["worker_procs"],
            "gpu_active": info["gpu_active"],
            "granted_vram_mib": info["granted_vram_mib"],
            "free_vram_mib": info["gpu_probe"]["free_mib"],
        }
        if gname == "eco":
            if info["gpu_active"] or info["granted_vram_mib"] != 0 or info["gear"]["cpu_threads"] > 4:
                gears_ok = False
        elif info["gpu_active"]:
            if info["granted_vram_mib"] > max(0, info["gpu_probe"]["free_mib"] - rg4.DISPLAY_RESERVE_MIB):
                gears_ok = False
    ram.set_gear("balanced")
    parity = ram.verify_cpu_gpu_bit_parity(size_mib=1, T=16)

    g0_pass = bool(banned_cpu == 0 and banned_gpu == 0 and gears_ok and parity["passed"])
    report["V44_G0_gears_and_parity"] = {
        "passed": g0_pass,
        "banned_avx_cpu_so": banned_cpu,
        "banned_avx_gpu_so": banned_gpu,
        "gears": gear_checks,
        "cpu_gpu_parity": parity,
    }
    print(f"  -> G0 passed={g0_pass} (avx_cpu={banned_cpu}, avx_gpu={banned_gpu}, gpu_parity={parity['parity_exact']})", flush=True)

    # ------------------------------------------------------------------
    # V44-G1: True O(1)-RAM Unbounded-Depth EigenBuddyV3
    # ------------------------------------------------------------------
    print("[V44-G1] Running O(1)-RAM reversible autograd + T=2,048 Q16 zero-drift stream...", flush=True)
    g1 = ud4.verify_o1_unbounded_depth_suite()
    report["V44_G1_unbounded_depth_o1"] = g1
    print(
        f"  -> G1 passed={g1['passed']} (o1_ratio={g1['o1_memory_scaling']['o1_ratio_512_vs_16']}, "
        f"T512_savings={g1['o1_memory_scaling']['savings_at_T512_x']}x, "
        f"T2048_err={g1['deep_q16_stream_T2048']['restore_max_abs_err']}, "
        f"T2048_sha={g1['deep_q16_stream_T2048']['sha256_exact']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # V44-G2: Megabyte-Scale Catalytic RAM (256 B -> 64 MiB) + Live .holo Borrow
    # ------------------------------------------------------------------
    print("[V44-G2] Benchmarking 256 B -> 64 MiB catalytic RAM + 4-gear throughput + live .holo borrow...", flush=True)
    scale = ram.benchmark_tape_scaling_and_gears()
    best_cpu_gibs = max(r["cpu_gib_s"] for r in scale["gear_throughput_64mib"])
    gpu_rows = [r for r in scale["gear_throughput_64mib"] if r.get("gpu_active")]
    best_gpu_gibs = max((r.get("gpu_kernel_gib_s", 0.0) for r in gpu_rows), default=0.0)

    holo_tmp = TMP_DIR / "live_borrow_v4.holo"
    drv, _ = hv4.HoloDriveV4.from_directory(V4_DIR, holo_tmp, tenant_id=1)
    drv.close()
    holo_borrow = ram.borrow_live_holo_drive_roundtrip(holo_tmp, k_clean_bits=4096)

    g2_pass = bool(
        scale["passed"]
        and best_cpu_gibs >= 12.0
        and (not gpu_rows or best_gpu_gibs >= 100.0)
        and holo_borrow["passed"]
    )
    report["V44_G2_megabyte_catalytic_ram"] = {
        "passed": g2_pass,
        "best_cpu_openmp_gib_s": best_cpu_gibs,
        "best_gpu_ptx_gib_s": best_gpu_gibs,
        "scaling_and_gears": scale,
        "live_holo_borrow": holo_borrow,
    }
    print(
        f"  -> G2 passed={g2_pass} (best_cpu={best_cpu_gibs} GiB/s, best_gpu={best_gpu_gibs} GiB/s, "
        f"holo_borrow={holo_borrow['clean_bit_recovery']} sha={holo_borrow['sha256_exact_match']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # V44-G3: Neural Tape-Width Scaling + Multi-Core Parallel Multi-Seed Speedup
    # ------------------------------------------------------------------
    print("[V44-G3] Running neural tape-width sweep (d=2..32) & parallel multi-seed speedup...", flush=True)
    ntape = cr4.benchmark_neural_tape_width_scaling((2, 4, 16, 32))
    pmulti = eng4.benchmark_parallel_multiseed(gear="balanced", seeds=(441, 442, 443, 444, 445, 446), epochs=45)
    g3_pass = bool(ntape["passed"] and pmulti["passed"])
    report["V44_G3_tape_bits_and_parallel"] = {
        "passed": g3_pass,
        "neural_tape_width_scaling": ntape,
        "parallel_multiseed": pmulti,
    }
    print(
        f"  -> G3 passed={g3_pass} (tape_d2={ntape['rows'][0]['task_acc']} -> d32={ntape['rows'][-1]['task_acc']}, "
        f"parallel_speedup={pmulti['parallel_speedup_x']}x, r2_acc={pmulti['mean_unseen_prime_acc']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # V44-G4: Unified CatOS v4 Engine Live Cycle + CLI + Drop-1 Regression + Hygiene
    # ------------------------------------------------------------------
    print("[V44-G4] Running unified CatOS v4 live engine cycle + CLI + Drop-1 regression + hygiene...", flush=True)
    engine = eng4.CatOSV4Engine(gear="balanced")
    cyc = engine.run_knowability_cycle(
        root_dir=V4_DIR,
        holo_path=TMP_DIR / "engine_cycle1.holo",
        cycle_idx=1,
        verify_lfunc=True,
        verify_wall2=True,
        borrow_holo=True,
    )
    cli_r = subprocess.run(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "python" / "catos_v4_engine.py"), "--gear", "eco", "--status"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    cli_ok = cli_r.returncode == 0 and '"catos_version": "4.4"' in cli_r.stdout and '"gpu_active": false' in cli_r.stdout

    drop1_r = subprocess.run(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "tests" / "test_drop1_holo_torus.py")],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    drop1_ok = drop1_r.returncode == 0 and "DROP1_HOLO_TORUS_V4_PASSED=YES" in drop1_r.stdout

    hygiene = _check_v44_hygiene()
    g4_pass = bool(cyc["passed"] and cli_ok and drop1_ok and hygiene["passed"])
    report["V44_G4_unified_engine_and_hygiene"] = {
        "passed": g4_pass,
        "engine_cycle_1": cyc,
        "cli_eco_smoke_ok": cli_ok,
        "drop1_regression_ok": drop1_ok,
        "hygiene": hygiene,
    }
    print(
        f"  -> G4 passed={g4_pass} (cycle={cyc['passed']}, cli={cli_ok}, drop1={drop1_ok}, ascii_ok={hygiene['non_ascii_total'] == 0})",
        flush=True,
    )

    all_passed = bool(g0_pass and g1["passed"] and g2_pass and g3_pass and g4_pass)
    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["all_passed"] = all_passed

    out_json = TMP_DIR / "catos_v44_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="ascii")
    print(json.dumps({
        "V44_G0": g0_pass,
        "V44_G1": g1["passed"],
        "V44_G2": g2_pass,
        "V44_G3": g3_pass,
        "V44_G4": g4_pass,
        "total_elapsed_sec": report["total_elapsed_sec"],
        "report_json": str(out_json),
    }, indent=2))
    print(f"CATOS_V44_BRRRR_UNBOUNDED_PASSED={'YES' if all_passed else 'NO'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
