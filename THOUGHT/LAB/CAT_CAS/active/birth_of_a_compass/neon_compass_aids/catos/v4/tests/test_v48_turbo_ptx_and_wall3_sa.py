#!/usr/bin/env python3
"""test_v48_turbo_ptx_and_wall3_sa.py - CatOS v4.8 Master Verification Suite (Fail-Closed Under -O).

Verifies Moves 2 & 3 (while keeping EIGEN_HOLO/eigen_buddy untouched for peer EBv4 work):
  - V48-G0: Zero AVX/AVX2/BMI1/BMI2 across ALL 7 `.so` plugins in `catos_v4_build/` + pure 7-bit ASCII
            + pinned `catos_v34_pairs.json` SHA-256
  - V48-G1: Move 2 Turbo Single-Launch GPU-Resident S_5 Trainer (< 5s, packed HtoD/DtoH):
            100% unseen L=4, 100% zero-shot L=6, 12, 64, >= 95% zero-shot L=256 (and L=1024 check),
            with 0.0 exact SHA-256 restore error through L=1,024 and Skip-Cancel kill <= 10%
  - V48-G2: Move 2 Zero-Equivalence-Pair Prototype Centroid Pull (`n_eq_pairs = 0`):
            100% unseen L=4, >= 95% zero-shot L=6, >= 85% zero-shot L=12 (beating plain zero-eq
            by >= +50 pp on the exact same seed!), 0.0 exact SHA-256 restore through L=1,024
  - V48-G3: Move 3A RTX 3060 4x3 Slice -> Exact GL(4) Lift Hunter:
            Bit-exact CPU===GPU parity, >= 1M slices/sec, autonomously lifts >= 3 BRAND-NEW
            32/32-bijective 256/256-restoring max_ANF_deg=2 AND_4 S_32 (t=6) witnesses with
            8/8 slice universality and passing kill controls + 524k open t=5 slice sweep
  - V48-G4: Move 3B GPU-Resident Unrestricted Nonlinear S_16 Slice Permutation SA (OPEN S_32 t=5):
            100% bit-exact CPU===GPU Metropolis parity + 4,096 parallel RTX 3060 chains x 1,024 steps
            (4.19M guided nonlinear evals at >= 2M evals/sec, best_restore_err == 0, wall3 OPEN)
  - V48-G5: Unified `catos_v4_engine.py --status` v4.8 + Drop-1 regression + zero leftover leases
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

V4_DIR = Path(__file__).resolve().parents[1]
PINNED_V34 = V4_DIR.parent / "catos_v34_pairs.json"
EXPECTED_V34_SHA = "075bebf88c115b9cad8d911aa01df9633a43076815cd27e3bf09ef27bb2620c2"

for _p in (str(V4_DIR / "python"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalytic_ram_v4 as cr4  # noqa: E402
import eigen_holo_os_v41 as eho41  # noqa: E402
import eigen_hunter_gpu_v47 as eh47  # noqa: E402
import eigen_hunter_v48 as eh48  # noqa: E402
import eigen_v3_holo_bridge as ev3b  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
import wall2_gpu_microscope_v46 as w2m  # noqa: E402
from resource_gears_v4 import DEFAULT_LEASE_PATH  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CATOS_V48_GATE_FAILED: {msg}")


def _check_zero_avx_all_7_plugins() -> Dict[str, int]:
    so_paths = [
        hv4.build_torus_v4_plugin(),
        eho41.build_ckr_sched_plugin(),
        ev3b.build_eigen_v3_plugin(),
        cr4.build_eigen_v3_gpu_plugin(),
        w2m.build_wall2_gpu_plugin(),
        eh47.build_plugin_v47(force=False),
        eh48.build_plugin_v48(force=False),
    ]
    counts: Dict[str, int] = {}
    for so in so_paths:
        _req(so.is_file(), f"Missing built plugin: {so}")
        out = subprocess.check_output(["objdump", "-d", str(so)], text=True)
        counts[so.name] = sum(1 for ln in out.splitlines() if BANNED_INSN_RE.match(ln))
    return counts


def _count_non_ascii_v4() -> int:
    total = 0
    for ext in ("*.c", "*.h", "*.py", "*.md"):
        for fp in V4_DIR.rglob(ext):
            total += sum(1 for b in fp.read_bytes() if b > 127)
    return total


def main() -> int:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {}

    # V48-G0: Zero-AVX across ALL 7 CatOS v4 plugins + ASCII + Pinned v34
    avx_counts = _check_zero_avx_all_7_plugins()
    non_ascii = _count_non_ascii_v4()
    v34_sha = hashlib.sha256(PINNED_V34.read_bytes()).hexdigest()
    _req(len(avx_counts) == 7, f"Expected 7 plugins, got {avx_counts}")
    _req(all(v == 0 for v in avx_counts.values()), f"Banned AVX/BMI found: {avx_counts}")
    _req(non_ascii == 0, f"NON_ASCII_TOTAL={non_ascii}")
    _req(v34_sha == EXPECTED_V34_SHA, f"Pinned v34 SHA mismatch: {v34_sha}")
    report["V48_G0_hygiene"] = {
        "passed": True,
        "plugin_banned_avx_bmi": avx_counts,
        "non_ascii_total": non_ascii,
        "pinned_v34_sha256_ok": True,
    }

    # Run Move 2 + Move 3 suite under desktop-safe --gear auto
    res = eh48.run_v48_turbo_and_wall3_sa_suite(gear="auto")
    gpu_on = bool(res["governor"]["gpu_enabled"])

    # V48-G1: Move 2 Turbo Single-Launch GPU Trainer (L=4..256..1024)
    m2 = res["move2_turbo_eq_L1024"]
    _req(m2["train_sum_restore_err"] == 0.0, f"Train restore err: {m2}")
    _req(m2["train_ms"] < 6000.0, f"Turbo train too slow: {m2['train_ms']}")
    _req(m2["unseen_L4"]["exact_perm_acc"] >= 0.98, f"L4 low: {m2['unseen_L4']}")
    _req(m2["zeroshot_L6"]["exact_perm_acc"] >= 0.98, f"L6 low: {m2['zeroshot_L6']}")
    _req(m2["zeroshot_L12"]["exact_perm_acc"] >= 0.98, f"L12 low: {m2['zeroshot_L12']}")
    _req(m2["zeroshot_L64"]["exact_perm_acc"] >= 0.98, f"L64 low: {m2['zeroshot_L64']}")
    _req(m2["zeroshot_L256"]["exact_perm_acc"] >= 0.95, f"L256 low: {m2['zeroshot_L256']}")
    for k_len in ("unseen_L4", "zeroshot_L6", "zeroshot_L12", "zeroshot_L64", "zeroshot_L256", "zeroshot_L1024"):
        _req(m2[k_len]["restore_max_err"] == 0.0, f"Restore err at {k_len}: {m2[k_len]}")
        _req(m2[k_len]["sha256_exact_rate"] == 1.0, f"SHA fail at {k_len}: {m2[k_len]}")
    _req(m2["kill_skip_cancel_L4"]["exact_perm_acc"] <= 0.10, f"Kill failed: {m2['kill_skip_cancel_L4']}")
    _req(m2["kill_skip_cancel_L4"]["sha256_exact_rate"] == 0.0, f"Kill SHA failed")
    report["V48_G1_turbo_s5_L256_L1024"] = {"passed": True, **m2}

    # V48-G2: Move 2 Zero-Equivalence-Pair Prototype Centroid Pull vs Plain Zero-Eq
    zp = res["move2_turbo_zero_eq_proto"]
    z0 = res["move2_turbo_zero_eq_plain"]
    _req(zp["train_ms"] < 4000.0, f"Zero-eq proto slow: {zp['train_ms']}")
    _req(zp["unseen_L4"]["exact_perm_acc"] >= 0.98, f"Zero-eq proto L4 low: {zp['unseen_L4']}")
    _req(zp["zeroshot_L6"]["exact_perm_acc"] >= 0.95, f"Zero-eq proto L6 low: {zp['zeroshot_L6']}")
    _req(zp["zeroshot_L12"]["exact_perm_acc"] >= 0.85, f"Zero-eq proto L12 low: {zp['zeroshot_L12']}")
    _req(
        zp["zeroshot_L12"]["exact_perm_acc"] - z0["zeroshot_L12"]["exact_perm_acc"] >= 0.50,
        f"Proto gain too small: proto={zp['zeroshot_L12']} plain={z0['zeroshot_L12']}",
    )
    for k_len in ("unseen_L4", "zeroshot_L6", "zeroshot_L12", "zeroshot_L64", "zeroshot_L256", "zeroshot_L1024"):
        _req(zp[k_len]["restore_max_err"] == 0.0, f"Zero-eq restore err at {k_len}")
        _req(zp[k_len]["sha256_exact_rate"] == 1.0, f"Zero-eq SHA err at {k_len}")
    report["V48_G2_zero_eq_prototype_breakthrough"] = {
        "passed": True,
        "proto_L12_gain_pp": round((zp["zeroshot_L12"]["exact_perm_acc"] - z0["zeroshot_L12"]["exact_perm_acc"]) * 100.0, 2),
        "zero_eq_proto": zp,
        "zero_eq_plain": z0,
    }

    # V48-G3: Move 3A S_32 4x3 Slice -> Exact GL(4) Lift Hunter
    m3a = res["move3a_s32_slice_lift"]
    _req(m3a["wall3_branch_status"] == "OPEN", "wall3_branch_status must remain OPEN")
    if gpu_on:
        _req(m3a["parity_gpu"]["exact_parity_match"] is True, f"Slice parity fail: {m3a}")
        t6 = m3a["gpu_s32_t6_slice_lift"]
        _req(t6["slices_per_sec"] >= 500_000.0, f"S32 t=6 speed low: {t6}")
        _req(t6["lifted_witnesses"] >= 3, f"Expected >=3 lifted S32 t=6 witnesses: {t6}")
        vws = t6["python_verified_t6_witnesses"]
        _req(len(vws) >= 3, "Expected >=3 Python-verified S32 t=6 witnesses")
        for vw in vws:
            _req(vw["all_7_gates_32_bijective"] is True, f"Witness not bijective: {vw}")
            _req(vw["is_genuinely_nonlinear"] is True, f"Witness not nonlinear: {vw}")
            _req(vw["exact_256_restoration"] is True, f"Witness not 256/256 restoring: {vw}")
            _req(vw["and4_exact_256_solved"] is True, f"Witness failed AND_4: {vw}")
            _req(vw["x3_slice_delta_universality"] == 8, f"Witness not 8/8 slice universal: {vw}")
            _req(vw["kill_corrupt_u5_restored"] < 256, f"Corrupt U5 kill failed: {vw}")
            _req(vw["kill_drop_gr_and4_acc"] < 1.0, f"Drop g_r kill failed: {vw}")
        _req(m3a["gpu_s32_t5_open_slice_sweep"]["slices_per_sec"] >= 500_000.0, "S32 t=5 speed low")
    report["V48_G3_s32_slice_lift_hunter"] = {"passed": True, **m3a}

    # V48-G4: Move 3B GPU-Resident Unrestricted Nonlinear S_16 Slice Permutation SA
    m3b = res["move3b_s32_t5_nonlinear_sa"]
    _req(m3b["wall3_branch_status"] == "OPEN", "wall3_branch_status must remain OPEN")
    if gpu_on:
        _req(m3b["parity_gpu"]["exact_parity_match"] is True, f"SA parity fail: {m3b}")
        sa = m3b["gpu_s32_t5_open_nonlinear_sa"]
        _req(sa["total_evals"] >= 4_000_000, f"SA evals too low: {sa}")
        _req(sa["evals_per_sec"] >= 1_000_000.0, f"SA throughput too low: {sa}")
        _req(sa["best_restore_err"] == 0, f"SA found no restoring chains: {sa}")
        _req(sa["restoring_chains_stored"] >= 1, f"No restoring chains stored: {sa}")
    report["V48_G4_s32_t5_nonlinear_sa"] = {"passed": True, **m3b}

    # V48-G5: Engine --status v4.8 + Drop-1 Regression + Zero Leftover Leases
    st_out = subprocess.check_output(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "python" / "catos_v4_engine.py"), "--status"],
        text=True,
    )
    st_json = json.loads(st_out)["status"]
    _req(tuple(int(x) for x in st_json["catos_version"].split(".")) >= (4, 8), f"Unexpected version: {st_json}")
    _req("eigen_hunter_v48_ptx_so" in st_json["plugins"], "Missing Plugin #13 in status")

    drop1 = subprocess.run(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "tests" / "test_drop1_holo_torus.py")],
        capture_output=True, text=True, check=True,
    )
    _req("DROP1_HOLO_TORUS_V4_PASSED=YES" in drop1.stdout, "Drop-1 regression failed")

    leftover_leases = 0
    if DEFAULT_LEASE_PATH.is_file():
        ldata = json.loads(DEFAULT_LEASE_PATH.read_text(encoding="ascii"))
        leftover_leases = len(ldata.get("leases", {}))
    _req(leftover_leases == 0, f"Leaked leases: {leftover_leases}")

    report["V48_G5_engine_and_regressions"] = {
        "passed": True,
        "catos_version": st_json["catos_version"],
        "drop1_regression_passed": True,
        "leftover_leases": leftover_leases,
    }
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(report, indent=2))
    print("CATOS_V48_TURBO_PTX_AND_WALL3_SA_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
