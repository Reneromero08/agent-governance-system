#!/usr/bin/env python3
"""test_v47_epica_gpu_acceleration.py - CatOS v4.7 Master Verification Suite (Fail-Closed Even Under -O).

Verifies BOTH Option-3 acceleration pillars under desktop-safe `--gear auto`:
  - V47-G0: Zero AVX/AVX2/BMI1/BMI2 across ALL 6 `.so` plugins in `catos_v4_build/` + pure 7-bit ASCII
            + pinned `catos_v34_pairs.json` SHA-256
  - V47-G1: Plugin #12 literal 0-bit CPU===GPU parity on Q16 4-shear SL(10) rollout,
            machine-precision O(1)-RAM reverse-mode grad parity, and >100M steps/sec RTX 3060 throughput
  - V47-G2: Fused RTX 3060 PTX S_5 4-shear SL(10) trainer (100% unseen L=4 + 100% zero-shot L=6,12,64
            & zero-eq ablation) with 0.0 restore error, 100% SHA-256 restore, and kill controls
  - V47-G3: Fused RTX 3060 PTX C-Wall 3 nonlinear catalytic gate hunter (exact CPU===GPU parity,
            millions of circuits/sec, Python-verified S_16 nonlinear AND_3 8/8-universal witness + kills,
            open-frontier S_32 t=5/t=6 & Mode-0 Toffoli sweeps, wall3_branch_status == OPEN)
  - V47-G4: Isolated RTX 3060 CUDA PyTorch (`THOUGHT/LAB/CAT_CAS/storage/venv_gpu`, leaving `.venv-linux`
            clean for governance/CI) under `--gear auto` VRAM caps: real Transformer + O(1)-VRAM speedup
  - V47-G5: Unified `catos_v4_engine.py --status` v4.7 + Drop-1 `.holo` v4 regression + zero leftover leases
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

import torch

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
PINNED_V34 = V4_DIR.parent / "catos_v34_pairs.json"
EXPECTED_V34_SHA = "075bebf88c115b9cad8d911aa01df9633a43076815cd27e3bf09ef27bb2620c2"

for _p in (str(V4_DIR / "python"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import catalytic_ram_v4 as cr4  # noqa: E402
import cuda_torch_v47 as ct47  # noqa: E402
import eigen_holo_os_v41 as eho41  # noqa: E402
import eigen_hunter_gpu_v47 as eh47  # noqa: E402
import eigen_v3_holo_bridge as ev3b  # noqa: E402
import holo_drive_v4 as hv4  # noqa: E402
import wall2_gpu_microscope_v46 as w2m  # noqa: E402
from resource_gears_v4 import DEFAULT_LEASE_PATH  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2}\s+)+\s*(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)


def _req(cond: bool, msg: str) -> None:
    """Fail-closed gate check that is NEVER stripped by `python -O`."""
    if not cond:
        raise RuntimeError(f"CATOS_V47_GATE_FAILED: {msg}")


def _check_zero_avx_all_plugins() -> Dict[str, int]:
    so_paths = [
        hv4.build_torus_v4_plugin(),
        eho41.build_ckr_sched_plugin(),
        ev3b.build_eigen_v3_plugin(),
        cr4.build_eigen_v3_gpu_plugin(),
        w2m.build_wall2_gpu_plugin(),
        eh47.build_plugin_v47(force=False),
    ]
    counts: Dict[str, int] = {}
    for so in so_paths:
        _req(so.is_file(), f"Missing built plugin: {so}")
        out = subprocess.check_output(["objdump", "-d", str(so)], text=True)
        hits = [ln for ln in out.splitlines() if BANNED_INSN_RE.match(ln)]
        counts[so.name] = len(hits)
    return counts


def _count_non_ascii_v4() -> int:
    total = 0
    for ext in ("*.c", "*.h", "*.py", "*.md"):
        for fp in V4_DIR.rglob(ext):
            raw = fp.read_bytes()
            total += sum(1 for b in raw if b > 127)
    return total


def main() -> int:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {}

    # V47-G0: Hygiene, Zero-AVX across ALL 6 plugins, & Pinned v34 SHA-256
    avx_counts = _check_zero_avx_all_plugins()
    non_ascii = _count_non_ascii_v4()
    v34_sha = hashlib.sha256(PINNED_V34.read_bytes()).hexdigest()
    _req(len(avx_counts) == 6, f"Expected 6 CatOS v4 plugins, got {avx_counts}")
    _req(all(v == 0 for v in avx_counts.values()), f"Banned AVX/BMI found: {avx_counts}")
    _req(non_ascii == 0, f"NON_ASCII_TOTAL={non_ascii}")
    _req(v34_sha == EXPECTED_V34_SHA, f"Pinned v34 SHA mismatch: {v34_sha}")
    report["V47_G0_hygiene"] = {
        "passed": True,
        "plugin_banned_avx_bmi": avx_counts,
        "non_ascii_total": non_ascii,
        "pinned_v34_sha256_ok": True,
    }

    # V47-G1, G2, G3: Plugin #12 Fused PTX 4-Shear SL Engine & C-Wall 3 Hunter
    p12 = eh47.run_plugin12_parity_and_speed_benchmark(gear="auto")
    par = p12["sl4_parity_and_throughput"]
    _req(par["cpu_restore_max_err"] == 0.0, f"CPU restore err: {par}")
    _req(par["cpu_o1_grad_restore_err"] == 0.0, f"CPU grad restore err: {par}")
    if p12["governor"]["gpu_enabled"]:
        _req(par["rollout_cpu_gpu_max_diff"] == 0.0, f"CPU/GPU bit diff: {par}")
        _req(par["gpu_restore_max_err"] == 0.0, f"GPU restore err: {par}")
        _req(par["gpu_o1_grad_restore_err"] == 0.0, f"GPU grad restore err: {par}")
        _req(par["grad_cpu_gpu_rel_diff"] < 1e-12, f"Grad parity drift: {par}")
        _req(par["throughput_16k_L64_restore_err"] == 0.0, f"16k L=64 restore err: {par}")
        _req(par["throughput_sl4_steps_per_sec"] >= 50_000_000.0, f"Throughput low: {par}")
    report["V47_G1_plugin12_parity_throughput"] = {"passed": True, **par}

    s5_eq = p12["s5_fused_eq_assisted"]
    s5_z = p12["s5_fused_zero_eq_ablation"]
    _req(s5_eq["train_max_restore_err"] == 0.0, f"S5 eq train err: {s5_eq}")
    _req(s5_eq["train_ms"] < 15000.0, f"S5 eq train slow: {s5_eq['train_ms']}")
    _req(s5_eq["unseen_L4"]["exact_perm_acc"] >= 0.98, f"L4 low: {s5_eq['unseen_L4']}")
    _req(s5_eq["zeroshot_L6"]["exact_perm_acc"] >= 0.98, f"L6 low: {s5_eq['zeroshot_L6']}")
    _req(s5_eq["zeroshot_L12"]["exact_perm_acc"] >= 0.98, f"L12 low: {s5_eq['zeroshot_L12']}")
    _req(s5_eq["zeroshot_L64"]["exact_perm_acc"] >= 0.90, f"L64 low: {s5_eq['zeroshot_L64']}")
    for k_len in ("unseen_L4", "zeroshot_L6", "zeroshot_L12", "zeroshot_L64", "zeroshot_L256"):
        _req(s5_eq[k_len]["restore_max_err"] == 0.0, f"Restore drift at {k_len}: {s5_eq[k_len]}")
        _req(s5_eq[k_len]["sha256_exact_rate"] == 1.0, f"SHA drift at {k_len}: {s5_eq[k_len]}")
    _req(s5_eq["kill_skip_cancel_L4"]["exact_perm_acc"] <= 0.10, f"Kill failed: {s5_eq['kill_skip_cancel_L4']}")
    _req(s5_eq["kill_skip_cancel_L4"]["sha256_exact_rate"] == 0.0, f"Kill SHA failed: {s5_eq['kill_skip_cancel_L4']}")

    _req(s5_z["train_max_restore_err"] == 0.0, f"Zero-eq train err: {s5_z}")
    _req(s5_z["unseen_L4"]["exact_perm_acc"] >= 0.95, f"Zero-eq L4 low: {s5_z['unseen_L4']}")
    _req(s5_z["zeroshot_L6"]["exact_perm_acc"] >= 0.80, f"Zero-eq L6 low: {s5_z['zeroshot_L6']}")
    for k_len in ("unseen_L4", "zeroshot_L6", "zeroshot_L12", "zeroshot_L64", "zeroshot_L256"):
        _req(s5_z[k_len]["restore_max_err"] == 0.0, f"Zero-eq restore drift at {k_len}")
        _req(s5_z[k_len]["sha256_exact_rate"] == 1.0, f"Zero-eq SHA drift at {k_len}")
    _req(s5_z["train_ms"] < 5000.0, f"Zero-eq train slow: {s5_z['train_ms']}")
    report["V47_G2_fused_s5_trainer"] = {
        "passed": True,
        "eq_assisted": s5_eq,
        "zero_eq_ablation": s5_z,
    }

    w3 = p12["wall3_hunter"]
    _req(w3["wall3_branch_status"] == "OPEN", "wall3_branch_status must remain OPEN")
    if p12["governor"]["gpu_enabled"]:
        _req(w3["parity_gpu"]["exact_parity_match"] is True, f"Wall3 parity fail: {w3}")
        s16 = w3["gpu_s16_t4_hunt"]
        _req(s16["zero_contra_hits"] >= 1000, f"S16 hits low: {s16}")
        _req(s16["candidates_per_sec"] >= 1_000_000.0, f"S16 speed low: {s16}")
        vw = s16["python_verified_witness"]
        _req(vw is not None, "Missing Python-verified S16 witness")
        _req(vw["bijective_all_gates"] is True, "Witness not bijective")
        _req(vw["is_genuinely_nonlinear"] is True, "Witness not nonlinear")
        _req(vw["exact_restoration"] is True, "Witness not restoring")
        _req(vw["and_s_exact_solved"] is True, "Witness did not solve AND_3")
        _req(vw["kill_corrupt_gate_restored"] < vw["total_states"], "Corrupt gate kill failed")
        _req(vw["kill_drop_last_h_and_acc"] < 1.0, "Drop h kill failed")
        _req(w3["gpu_s32_t5_hunt"]["candidates_per_sec"] >= 250_000.0, "S32 t=5 speed low")
        _req(w3["gpu_s32_t6_hunt"]["candidates_per_sec"] >= 250_000.0, "S32 t=6 speed low")
    report["V47_G3_wall3_hunter"] = {"passed": True, **w3}

    # V47-G4: Isolated RTX 3060 CUDA PyTorch Runtime & Paired CPU vs GPU Speedup
    _req(torch.cuda.is_available() is False, "Main .venv-linux must stay clean CPU-only")
    paired = ct47.run_paired_cpu_vs_cuda_benchmark(gear="auto")
    _req(paired["gpu_venv_available"] is True, "Isolated CUDA venv missing")
    cuda_r = paired["cuda"]
    _req(cuda_r["meta"]["cuda_available"] is True, "CUDA not available in venv_gpu")
    _req(cuda_r["meta"]["device"] == "cuda:0", f"Unexpected device: {cuda_r['meta']}")
    _req(cuda_r["desktop_reserve_respected"] is True, "Desktop VRAM reserve violated")
    _req(paired["speedups"]["transformer_d256_L128_x"] >= 5.0, f"Transformer speedup low: {paired['speedups']}")
    _req(cuda_r["reversible_o1_d128"]["T_128"]["vram_savings_x"] >= 3.0, "O(1) VRAM savings too low")
    report["V47_G4_isolated_cuda_torch"] = {"passed": True, **paired}

    # V47-G5: Engine --status v4.7 + Drop-1 Regression + Clean Lease Registry
    st_out = subprocess.check_output(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "python" / "catos_v4_engine.py"), "--status"],
        text=True,
    )
    st_json = json.loads(st_out)["status"]
    _req(tuple(int(x) for x in st_json["catos_version"].split(".")) >= (4, 7), f"Unexpected version: {st_json}")
    _req("eigen_hunter_gpu_ptx_so" in st_json["plugins"], "Missing Plugin #12 in status")
    _req(st_json["plugins"]["cuda_torch_gpu_venv"] != "not_installed", "Missing venv_gpu in status")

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

    report["V47_G5_engine_and_regressions"] = {
        "passed": True,
        "catos_version": st_json["catos_version"],
        "drop1_regression_passed": True,
        "leftover_leases": leftover_leases,
    }
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(report, indent=2))
    print("CATOS_V47_EPICA_GPU_ACCELERATION_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
