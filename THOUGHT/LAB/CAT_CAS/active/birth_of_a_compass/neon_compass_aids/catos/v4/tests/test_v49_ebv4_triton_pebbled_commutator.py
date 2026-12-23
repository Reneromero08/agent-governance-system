#!/usr/bin/env python3
"""test_v49_ebv4_triton_pebbled_commutator.py - CatOS v4.9 Master Verification Suite (Fail-Closed Under -O).

Verifies CatOS v4.9 (`ebv4_turbo_v49`) with ZERO edits to `EIGEN_HOLO/` or `neo_catalytic_bridge/`:
  - V49-G0: Zero AVX/AVX2/BMI1/BMI2 across ALL 7 `.so` plugins + pure 7-bit ASCII + pinned v34 SHA-256
  - V49-G1: Fused Triton 3.6 GPU Kernel for `EigenBuddyV4` (`ContinuousShearSL4BlockV4`):
            machine-precision forward/grad parity (`< 1e-11` float64), `0.0` exact Q16 restore,
            single-launch rollout speedup & `O(1)`-VRAM algebraic reverse speedup (`>= 5x`),
            flat `0.000 MiB` tape VRAM growth across `T = 16..512`
  - V49-G2: Bennett / Williams `O(log T)` Recursive Tree-Pebbled Uncomputation:
            drop-in on unmodified `EigenBuddyV4.catalytic_lockstep_adaptive` across `T = 8..512`,
            `max_pebbles == ceil(log2(T)) + 1` (`51.2x` slot cut / `35.8x` byte cut at `T = 512`),
            `0.0` exact SHA-256 restore, 1-pebble corruption kill control detected, and
            `O(log T)` checkpointed autograd parity (`< 1e-11` float64)
  - V49-G3: True `S_clean = 0`, 0-byte-trace Differentiable `SL(2d)` Group-Commutator `[A(x), B(y)]`:
            solves linearly inseparable quadrant XOR with a STRICTLY LINEAR readout (`>= 96%`)
            while matched Abelian/additive control stays near chance (`<= 62%`), exact `0.0`
            identity annihilation (`A=I` or `B=I`), `0.0` SHA-256 restore on 8x OOD dirty tapes,
            and Freeze/Skip-Cancel kills at chance
  - V49-G4: Head-to-Head on Disjoint `768/256` `L = 5` + Zero-Shot `L = 6, 8` Adaptive `S_5`
            + Depth VRAM Race (`T = 16..512`) vs Parameter-Matched RTX 3060 `nn.TransformerEncoder`:
            Triton Oblivious `c=0` vs Pebbled `O(log T)` Lockstep vs `0`-byte-trace Lie-Commutator-Feistel
            vs Matched Irreversible Transformer (with exact `shuffle_gate` causal kills & `0.0` restore)
  - V49-G5: `EigenBuddyV4` Sealed in `.holo` v4 + Real `FORMALGEN` Lean 4.35 Certification +
            Cold Mount + `rc=-11` Cross-Tenant + `rc=-12` 1-Byte Tamper + Engine `--status` +
            Drop-1 Regression + Zero Leftover Fair-Share Leases.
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
import ebv4_turbo_v49 as eb49  # noqa: E402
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
        raise RuntimeError(f"CATOS_V49_GATE_FAILED: {msg}")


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

    # V49-G0: Hygiene across ALL 7 .so plugins + pure 7-bit ASCII + pinned v34 SHA-256
    avx_counts = _check_zero_avx_all_7_plugins()
    non_ascii = _count_non_ascii_v4()
    v34_sha = hashlib.sha256(PINNED_V34.read_bytes()).hexdigest()
    _req(len(avx_counts) == 7, f"Expected 7 plugins, got {avx_counts}")
    _req(all(v == 0 for v in avx_counts.values()), f"Banned AVX/BMI found: {avx_counts}")
    _req(non_ascii == 0, f"NON_ASCII_TOTAL={non_ascii}")
    _req(v34_sha == EXPECTED_V34_SHA, f"Pinned v34 SHA mismatch: {v34_sha}")
    report["V49_G0_hygiene"] = {
        "passed": True,
        "plugin_banned_avx_bmi": avx_counts,
        "non_ascii_total": non_ascii,
        "pinned_v34_sha256_ok": True,
    }

    # Run all 4 GPU-accelerated CatOS v4.9 pillars seamlessly under --gear auto
    res = eb49.run_v49_ebv4_turbo_suite(gear="auto", prefer_gpu_venv=True)
    meta = res["meta"]
    gpu_on = bool(meta.get("device", "").startswith("cuda"))

    # V49-G1: Fused Triton SL(2d) Q16 Kernel
    p1 = res["pillar1_triton_sl4_ebv4"]
    _req(p1["passed"] is True, f"Pillar 1 Triton failed: {p1}")
    for m_name, pr in p1["parity"].items():
        _req(pr["fwd_max_diff"] < 1e-12, f"Triton fwd parity fail ({m_name}): {pr}")
        _req(pr["grad_w_max_diff"] < 1e-11, f"Triton grad_w parity fail ({m_name}): {pr}")
        _req(pr["grad_u_max_diff"] < 1e-11, f"Triton grad_u parity fail ({m_name}): {pr}")
        _req(pr["grad_param_max_diff"] < 1e-11, f"Triton grad_param parity fail ({m_name}): {pr}")
        _req(pr["q16_restore_max_err"] == 0.0, f"Triton Q16 restore fail ({m_name}): {pr}")
    if gpu_on:
        b1 = p1["benchmarks"]
        _req(b1["q16_512x16_fwd_inv"]["triton_restore_err"] == 0.0, "Triton 512x16 restore err")
        _req(b1["train_o1_fwd_bwd_B256_T64_paeth"]["speedup_x"] >= 5.0, f"Paeth speedup low: {b1}")
        _req(b1["train_o1_fwd_bwd_B64_T64_hypernet"]["speedup_x"] >= 3.0, f"Hypernet speedup low: {b1}")
    report["V49_G1_triton_sl4_ebv4"] = p1

    # V49-G2: Bennett / Williams O(log T) Recursive Pebbled Uncomputation
    p2 = res["pillar2_pebbled_ologt"]
    _req(p2["passed"] is True, f"Pillar 2 Pebbled failed: {p2}")
    _req(p2["pebble_corrupt_kill_control"]["detected_corruption"] is True, "Pebble corruption kill failed")
    _req(p2["autograd_o_log_t_parity_T16"]["grad_param_max_diff"] < 1e-11, "Pebbled autograd parity failed")
    report["V49_G2_pebbled_ologt"] = p2

    # V49-G3: Single-Tape S_clean=0 SL(2d) Group-Commutator [A(x), B(y)] Quadrant XOR
    p3a = res["pillar3a_single_tape_commutator_xor"]
    _req(p3a["passed"] is True, f"Pillar 3A Commutator XOR failed: {p3a}")
    report["V49_G3_single_tape_commutator_xor"] = p3a

    # V49-G4: Adaptive S_5 Head-to-Head + Matched RTX 3060 Transformer VRAM Race
    p3b = res["pillar3b_adaptive_s5_and_transformer_race"]
    _req(p3b["passed"] is True, f"Pillar 3B Adaptive S5 / Transformer Race failed: {p3b}")
    report["V49_G4_adaptive_s5_and_transformer_race"] = p3b

    # V49-G5: .holo v4 + FORMALGEN Bridge + Engine --status + Drop-1 + Zero Leaked Leases
    p4 = res["pillar4_holo_formalgen_bridge"]
    _req(p4["passed"] is True, f"Pillar 4 .holo+FORMALGEN failed: {p4}")

    st_out = subprocess.check_output(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "python" / "catos_v4_engine.py"), "--status"],
        text=True,
    )
    st_json = json.loads(st_out)["status"]
    _req(tuple(int(x) for x in st_json["catos_version"].split(".")) >= (4, 9), f"Unexpected version: {st_json}")
    _req("ebv4_triton_v49_py" in st_json["plugins"], "Missing ebv4_triton_v49_py in status")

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

    report["V49_G5_holo_formalgen_and_regressions"] = {
        "passed": True,
        "holo_formalgen_bridge": p4,
        "catos_version": st_json["catos_version"],
        "drop1_regression_passed": True,
        "leftover_leases": leftover_leases,
    }
    report["meta"] = meta
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(report, indent=2))
    print("CATOS_V49_EBV4_TRITON_PEBBLED_COMMUTATOR_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
