#!/usr/bin/env python3
"""test_v46_nonabelian_wall2_microscope.py - Master Verification Suite for Move 1 + Move 2 (CatOS v4.6).

Verifies all 4 frontier upgrades end-to-end with zero LLM dependency:
  - V46-G0 (Move 2): Zero-AVX Plugin #11 `plugin_wall2_s5_gpu.so` (`0` banned AVX/BMI insns),
            100% bit-for-bit parity with immutable `core_wall2_harness.py` (`balanced_s5_pingpong`
            and `tall_skinny_treeeval`), 262,144-trajectory RTX 3060 PTX batch (forward + exact
            algebraic backward reversal, >= 100x speedup over Python), and exhaustive 65,536 w=16
            non-abelian `S_5` vs Abelian `Z_120` Wall-2 boundary microscope (`wall2_branch_status=OPEN`).
  - V46-G1 (Move 1A): `NonAbelianGroupFeistelV46` 3-shear reversible `SL` catalytic group core
            on `S_5` (order 120): unseen `L=4` + zero-shot longer `L=6, 8, 12` composition inside
            high-entropy dirty tapes (`std=4.0`), `100.0%` `0.0`-err SHA-256 restore, beating the
            Abelian bag control and passing Freeze-Tape + Raw-Dirty kill controls.
  - V46-G2 (Move 1A): Multi-step nonlinear cross-time `XOR(bit_i, bit_j)` across horizons
            `T = 4, 8, 12` inside high-entropy dirty tapes with TRUE algebraic reverse uncomputation
            during BOTH training and evaluation (`100.0%` `0.0`-err SHA-256 restore, both kill
            controls near 50% chance).
  - V46-G3 (Move 1B): Zero-LLM open-world surprise (`w_other`) -> dev-only residual synthesis ->
            contradictory candidate rejection -> `FORMALGEN` Lean 4.35 -> `EigenBuddyV3` promotion
            & poisoned rollback -> live `.holo` v4 catalytic borrow -> cold restart from disk ->
            `10/10` unseen L-functions + 5-arm causal ablation + CLI `--wall2-microscope` smoke +
            pure 7-bit ASCII + `py_compile` + untouched `catos_v34_pairs.json`.
"""
from __future__ import annotations

import hashlib
import json
import py_compile
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

V4_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = V4_DIR.parents[7]
TMP_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v46_test"
V34_PAIRS = V4_DIR.parent / "catos_v34_pairs.json"
V34_EXPECTED_SHA = "075bebf88c115b9cad8d911aa01df9633a43076815cd27e3bf09ef27bb2620c2"

if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

import eigen_v3_nonabelian_v46 as na46  # noqa: E402
import open_world_repair_v46 as ow46  # noqa: E402
import wall2_gpu_microscope_v46 as w2m  # noqa: E402

BANNED_INSN_RE = re.compile(
    r"\b(v[a-z0-9]+|ymm[0-9]+|zmm[0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)


def _count_banned_avx_bmi(so_path: Path) -> int:
    r = subprocess.run(["objdump", "-d", str(so_path)], stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
    return sum(1 for line in r.stdout.splitlines() if "\t" in line and BANNED_INSN_RE.search(line.split("\t")[-1]))


def _check_hygiene() -> Dict[str, Any]:
    files = [
        V4_DIR / "include" / "catos_wall2_gpu.h",
        V4_DIR / "plugins" / "plugin_wall2_s5_gpu.c",
        V4_DIR / "python" / "wall2_gpu_microscope_v46.py",
        V4_DIR / "python" / "eigen_v3_nonabelian_v46.py",
        V4_DIR / "python" / "open_world_repair_v46.py",
        V4_DIR / "python" / "ckr_sandbox_v42.py",
        V4_DIR / "python" / "catos_v4_engine.py",
        V4_DIR / "tests" / "test_v46_nonabelian_wall2_microscope.py",
    ]
    non_ascii = 0
    for f in files:
        non_ascii += sum(1 for b in f.read_bytes() if b >= 128)
        if f.suffix == ".py":
            py_compile.compile(str(f), doraise=True)
    v34_sha_ok = hashlib.sha256(V34_PAIRS.read_bytes()).hexdigest() == V34_EXPECTED_SHA
    return {
        "non_ascii_total": non_ascii,
        "py_compile_ok": True,
        "v34_pairs_sha_exact": v34_sha_ok,
        "passed": bool(non_ascii == 0 and v34_sha_ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # V46-G0: Move 2 RTX 3060 PTX Wall-2 S_5 & TreeEval Microscope
    print("[V46-G0] Auditing zero-AVX Plugin #11 & running RTX 3060 PTX Wall-2 S_5 / TreeEval microscope...", flush=True)
    so_path = w2m.build_wall2_gpu_plugin()
    banned_avx = _count_banned_avx_bmi(so_path)
    with w2m.Wall2GpuMicroscopeV46(gear="auto", registry_path=TMP_DIR / "v46_leases.json") as mic:
        g0_mic = mic.run_full_wall2_microscope_suite()
    g0_pass = bool(banned_avx == 0 and g0_mic["passed"])
    tp = g0_mic["throughput_262k_s5_fwd_rev"]
    print(
        f"  -> G0 passed={g0_pass} (avx={banned_avx}, backend={g0_mic['active_backend']}, "
        f"rate={tp['gpu_ptx_m_trans_per_sec']} M trans/s, speedup={tp['speedup_vs_python_x']}x vs py)",
        flush=True,
    )

    # V46-G1: Move 1A Non-Abelian S_5 4-Shear SL Catalytic Group Homomorphism
    print("[V46-G1] Training 4-shear universal SL catalytic core on non-abelian S_5 (unseen L=4 + zero-shot L=6,8,12)...", flush=True)
    g1 = na46.run_nonabelian_s5_catalytic_benchmark()
    print(
        f"  -> G1 passed={g1['passed']} (L4={g1['unseen_l4']['exact_perm_acc']}, L6={g1['zeroshot_l6_longer']['exact_perm_acc']}, "
        f"L8={g1['zeroshot_l8_longer']['exact_perm_acc']}, L12={g1['zeroshot_l12_3x_longer']['exact_perm_acc']}, "
        f"abelian_bag={g1['abelian_bag_l4_exact_perm']}, err={g1['unseen_l4']['restore_max_abs_err']})",
        flush=True,
    )

    # V46-G2: Move 1A Multi-Step Nonlinear Cross-Time XOR (T=4, 8, 12)
    print("[V46-G2] Running multi-step nonlinear cross-time XOR catalytic scaling across T = 4, 8, 12...", flush=True)
    g2 = na46.run_nonlinear_xor_horizon_benchmark()
    accs = [r["xor_acc"] for r in g2["rows"]]
    kills = [(r["kill_freeze_tape"], r["kill_skip_uncompute"]) for r in g2["rows"]]
    print(f"  -> G2 passed={g2['passed']} (T=4,8,12 xor_acc={accs}, kills={kills})", flush=True)

    # V46-G3: Move 1B Open-World Surprise -> FORMALGEN Self-Repair -> Cold Restart + CLI & Hygiene
    print("[V46-G3] Running zero-LLM open-world surprise -> FORMALGEN self-repair -> cold-restart transfer & CLI...", flush=True)
    g3_ow = ow46.run_open_world_repair_cycle_v46(TMP_DIR / "open_world", gear="auto")
    cli_r = subprocess.run(
        [sys.executable, "-B", "-O", "-W", "error", str(V4_DIR / "python" / "catos_v4_engine.py"), "--wall2-microscope"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    cli_ok = cli_r.returncode == 0 and '"wall2_branch_status": "OPEN"' in cli_r.stdout and '"passed": true' in cli_r.stdout
    hyg = _check_hygiene()
    g3_pass = bool(g3_ow["passed"] and cli_ok and hyg["passed"])
    print(
        f"  -> G3 passed={g3_pass} (repair={g3_ow['heldout_pre_repair']}->{g3_ow['heldout_post_repair_cold_restart']}, "
        f"5arm={g3_ow['causal_5arm_cold_restart']}, cli={cli_ok}, ascii={hyg['non_ascii_total'] == 0})",
        flush=True,
    )

    all_passed = bool(g0_pass and g1["passed"] and g2["passed"] and g3_pass)
    report = {
        "V46_G0_wall2_gpu_microscope": {"passed": g0_pass, "banned_avx_bmi": banned_avx, **g0_mic},
        "V46_G1_nonabelian_s5_catalytic": g1,
        "V46_G2_nonlinear_xor_horizons": g2,
        "V46_G3_open_world_repair_and_cli": {
            "passed": g3_pass,
            "open_world_repair": g3_ow,
            "cli_wall2_microscope_ok": cli_ok,
            "hygiene": hyg,
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "all_passed": all_passed,
    }
    out_json = TMP_DIR / "catos_v46_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="ascii")
    print(json.dumps({
        "V46_G0": g0_pass,
        "V46_G1": g1["passed"],
        "V46_G2": g2["passed"],
        "V46_G3": g3_pass,
        "total_elapsed_sec": report["total_elapsed_sec"],
        "report_json": str(out_json),
    }, indent=2))
    print(f"CATOS_V46_NONABELIAN_WALL2_PASSED={'YES' if all_passed else 'NO'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
