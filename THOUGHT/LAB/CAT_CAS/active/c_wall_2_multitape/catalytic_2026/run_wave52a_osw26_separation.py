#!/usr/bin/env python3
"""Wave 52A Runner: arXiv:2610.24377 Catalytic O(n log n) NTT, Zero-Output-Tape 1-Bit ED_n
(Breaking CW-07 Omega(n^2) on Bounded Universe), and O(|C| * 2^d) Layered Catalytic Circuits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../../../.venv-linux/bin/python -B -W error active/c_wall_2_multitape/catalytic_2026/run_wave52a_osw26_separation.py
MOONSHOT_BRANCH: wall2_3_branch2_osw26_catalytic_ed_n_and_ntt
CORE_TARGET: break_cw07_omega_n2_ed_n_and_dft_timespace_lower_bounds_with_ologn_clean_space
BRANCH_STATUS: OPEN
OFF_MOONSHOT: breaks classical T*S = Omega(n^2) DFT and bounded-universe (U=2n) 1-bit ED_n using O(log n) clean space + linear dirty tape; does NOT cross C-Wall 2 (DTIME(T) <= DSPACE(T^{1/2-eps})) on core_wall2_harness.py.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import tempfile
from typing import Any, Dict, List

HERE = pathlib.Path(__file__).resolve().parent
C_SRC = HERE / "wave52a_osw26_catalytic_ntt_conv_and_layers.c"
OUT_JSON = HERE / "wave52a_osw26_separation_results.json"
REPO_ROOT = HERE.parents[5]
SCRATCH_ROOT = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
SHM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create)\b|/dev/shm|/run/shm")


def log_slope(xs: List[float], ys: List[float]) -> float:
    return math.log(ys[-1] / ys[0]) / math.log(xs[-1] / xs[0])


def audit_binary(bin_path: pathlib.Path, src_path: pathlib.Path) -> Dict[str, Any]:
    obj = subprocess.run(
        ["objdump", "-d", str(bin_path)],
        capture_output=True, text=True, check=True,
    )
    banned = 0
    total_insns = 0
    for line in obj.stdout.splitlines():
        if re.match(r"^\s+[0-9a-f]+:\t", line):
            total_insns += 1
            if BANNED_INSN_RE.search(line):
                banned += 1

    nm = subprocess.run(
        ["nm", "-u", str(bin_path)],
        capture_output=True, text=True, check=True,
    )
    linked_shm = [ln.strip() for ln in nm.stdout.splitlines() if SHM_RE.search(ln)]

    pp = subprocess.run(
        ["gcc", "-E", "-std=c11", str(src_path)],
        capture_output=True, text=True, check=True,
    )
    user_shm = []
    in_sys = False
    for ln in pp.stdout.splitlines():
        if ln.startswith("# "):
            in_sys = ('"/usr/' in ln) or ('"/lib/' in ln)
            continue
        if not in_sys and SHM_RE.search(ln):
            user_shm.append(ln.strip())

    return {
        "total_insns": total_insns,
        "banned_avx_bmi1_bmi2_insns": banned,
        "linked_shm_refs": len(linked_shm),
        "preprocessed_user_shm_refs": len(user_shm),
    }


def main() -> int:
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="wave52a_", dir=str(SCRATCH_ROOT)))
    bin_path = tmp_dir / "wave52a_osw26"
    try:
        cmd = [
            "gcc", "-O3", "-std=c11",
            "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
            "-Wall", "-Wextra", "-Werror",
            str(C_SRC), "-o", str(bin_path),
        ]
        subprocess.run(cmd, check=True)
        bin_audit = audit_binary(bin_path, C_SRC)
        run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        c_data = json.loads(run.stdout)
    finally:
        if bin_path.exists():
            bin_path.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()

    dft_rows = c_data["part1_catalytic_dft_vs_direct"]
    ed_rows = c_data["part2_zero_output_tape_ed_n_cw07"]
    lay_rows = c_data["part3_layered_circuit_2d"]

    dft_cat_slope = round(log_slope([r["n"] for r in dft_rows], [r["cat_ops"] for r in dft_rows]), 4)
    dft_dir_slope = round(log_slope([r["n"] for r in dft_rows], [r["direct_logspace_ops"] for r in dft_rows]), 4)
    ed_cat_slope = round(log_slope([r["n"] for r in ed_rows], [r["cat_ops"] for r in ed_rows]), 4)
    ed_dir_slope = round(log_slope([r["n"] for r in ed_rows], [r["direct_logspace_ops"] for r in ed_rows]), 4)

    # Check exact recurrence T(d) = 3 * 2^{d-1} - 2 layer sweeps (converging monotonically to 2.0x, NOT 4.0x!)
    lay_ratios = [
        round(lay_rows[i]["ops_fwd"] / lay_rows[i - 1]["ops_fwd"], 4)
        for i in range(1, len(lay_rows))
    ]
    lay_closed_form_exact = all(
        r["ops_fwd"] == (3 * (1 << (r["depth"] - 1)) - 2) * r["wires"] * (2 * 4 + 1)
        for r in lay_rows
    )

    all_ok = bool(
        c_data["all_passed"]
        and c_data["sha256_kat_abc_passed"]
        and bin_audit["banned_avx_bmi1_bmi2_insns"] == 0
        and bin_audit["linked_shm_refs"] == 0
        and bin_audit["preprocessed_user_shm_refs"] == 0
        and dft_cat_slope < 1.25
        and dft_dir_slope > 1.95
        and ed_cat_slope < 1.25
        and ed_dir_slope > 1.95
        and lay_closed_form_exact
        and lay_ratios[-1] < 2.10
    )

    out = {
        "schema_version": "wave52a_osw26_separation_v1",
        "research_gate": "diagnostic catalytic O(log n)-clean-space time-space separation (arXiv:2610.24377)",
        "binary_audit": bin_audit,
        "scaling_summary": {
            "dft_catalytic_log_slope": dft_cat_slope,
            "dft_direct_logspace_log_slope": dft_dir_slope,
            "dft_max_n_speedup_x": dft_rows[-1]["speedup_x"],
            "ed_n_catalytic_log_slope": ed_cat_slope,
            "ed_n_direct_logspace_log_slope": ed_dir_slope,
            "ed_n_max_n_speedup_x": ed_rows[-1]["speedup_x"],
            "layered_2d_step_ratios": lay_ratios,
            "clean_workspace_model": "O(log n) scalar registers only (zero clean arrays; ED_n uses 1 saved 64-bit scalar and zero output tape)",
            "honest_limits": (
                "DFT uses the additive write-only output model (OUT += delta, never read); "
                "zero-output-tape 1-bit ED_n uses bounded universe U = 2n (for general unbounded 64-bit keys "
                "without hashing, universe size U enters M = 2*U); Part 3 proves O(|C|*2^d) for layered linear "
                "circuits (arbitrary nonlinear threshold gates without full arXiv:2610.24377 PDF remain unimplemented). "
                "Does NOT cross C-Wall 2 (DTIME(T) <= DSPACE(T^{1/2-eps}))."
            ),
        },
        "c_results": c_data,
        "all_passed": all_ok,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print(json.dumps(out["scaling_summary"], indent=2, ensure_ascii=True))
    print("BIN_AUDIT:", json.dumps(bin_audit, ensure_ascii=True))
    print("ALL_PASSED:", all_ok)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
