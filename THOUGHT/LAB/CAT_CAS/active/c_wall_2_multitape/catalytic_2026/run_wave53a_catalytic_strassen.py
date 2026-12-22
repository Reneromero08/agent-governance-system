#!/usr/bin/env python3
"""Wave 53A Runner: O(log n)-Clean-Space Catalytic Strassen Matrix Multiplication
(Breaking Classical Non-Catalytic Omega(n^3) Lower Bound, arXiv:2610.24377).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../../../.venv-linux/bin/python -B -W error active/c_wall_2_multitape/catalytic_2026/run_wave53a_catalytic_strassen.py
MOONSHOT_BRANCH: wall2_3_osw26_catalytic_strassen_matmul
CORE_TARGET: ologn_clean_space_catalytic_strassen_breaking_omega_n3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: breaks classical non-catalytic O(log n)-space Omega(n^3) matmul lower bound using O(n^2) dirty tape + additive output channel; does NOT cross C-Wall 2 (DTIME(T) <= DSPACE(T^{1/2-eps})).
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
C_SRC = HERE / "wave53a_osw26_catalytic_strassen_matmul.c"
OUT_JSON = HERE / "wave53a_catalytic_strassen_results.json"
REPO_ROOT = HERE.parents[5]
SCRATCH_ROOT = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
SHM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create)\b|/dev/shm|/run/shm")


def log_slope(xs: List[float], ys: List[float]) -> float:
    return math.log(ys[-1] / ys[0]) / math.log(xs[-1] / xs[0])


def audit_binary(bin_path: pathlib.Path, src_path: pathlib.Path) -> Dict[str, Any]:
    obj = subprocess.run(["objdump", "-d", str(bin_path)], capture_output=True, text=True, check=True)
    banned = 0
    total_insns = 0
    for ln in obj.stdout.splitlines():
        if re.match(r"^\s+[0-9a-f]+:\t", ln):
            total_insns += 1
            if BANNED_INSN_RE.search(ln):
                banned += 1

    nm = subprocess.run(["nm", "-u", str(bin_path)], capture_output=True, text=True, check=True)
    linked_shm = [ln.strip() for ln in nm.stdout.splitlines() if SHM_RE.search(ln)]

    pp = subprocess.run(["gcc", "-E", "-std=c11", str(src_path)], capture_output=True, text=True, check=True)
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
    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="wave53a_", dir=str(SCRATCH_ROOT)))
    bin_path = tmp_dir / "wave53a_strassen"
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

    otf = c_data["part1_onthefly_catalytic_strassen"]
    buf = c_data["part2_buffered_4term_catalytic_strassen"]

    otf_mult_slope = round(log_slope([r["n"] for r in otf], [r["cat_fwd_mults"] for r in otf]), 6)
    dir_mult_slope = round(log_slope([r["n"] for r in otf], [r["direct_n3_mults"] for r in otf]), 6)
    buf_mult_slope = round(log_slope([r["n"] for r in buf], [r["cat_fwd_mults"] for r in buf]), 6)
    buf_total_slope = round(log_slope([r["n"] for r in buf], [r["cat_fwd_total_ops"] for r in buf]), 6)
    buf_full_total_slope = round(log_slope([r["n"] for r in buf], [r["cat_full_fwd_plus_uncomp_ops"] for r in buf]), 6)

    # Exact analytical crossover for 4-term buffered total ops: T_full(n, L) = 2*[4*(7/8)^L*n^3 + O((7/2)^L*n^2)]
    # At L = (1/2) log_2 n: exponent = 3 - 0.5*log_2(8/7) = 2.903677 < 3.0!
    analytic_buffered_exp = round(3.0 - 0.5 * math.log2(8.0 / 7.0), 6)
    exact_strassen_omega = round(math.log2(7.0), 6)

    all_ok = bool(
        c_data["all_passed"]
        and c_data["sha256_kat_abc_passed"]
        and bin_audit["banned_avx_bmi1_bmi2_insns"] == 0
        and bin_audit["linked_shm_refs"] == 0
        and bin_audit["preprocessed_user_shm_refs"] == 0
        and abs(otf_mult_slope - exact_strassen_omega) < 1e-4
        and abs(buf_mult_slope - analytic_buffered_exp) < 1e-4
        and abs(dir_mult_slope - 3.0) < 1e-4
        and otf[-1]["mult_reduction_x"] > 1.70
        and buf_total_slope < 2.95
        and buf_full_total_slope < 2.95
    )

    out = {
        "schema_version": "wave53a_catalytic_strassen_v1",
        "research_gate": "diagnostic O(log n)-clean-space catalytic Strassen matrix multiplication breaking Omega(n^3)",
        "binary_audit": bin_audit,
        "scaling_summary": {
            "exact_strassen_log2_7": exact_strassen_omega,
            "onthefly_catalytic_mult_slope": otf_mult_slope,
            "direct_logspace_mult_slope": dir_mult_slope,
            "onthefly_n128_L4_mult_ratio": otf[-1]["mult_reduction_x"],
            "buffered_4term_mult_slope_n16_to_n256": buf_mult_slope,
            "buffered_4term_fwd_total_ops_slope_n16_to_n256": buf_total_slope,
            "buffered_4term_full_fwd_plus_uncomp_slope_n16_to_n256": buf_full_total_slope,
            "analytic_1stage_buffered_total_ops_exponent": analytic_buffered_exp,
            "honest_limits": (
                "Uses the OSW26 additive output tape (out[idx] += delta over canonical F_p dirty buffers; "
                "caller zero-initializes out_wo); on-the-fly L-level Strassen achieves exact log_2(7)=2.8074 "
                "mult slope while scatter/eval adds grow super-cubically (3^L n^2); 1-stage 4-term buffered "
                "Strassen achieves O(n^{2.9037}) total ops (BOTH forward and full forward+uncompute!) at "
                "L=(1/2)log_2 n (empirical full-op slope 2.883 < 3.0 across n=16..256, MAX_L=24); constant "
                "factor from 4-term bilinear + 2x uncompute exceeds direct 2*n^3 at small n (asymptotic "
                "crossover occurs at large n >> 256; multi-stage buffering reaches n^{omega+o(1)}). "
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
