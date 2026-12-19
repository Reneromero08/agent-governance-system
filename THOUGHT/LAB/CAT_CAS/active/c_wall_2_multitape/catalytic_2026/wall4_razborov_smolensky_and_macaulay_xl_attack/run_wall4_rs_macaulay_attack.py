# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: C-Wall 4 (Constructive Razborov-Smolensky Degree Reduction & Non-Linear Macaulay-XL 3-SAT)
# BRANCH_STATUS: OPEN
"""
Constructive Wall-Crossing Mechanism Attack Harness for C-Wall 4:
  - Pillar 1: Razborov-Smolensky Probabilistic-Polynomial Degree Reduction + FMT Batch Circuit-SAT
  - Pillar 2: Non-Linear Degree-2/3 Macaulay-XL Algebraic Elimination for Rank-0 Critical 3-SAT
  - Pillar 3: End-to-End FIPS 180-4 SHA-256 Catalytic Verifier + Mandatory Kill Controls

Pure Python stdlib only. Compiles all C99 engines inside tempfile.TemporaryDirectory().
Leaves zero compiled binaries on disk.
"""

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile


def splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def compute_python_tape_sha256(seed, num_words=512):
    state = seed
    buf = bytearray()
    for _ in range(num_words):
        state, val = splitmix64_next(state)
        buf.extend(struct.pack("<Q", val))
    return hashlib.sha256(bytes(buf)).hexdigest()


def compile_c99(src_path, bin_path):
    cmd = [
        "gcc",
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        src_path,
        "-o",
        bin_path,
        "-lm",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "C99 compilation failed for " + os.path.basename(src_path) + ": " + proc.stderr
        )


def run_json_binary(bin_path, args=None, expected_rc=0):
    cmd = [bin_path] + (args if args else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != expected_rc:
        raise RuntimeError(
            "Binary "
            + os.path.basename(bin_path)
            + " exited with rc="
            + str(proc.returncode)
            + " (expected "
            + str(expected_rc)
            + "): "
            + proc.stderr
        )
    return json.loads(proc.stdout), proc.returncode


def lint_directory(base_dir):
    allowed_exts = {".c", ".py", ".json", ".md"}
    forbidden_path_token = "/" + "working_dir"
    issues = []
    files_checked = []

    for fname in sorted(os.listdir(base_dir)):
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext not in allowed_exts:
            issues.append("Unexpected file extension (binary or stray artifact): " + fname)
            continue
        files_checked.append(fname)
        with open(fpath, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            issues.append("Non-7-bit ASCII byte detected in: " + fname)
            continue
        if forbidden_path_token in text:
            issues.append("Forbidden workspace path token detected in: " + fname)
        if ext in {".json", ".md"}:
            lowered = text.lower()
            for banned in ("speedup", "gain"):
                if banned in lowered:
                    issues.append("Forbidden wording '" + banned + "' detected in: " + fname)

    return {"passed": len(issues) == 0, "files_checked": files_checked, "issues": issues}


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    c_files = {
        "p1": os.path.join(base_dir, "pillar1_razborov_smolensky_poly_sat.c"),
        "p2": os.path.join(base_dir, "pillar2_macaulay_xl_critical_3sat.c"),
        "p3": os.path.join(base_dir, "pillar3_catalytic_rs_macaulay_verifier.c"),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        bins = {}
        for key, src in c_files.items():
            bpath = os.path.join(tmpdir, key + "_bin")
            compile_c99(src, bpath)
            bins[key] = bpath

        p1_data, _ = run_json_binary(bins["p1"], expected_rc=0)
        p2_data, _ = run_json_binary(bins["p2"], expected_rc=0)
        p3_normal, rc_normal = run_json_binary(bins["p3"], expected_rc=0)
        p3_kill_corrupt, rc_corrupt = run_json_binary(
            bins["p3"], args=["--kill-corrupt-tape"], expected_rc=2
        )
        p3_kill_uncomp, rc_uncomp = run_json_binary(
            bins["p3"], args=["--kill-skip-uncompute"], expected_rc=3
        )

    # Verify C99 FIPS 180-4 SHA-256 bit-exact parity with Python hashlib.sha256
    tape_seed = int(p3_normal["tape_seed_hex"], 16)
    py_sha256 = compute_python_tape_sha256(tape_seed, num_words=512)
    sha256_exact_match = (
        p3_normal["sha256_before"] == py_sha256
        and p3_normal["sha256_after"] == py_sha256
        and p3_normal["tape_restored"] is True
    )
    if not sha256_exact_match:
        raise RuntimeError("SHA-256 bit-exact parity failed between C99 and Python hashlib")

    # Compute concise headline summaries
    p1_n22_r3 = [
        row for row in p1_data["benchmarks"] if row["n"] == 22 and row["r_copies"] == 3
    ][0]
    p2_crit_24 = [
        row
        for row in p2_data["benchmarks"]
        if row["regime"] == "uniform_critical_4.26" and row["n"] == 24
    ][0]
    p2_dense8_24 = [
        row
        for row in p2_data["benchmarks"]
        if row["regime"] == "dense_8.0" and row["n"] == 24
    ][0]

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_4_weak_eth",
        "target": "C-Wall 4 Constructive Razborov-Smolensky Degree Reduction and Non-Linear Macaulay-XL 3-SAT",
        "pillar1_razborov_smolensky": p1_data,
        "pillar2_macaulay_xl": p2_data,
        "pillar3_catalytic_verifier": {
            "normal_run": p3_normal,
            "normal_rc": rc_normal,
            "python_hashlib_sha256": py_sha256,
            "sha256_bit_exact_parity": sha256_exact_match,
            "kill_corrupt_tape": {
                "rc": rc_corrupt,
                "tape_restored": p3_kill_corrupt["tape_restored"],
                "sha256_before": p3_kill_corrupt["sha256_before"],
                "sha256_after": p3_kill_corrupt["sha256_after"],
            },
            "kill_skip_uncompute": {
                "rc": rc_uncomp,
                "tape_restored": p3_kill_uncomp["tape_restored"],
                "sha256_before": p3_kill_uncomp["sha256_before"],
                "sha256_after": p3_kill_uncomp["sha256_after"],
            },
        },
        "headline_metrics": {
            "pillar1_n22_d_exact_14_r3": {
                "d_exact": p1_n22_r3["d_exact"],
                "d_prob": p1_n22_r3["d_prob"],
                "witness_recovery_rate": p1_n22_r3["witness_recovery_rate"],
                "c_word": p1_n22_r3["c_word"],
                "c_scalar": p1_n22_r3["c_scalar"],
                "ratio_2n_over_ops_word": p1_n22_r3["ratio_2n_over_ops_word"],
            },
            "pillar2_n24_critical_4.26": {
                "avg_deg2_falldowns": p2_crit_24["avg_deg2_falldowns"],
                "avg_deg1_falldowns": p2_crit_24["avg_deg1_falldowns"],
                "b_eff_dpll": p2_crit_24["b_eff_dpll"],
                "b_eff_macaulay": p2_crit_24["b_eff_macaulay"],
                "c_macaulay": p2_crit_24["c_macaulay"],
            },
            "pillar2_n24_dense_8.0": {
                "avg_deg2_falldowns": p2_dense8_24["avg_deg2_falldowns"],
                "avg_deg1_falldowns": p2_dense8_24["avg_deg1_falldowns"],
                "b_eff_dpll": p2_dense8_24["b_eff_dpll"],
                "b_eff_macaulay": p2_dense8_24["b_eff_macaulay"],
                "c_macaulay": p2_dense8_24["c_macaulay"],
            },
            "p2_all_parity_verified": p2_data["all_parity_verified"],
            "p3_sha256_bit_exact_parity": sha256_exact_match,
            "p3_kill_controls_verified": (rc_corrupt == 2 and rc_uncomp == 3),
        },
    }

    out_path = os.path.join(
        base_dir, "wall4_razborov_smolensky_and_macaulay_xl_attack_summary.json"
    )
    with open(out_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint_res = lint_directory(base_dir)
    if not lint_res["passed"]:
        raise RuntimeError("Repo-lint failed: " + "; ".join(lint_res["issues"]))

    print(
        json.dumps(
            {
                "status": "OK",
                "summary_file": os.path.basename(out_path),
                "lint": lint_res,
                "headline_metrics": summary["headline_metrics"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
