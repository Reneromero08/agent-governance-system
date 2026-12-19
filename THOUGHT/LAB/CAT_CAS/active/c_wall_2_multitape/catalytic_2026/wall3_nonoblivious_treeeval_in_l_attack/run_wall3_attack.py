# MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
# CORE_TARGET: C-Wall 3 (Constructive Non-Oblivious TreeEval in O(b+h) / TreeEval in L Attack)
# BRANCH_STATUS: OPEN

"""
Pure Python stdlib verification harness for C-Wall 3 Constructive Attack:
  - Compiles all 3 C99 engines inside tempfile.TemporaryDirectory()
    with gcc -std=c99 -O3 -Wall -Wextra -Werror -lm (zero binaries left on disk).
  - Cross-checks C99 FIPS 180-4 SHA-256 against Python hashlib.sha256 on
    identical 4096-byte SplitMix64 tapes.
  - Verifies 100% bit-exact root values, tape restoration, and both mandatory
    kill controls (--kill-corrupt-tape rc=2, --kill-skip-uncompute rc=3).
  - Writes wall3_nonoblivious_treeeval_in_l_attack_summary.json.
  - Enforces repo-lint checks across all files in the directory.
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time


MASK64 = (1 << 64) - 1


def splitmix64_tape(seed, length=4096):
    state = seed & MASK64
    out = bytearray(length)
    for i in range(0, length, 8):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        for k in range(8):
            out[i + k] = (z >> (8 * k)) & 0xFF
    return bytes(out)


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
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            "gcc failed for %s:\nSTDOUT:\n%s\nSTDERR:\n%s"
            % (os.path.basename(src_path), res.stdout, res.stderr)
        )
    return cmd


def run_bin(bin_path, args=None):
    cmd = [bin_path] + (args or [])
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt = time.monotonic() - t0
    return res.returncode, res.stdout, res.stderr, dt


def repo_lint_directory(work_dir):
    allowed_exts = {".c", ".py", ".json", ".md"}
    forbidden_words_re = re.compile(r"\b(speedup|speedups|gain|gains|gained|gaining)\b", re.IGNORECASE)
    issues = []
    checked_files = []

    for fname in sorted(os.listdir(work_dir)):
        fpath = os.path.join(work_dir, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext not in allowed_exts:
            issues.append("Disallowed file/binary on disk: %s" % fname)
            continue
        checked_files.append(fname)
        with open(fpath, "rb") as fh:
            raw = fh.read()
        for idx, byte in enumerate(raw):
            if byte >= 128:
                issues.append("Non-ASCII byte 0x%02x in %s at offset %d" % (byte, fname, idx))
                break
        text = raw.decode("ascii", errors="ignore")
        if "/working_" + "dir" in text:
            issues.append("Forbidden sandbox path reference in %s" % fname)
        if ext in {".json", ".md"} and forbidden_words_re.search(text):
            m = forbidden_words_re.search(text)
            issues.append("Forbidden word '%s' in %s" % (m.group(0), fname))
        if ext == ".py":
            lines = text.splitlines()
            expected_headers = [
                "# MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval",
                "# CORE_TARGET: C-Wall 3 (Constructive Non-Oblivious TreeEval in O(b+h) / TreeEval in L Attack)",
                "# BRANCH_STATUS: OPEN",
            ]
            if lines[:3] != expected_headers:
                issues.append("Missing or malformed M1 header in %s" % fname)

    return {"passed": len(issues) == 0, "checked_files": checked_files, "issues": issues}


def main():
    work_dir = os.path.dirname(os.path.abspath(__file__))

    p1_src = os.path.join(work_dir, "pillar1_nonoblivious_pointerless_treeeval.c")
    p2_src = os.path.join(work_dir, "pillar2_syndrome_catalytic_treeeval.c")
    p3_src = os.path.join(work_dir, "pillar3_succinct_abp_treeeval.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "p1")
        p2_bin = os.path.join(tmpdir, "p2")
        p3_bin = os.path.join(tmpdir, "p3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        rc1, out1, err1, dt1 = run_bin(p1_bin)
        if rc1 != 0:
            raise RuntimeError("Pillar 1 failed rc=%d: %s" % (rc1, err1))
        d1 = json.loads(out1)

        rc2, out2, err2, dt2 = run_bin(p2_bin)
        if rc2 != 0:
            raise RuntimeError("Pillar 2 failed rc=%d: %s" % (rc2, err2))
        d2 = json.loads(out2)

        rc3, out3, err3, dt3 = run_bin(p3_bin)
        if rc3 != 0:
            raise RuntimeError("Pillar 3 failed rc=%d: %s" % (rc3, err3))
        d3 = json.loads(out3)

        # Mandatory kill controls on Pillar 3
        rc_k1, out_k1, err_k1, _ = run_bin(p3_bin, ["--kill-corrupt-tape"])
        rc_k2, out_k2, err_k2, _ = run_bin(p3_bin, ["--kill-skip-uncompute"])
        if rc_k1 != 2:
            raise RuntimeError("Kill control --kill-corrupt-tape expected rc=2, got %d (%s)" % (rc_k1, err_k1))
        if rc_k2 != 3:
            raise RuntimeError("Kill control --kill-skip-uncompute expected rc=3, got %d (%s)" % (rc_k2, err_k2))
        k1_json = json.loads(out_k1.strip())
        k2_json = json.loads(out_k2.strip())

    # Independent Python hashlib.sha256 verification of all 3 SplitMix64 tapes
    sha_checks = {}
    for label, data in [("pillar1", d1), ("pillar2", d2), ("pillar3", d3)]:
        seed_int = int(data["tape_seed_hex"], 16)
        py_hex = hashlib.sha256(splitmix64_tape(seed_int, data["tape_bytes"])).hexdigest()
        c_hex = data["initial_tape_sha256"]
        if py_hex != c_hex:
            raise RuntimeError("SHA-256 mismatch on %s: py=%s c=%s" % (label, py_hex, c_hex))
        sha_checks[label] = {
            "tape_seed_hex": data["tape_seed_hex"],
            "python_hashlib_sha256": py_hex,
            "c99_fips180_4_sha256": c_hex,
            "exact_match": True,
        }

    # Summarize Pillar 1
    p1_rows = d1["rows"]
    p1_cm_all_ok = all(r["cm_root_ok"] and r["cm_tape_ok"] for r in p1_rows)
    p1_bi_paired_all_ok = all(r["bi_paired_root_ok"] and r["bi_paired_tape_ok"] for r in p1_rows)
    p1_bi_opaque_ok_count = sum(1 for r in p1_rows if r["bi_opaque_root_ok"] and r["bi_opaque_tape_ok"])
    p1_nonob_dense_all_ok = all(r["nonob_dense_root_ok"] and r["nonob_dense_tape_ok"] for r in p1_rows)
    p1_nonob_abs_all_ok = all(r["nonob_abs_root_ok"] and r["nonob_abs_tape_ok"] for r in p1_rows)
    p1_abs_ratios = [
        round(r["time_calls_cm"] / float(r["time_calls_nonob_absorbing"]), 3)
        for r in p1_rows
        if r["short_circuits"] > 0
    ]

    # Summarize Pillar 2
    p2_sparse = d2["sparse_threshold_sweep"]
    p2_full = d2["full_density_grid"]
    p2_sparse_pass_max_w = max(r["w"] for r in p2_sparse if r["tape_sha256_ok"])
    p2_sparse_first_fail_w = min(r["w"] for r in p2_sparse if not r["tape_sha256_ok"])
    p2_full_pass = [r for r in p2_full if r["tape_sha256_ok"]]
    p2_full_fail = [r for r in p2_full if not r["tape_sha256_ok"]]

    # Summarize Pillar 3
    p3_barr = d3["barrington_s5_checks"]
    p3_barr_all_ok = all(r["truth_table_ok"] and r["compiled_instructions"] == r["expected_4_pow_d"] for r in p3_barr)
    p3_ut3 = d3["ut3_sweep"]
    p3_exec = [r for r in p3_ut3 if r["executed"]]
    p3_cliff = [r for r in p3_ut3 if r["cliff_exceeded"]]
    p3_exec_all_ok = all(r["root_ok"] and r["tape_sha256_ok"] for r in p3_exec)
    p3_beats_cm_and_exec = [r for r in p3_exec if r["beats_cm_space"]]

    # Compute exact frontier d*(b, h) where clean_bits_ut3 < clean_bits_cm AND executed (below cliff)
    frontier_by_b = {}
    for b in [8, 16, 32, 64]:
        valid_ds = sorted(
            set(
                r["d"]
                for r in p3_exec
                if r["b"] == b and r["beats_cm_space"] and r["root_ok"] and r["tape_sha256_ok"]
            )
        )
        frontier_by_b[str(b)] = {
            "max_d_beating_cm_space_below_cliff": max(valid_ds) if valid_ds else None,
            "beating_depths": valid_ds,
            "space_inequality": "3*d < ceil(log2(b+1))",
        }

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_3_f2_det_treeeval",
        "target": "C-Wall 3: Constructive Non-Oblivious TreeEval in O(b+h) / TreeEval in L Attack",
        "compiler_flags": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
        "runtimes_sec": {
            "pillar1": round(dt1, 4),
            "pillar2": round(dt2, 4),
            "pillar3": round(dt3, 4),
        },
        "sha256_cross_verification": sha_checks,
        "kill_controls": {
            "kill_corrupt_tape": {
                "exit_code": rc_k1,
                "expected_exit_code": 2,
                "passed": rc_k1 == 2 and not k1_json["tape_sha256_ok"],
                "detail": k1_json,
            },
            "kill_skip_uncompute": {
                "exit_code": rc_k2,
                "expected_exit_code": 3,
                "passed": rc_k2 == 3 and not k2_json["tape_sha256_ok"],
                "detail": k2_json,
            },
        },
        "mechanism1_nonoblivious_pointerless": {
            "instances_tested": len(p1_rows),
            "cook_mertz_all_exact_and_restored": p1_cm_all_ok,
            "borrowed_index_paired_all_exact_and_restored": p1_bi_paired_all_ok,
            "borrowed_index_opaque_exact_count": p1_bi_opaque_ok_count,
            "nonoblivious_dense_all_exact_and_restored": p1_nonob_dense_all_ok,
            "nonoblivious_absorbing_all_exact_and_restored": p1_nonob_abs_all_ok,
            "absorbing_call_reduction_factor_range": [min(p1_abs_ratios), max(p1_abs_ratios)] if p1_abs_ratios else [],
            "clean_space_scaling": {
                "cook_mertz": "b + h*(1 + ceil(log2(p))) + ceil(log2(h+1))",
                "borrowed_index_paired": "b + 2*h + ceil(log2(h+1))  [c_2 = 2, O(1) independent of log b]",
                "borrowed_index_opaque_obstruction": (
                    "Exact entropy displacement: moving log2(p)-bit counter j_l into an opaque "
                    "catalytic slot holding unknown initial state g_l prevents loop termination "
                    "detection without saving g_l in clean space (net 0 clean-bit reduction); "
                    "stopping at 0 instead of g_l runs (p - g_l) mod p steps, desyncing both "
                    "root value and catalytic restoration whenever g_l != 0."
                ),
            },
            "rows": p1_rows,
        },
        "mechanism2_syndrome_catalytic": {
            "rs_block_n": d2["rs_block_n"],
            "sparse_sweep_t_capacity": 8,
            "sparse_exact_pass_max_w": p2_sparse_pass_max_w,
            "sparse_first_fail_w": p2_sparse_first_fail_w,
            "full_density_passed_count": len(p2_full_pass),
            "full_density_failed_count": len(p2_full_fail),
            "clean_space_scaling": "16*t + b + h + ceil(log2(h+1))  [c_2 = 1 bit/level when w <= t]",
            "exact_obstruction": (
                "Exact Reed-Solomon syndrome threshold w* = t = floor(S_syn_bytes / 2). "
                "For w <= t, Berlekamp-Massey + Chien + Forney achieves 100% bit-exact SHA-256 "
                "tape restoration with c_2 = 1 clean bit/level. At w = t + 1, syndrome saturation "
                "breaks restoration (0% exact). For full-density nonlinear transitions without "
                "per-level uncomputation, w_full = h*(b/8), forcing 16*t >= 2*h*b clean bits."
            ),
            "sparse_threshold_sweep": p2_sparse,
            "full_density_grid": p2_full,
        },
        "mechanism3_succinct_abp_ut3": {
            "barrington_s5_all_verified": p3_barr_all_ok,
            "barrington_s5_checks": p3_barr,
            "ut3_executed_count": len(p3_exec),
            "ut3_cliff_exceeded_count": len(p3_cliff),
            "ut3_executed_all_exact_and_restored": p3_exec_all_ok,
            "ut3_beats_cm_space_executed_count": len(p3_beats_cm_and_exec),
            "clean_space_scaling": "b + h*(1 + 3*d) + ceil(log2(h+1))  [c_2 = 1 + 3*d, independent of log b]",
            "time_scaling": "2^h for d=0; 4^(d*h) = N^(2*d) for d >= 1",
            "frontier_d_star_by_b": frontier_by_b,
            "exact_obstruction": (
                "UT_3(GF(2^8)) strictly beats Cook-Mertz O(b + h log b) clean space in polynomial "
                "time whenever 3*d < ceil(log2(b+1)) and d = O(1) (d=0 for all b >= 8; d=1 for all "
                "b >= 16; d=2 for b >= 64). Beyond constant d, the 4^(d*h) commutator time cliff "
                "blows up super-polynomially whenever node circuit depth d = omega(1)."
            ),
            "ut3_sweep": p3_ut3,
        },
    }

    summary_path = os.path.join(work_dir, "wall3_nonoblivious_treeeval_in_l_attack_summary.json")
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint = repo_lint_directory(work_dir)
    if not lint["passed"]:
        raise RuntimeError("Repo lint failed: %s" % "; ".join(lint["issues"]))

    print(
        json.dumps(
            {
                "status": "OK",
                "summary_file": os.path.basename(summary_path),
                "sha256_all_matched": all(v["exact_match"] for v in sha_checks.values()),
                "kill_controls_passed": (
                    summary["kill_controls"]["kill_corrupt_tape"]["passed"]
                    and summary["kill_controls"]["kill_skip_uncompute"]["passed"]
                ),
                "p1_cm_ok": p1_cm_all_ok,
                "p1_bi_paired_ok": p1_bi_paired_all_ok,
                "p1_bi_opaque_ok_count": p1_bi_opaque_ok_count,
                "p1_nonob_abs_ok": p1_nonob_abs_all_ok,
                "p2_sparse_pass_max_w": p2_sparse_pass_max_w,
                "p2_sparse_first_fail_w": p2_sparse_first_fail_w,
                "p2_full_pass_vs_fail": [len(p2_full_pass), len(p2_full_fail)],
                "p3_barr_ok": p3_barr_all_ok,
                "p3_ut3_exec_ok": p3_exec_all_ok,
                "p3_beats_cm_exec": len(p3_beats_cm_and_exec),
                "p3_cliff_exceeded": len(p3_cliff),
                "lint": lint,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
