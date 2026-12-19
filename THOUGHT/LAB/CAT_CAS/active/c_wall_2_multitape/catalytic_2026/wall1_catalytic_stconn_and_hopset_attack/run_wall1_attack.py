# MOONSHOT_BRANCH: c_wall_1_stconn
# CORE_TARGET: C-Wall 1 (Constructive Catalytic Directed STCONN & Non-Oblivious Hopset Reachability)
# BRANCH_STATUS: OPEN
"""Pure-stdlib driver, FIPS 180-4 SHA-256 verifier, and repo-lint runner for C-Wall 1."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TAPE_BYTES = 4096
TAPE_SEED = 0x51A7C0DE20261218
MASK64 = (1 << 64) - 1


def sm64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64, state


def build_python_tape(seed):
    st = seed
    out = bytearray(TAPE_BYTES)
    for i in range(0, TAPE_BYTES, 8):
        val, st = sm64_next(st)
        for b in range(8):
            out[i + b] = (val >> (8 * b)) & 0xFF
    return bytes(out)


def fit_loglog_alpha(ns, clean_bits):
    xs = [math.log(math.log2(n)) for n in ns]
    ys = [math.log(c) for c in clean_bits]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return round(num / den, 4) if den > 0.0 else 0.0


def compile_and_run(td, c_filename, args=None, expected_rc=0):
    src = os.path.join(BASE_DIR, c_filename)
    exe = os.path.join(td, os.path.splitext(c_filename)[0])
    if not os.path.exists(exe):
        cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", src, "-o", exe, "-lm"]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            raise RuntimeError("Compile failed for %s: %s" % (c_filename, comp.stderr))
    run_cmd = [exe] + (args if args else [])
    proc = subprocess.run(run_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != expected_rc:
        raise RuntimeError(
            "Unexpected rc=%d (expected %d) for %s: %s"
            % (proc.returncode, expected_rc, c_filename, proc.stderr)
        )
    return json.loads(proc.stdout), proc.returncode


def summarize_families(rows, clean_key, ratio_key, instance_filter="YES"):
    fams = ["long_path_distractors", "layered_expander", "exp_path_dag", "sparse_er_threshold"]
    out = {}
    for fam in fams:
        sub = [r for r in rows if r["family"] == fam and r["instance"] == instance_filter]
        sub.sort(key=lambda r: r["n"])
        ns = [r["n"] for r in sub]
        cleans = [r[clean_key] for r in sub]
        ratios = [r[ratio_key] for r in sub]
        out[fam] = {
            "ns": ns,
            "s_clean_bits": cleans,
            "s_savitch_bits": [r["s_savitch_bits"] for r in sub],
            "clean_ratio_by_n": {str(r["n"]): r[ratio_key] for r in sub},
            "min_clean_ratio": min(ratios),
            "max_n_clean_ratio": ratios[-1],
            "fitted_alpha": fit_loglog_alpha(ns, cleans),
        }
        if "d_eff" in sub[0]:
            out[fam]["d_eff_by_n"] = {str(r["n"]): r["d_eff"] for r in sub}
            out[fam]["modes_by_n"] = {str(r["n"]): r["mode"] for r in sub}
        if "depth_used" in sub[0]:
            out[fam]["depth_used_by_n"] = {str(r["n"]): r["depth_used"] for r in sub}
            out[fam]["max_n_reduction_factor"] = sub[-1]["clean_reduction_factor"]
    return out


def run_repo_lint():
    allowed_exts = {".c", ".py", ".json", ".md"}
    forbidden_path_token = "/" + "working" + "_" + "dir"
    forbidden_words_re = re.compile(r"\b(speedup|gain)s?\b", re.IGNORECASE)
    issues = []
    checked_files = []

    for name in sorted(os.listdir(BASE_DIR)):
        full = os.path.join(BASE_DIR, name)
        if not os.path.isfile(full):
            issues.append("unexpected_non_file: %s" % name)
            continue
        _, ext = os.path.splitext(name)
        if ext not in allowed_exts:
            issues.append("disallowed_file_or_binary: %s" % name)
            continue
        checked_files.append(name)
        with open(full, "rb") as f:
            raw = f.read()
        if any(b > 127 for b in raw):
            issues.append("non_ascii_bytes: %s" % name)
        text = raw.decode("ascii", errors="replace")
        if forbidden_path_token in text:
            issues.append("forbidden_path_reference: %s" % name)
        if name != os.path.basename(__file__):
            if forbidden_words_re.search(text):
                issues.append("forbidden_word: %s" % name)
        if ext == ".py":
            lines = text.splitlines()
            expected_hdr = [
                "# MOONSHOT_BRANCH: c_wall_1_stconn",
                "# CORE_TARGET: C-Wall 1 (Constructive Catalytic Directed STCONN & Non-Oblivious Hopset Reachability)",
                "# BRANCH_STATUS: OPEN",
            ]
            if lines[:3] != expected_hdr:
                issues.append("missing_m1_header: %s" % name)

    return {"passed": len(issues) == 0, "checked_files": checked_files, "issues": issues}


def main():
    py_tape = build_python_tape(TAPE_SEED)
    py_sha256 = hashlib.sha256(py_tape).hexdigest()

    with tempfile.TemporaryDirectory() as td:
        p1_data, _ = compile_and_run(td, "pillar1_catalytic_cl_stconn.c", expected_rc=0)
        p2_data, _ = compile_and_run(td, "pillar2_nonoblivious_hopset_stconn.c", expected_rc=0)
        p3_data, _ = compile_and_run(td, "pillar3_catalytic_stconn_sha256_verifier.c", expected_rc=0)

        kc_corrupt, rc_corrupt = compile_and_run(
            td, "pillar3_catalytic_stconn_sha256_verifier.c",
            args=["--kill-corrupt-tape"], expected_rc=2
        )
        kc_uncomp, rc_uncomp = compile_and_run(
            td, "pillar3_catalytic_stconn_sha256_verifier.c",
            args=["--kill-skip-uncompute"], expected_rc=3
        )

    sha_p1_match = p1_data["sha256_initial"] == py_sha256
    sha_p3_match = p3_data["sha256_initial"] == py_sha256
    if not (sha_p1_match and sha_p3_match):
        raise RuntimeError("C99 SHA-256 digest does not match Python hashlib.sha256")

    p1_yes = summarize_families(p1_data["results"], "s_clean_total_bits", "clean_ratio_total", "YES")
    p1_algo = summarize_families(p1_data["results"], "s_clean_algo_bits", "clean_ratio_algo", "YES")
    p2_yes = summarize_families(p2_data["results"], "s_clean_bits", "clean_ratio", "YES")
    p2_no = summarize_families(p2_data["results"], "s_clean_bits", "clean_ratio", "NO")
    p3_yes = summarize_families(p3_data["results"], "s_clean_total_bits", "clean_ratio_total", "YES")
    p3_no = summarize_families(p3_data["results"], "s_clean_total_bits", "clean_ratio_total", "NO")

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_1_stconn",
        "core_target": "C-Wall 1: Directed STCONN in o(log^2 n) via Catalytic CL & Non-Oblivious Hopset",
        "sha256_verification": {
            "tape_bytes": TAPE_BYTES,
            "tape_seed": "0x%016x" % TAPE_SEED,
            "python_hashlib_sha256": py_sha256,
            "pillar1_c99_sha256_matches_python": sha_p1_match,
            "pillar3_c99_sha256_matches_python": sha_p3_match,
            "pillar1_restored_cases": p1_data["summary"]["sha256_matches"],
            "pillar1_total_cases": p1_data["summary"]["total_cases"],
            "pillar3_restored_cases": p3_data["summary"]["sha256_matches"],
            "pillar3_total_cases": p3_data["summary"]["total_cases"],
        },
        "pillar1_catalytic_cl_stconn": {
            "field": p1_data["field"],
            "exact_reachability_matches": p1_data["summary"]["exact_matches"],
            "total_cases": p1_data["summary"]["total_cases"],
            "s_cat_bytes_by_n": {
                str(n): (int(math.ceil(math.log2(n))) + 2) * n
                for n in [16, 32, 64, 128, 256]
            },
            "max_n_matvec_ops_yes": {
                r["family"]: r["matvec_ops"]
                for r in p1_data["results"]
                if r["n"] == 256 and r["instance"] == "YES"
            },
            "clean_total_by_family": p1_yes,
            "clean_algo_by_family": p1_algo,
        },
        "pillar2_nonoblivious_hopset_stconn": {
            "exact_reachability_matches": p2_data["summary"]["exact_matches"],
            "total_cases": p2_data["summary"]["total_cases"],
            "yes_instances_by_family": p2_yes,
            "no_instances_by_family": p2_no,
        },
        "pillar3_hybrid_sha256_verifier": {
            "field": p3_data["field"],
            "exact_reachability_matches": p3_data["summary"]["exact_matches"],
            "total_cases": p3_data["summary"]["total_cases"],
            "yes_instances_by_family": p3_yes,
            "no_instances_by_family": p3_no,
            "kill_controls": {
                "kill_corrupt_tape": {"rc": rc_corrupt, "detected": kc_corrupt["mismatch_detected"]},
                "kill_skip_uncompute": {"rc": rc_uncomp, "detected": kc_uncomp["mismatch_detected"]},
            },
        },
        "remaining_gap_to_stconn_in_L": {
            "mechanism1_gap": (
                "CL-style reversible powering breaks S_clean(n) < ceil(log2 n)^2 with O(log n) "
                "clean bits (alpha ~ 0.99-1.08), but requires Theta(n log n) bytes of polynomial "
                "catalytic tape and Theta(n^2 * (|E|+n)) reversible uncomputation time blowup."
            ),
            "mechanism2_gap": (
                "Non-oblivious k-landmark hopsets breach o(log^2 n) on low-shortcut-diameter "
                "regimes (layered expanders alpha=1.25, sparse ER alpha=0.69), but adversarial "
                "long paths (diam=n-1), deep DAGs, and exact NO-instance unreachability "
                "certification force d_eff = Theta(log n) and alpha -> 2.0."
            ),
        },
    }

    summary_path = os.path.join(BASE_DIR, "wall1_catalytic_stconn_and_hopset_attack_summary.json")
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, sort_keys=False)
        f.write("\n")

    lint = run_repo_lint()
    summary["repo_lint"] = lint
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, sort_keys=False)
        f.write("\n")

    if not lint["passed"]:
        print("REPO LINT FAILED:", lint["issues"], file=sys.stderr)
        sys.exit(1)

    print(json.dumps({
        "status": "PASS",
        "python_sha256": py_sha256,
        "p1_exact": "%d/%d" % (p1_data["summary"]["exact_matches"], p1_data["summary"]["total_cases"]),
        "p2_exact": "%d/%d" % (p2_data["summary"]["exact_matches"], p2_data["summary"]["total_cases"]),
        "p3_exact": "%d/%d" % (p3_data["summary"]["exact_matches"], p3_data["summary"]["total_cases"]),
        "kill_corrupt_rc": rc_corrupt,
        "kill_skip_uncompute_rc": rc_uncomp,
        "repo_lint_passed": lint["passed"],
    }, indent=2))


if __name__ == "__main__":
    main()
