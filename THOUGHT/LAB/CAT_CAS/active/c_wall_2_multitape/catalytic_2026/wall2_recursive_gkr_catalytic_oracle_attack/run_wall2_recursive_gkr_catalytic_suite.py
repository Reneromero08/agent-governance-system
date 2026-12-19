# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 2 (Constructive Recursive GKR Delegated Sumcheck & Catalytic Oracle Composition)
# BRANCH_STATUS: OPEN

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile


CAT_TAPE_BYTES = 4096
CAT_TAPE_SEED = 0x20261218C47A171C
MASK64 = (1 << 64) - 1


def splitmix64_tape(seed, nbytes):
    state = seed & MASK64
    out = bytearray(nbytes)
    for i in range(0, nbytes, 8):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        for b in range(8):
            out[i + b] = (z >> (b * 8)) & 0xFF
    return bytes(out)


def compile_c99(src_dir, c_filename, out_exe):
    cmd = [
        "gcc",
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        src_dir,
        os.path.join(src_dir, c_filename),
        "-o",
        out_exe,
        "-lm",
    ]
    subprocess.run(cmd, check=True)


def run_repo_lint(base_dir):
    allowed_exts = {".c", ".h", ".py", ".json", ".md"}
    forbidden_path_token = "/" + "working_dir"
    forbidden_words_re = re.compile(
        r"\b(" + "speed" + "up" + r"|" + "ga" + "in" + r"s?)\b",
        re.IGNORECASE,
    )
    required_py_headers = [
        "# MOONSHOT_BRANCH: c_wall_2_multitape",
        "# CORE_TARGET: C-Wall 2 (Constructive Recursive GKR Delegated Sumcheck & Catalytic Oracle Composition)",
        "# BRANCH_STATUS: OPEN",
    ]

    errors = []
    checked_files = []

    for entry in sorted(os.listdir(base_dir)):
        full_path = os.path.join(base_dir, entry)
        if os.path.isdir(full_path):
            errors.append("Unexpected subdirectory found: " + entry)
            continue
        _, ext = os.path.splitext(entry)
        if ext not in allowed_exts:
            errors.append("Disallowed file or binary left on disk: " + entry)
            continue
        checked_files.append(entry)

        with open(full_path, "rb") as f:
            raw = f.read()

        non_ascii = [b for b in raw if b >= 128]
        if non_ascii:
            errors.append("Non-ASCII bytes in " + entry)
            continue

        text = raw.decode("ascii")
        if forbidden_path_token in text:
            errors.append("Forbidden absolute path token in " + entry)

        if ext in {".json", ".md"}:
            m = forbidden_words_re.search(text)
            if m:
                errors.append("Forbidden terminology in " + entry + ": " + m.group(0))

        if ext == ".py":
            lines = text.splitlines()
            if len(lines) < 3 or lines[:3] != required_py_headers:
                errors.append("Missing M1 header comments in " + entry)

    return {
        "passed": len(errors) == 0,
        "checked_files": checked_files,
        "errors": errors,
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    py_tape = splitmix64_tape(CAT_TAPE_SEED, CAT_TAPE_BYTES)
    py_sha256 = hashlib.sha256(py_tape).hexdigest()

    with tempfile.TemporaryDirectory() as tmpdir:
        exe_p1 = os.path.join(tmpdir, "pillar1")
        exe_p2 = os.path.join(tmpdir, "pillar2")
        exe_p3 = os.path.join(tmpdir, "pillar3")

        compile_c99(base_dir, "pillar1_recursive_gkr_delegated_tm.c", exe_p1)
        compile_c99(base_dir, "pillar2_catalytic_oracle_composition_tm.c", exe_p2)
        compile_c99(base_dir, "pillar3_gkr_catalytic_sha256_verifier.c", exe_p3)

        p1_data = json.loads(subprocess.check_output([exe_p1], text=True))
        p2_data = json.loads(subprocess.check_output([exe_p2], text=True))
        p3_data = json.loads(subprocess.check_output([exe_p3], text=True))

        kill_corrupt_proc = subprocess.run(
            [exe_p3, "--kill-corrupt-tape"],
            capture_output=True,
            text=True,
            check=False,
        )
        kill_corrupt_json = json.loads(kill_corrupt_proc.stdout)

        kill_skip_proc = subprocess.run(
            [exe_p3, "--kill-skip-uncompute"],
            capture_output=True,
            text=True,
            check=False,
        )
        kill_skip_json = json.loads(kill_skip_proc.stdout)

    sha256_c_equals_python = (p3_data["sha256_initial"] == py_sha256)
    kill_corrupt_ok = (
        kill_corrupt_proc.returncode == 2
        and kill_corrupt_json.get("sha256_restored") is False
    )
    kill_skip_ok = (
        kill_skip_proc.returncode == 3
        and kill_skip_json.get("sha256_restored") is False
    )

    if not (
        p1_data["all_bit_exact"]
        and p1_data["all_gkr_passed"]
        and p2_data["all_bit_exact"]
        and p2_data["all_cat_restored"]
        and p3_data["all_bit_exact"]
        and p3_data["all_gkr_passed"]
        and p3_data["all_sha256_restored"]
        and sha256_c_equals_python
        and kill_corrupt_ok
        and kill_skip_ok
    ):
        sys.stderr.write("Verification failure detected.\n")
        sys.exit(1)

    p1_highlights = {}
    for m1 in p1_data["machines"]:
        t_max_runs = [r for r in m1["runs"] if r["T"] == 16384]
        p1_highlights[m1["name"]] = {
            "T_max": 16384,
            "by_level": [
                {
                    "L": r["L"],
                    "B_top": r["B_top"],
                    "B_leaf": r["B_leaf"],
                    "tseitin_max_degree": r["tseitin_max_degree"],
                    "total_gkr_rounds": r["total_gkr_rounds"],
                    "S_ver_bits": r["S_ver_bits"],
                    "S_clean_bits": r["S_clean_bits"],
                    "S_cat_bits": r["S_cat_bits"],
                    "S_sim_bits": r["S_sim_bits"],
                    "S_ver_over_sqrt_TlogT": r["S_ver_over_sqrt_TlogT"],
                    "S_clean_over_sqrt_TlogT": r["S_clean_over_sqrt_TlogT"],
                    "S_sim_over_sqrt_TlogT": r["S_sim_over_sqrt_TlogT"],
                    "Pi_T_L": r["Pi_T_L"],
                    "time_blowup": r["time_blowup"],
                    "breached_Pi_lt_1": r["Pi_T_L"] < 1.0,
                }
                for r in t_max_runs
            ],
        }

    p2_highlights = {}
    for m2 in p2_data["machines"]:
        rmax = m2["runs"][-1]
        p2_highlights[m2["name"]] = {
            "T_max": rmax["T"],
            "L_opt": rmax["L_opt"],
            "B_chaotic_opt": rmax["B_chaotic_opt"],
            "M_blocks": rmax["M_blocks"],
            "M_structured": rmax["M_structured"],
            "M_chaotic": rmax["M_chaotic"],
            "S_clean_bits": rmax["S_clean_bits"],
            "S_cat_bits": rmax["S_cat_bits"],
            "S_clean_over_sqrt_TlogT": rmax["S_clean_over_sqrt_TlogT"],
            "Pi_T": rmax["Pi_T"],
            "recomputation_factor": rmax["recomputation_factor"],
            "fitted_beta": m2["fitted_beta"],
            "breached_S_clean_lt_sqrt_TlogT": rmax["S_clean_over_sqrt_TlogT"] < 1.0,
            "breached_Pi_lt_1": rmax["Pi_T"] < 1.0,
        }

    p3_highlights = {}
    for m3 in p3_data["machines"]:
        rmax = m3["runs"][-1]
        p3_highlights[m3["name"]] = {
            "T_max": rmax["T"],
            "L_gkr": rmax["L_gkr"],
            "M_blocks": rmax["M_blocks"],
            "S_ver_gkr_bits": rmax["S_ver_gkr_bits"],
            "S_clean_bits": rmax["S_clean_bits"],
            "S_cat_bits": rmax["S_cat_bits"],
            "S_sim_bits": rmax["S_sim_bits"],
            "S_clean_over_sqrt_TlogT": rmax["S_clean_over_sqrt_TlogT"],
            "Pi_T": rmax["Pi_T"],
            "recomputation_factor": rmax["recomputation_factor"],
            "clean_reduction_ratio_vs_williams": rmax["clean_reduction_ratio_vs_williams"],
            "gkr_all_layers_passed": rmax["gkr_all_layers_passed"],
            "sha256_restored": rmax["sha256_restored"],
        }

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_2_multitape",
        "core_target": "C-Wall 2 (Constructive Recursive GKR Delegated Sumcheck & Catalytic Oracle Composition)",
        "verification": {
            "pillar1_all_bit_exact": p1_data["all_bit_exact"],
            "pillar1_all_gkr_passed": p1_data["all_gkr_passed"],
            "pillar2_all_bit_exact": p2_data["all_bit_exact"],
            "pillar2_all_cat_restored": p2_data["all_cat_restored"],
            "pillar3_all_bit_exact": p3_data["all_bit_exact"],
            "pillar3_all_gkr_passed": p3_data["all_gkr_passed"],
            "pillar3_all_sha256_restored": p3_data["all_sha256_restored"],
            "python_hashlib_sha256_initial": py_sha256,
            "c99_sha256_initial": p3_data["sha256_initial"],
            "sha256_c99_equals_python": sha256_c_equals_python,
            "kill_controls": {
                "kill_corrupt_tape": {
                    "exit_code": kill_corrupt_proc.returncode,
                    "expected_exit_code": 2,
                    "sha256_restored": kill_corrupt_json["sha256_restored"],
                    "passed": kill_corrupt_ok,
                },
                "kill_skip_uncompute": {
                    "exit_code": kill_skip_proc.returncode,
                    "expected_exit_code": 3,
                    "sha256_restored": kill_skip_json["sha256_restored"],
                    "passed": kill_skip_ok,
                },
            },
        },
        "pillar1_highlights": p1_highlights,
        "pillar2_highlights": p2_highlights,
        "pillar3_highlights": p3_highlights,
        "pillar1_recursive_gkr_delegated_tm": p1_data,
        "pillar2_catalytic_oracle_composition_tm": p2_data,
        "pillar3_gkr_catalytic_sha256_verifier": p3_data,
    }

    summary_path = os.path.join(
        base_dir, "wall2_recursive_gkr_catalytic_oracle_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    lint_result = run_repo_lint(base_dir)
    summary["repo_lint"] = lint_result
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    if not lint_result["passed"]:
        sys.stderr.write("Repo lint failed: " + json.dumps(lint_result["errors"]) + "\n")
        sys.exit(2)

    print("ALL VERIFICATIONS AND REPO LINT PASSED.")
    print("SHA-256 (C99 == Python):", py_sha256)
    print("Kill controls: corrupt_tape rc=2, skip_uncompute rc=3 -> PASS")
    print("\n--- PILLAR 1 (Recursive GKR Delegated Sumcheck at T=16384) ---")
    for name, h in p1_highlights.items():
        print(" ", name)
        for r in h["by_level"]:
            print(
                f"    L={r['L']} B_top={r['B_top']:4d} B_leaf={r['B_leaf']:4d} "
                f"S_ver={r['S_ver_bits']:3d}b (S_ver/W={r['S_ver_over_sqrt_TlogT']:.4f}) "
                f"S_c={r['S_clean_bits']:4d}b S_cat={r['S_cat_bits']:5d}b S_sim={r['S_sim_bits']:5d}b "
                f"Pi={r['Pi_T_L']:.4f} blowup={r['time_blowup']:.2f}x"
            )
    print("\n--- PILLAR 2 (Catalytic Oracle Composition at T=32768) ---")
    for name, h in p2_highlights.items():
        print(
            f"  {name:32s} | L={h['L_opt']} B_c={h['B_chaotic_opt']:4d} "
            f"beta={h['fitted_beta']:.4f} S_c={h['S_clean_bits']:4d}b S_cat={h['S_cat_bits']:4d}b "
            f"S_c/W={h['S_clean_over_sqrt_TlogT']:.4f} Pi={h['Pi_T']:.4f} R={h['recomputation_factor']:.2f}x"
        )
    print("\n--- PILLAR 3 (End-to-End FIPS 180-4 SHA-256 Verifier at T=16384) ---")
    for name, h in p3_highlights.items():
        print(
            f"  {name:32s} | L={h['L_gkr']} S_ver={h['S_ver_gkr_bits']:3d}b S_c={h['S_clean_bits']:4d}b "
            f"S_cat={h['S_cat_bits']:4d}b S_c/W={h['S_clean_over_sqrt_TlogT']:.4f} "
            f"Pi={h['Pi_T']:.4f} R={h['recomputation_factor']:.2f}x vs_W={h['clean_reduction_ratio_vs_williams']:.2f}x"
        )


if __name__ == "__main__":
    main()
