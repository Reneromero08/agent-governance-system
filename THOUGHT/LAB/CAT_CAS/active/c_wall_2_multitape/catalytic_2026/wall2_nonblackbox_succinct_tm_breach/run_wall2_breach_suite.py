# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 2 (Constructive Non-Black-Box Succinct TM Composition & S_cat*S_clean < T Attack)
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
        "# CORE_TARGET: C-Wall 2 (Constructive Non-Black-Box Succinct TM Composition & S_cat*S_clean < T Attack)",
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

        compile_c99(base_dir, "pillar1_nonblackbox_tm_composition.c", exe_p1)
        compile_c99(base_dir, "pillar2_head_trajectory_dag_folding.c", exe_p2)
        compile_c99(base_dir, "pillar3_catalytic_succinct_tm_verifier.c", exe_p3)

        p1_out = subprocess.check_output([exe_p1], text=True)
        p1_data = json.loads(p1_out)

        p2_out = subprocess.check_output([exe_p2], text=True)
        p2_data = json.loads(p2_out)

        p3_out = subprocess.check_output([exe_p3], text=True)
        p3_data = json.loads(p3_out)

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
        and p2_data["all_bit_exact"]
        and p3_data["all_bit_exact"]
        and p3_data["all_sha256_restored"]
        and sha256_c_equals_python
        and kill_corrupt_ok
        and kill_skip_ok
    ):
        sys.stderr.write("Verification failure detected.\n")
        sys.exit(1)

    breach_highlights = {}
    for m1, m2, m3 in zip(p1_data["machines"], p2_data["machines"], p3_data["machines"]):
        name = m1["name"]
        r1_max = m1["runs"][-1]
        r2_max = m2["runs"][-1]
        r3_max = m3["runs"][-1]
        breach_highlights[name] = {
            "T_max": r1_max["T"],
            "pillar1_fitted_beta": m1["fitted_beta"],
            "pillar1_S_clean_over_sqrt_TlogT": r1_max["S_clean_over_sqrt_TlogT"],
            "pillar1_Pi_T": r1_max["Pi_T"],
            "pillar1_anf_deg": r1_max["anf_deg"],
            "pillar1_breached_Pi_lt_1": r1_max["Pi_T"] < 1.0,
            "pillar1_breached_sub_williams_beta": m1["fitted_beta"] < 0.5,
            "pillar2_fitted_beta": m2["fitted_beta"],
            "pillar2_M_eff_over_T_div_B": r2_max["M_eff_over_T_div_B"],
            "pillar2_S_clean_over_sqrt_TlogT": r2_max["S_clean_over_sqrt_TlogT"],
            "pillar2_Pi_T": r2_max["Pi_T"],
            "pillar2_breached_sub_williams_beta": m2["fitted_beta"] < 0.5,
            "pillar3_S_clean_bits": r3_max["S_clean_bits"],
            "pillar3_S_cat_bits": r3_max["S_cat_bits"],
            "pillar3_Pi_T": r3_max["Pi_T"],
            "pillar3_clean_compression_ratio_vs_williams": r3_max["clean_compression_ratio_vs_williams"],
        }

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_2_multitape",
        "core_target": "C-Wall 2 (Constructive Non-Black-Box Succinct TM Composition & S_cat*S_clean < T Attack)",
        "verification": {
            "pillar1_all_bit_exact": p1_data["all_bit_exact"],
            "pillar2_all_bit_exact": p2_data["all_bit_exact"],
            "pillar3_all_bit_exact": p3_data["all_bit_exact"],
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
        "breach_highlights": breach_highlights,
        "pillar1_nonblackbox_tm_composition": p1_data,
        "pillar2_head_trajectory_dag_folding": p2_data,
        "pillar3_catalytic_succinct_tm_verifier": p3_data,
    }

    summary_path = os.path.join(base_dir, "wall2_nonblackbox_succinct_tm_breach_summary.json")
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
    for name, h in breach_highlights.items():
        print(
            f"  {name:32s} | P1 beta={h['pillar1_fitted_beta']:.4f} "
            f"S_c/W={h['pillar1_S_clean_over_sqrt_TlogT']:.4f} Pi={h['pillar1_Pi_T']:.4f} | "
            f"P2 beta={h['pillar2_fitted_beta']:.4f} M_eff/M={h['pillar2_M_eff_over_T_div_B']:.3f} | "
            f"P3 comp_ratio={h['pillar3_clean_compression_ratio_vs_williams']:.2f}x"
        )


if __name__ == "__main__":
    main()
