# MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
# CORE_TARGET: C-Wall 3 (Constructive Sub-4 Commutator Amortization & Amortized Block-Odometer TreeEval)
# BRANCH_STATUS: OPEN
"""
Orchestrator for C-Wall 3 Constructive Wall-Crossing Mechanism Attack:
  - Pillar 1: Sub-4 Shared-Operand UT_3(GF(2^8)) Commutator Amortization &
              Exhaustive Minimal Catalytic Word-Length Search
  - Pillar 2: Amortized Multi-Level Block-Odometer Fermat-Sum TreeEval
  - Pillar 3: Hybrid Sub-4 Commutator + Amortized Block-Odometer Verifier
              with Mandatory Kill Controls (rc=2, rc=3)
"""

import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

TAPE_BYTES = 4096
SEED_P1 = 0x20261218A1B2C3D4
SEED_P2 = 0x20261218FEEDFACE
SEED_P3 = 0x20261218CAFEBABE


def splitmix64_tape_sha256(seed: int, length: int = TAPE_BYTES) -> str:
    """Compute exact Python hashlib.sha256 of the SplitMix64 opaque tape."""
    mask = (1 << 64) - 1
    st = seed & mask
    buf = bytearray()
    while len(buf) < length:
        st = (st + 0x9E3779B97F4A7C15) & mask
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        for k in range(8):
            if len(buf) < length:
                buf.append((z >> (8 * k)) & 0xFF)
    return hashlib.sha256(bytes(buf)).hexdigest()


def compile_c99(src_path: pathlib.Path, out_bin: pathlib.Path) -> None:
    cmd = [
        "gcc",
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(src_path),
        "-o",
        str(out_bin),
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"C99 compile failed for {src_path.name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def run_bin(bin_path: pathlib.Path, args=None, expected_rc: int = 0):
    cmd = [str(bin_path)] + (args if args else [])
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    dt = time.perf_counter() - t0
    if res.returncode != expected_rc:
        raise RuntimeError(
            f"{bin_path.name} {args or []} exited rc={res.returncode} "
            f"(expected {expected_rc})\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    data = json.loads(res.stdout)
    return data, dt


def lint_directory(base_dir: pathlib.Path) -> dict:
    allowed_exts = {".c", ".py", ".json", ".md"}
    forbidden_path_token = "/" + "working_dir"
    forbidden_words = [
        re.compile(r"\bspeed" + r"up\b", re.IGNORECASE),
        re.compile(r"\bga" + r"in\b", re.IGNORECASE),
        re.compile(r"\bga" + r"ins\b", re.IGNORECASE),
    ]
    m1_headers = [
        "# MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval",
        "# CORE_TARGET: C-Wall 3 (Constructive Sub-4 Commutator Amortization & Amortized Block-Odometer TreeEval)",
        "# BRANCH_STATUS: OPEN",
    ]
    checked_files = []
    errors = []

    for entry in sorted(base_dir.iterdir()):
        if entry.is_dir():
            errors.append(f"Unexpected subdirectory: {entry.name}")
            continue
        if entry.suffix not in allowed_exts:
            errors.append(f"Disallowed file extension (possible leftover binary): {entry.name}")
            continue
        checked_files.append(entry.name)
        with open(entry, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            errors.append(f"Non-ASCII byte in {entry.name}: {exc}")
            continue
        if forbidden_path_token in text:
            errors.append(f"Forbidden absolute workspace path token in {entry.name}")
        if entry.suffix in {".json", ".md"}:
            for pat in forbidden_words:
                if pat.search(text):
                    errors.append(f"Forbidden term matching {pat.pattern} in {entry.name}")
        if entry.suffix == ".py":
            lines = text.splitlines()
            if len(lines) < 3 or lines[:3] != m1_headers:
                errors.append(f"Missing or malformed M1 header in {entry.name}")

    return {
        "passed": len(errors) == 0,
        "checked_files": checked_files,
        "errors": errors,
    }


def main() -> int:
    base_dir = pathlib.Path(__file__).resolve().parent
    p1_src = base_dir / "pillar1_sub4_commutator_algebra.c"
    p2_src = base_dir / "pillar2_amortized_block_odometer_treeeval.c"
    p3_src = base_dir / "pillar3_hybrid_sub4_odometer_verifier.c"

    py_sha_p1 = splitmix64_tape_sha256(SEED_P1)
    py_sha_p2 = splitmix64_tape_sha256(SEED_P2)
    py_sha_p3 = splitmix64_tape_sha256(SEED_P3)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        p1_bin = tmp / "pillar1"
        p2_bin = tmp / "pillar2"
        p3_bin = tmp / "pillar3"

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        p1_data, p1_sec = run_bin(p1_bin, expected_rc=0)
        p2_data, p2_sec = run_bin(p2_bin, expected_rc=0)
        p3_data, p3_sec = run_bin(p3_bin, expected_rc=0)

        kill_corrupt_data, _ = run_bin(p3_bin, ["--kill-corrupt-tape"], expected_rc=2)
        kill_uncomp_data, _ = run_bin(p3_bin, ["--kill-skip-uncompute"], expected_rc=3)

    sha_cross_check = {
        "pillar1_c99_equals_python_hashlib": (p1_data["tape_sha256_init"] == py_sha_p1),
        "pillar2_c99_equals_python_hashlib": (p2_data["tape_sha256_init"] == py_sha_p2),
        "pillar3_c99_equals_python_hashlib": (p3_data["tape_sha256_init"] == py_sha_p3),
        "pillar1_sha256": py_sha_p1,
        "pillar2_sha256": py_sha_p2,
        "pillar3_sha256": py_sha_p3,
    }
    if not all(
        [
            sha_cross_check["pillar1_c99_equals_python_hashlib"],
            sha_cross_check["pillar2_c99_equals_python_hashlib"],
            sha_cross_check["pillar3_c99_equals_python_hashlib"],
        ]
    ):
        raise RuntimeError(f"SHA-256 cross-check failed: {sha_cross_check}")

    # Compute aggregate headline metrics
    p1_runs = p1_data["shared_operand_runs"]
    best_p1_branch = min(r["effective_branching_per_layer"] for r in p1_runs)
    max_p1_reduction = max(r["call_reduction_ratio"] for r in p1_runs)

    p2_live = p2_data["live_gf4_runs"]
    p2_prime = p2_data["prime_p_regime_scaling"]
    p2_collapsed_count = sum(1 for r in p2_prime if r["regime"] == "O(b)_collapsed")
    p2_entropy_count = sum(1 for r in p2_prime if r["regime"] == "Omega(h_log_b)_entropy_bound")

    p3_runs = p3_data["hybrid_runs"]
    max_p3_clean_ratio = max(r["clean_space_reduction_ratio"] for r in p3_runs)
    max_p3_time_ratio = max(r["time_reduction_ratio"] for r in p3_runs)

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_3_f2_det_treeeval",
        "target": "C-Wall 3 Constructive Sub-4 Commutator Amortization & Amortized Block-Odometer TreeEval",
        "compilation": {
            "compiler": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
            "tempdir_only": True,
            "zero_warnings": True,
        },
        "runtime_seconds": {
            "pillar1": round(p1_sec, 4),
            "pillar2": round(p2_sec, 4),
            "pillar3": round(p3_sec, 4),
        },
        "sha256_cross_check": sha_cross_check,
        "headline_metrics": {
            "pillar1_all_exact_root": p1_data["all_exact_root"],
            "pillar1_all_sha256_restored": p1_data["all_sha256_restored"],
            "pillar1_minimal_unshared_word_length": p1_data["minimal_word_search"]["minimal_unshared_word_length"],
            "pillar1_best_effective_branching_per_layer": round(best_p1_branch, 6),
            "pillar1_max_call_reduction_ratio": round(max_p1_reduction, 6),
            "pillar2_live_configs_verified": len(p2_live),
            "pillar2_all_exact_root": p2_data["all_exact_root"],
            "pillar2_all_odometer_zeroed": p2_data["all_odometer_zeroed"],
            "pillar2_all_sha256_restored": p2_data["all_sha256_restored"],
            "pillar2_prime_collapsed_O_b_configs": p2_collapsed_count,
            "pillar2_prime_entropy_Omega_h_log_b_configs": p2_entropy_count,
            "pillar3_hybrid_configs_verified": len(p3_runs),
            "pillar3_all_exact_root": p3_data["all_exact_root"],
            "pillar3_all_sha256_restored": p3_data["all_sha256_restored"],
            "pillar3_max_clean_space_reduction_ratio": round(max_p3_clean_ratio, 6),
            "pillar3_max_time_reduction_ratio_vs_4dh": round(max_p3_time_ratio, 6),
        },
        "kill_controls": {
            "corrupt_tape": {
                "expected_rc": 2,
                "observed_rc": 2,
                "detected": kill_corrupt_data["detected"],
                "sha256_restored": kill_corrupt_data["sha256_restored"],
                "tape_sha256_after": kill_corrupt_data["tape_sha256_after"],
            },
            "skip_uncompute": {
                "expected_rc": 3,
                "observed_rc": 3,
                "detected": kill_uncomp_data["detected"],
                "sha256_restored": kill_uncomp_data["sha256_restored"],
                "exact_root_match": kill_uncomp_data["exact_root_match"],
                "tape_sha256_after": kill_uncomp_data["tape_sha256_after"],
            },
        },
        "pillar1_results": p1_data,
        "pillar2_results": p2_data,
        "pillar3_results": p3_data,
    }

    summary_path = base_dir / "wall3_sub4_commutator_and_amortized_clock_attack_summary.json"
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
        f.write("\n")

    lint_res = lint_directory(base_dir)
    if not lint_res["passed"]:
        print("LINT FAILED:", json.dumps(lint_res, indent=2), file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "status": "OK",
                "summary_file": summary_path.name,
                "headline_metrics": summary["headline_metrics"],
                "kill_controls": summary["kill_controls"],
                "runtime_seconds": summary["runtime_seconds"],
                "lint": lint_res,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
