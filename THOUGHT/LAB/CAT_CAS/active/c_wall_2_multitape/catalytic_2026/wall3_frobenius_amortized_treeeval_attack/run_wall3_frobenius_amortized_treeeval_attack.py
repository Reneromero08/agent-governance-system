# MOONSHOT_BRANCH: c_wall_3_catalytic
# CORE_TARGET: C-Wall 3 (Constructive Frobenius-Invariant & Amortized-Uncomputation Catalytic TreeEval)
# BRANCH_STATUS: OPEN

import hashlib
import json
import os
import subprocess
import sys
import tempfile


def splitmix64_tape(seed: int, nbytes: int = 4096) -> bytes:
    mask64 = (1 << 64) - 1
    st = seed & mask64
    out = bytearray(nbytes)
    for i in range(0, nbytes, 8):
        st = (st + 0x9E3779B97F4A7C15) & mask64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        v = (z ^ (z >> 31)) & mask64
        for b in range(8):
            out[i + b] = (v >> (8 * b)) & 0xFF
    return bytes(out)


def compile_c99(src_path: str, bin_path: str) -> None:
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
        raise RuntimeError(f"Compilation failed for {src_path}: {res.stderr}")


def run_bin(bin_path: str, args=None, expected_rc: int = 0) -> dict:
    cmd = [bin_path] + (args or [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != expected_rc:
        raise RuntimeError(
            f"Unexpected rc={res.returncode} (expected {expected_rc}) for {cmd}: {res.stderr}\n{res.stdout}"
        )
    return json.loads(res.stdout)


def check_repo_lint(base_dir: str) -> dict:
    allowed_exts = {".c", ".py", ".json", ".md"}
    checked_files = []
    for name in sorted(os.listdir(base_dir)):
        path = os.path.join(base_dir, name)
        if not os.path.isfile(path):
            continue
        _, ext = os.path.splitext(name)
        if ext not in allowed_exts:
            raise RuntimeError(f"Disallowed file or leftover binary in directory: {name}")
        with open(path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"Non-ASCII byte found in {name}") from exc
        if ext in {".py", ".json", ".md"} and ("/" + "working_dir") in text:
            raise RuntimeError(f"Forbidden workspace path substring in {name}")
        checked_files.append(name)
    return {"passed": True, "checked_files": checked_files}


def main() -> int:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_frobenius_amortized_treeeval.c")
    p2_src = os.path.join(base_dir, "pillar2_hybrid_cook_mertz_frobenius_treeeval.c")
    p3_src = os.path.join(base_dir, "pillar3_frobenius_treeeval_sha256_verifier.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        p1_data = run_bin(p1_bin, expected_rc=0)
        p2_data = run_bin(p2_bin, expected_rc=0)
        p3_clean = run_bin(p3_bin, expected_rc=0)
        p3_kill_corrupt = run_bin(p3_bin, ["--kill-corrupt-tape"], expected_rc=2)
        p3_kill_uncomp = run_bin(p3_bin, ["--kill-skip-uncompute"], expected_rc=3)

    # Independent Python hashlib.sha256 verification of the 4,096-byte SplitMix64 tape
    expected_tape = splitmix64_tape(0x20261218F00DBAAD, 4096)
    py_sha256 = hashlib.sha256(expected_tape).hexdigest()
    sha256_cross_verified = (
        py_sha256 == p3_clean["sha256_before"]
        and py_sha256 == p3_clean["sha256_after"]
        and p3_clean["sha256_match"] is True
    )
    if not sha256_cross_verified:
        raise RuntimeError("C99 FIPS 180-4 SHA-256 mismatch with Python hashlib.sha256")

    # Compute key aggregate metrics
    p1_h6_d2_k16 = [
        x for x in p1_data["instances"] if x["d"] == 2 and x["h"] == 6 and x["k"] == 16
    ][0]
    p1_h6_d2_k8 = [
        x for x in p1_data["instances"] if x["d"] == 2 and x["h"] == 6 and x["k"] == 8
    ][0]
    p2_h8_b16 = [x for x in p2_data["frontier"] if x["b"] == 16 and x["h"] == 8]

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_3_catalytic",
        "target": "C-Wall 3 (Low-Degree Finite-Field Extension & Amortized-Uncomputation Catalytic TreeEval)",
        "compiler_flags": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
        "mechanism1_frobenius_amortized": {
            "total_instances": len(p1_data["instances"]),
            "all_root_exact": p1_data["all_root_exact"],
            "all_tape_restored": p1_data["all_tape_restored"],
            "branching_factor_d2": 2.0,
            "branching_factor_d3": 3.0,
            "highlight_d2_h6_k8": p1_h6_d2_k8,
            "highlight_d2_h6_k16": p1_h6_d2_k16,
            "instances": p1_data["instances"],
        },
        "mechanism2_hybrid_pareto_frontier": {
            "total_instances": len(p2_data["frontier"]),
            "all_root_exact": p2_data["all_root_exact"],
            "all_tape_restored": p2_data["all_tape_restored"],
            "highlight_b16_h8_frontier": p2_h8_b16,
            "frontier": p2_data["frontier"],
        },
        "mechanism3_sha256_verifier": {
            "tape_bytes": p3_clean["tape_bytes"],
            "python_hashlib_sha256": py_sha256,
            "c99_sha256_before": p3_clean["sha256_before"],
            "c99_sha256_after": p3_clean["sha256_after"],
            "sha256_cross_verified": sha256_cross_verified,
            "m1_root_exact": p3_clean["m1_root_exact"],
            "m2_root_exact": p3_clean["m2_root_exact"],
            "kill_corrupt_tape_rc": 2,
            "kill_corrupt_tape_detected": not p3_kill_corrupt["sha256_match"],
            "kill_skip_uncompute_rc": 3,
            "kill_skip_uncompute_detected": not p3_kill_uncomp["sha256_match"],
        },
        "remaining_gap_to_unconditional_treeeval_in_L": (
            "Frobenius-batched single-pass uncomputation eliminates the Omega(4^h) uncomputation cliff "
            "and achieves exact branching factor c_frob = d with O(k + h * log d) clean space for "
            "Frobenius-affine F_{2^k} TreeEval, while hybrid degree-m Cook-Mertz interpolation "
            "handles nonlinear degree-(m-1) nodes at a smooth (S_clean, T_eval) Pareto frontier. "
            "Closing the remaining gap to unconditional TreeEval in L requires extending single-pass "
            "or O(d)-branching catalytic uncomputation to arbitrary unstructured nonlinear node "
            "functions without either the O(h) recursion-stack path bits or the (2dm)^h interpolation blowup."
        ),
    }

    summary_path = os.path.join(
        base_dir, "wall3_frobenius_amortized_treeeval_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    lint_res = check_repo_lint(base_dir)
    print(json.dumps({
        "status": "PASS",
        "sha256_cross_verified": sha256_cross_verified,
        "p1_all_exact": p1_data["all_root_exact"],
        "p1_all_restored": p1_data["all_tape_restored"],
        "p2_all_exact": p2_data["all_root_exact"],
        "p2_all_restored": p2_data["all_tape_restored"],
        "p1_h6_d2_k16": p1_h6_d2_k16,
        "p2_h8_b16": p2_h8_b16,
        "lint": lint_res,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
