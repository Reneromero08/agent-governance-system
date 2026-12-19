# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: C-Wall 4 (Constructive Probabilistic Low-Rank 3-SAT Tensor Contraction)
# BRANCH_STATUS: OPEN

"""
End-to-end C99 compilation, execution, FIPS 180-4 SHA-256 parity verification,
kill-control audit, JSON summary generation, and repo-lint check for C-Wall 4.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile


MASK64 = (1 << 64) - 1


def splitmix64_tape(seed, length):
    state = seed & MASK64
    out = bytearray()
    for _ in range(0, length, 8):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        out.extend(z.to_bytes(8, "little"))
    return bytes(out[:length])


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
            "C99 compile failed for %s:\n%s\n%s" % (src_path, res.stdout, res.stderr)
        )


def run_bin(bin_path, args=None):
    cmd = [bin_path] + (args if args else [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode, res.stdout, res.stderr


def repo_lint(base_dir):
    allowed_ext = {".c", ".py", ".json", ".md"}
    forbidden_path_token = "/working_" + "dir"
    forbidden_words = ("speed" + "up", "ga" + "in")
    required_py_header = [
        "# MOONSHOT_BRANCH: c_wall_4_weak_eth",
        "# CORE_TARGET: C-Wall 4 (Constructive Probabilistic Low-Rank 3-SAT Tensor Contraction)",
        "# BRANCH_STATUS: OPEN",
    ]
    issues = []
    for name in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, name)
        if not os.path.isfile(full):
            issues.append("unexpected non-file entry: %s" % name)
            continue
        _, ext = os.path.splitext(name)
        if ext not in allowed_ext:
            issues.append("disallowed file extension: %s" % name)
            continue
        with open(full, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            issues.append("non-ASCII bytes in: %s" % name)
            continue
        if forbidden_path_token in text:
            issues.append("forbidden path token in: %s" % name)
        if ext == ".py":
            lines = text.splitlines()
            if lines[:3] != required_py_header:
                issues.append("missing M1 header in: %s" % name)
        if ext in (".json", ".md"):
            lower = text.lower()
            for w in forbidden_words:
                if w in lower:
                    issues.append("forbidden word '%s' in: %s" % (w, name))
    return issues


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_rs_prob_3sat_tensor_contraction.c")
    p2_src = os.path.join(base_dir, "pillar2_clause_hash_tensor_pruning_3sat.c")
    p3_src = os.path.join(base_dir, "pillar3_prob_lowrank_3sat_sha256_verifier.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        rc1, out1, err1 = run_bin(p1_bin)
        if rc1 != 0:
            raise RuntimeError("pillar1 failed rc=%d: %s" % (rc1, err1))
        p1_data = json.loads(out1)

        rc2, out2, err2 = run_bin(p2_bin)
        if rc2 != 0:
            raise RuntimeError("pillar2 failed rc=%d: %s" % (rc2, err2))
        p2_data = json.loads(out2)

        rc3_ok, out3_ok, err3_ok = run_bin(p3_bin)
        if rc3_ok != 0:
            raise RuntimeError("pillar3 normal failed rc=%d: %s" % (rc3_ok, err3_ok))
        p3_ok = json.loads(out3_ok)

        rc3_corrupt, out3_corrupt, _ = run_bin(p3_bin, ["--kill-corrupt-tape"])
        if rc3_corrupt != 2:
            raise RuntimeError("pillar3 --kill-corrupt-tape expected rc=2, got %d" % rc3_corrupt)
        p3_corrupt = json.loads(out3_corrupt)

        rc3_skip, out3_skip, _ = run_bin(p3_bin, ["--kill-skip-uncompute"])
        if rc3_skip != 3:
            raise RuntimeError("pillar3 --kill-skip-uncompute expected rc=3, got %d" % rc3_skip)
        p3_skip = json.loads(out3_skip)

    # Verify bit-exact FIPS 180-4 SHA-256 parity against Python hashlib.sha256
    py_tape = splitmix64_tape(0x51A7C4A120261218, 4096)
    py_sha256 = hashlib.sha256(py_tape).hexdigest()
    sha256_parity = (
        py_sha256 == p3_ok["sha256_before"]
        and p3_ok["sha256_before"] == p3_ok["sha256_after"]
        and p3_ok["sha256_restored"] is True
        and p3_ok["witness_verified"] is True
    )
    if not sha256_parity:
        raise RuntimeError(
            "SHA-256 parity mismatch: py=%s c_before=%s c_after=%s"
            % (py_sha256, p3_ok["sha256_before"], p3_ok["sha256_after"])
        )

    if p2_data["total_parity_ok"] != p2_data["total_instances"]:
        raise RuntimeError(
            "Pillar 2 DPLL parity failure: %d/%d"
            % (p2_data["total_parity_ok"], p2_data["total_instances"])
        )

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_4_weak_eth",
        "target": "C-Wall 4 Constructive Probabilistic Low-Rank 3-SAT Tensor Contraction",
        "compiler_flags": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
        "pillar1_rs_prob_3sat_tensor_contraction": p1_data,
        "pillar2_clause_hash_tensor_pruning_3sat": p2_data,
        "pillar3_catalytic_sha256_verifier": {
            "python_hashlib_sha256": py_sha256,
            "c99_sha256_before": p3_ok["sha256_before"],
            "c99_sha256_after": p3_ok["sha256_after"],
            "bit_exact_sha256_parity": sha256_parity,
            "witness_verified": p3_ok["witness_verified"],
            "kill_controls": {
                "kill_corrupt_tape_rc": rc3_corrupt,
                "kill_corrupt_tape_restored": p3_corrupt["sha256_restored"],
                "kill_skip_uncompute_rc": rc3_skip,
                "kill_skip_uncompute_restored": p3_skip["sha256_restored"],
            },
        },
        "verdict": {
            "weak_eth_broken": False,
            "pillar1_wall": (
                "False-positive / degree-amplification wall: bounded-rank RS clause-subset "
                "tensor contraction (r <= 8, M(r) <= 256) avoids 2^n materialization, but "
                "expected false-positive assignments scale as 2^n * (7/8)^r; suppressing "
                "false positives to O(1) requires r >= n / log2(8/7) ~ 5.19n clauses, "
                "forcing rank M(r) = 2^r = 2^(Omega(n))."
            ),
            "pillar2_wall": (
                "Cross-block expander survival wall: 100% exact DPLL parity is achieved with "
                "bounded active chunk bond dimension chi <= 4096, but ~89% of random critical "
                "3-SAT clauses cross the 3-way partition, leaving intra-block survival high "
                "and total cross-block pairs growing exponentially."
            ),
            "pillar3_status": (
                "100% bit-exact FIPS 180-4 SHA-256 catalytic tape restoration verified "
                "vs Python hashlib.sha256; both kill controls exit with exact rc=2 and rc=3."
            ),
        },
    }

    summary_path = os.path.join(
        base_dir, "wall4_prob_lowrank_3sat_tensor_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint_issues = repo_lint(base_dir)
    if lint_issues:
        raise RuntimeError("Repo-lint failed:\n" + "\n".join(lint_issues))

    print("ALL_CHECKS_PASSED")
    print("SHA256_PARITY:", py_sha256)
    print("P2_DPLL_PARITY:", "%d/%d" % (p2_data["total_parity_ok"], p2_data["total_instances"]))
    print("KILL_CONTROLS: corrupt_rc=%d skip_uncompute_rc=%d" % (rc3_corrupt, rc3_skip))


if __name__ == "__main__":
    main()
