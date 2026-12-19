# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 2 (Constructive Grammar/LZ77-Compressed Williams TIME[t] Simulation & Catalytic TreeEval)
# BRANCH_STATUS: OPEN
"""
Driver and verifier for C-Wall 2 Constructive Grammar/LZ77-Compressed Williams
TIME[t] Simulation and Catalytic TreeEval attack.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile


def splitmix64_tape(length: int = 4096) -> bytes:
    """Generate the exact 4,096-byte SplitMix64 catalytic tape in Python."""
    mask = (1 << 64) - 1
    x = 0x9E3779B97F4A7C15
    out = bytearray(length)
    for i in range(0, length, 8):
        x = (x + 0x9E3779B97F4A7C15) & mask
        z = x
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        v = (z ^ (z >> 31)) & mask
        for b in range(8):
            if i + b < length:
                out[i + b] = (v >> (8 * b)) & 0xFF
    return bytes(out)


def compile_c99(src_path: str, bin_path: str) -> None:
    """Compile a C99 pillar with strict warnings and -Werror."""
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
        raise RuntimeError(f"Compilation failed for {src_path}:\n{res.stderr}")


def run_bin(bin_path: str, args=None, expected_rc: int = 0) -> dict:
    """Execute a compiled binary, assert return code, and parse JSON stdout."""
    cmd = [bin_path] + (args or [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != expected_rc:
        raise RuntimeError(
            f"Unexpected rc={res.returncode} (expected {expected_rc}) for {cmd}:\n"
            f"stdout={res.stdout}\nstderr={res.stderr}"
        )
    return json.loads(res.stdout)


def repo_lint_check(base_dir: str) -> dict:
    """Enforce 7-bit ASCII, no forbidden path leaks, allowed extensions, and M1 headers."""
    allowed_exts = {".c", ".py", ".json", ".md"}
    checked_files = []
    errors = []
    forbidden_path = "/" + "working_dir"

    for fname in sorted(os.listdir(base_dir)):
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext not in allowed_exts:
            errors.append(f"Disallowed file extension: {fname}")
            continue
        checked_files.append(fname)
        with open(fpath, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            errors.append(f"Non-ASCII bytes found in {fname}")
            continue
        if forbidden_path in text:
            errors.append(f"Forbidden workspace path found in {fname}")
        if ext == ".py":
            lines = text.splitlines()
            if len(lines) < 3 or not lines[0].startswith("# MOONSHOT_BRANCH:"):
                errors.append(f"Missing M1 header in {fname}")
        if ext in {".json", ".md"}:
            lower = text.lower()
            for bad_word in ("speedup", "gain"):
                if bad_word in lower:
                    errors.append(f"Forbidden word '{bad_word}' in {fname}")

    return {
        "passed": len(errors) == 0,
        "checked_files": checked_files,
        "errors": errors,
    }


def main() -> int:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(os.path.join(base_dir, "pillar1_grammar_compressed_williams_tm.c"), p1_bin)
        compile_c99(os.path.join(base_dir, "pillar2_catalytic_compressed_treeeval_tm.c"), p2_bin)
        compile_c99(os.path.join(base_dir, "pillar3_grammar_williams_sha256_verifier.c"), p3_bin)

        p1_data = run_bin(p1_bin, expected_rc=0)
        p2_data = run_bin(p2_bin, expected_rc=0)
        p3_clean = run_bin(p3_bin, expected_rc=0)
        p3_kill_corrupt = run_bin(p3_bin, ["--kill-corrupt-tape"], expected_rc=2)
        p3_kill_uncompute = run_bin(p3_bin, ["--kill-skip-uncompute"], expected_rc=3)

    # Independent Python hashlib.sha256 verification of the 4,096-byte SplitMix64 tape
    py_tape = splitmix64_tape(4096)
    py_sha256 = hashlib.sha256(py_tape).hexdigest()

    sha_bit_exact = (
        p3_clean["sha256_before"] == py_sha256
        and p3_clean["sha256_after"] == py_sha256
        and p3_clean["sha256_match"] == 1
    )
    if not sha_bit_exact:
        raise RuntimeError(
            f"SHA-256 mismatch: C={p3_clean['sha256_before']} vs Py={py_sha256}"
        )

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_2_multitape",
        "attack_name": "wall2_grammar_compressed_williams_tm_attack",
        "pillar1_grammar_compressed_williams_tm": p1_data,
        "pillar2_catalytic_compressed_treeeval_tm": p2_data,
        "pillar3_sha256_verifier": {
            "python_hashlib_sha256": py_sha256,
            "c99_sha256_before": p3_clean["sha256_before"],
            "c99_sha256_after": p3_clean["sha256_after"],
            "bit_exact_match": sha_bit_exact,
            "tm_exact_count": p3_clean["tm_exact_count"],
            "family_count": p3_clean["family_count"],
            "family_output_sha256": p3_clean["family_output_sha256"],
            "kill_controls": {
                "kill_corrupt_tape_rc": 2,
                "kill_corrupt_tape_detected": p3_kill_corrupt["sha256_match"] == 0,
                "kill_skip_uncompute_rc": 3,
                "kill_skip_uncompute_detected": p3_kill_uncompute["sha256_match"] == 0,
            },
        },
        "remaining_gap": (
            "Grammar/LZ77-compressed block-transcript simulation and catalytic TreeEval "
            "break beta < 0.5 and Pi_comp < 1 on structured/compressible multitape TM "
            "families, but incompressible adversarial_feistel_tm traces enforce "
            "beta >= 0.5 and Pi_comp >= 1. Unconditional TIME[t] <= SPACE[o(sqrt(t log t))] "
            "requires a compression or algebraic-evaluation mechanism that operates "
            "below Kolmogorov/Shannon entropy on arbitrary incompressible traces."
        ),
    }

    summary_path = os.path.join(
        base_dir, "wall2_grammar_compressed_williams_tm_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint = repo_lint_check(base_dir)
    if not lint["passed"]:
        raise RuntimeError(f"Repo lint failed: {lint['errors']}")

    print(json.dumps({"status": "PASS", "sha256_bit_exact": sha_bit_exact, "lint": lint}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
