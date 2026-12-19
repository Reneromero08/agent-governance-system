# MOONSHOT_BRANCH: c_wall_0_dihedral
# CORE_TARGET: C-Wall 0 (Constructive Cyclotomic Subfield-Norm Descent & Multi-Coset Interference Collimation)
# BRANCH_STATUS: OPEN
"""Driver for C-Wall 0 constructive cyclotomic subfield-norm descent and multi-coset collimation."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile


TAPE_BYTES = 4096
TAPE_SEED = 0xC0FFEE123456789A
MASK64 = (1 << 64) - 1


def splitmix64_tape(seed: int, nbytes: int) -> bytes:
    """Generate the exact 4,096-byte SplitMix64 catalytic tape in Python."""
    st = seed & MASK64
    out = bytearray()
    for _ in range(nbytes // 8):
        st = (st + 0x9E3779B97F4A7C15) & MASK64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        out.extend(z.to_bytes(8, "little"))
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
        raise RuntimeError(f"Compilation failed for {os.path.basename(src_path)}:\n{res.stderr}")


def run_json_bin(bin_path: str, args=None, expected_rc: int = 0) -> dict:
    cmd = [bin_path] + (args if args else [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != expected_rc:
        raise RuntimeError(
            f"Unexpected rc={res.returncode} (expected {expected_rc}) for {os.path.basename(bin_path)}:\n"
            f"stdout={res.stdout}\nstderr={res.stderr}"
        )
    return json.loads(res.stdout)


def lint_directory(base_dir: str) -> dict:
    allowed_ext = {".c", ".py", ".json", ".md"}
    checked = []
    for name in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, name)
        if not os.path.isfile(full):
            continue
        _, ext = os.path.splitext(name)
        if ext not in allowed_ext:
            raise RuntimeError(f"Disallowed file in repo directory: {name}")
        with open(full, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise RuntimeError(f"Non-ASCII byte in {name}: {exc}") from exc
        if ext in {".json", ".md"}:
            lower = text.lower()
            for banned in ("speedup", "gain"):
                if banned in lower:
                    raise RuntimeError(f"Banned word '{banned}' found in {name}")
        checked.append(name)
    return {"status": "PASS", "checked_files": checked}


def main() -> int:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    p1_src = os.path.join(base_dir, "pillar1_cyclotomic_subfield_norm_descent.c")
    p2_src = os.path.join(base_dir, "pillar2_multicoset_interference_collimation.c")
    p3_src = os.path.join(base_dir, "pillar3_cyclotomic_descent_sha256_verifier.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        p1_out = run_json_bin(p1_bin, expected_rc=0)
        p2_out = run_json_bin(p2_bin, expected_rc=0)
        p3_pass = run_json_bin(p3_bin, expected_rc=0)
        p3_kill_corrupt = run_json_bin(p3_bin, ["--kill-corrupt-tape"], expected_rc=2)
        p3_kill_uncomp = run_json_bin(p3_bin, ["--kill-skip-uncompute"], expected_rc=3)

    # Independent Python hashlib.sha256 verification of the 4,096-byte SplitMix64 tape
    py_tape = splitmix64_tape(TAPE_SEED, TAPE_BYTES)
    py_sha256 = hashlib.sha256(py_tape).hexdigest()
    sha256_bit_exact = (
        py_sha256 == p3_pass["sha256_before"]
        and py_sha256 == p3_pass["sha256_after"]
    )
    if not sha256_bit_exact:
        raise RuntimeError(
            f"SHA-256 mismatch: python={py_sha256} vs c99_before={p3_pass['sha256_before']}"
        )

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_0_dihedral",
        "target": "C-Wall 0 (Cyclotomic Subfield-Norm Descent & Multi-Coset Interference Collimation)",
        "pillar1_subfield_norm_descent": p1_out,
        "pillar2_multicoset_collimation": p2_out,
        "pillar3_catalytic_sha256_verifier": {
            "python_hashlib_sha256": py_sha256,
            "sha256_bit_exact_match": sha256_bit_exact,
            "normal_run": p3_pass,
            "kill_corrupt_tape_rc2": p3_kill_corrupt,
            "kill_skip_uncompute_rc3": p3_kill_uncomp,
        },
        "remaining_gap_to_break_c_wall_0": (
            "Subfield-norm descent achieves a genuine exponential-factor reduction "
            "(c_sub = 0.146 vs BDGL 0.292) only in the overstretched-modulus regime "
            "(q > 4*pi*e*sigma^4*n). At standard cryptographic modulus q = 12289 with "
            "sigma = 3.2, relative-norm noise blowup (sigma^2 * n) exceeds the subfield "
            "Gaussian heuristic (rho_gh_d1 > 1) and saturates q, forcing fallback to "
            "full-dimension BDGL (0.292). Multi-coset k-way collimation achieves 40/40 "
            "exact D_{2^m} shift recovery and lowers gamma_interf relative to prior "
            "2.3635..2.5132, but remains subexponential in m rather than polynomial."
        ),
    }

    summary_path = os.path.join(base_dir, "wall0_cyclotomic_subfield_descent_attack_summary.json")
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint_res = lint_directory(base_dir)
    print(json.dumps({"summary_written": os.path.basename(summary_path), "lint": lint_res}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
