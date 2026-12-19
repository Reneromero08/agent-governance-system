# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: C-Wall 4 (Constructive Output-Free n/3-Split Tensor Contraction & SZ Zero-Testing SAT)
# BRANCH_STATUS: OPEN

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def sm64_tape_sha256(seed: int, nbytes: int = 4096) -> str:
    mask = 0xFFFFFFFFFFFFFFFF
    state = seed & mask
    buf = bytearray()
    for _ in range(nbytes // 8):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        buf.extend(struct.pack("<Q", z))
    return hashlib.sha256(bytes(buf)).hexdigest()


def compile_c99(src_path: Path, out_path: Path) -> None:
    cmd = [
        "gcc",
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(src_path),
        "-o",
        str(out_path),
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Compilation failed for {src_path.name}:\n{res.stderr}")


def run_bin(bin_path: Path, args: list[str], expected_rc: int) -> dict:
    res = subprocess.run([str(bin_path), *args], capture_output=True, text=True, check=False)
    if res.returncode != expected_rc:
        raise RuntimeError(
            f"{bin_path.name} {' '.join(args)} returned rc={res.returncode}, "
            f"expected {expected_rc}.\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    return json.loads(res.stdout)


def lint_repo(repo_dir: Path) -> dict:
    allowed_exts = {".c", ".py", ".json", ".md"}
    checked_files = []
    errors = []
    for entry in sorted(repo_dir.iterdir()):
        if entry.is_dir():
            errors.append(f"Unexpected directory: {entry.name}")
            continue
        if entry.suffix not in allowed_exts:
            errors.append(f"Disallowed file or binary left on disk: {entry.name}")
            continue
        checked_files.append(entry.name)
        with open(entry, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            errors.append(f"Non-ASCII bytes found in {entry.name}")
            continue
        if "/working" + "_dir" in text:
            errors.append(f"Forbidden workspace path string in {entry.name}")
        if entry.suffix == ".py":
            lines = text.splitlines()
            expected_headers = [
                "# MOONSHOT_BRANCH: c_wall_4_weak_eth",
                "# CORE_TARGET: C-Wall 4 (Constructive Output-Free n/3-Split Tensor Contraction & SZ Zero-Testing SAT)",
                "# BRANCH_STATUS: OPEN",
            ]
            if len(lines) < 3 or lines[:3] != expected_headers:
                errors.append(f"Missing or mismatched M1 header in {entry.name}")
        if entry.suffix in {".json", ".md"}:
            lower = text.lower()
            for bad_word in ("speedup", "gain"):
                if bad_word in lower:
                    errors.append(f"Forbidden word '{bad_word}' in {entry.name}")
    return {
        "passed": len(errors) == 0,
        "checked_files": checked_files,
        "errors": errors,
    }


def main() -> int:
    repo_dir = Path(__file__).resolve().parent
    p1_src = repo_dir / "pillar1_output_free_tensor_sz_sat.c"
    p2_src = repo_dir / "pillar2_output_free_isolation_3sat.c"
    p3_src = repo_dir / "pillar3_catalytic_tensor_sat_verifier.c"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        p1_bin = tmp / "pillar1_bin"
        p2_bin = tmp / "pillar2_bin"
        p3_bin = tmp / "pillar3_bin"

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        p1_data = run_bin(p1_bin, [], expected_rc=0)
        p2_data = run_bin(p2_bin, [], expected_rc=0)
        p3_normal = run_bin(p3_bin, [], expected_rc=0)
        p3_kill_corrupt = run_bin(p3_bin, ["--kill-corrupt-tape"], expected_rc=2)
        p3_kill_skip = run_bin(p3_bin, ["--kill-skip-uncompute"], expected_rc=3)

    py_sha256 = sm64_tape_sha256(0x517CC1B727220A95, 4096)
    sha256_bit_exact = (
        p3_normal["initial_sha256"] == py_sha256
        and p3_normal["final_sha256"] == py_sha256
        and p3_normal["tape_restored"] is True
    )
    if not sha256_bit_exact:
        raise RuntimeError(
            f"SHA-256 mismatch: python={py_sha256}, c_init={p3_normal['initial_sha256']}, "
            f"c_final={p3_normal['final_sha256']}"
        )

    p1_all_exact = all(
        row["exact_parity_matches"] == row["instances"]
        and row["sat_witness_verified"] == row["sat_count"]
        for row in p1_data["results"]
    )
    p2_all_exact = all(
        row["dpll_parity_matches"] == row["instances"]
        for row in p2_data["results"]
    )
    if not p1_all_exact:
        raise RuntimeError("Pillar 1 exact parity or witness verification failed.")
    if not p2_all_exact:
        raise RuntimeError("Pillar 2 DPLL parity verification failed.")

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_4_weak_eth",
        "target": "C-Wall 4 (Constructive Output-Free n/3-Split Tensor Contraction & SZ Zero-Testing SAT)",
        "compiler_flags": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
        "verification": {
            "pillar1_exact_parity_and_witnesses": p1_all_exact,
            "pillar2_exact_dpll_parity": p2_all_exact,
            "pillar3_python_sha256_bit_exact": sha256_bit_exact,
            "pillar3_python_sha256": py_sha256,
            "kill_corrupt_tape_rc": p3_kill_corrupt["exit_code"],
            "kill_skip_uncompute_rc": p3_kill_skip["exit_code"],
        },
        "pillar1_output_free_tensor_sz_sat": p1_data,
        "pillar2_output_free_isolation_3sat": p2_data,
        "pillar3_catalytic_verifier": {
            "normal": p3_normal,
            "kill_corrupt_tape": p3_kill_corrupt,
            "kill_skip_uncompute": p3_kill_skip,
        },
    }

    summary_path = repo_dir / "wall4_output_free_tensor_sz_sat_attack_summary.json"
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint_result = lint_repo(repo_dir)
    if not lint_result["passed"]:
        raise RuntimeError(f"Repo lint failed: {lint_result['errors']}")

    print(json.dumps({"status": "PASS", "lint": lint_result, "verification": summary["verification"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
