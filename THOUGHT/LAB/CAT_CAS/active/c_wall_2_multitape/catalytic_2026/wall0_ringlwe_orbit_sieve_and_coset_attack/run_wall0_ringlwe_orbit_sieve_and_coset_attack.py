# MOONSHOT_BRANCH: c_wall_0_dihedral
# CORE_TARGET: C-Wall 0 (Constructive Ring-LWE Automorphism-Orbit Sieving & Subgroup-Coset Collimation)
# BRANCH_STATUS: OPEN
"""Orchestrator and exact verifier for C-Wall 0 constructive attack."""

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile


def sm64_tape(seed: int, length: int) -> bytes:
    """Reproduce the exact C99 SplitMix64 4,096-byte catalytic tape."""
    state = seed & 0xFFFFFFFFFFFFFFFF
    out = bytearray(length)
    for offset in range(0, length, 8):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
        for b in range(8):
            out[offset + b] = (z >> (8 * b)) & 0xFF
    return bytes(out)


def compile_c99(src_path: str, bin_path: str) -> None:
    """Compile a C99 source file with strict warnings-as-errors."""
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
        raise RuntimeError(f"Compile failed for {src_path}:\n{res.stderr}")


def parse_kv_line(line: str) -> dict:
    """Parse space-separated key=value tokens from C99 stdout."""
    data = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            data[k] = v
    return data


def run_pillar1(tmp_dir: str, base_dir: str) -> dict:
    src = os.path.join(base_dir, "pillar1_ringlwe_orbit_rotation_sieve.c")
    exe = os.path.join(tmp_dir, "pillar1")
    compile_c99(src, exe)
    res = subprocess.run([exe], capture_output=True, text=True, check=True)
    dims = []
    for line in res.stdout.splitlines():
        if line.startswith("DIM "):
            kv = parse_kv_line(line)
            dims.append({
                "n": int(kv["n"]),
                "L_raw": int(kv["L_raw"]),
                "L_orbit": int(kv["L_orbit"]),
                "list_reduction_ratio": float(kv["list_ratio"]),
                "c_raw": float(kv["c_raw"]),
                "c_orbit": float(kv["c_orbit"]),
                "delta_c": float(kv["delta_c"]),
                "theoretical_log2n_over_n": round(math.log2(int(kv["n"])) / int(kv["n"]), 6),
                "raw_ops": int(kv["raw_ops"]),
                "orbit_ops": int(kv["orbit_ops"]),
                "op_reduction_ratio": float(kv["op_reduction_ratio"]),
                "raw_exact": kv["raw_exact"],
                "orbit_exact": kv["orbit_exact"],
                "raw_norm_reduction": float(kv["raw_norm_red"]),
                "orbit_norm_reduction": float(kv["orbit_norm_red"]),
            })
    total_ok = sum(int(d["orbit_exact"].split("/")[0]) for d in dims)
    total_trials = sum(int(d["orbit_exact"].split("/")[1]) for d in dims)
    return {
        "status": "PASS" if total_ok == total_trials and total_trials == 30 else "FAIL",
        "q_mod": 12289,
        "bdgl_reference_exponent": 0.292,
        "orbit_exact_recovery_total": f"{total_ok}/{total_trials}",
        "asymptotic_verdict": (
            "polynomial O(n) list-size reduction factor and O(n^2 / log n) pairwise "
            "operation reduction ratio via FFT negacyclic correlation; exponent shift "
            "delta_c = log2(n)/n decays to 0 as n -> infinity (no constant exponential shift)"
        ),
        "dimensions": dims,
    }


def run_pillar2(tmp_dir: str, base_dir: str) -> dict:
    src = os.path.join(base_dir, "pillar2_subgroup_coset_collimation.c")
    exe = os.path.join(tmp_dir, "pillar2")
    compile_c99(src, exe)
    res = subprocess.run([exe], capture_output=True, text=True, check=True)
    rows = []
    for line in res.stdout.splitlines():
        if line.startswith("M="):
            kv = parse_kv_line(line)
            rows.append({
                "m": int(kv["M"]),
                "N": int(kv["N"]),
                "exact": kv["exact"],
                "avg_Q_full": float(kv["avg_Q"]),
                "avg_Q_lsb": float(kv["avg_Q1"]),
                "avg_peak_memory_M": float(kv["avg_M"]),
                "gamma_coset_full": float(kv["gamma_coset"]),
                "gamma_coset_lsb": float(kv["gamma_lsb"]),
            })
    total_ok = sum(int(r["exact"].split("/")[0]) for r in rows)
    total_trials = sum(int(r["exact"].split("/")[1]) for r in rows)
    gammas = [r["gamma_coset_full"] for r in rows]
    lsb_gammas = [r["gamma_coset_lsb"] for r in rows]
    return {
        "status": "PASS" if total_ok == total_trials and total_trials >= 30 else "FAIL",
        "kuperberg_sqrt2_ref": round(math.sqrt(2.0), 6),
        "previous_gamma_range": [2.6462, 3.4094],
        "exact_recovery_total": f"{total_ok}/{total_trials}",
        "gamma_coset_full_range": [min(gammas), max(gammas)],
        "gamma_coset_lsb_range": [min(lsb_gammas), max(lsb_gammas)],
        "instances": rows,
    }


def run_pillar3(tmp_dir: str, base_dir: str) -> dict:
    src = os.path.join(base_dir, "pillar3_ringlwe_orbit_sha256_verifier.c")
    exe = os.path.join(tmp_dir, "pillar3")
    compile_c99(src, exe)

    expected_hex = hashlib.sha256(sm64_tape(0x517CC1B727220A95, 4096)).hexdigest()

    res_ok = subprocess.run([exe], capture_output=True, text=True, check=False)
    kv_ok = parse_kv_line(res_ok.stdout.strip())
    c_before = kv_ok.get("sha256_before", "")
    c_after = kv_ok.get("sha256_after", "")

    res_corrupt = subprocess.run(
        [exe, "--kill-corrupt-tape"], capture_output=True, text=True, check=False
    )
    res_skip = subprocess.run(
        [exe, "--kill-skip-uncompute"], capture_output=True, text=True, check=False
    )

    bit_exact = (c_before == expected_hex) and (c_after == expected_hex)
    kills_ok = (res_corrupt.returncode == 2) and (res_skip.returncode == 3)
    passed = (res_ok.returncode == 0) and bit_exact and kills_ok

    return {
        "status": "PASS" if passed else "FAIL",
        "tape_bytes": 4096,
        "python_hashlib_sha256": expected_hex,
        "c99_sha256_before": c_before,
        "c99_sha256_after": c_after,
        "sha256_bit_exact_match": bit_exact,
        "ringlwe_exact": kv_ok.get("ringlwe_exact", ""),
        "coset_exact": kv_ok.get("coset_exact", ""),
        "normal_rc": res_ok.returncode,
        "kill_corrupt_tape_rc": res_corrupt.returncode,
        "kill_skip_uncompute_rc": res_skip.returncode,
    }


def repo_lint(base_dir: str) -> dict:
    """Verify ASCII-only, no sandbox root paths, no forbidden words, no stray binaries."""
    allowed_exts = {".c", ".py", ".json", ".md"}
    forbidden_re = re.compile(r"\b(speedup|gain)s?\b", re.IGNORECASE)
    issues = []
    checked_files = []

    for fname in sorted(os.listdir(base_dir)):
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext not in allowed_exts:
            issues.append(f"Disallowed file extension: {fname}")
            continue
        checked_files.append(fname)
        with open(fpath, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            issues.append(f"Non-ASCII bytes in {fname}")
            continue
        if "/" + "working_dir" in text:
            issues.append(f"Forbidden path substring in {fname}")
        if ext in {".json", ".md"} and forbidden_re.search(text):
            issues.append(f"Forbidden terminology in {fname}")

    return {
        "status": "PASS" if not issues else "FAIL",
        "checked_files": checked_files,
        "issues": issues,
    }


def main() -> int:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as tmp_dir:
        p1 = run_pillar1(tmp_dir, base_dir)
        p2 = run_pillar2(tmp_dir, base_dir)
        p3 = run_pillar3(tmp_dir, base_dir)

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_0_dihedral",
        "target": "C-Wall 0 (Ring-LWE Automorphism-Orbit Sieving & Subgroup-Coset Collimation)",
        "pillar1_ringlwe_orbit_sieve": p1,
        "pillar2_subgroup_coset_collimation": p2,
        "pillar3_sha256_catalytic_verifier": p3,
        "remaining_gap_to_break_c_wall_0": (
            "Negacyclic rotation orbits yield a polynomial O(n) list-size reduction "
            "factor (delta_c = log2(n)/n -> 0) rather than an exponential shift below "
            "BDGL (0.292/0.265). Subgroup-coset tower collimation lowers gamma_coset "
            "to 2.3635..2.5132 (1.7306..1.9784 for single-bit LSB) vs. previous "
            "2.6462..3.4094, but remains subexponential 2^(O(sqrt(m))) above Kuperberg "
            "sqrt(2) = 1.4142 rather than polynomial in m."
        ),
    }

    summary_path = os.path.join(
        base_dir, "wall0_ringlwe_orbit_sieve_and_coset_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    lint = repo_lint(base_dir)
    print(json.dumps({"pillar1": p1["status"], "pillar2": p2["status"],
                      "pillar3": p3["status"], "lint": lint}, indent=2))

    if (
        p1["status"] != "PASS"
        or p2["status"] != "PASS"
        or p3["status"] != "PASS"
        or lint["status"] != "PASS"
    ):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
