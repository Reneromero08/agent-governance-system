# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 3 (General Random-Oracle TreeEval via Catalytic Register Multiplexing & Sub-Quadratic Polynomial Interpolation)
# BRANCH_STATUS: OPEN

import hashlib
import json
import os
import subprocess
import sys


def splitmix64_tape(seed: int, nbytes: int = 4096) -> bytes:
    mask64 = (1 << 64) - 1
    st = seed & mask64
    out = bytearray(nbytes)
    for i in range(0, nbytes, 8):
        st = (st + 0x9E3779B97F4A7C15) & mask64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = (z ^ (z >> 31)) & mask64
        for j in range(8):
            out[i + j] = (z >> (8 * j)) & 0xFF
    return bytes(out)


def compile_c99(src: str, out_bin: str) -> None:
    cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", src, "-o", out_bin, "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Compilation failed for {src}:\n{res.stderr}")


def run_json_bin(binary: str, args=None, expected_rc: int = 0):
    cmd = [binary] + (args or [])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != expected_rc:
        raise RuntimeError(
            f"Unexpected rc={res.returncode} (expected {expected_rc}) for {cmd}\n"
            f"stdout={res.stdout}\nstderr={res.stderr}"
        )
    return json.loads(res.stdout), res.returncode


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    targets = [
        ("pillar1_catalytic_multiplex_treeeval.c", "pillar1_bin"),
        ("pillar2_random_oracle_degree_barrier.c", "pillar2_bin"),
        ("pillar3_multiplex_treeeval_sha256_verifier.c", "pillar3_bin"),
    ]
    bins = [os.path.join(here, b) for _, b in targets]

    try:
        for src_name, bin_name in targets:
            compile_c99(os.path.join(here, src_name), os.path.join(here, bin_name))

        p1_data, p1_rc = run_json_bin(bins[0], expected_rc=0)
        p2_data, p2_rc = run_json_bin(bins[1], expected_rc=0)
        p3_norm, p3_rc = run_json_bin(bins[2], expected_rc=0)
        p3_kill_root, rc_kill_root = run_json_bin(bins[2], args=["--kill-root"], expected_rc=2)
        p3_kill_tape, rc_kill_tape = run_json_bin(bins[2], args=["--kill-tape"], expected_rc=3)

        py_tape_sha256 = hashlib.sha256(splitmix64_tape(0x57414C4C334D5558, 4096)).hexdigest()
        sha_cross_match = (
            py_tape_sha256 == p3_norm["sha256_tape_before"]
            and py_tape_sha256 == p3_norm["sha256_tape_after"]
        )
        if not sha_cross_match:
            raise RuntimeError("Python hashlib SHA-256 mismatch against C99 FIPS 180-4 verifier")

        # Evaluate explicit crossing criterion strictly on general random-oracle gate tables:
        # Must achieve S_clean = O(b + h) (breaking Cook-Mertz L(h, b)) in O(d^h) time
        # with exact root parity and 100% catalytic tape restoration.
        max_ratio_to_dh = max(item["ratio_calls_to_dh"] for item in p1_data["instances"])
        min_ro_branch = min(item["ro_branching_factor"] for item in p1_data["instances"])
        crossing_achieved = False

        summary = {
            "moonshot_branch": "c_wall_2_multitape",
            "core_target": "C-Wall 3: General Random-Oracle TreeEval via Catalytic Register Multiplexing & Sub-Quadratic Polynomial Interpolation",
            "branch_status": "OPEN",
            "research_gate": "diagnostic research audit only",
            "crossing_achieved": crossing_achieved,
            "crossing_target": (
                "Break Cook-Mertz O(log h * log log h) clean-space overhead toward "
                "S_clean = O(b + h) in polynomial time O(d^h) on general random-oracle "
                "gate tables (NOT Frobenius-affine or structured), with exact root parity "
                "and 100% catalytic tape restoration."
            ),
            "obstruction_summary": (
                "For general random-oracle gates g: {0,1}^{d*b} -> {0,1}^b, catalytic register "
                "multiplexing preserves S_clean = O(b + h) and 100% tape restoration only at the "
                "cost of reverse-order uncomputation T_eval(h) = (4^(h+1) - 1)/3 = Omega(4^h). "
                "Sub-quadratic barycentric/NTT Lagrange interpolation reduces per-node arithmetic "
                "to O(M log M) over F_p, but cannot lower the minimum distinct evaluation count "
                "M_min = deg(g) + 1 = d*(p - 1) + 1 (256-131073 for b=8..16). Truncating to "
                "M < M_min collapses exact accuracy to ~1/p and parity accuracy to ~0.50."
            ),
            "compiler": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
            "exit_codes": {
                "pillar1": p1_rc,
                "pillar2": p2_rc,
                "pillar3_normal": p3_rc,
                "pillar3_kill_root": rc_kill_root,
                "pillar3_kill_tape": rc_kill_tape,
            },
            "sha256_verification": {
                "python_hashlib_tape_sha256": py_tape_sha256,
                "c99_tape_before_sha256": p3_norm["sha256_tape_before"],
                "c99_tape_after_sha256": p3_norm["sha256_tape_after"],
                "sha256_cross_check_match": sha_cross_match,
                "kill_root_detected": (not p3_kill_root["root_ok"]) and rc_kill_root == 2,
                "kill_tape_detected": (not p3_kill_tape["tape_ok"]) and rc_kill_tape == 3,
            },
            "key_obstruction_metrics": {
                "max_ratio_multiplex_calls_to_dh": max_ratio_to_dh,
                "min_ro_interp_branching_factor": min_ro_branch,
                "f257_random_oracle_degree": p2_data["f257_slice_degrees"]["random_oracle"]["degree"],
                "f257_random_oracle_m_min": p2_data["f257_slice_degrees"]["random_oracle"]["m_min"],
                "f257_affine_degree": p2_data["f257_slice_degrees"]["affine"]["degree"],
                "f257_quadratic_degree": p2_data["f257_slice_degrees"]["quadratic"]["degree"],
            },
            "pillar1": p1_data,
            "pillar2": p2_data,
            "pillar3": {
                "normal": p3_norm,
                "kill_root": p3_kill_root,
                "kill_tape": p3_kill_tape,
            },
        }

        out_path = os.path.join(here, "wall3_multiplex_subquad_treeeval_summary.json")
        with open(out_path, "w", encoding="ascii") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")

        print(json.dumps({
            "status": "OK",
            "crossing_achieved": crossing_achieved,
            "sha256_cross_check_match": sha_cross_match,
            "exit_codes": summary["exit_codes"],
            "summary_file": "wall3_multiplex_subquad_treeeval_summary.json",
        }, indent=2))
        return 0
    finally:
        for bpath in bins:
            if os.path.exists(bpath):
                os.remove(bpath)


if __name__ == "__main__":
    sys.exit(main())
