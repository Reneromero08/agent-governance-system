# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: C-Wall 4 (Crossing Attempt: Hybrid PPSZ & Low-Rank Tensor-Contraction Critical 3-SAT)
# BRANCH_STATUS: OPEN

"""Driver for C-Wall 4 Hybrid PPSZ + Tensor-Contraction & BIG-SCC Critical 3-SAT Audit."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile


def splitmix64_tape_bytes(length=4096, seed=0xC47A171C35A70004):
    """Generate the exact SplitMix64 4,096-byte catalytic tape used by Pillar 3."""
    mask = (1 << 64) - 1
    st = seed & mask
    out = bytearray()
    for _ in range(0, length, 8):
        st = (st + 0x9E3779B97F4A7C15) & mask
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        for b in range(8):
            out.append((z >> (8 * b)) & 0xFF)
    return bytes(out[:length])


def compile_c99(src_path, bin_path):
    cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", src_path, "-o", bin_path, "-lm"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError("C99 compile failed for %s:\n%s" % (src_path, proc.stderr))


def run_json_bin(bin_path, args=None, expected_rc=0):
    cmd = [bin_path] + (args if args else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != expected_rc:
        raise RuntimeError(
            "Unexpected exit code %d (expected %d) for %s\nstdout: %s\nstderr: %s"
            % (proc.returncode, expected_rc, " ".join(cmd), proc.stdout, proc.stderr)
        )
    return json.loads(proc.stdout), proc.returncode


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(here, "pillar1_hybrid_ppsz_tensor_3sat.c")
    p2_src = os.path.join(here, "pillar2_backbone_implication_tensor_3sat.c")
    p3_src = os.path.join(here, "pillar3_hybrid_ppsz_tensor_sha256_verifier.c")

    py_expected_sha256 = hashlib.sha256(splitmix64_tape_bytes()).hexdigest()

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        p1_data, _ = run_json_bin(p1_bin, expected_rc=0)
        p2_data, _ = run_json_bin(p2_bin, expected_rc=0)

        p3_normal, p3_rc = run_json_bin(p3_bin, expected_rc=0)
        p3_kill_corrupt, rc_corrupt = run_json_bin(p3_bin, ["--kill-corrupt-tape"], expected_rc=2)
        p3_kill_skip, rc_skip = run_json_bin(p3_bin, ["--kill-skip-uncompute"], expected_rc=3)

    sha_parity = (
        p3_normal["sha256_before"] == py_expected_sha256
        and p3_normal["sha256_after"] == py_expected_sha256
        and p3_normal["tape_restored"] is True
    )
    if not sha_parity:
        raise RuntimeError("SHA-256 catalytic tape mismatch against Python hashlib.sha256")

    n28_p1 = p1_data["sizes"][-1]
    n28_p2 = p2_data["sizes"][-1]
    breaks_p1_all = all(row["random_breaks_1307"] for row in p1_data["sizes"])
    breaks_p2_all = all(row["random_breaks_1307"] for row in p2_data["sizes"])

    crossing_achieved = bool(breaks_p1_all or breaks_p2_all)
    if crossing_achieved:
        verdict = "CROSSING_ACHIEVED_IN_RANGE"
    else:
        verdict = "BARRIER_HELD_BELOW_1307_NOT_ACHIEVED"

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "moonshot_branch": "c_wall_4_weak_eth",
        "core_target": "C-Wall 4 (Hybrid PPSZ + Low-Rank Tensor-Contraction Critical 3-SAT)",
        "crossing_target": "b_eff < 1.307 on general random critical 3-SAT (m/n = 4.26)",
        "crossing_achieved": crossing_achieved,
        "verdict": verdict,
        "ppsz_reference_base": 1.307,
        "n28_headline": {
            "random_dpll_b_eff": n28_p1["random_dpll_b_eff"],
            "random_ppsz_b_eff": n28_p1["random_ppsz_b_eff"],
            "random_hybrid_ppsz_tensor_b_eff": n28_p1["random_hybrid_b_eff"],
            "random_big_scc_tensor_b_eff": n28_p2["random_big_scc_b_eff"],
            "random_f_forced_mean": n28_p1["random_f_forced_mean"],
            "random_tw_res_mean": n28_p1["random_tw_res_mean"],
            "random_var_collapse_ratio": n28_p2["random_var_collapse_ratio"],
            "random_residual_clause_density": n28_p2["random_residual_clause_density"],
            "xor_hybrid_b_eff_p1": n28_p1["xor_hybrid_b_eff"],
            "xor_hybrid_b_eff_p2": n28_p2["xor_hybrid_big_scc_b_eff"],
        },
        "pillar1_hybrid_ppsz_tensor": p1_data,
        "pillar2_backbone_implication_tensor": p2_data,
        "pillar3_catalytic_sha256_verifier": {
            "python_hashlib_sha256_expected": py_expected_sha256,
            "sha256_parity_exact": sha_parity,
            "normal": p3_normal,
            "normal_exit_code": p3_rc,
            "kill_corrupt_tape": p3_kill_corrupt,
            "kill_corrupt_tape_exit_code": rc_corrupt,
            "kill_skip_uncompute": p3_kill_skip,
            "kill_skip_uncompute_exit_code": rc_skip,
        },
        "all_exact_parity": (
            p1_data["exact_parity_total"] == p1_data["total_instances"]
            and p2_data["exact_parity_total"] == p2_data["total_instances"]
            and p3_normal["checks_passed"] == p3_normal["checks_total"]
        ),
        "primary_obstruction": (
            "On unplanted general random critical 3-SAT (m/n = 4.26), bounded-width resolution "
            "(w = 3, 4) and Tarjan SCC on the binary implication graph leave a dense expander "
            "residual core with high min-fill treewidth tw_res(n) growing linearly with n, "
            "forcing bond dimension chi = 2^{tw_res} beyond chi_max and requiring exponential "
            "separator branching before exact tensor contraction fires."
        ),
    }

    out_path = os.path.join(here, "wall4_hybrid_ppsz_tensor_backbone_3sat_attack_summary.json")
    with open(out_path, "w", encoding="ascii") as fp:
        json.dump(summary, fp, indent=2)
        fp.write("\n")

    print("WROTE:", os.path.basename(out_path))
    print("VERDICT:", verdict)
    print("P1 PARITY:", "%d/%d" % (p1_data["exact_parity_total"], p1_data["total_instances"]))
    print("P2 PARITY:", "%d/%d" % (p2_data["exact_parity_total"], p2_data["total_instances"]))
    print("P3 SHA256 PARITY:", sha_parity, "rc_corrupt=", rc_corrupt, "rc_skip=", rc_skip)
    return 0


if __name__ == "__main__":
    sys.exit(main())
