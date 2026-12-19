# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 2 (Algebraic Polynomial-Commitment / Reed-Muller Compressed Williams TIME[t] Simulation)
# BRANCH_STATUS: OPEN
"""
Driver and verifier for C-Wall 2: Algebraic Polynomial-Commitment / Reed-Muller
Compressed Williams TIME[t] Simulation attack.
Pure Python stdlib only. Zero compiled binaries left behind.
"""

import hashlib
import json
import os
import subprocess
import sys

CROSSING_TARGET = (
    "Break Williams' S_clean = sqrt(T log2 T) space barrier "
    "(S_clean / sqrt(T log2 T) < 1 and catalytic product Pi < 1, or scaling exponent beta < 0.5) "
    "on incompressible adversarial Feistel TMs with exact soundness and bit-exact tape restoration."
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PILLARS = [
    ("pillar1", "pillar1_rm_polycommit_williams_tm.c", "pillar1_rm_polycommit_williams_tm_bin"),
    ("pillar2", "pillar2_catalytic_rm_treeeval_bridge.c", "pillar2_catalytic_rm_treeeval_bridge_bin"),
    ("pillar3", "pillar3_rm_polycommit_sha256_verifier.c", "pillar3_rm_polycommit_sha256_verifier_bin"),
]


def splitmix64_tape(length: int = 4096) -> bytes:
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
        sys.stderr.write(f"Compilation failed for {src_path}:\n{res.stderr}\n")
        raise RuntimeError(f"gcc failed with rc={res.returncode}")


def main() -> int:
    bin_paths = [os.path.join(SCRIPT_DIR, b) for _, _, b in PILLARS]
    try:
        bins = {}
        for name, src, bname in PILLARS:
            src_path = os.path.join(SCRIPT_DIR, src)
            bin_path = os.path.join(SCRIPT_DIR, bname)
            compile_c99(src_path, bin_path)
            bins[name] = bin_path

        # Run Pillar 1
        p1_proc = subprocess.run([bins["pillar1"]], capture_output=True, text=True, check=True)
        p1_data = json.loads(p1_proc.stdout)

        # Run Pillar 2
        p2_proc = subprocess.run([bins["pillar2"]], capture_output=True, text=True, check=True)
        p2_data = json.loads(p2_proc.stdout)

        # Run Pillar 3 (normal)
        p3_proc = subprocess.run([bins["pillar3"]], capture_output=True, text=True, check=True)
        p3_data = json.loads(p3_proc.stdout)

        # Verify catalytic tape SHA-256 independently in Python
        py_cat_sha256 = hashlib.sha256(splitmix64_tape(4096)).hexdigest()
        py_cat_match = (
            py_cat_sha256 == p3_data["cat_tape_init_sha256"]
            and py_cat_sha256 == p3_data["cat_tape_restored_sha256"]
        )
        if not py_cat_match:
            raise RuntimeError("Python SHA-256 cross-check failed for catalytic tape")

        # Run kill controls
        kc_commit = subprocess.run(
            [bins["pillar3"], "--kill-commit"], capture_output=True, text=True, check=False
        )
        kc_tape = subprocess.run(
            [bins["pillar3"], "--kill-tape"], capture_output=True, text=True, check=False
        )
        if kc_commit.returncode != 2:
            raise RuntimeError(f"Expected --kill-commit rc=2, got {kc_commit.returncode}")
        if kc_tape.returncode != 3:
            raise RuntimeError(f"Expected --kill-tape rc=3, got {kc_tape.returncode}")

        # Verify exact match and restoration across all runs
        p1_all_exact = all(
            run["exact_match"] == 1 and run["sumcheck_verified"] == 1
            for fam in p1_data["families"].values()
            for run in fam["runs"]
        )
        p2_all_restored = all(
            run["cat_restored"] == 1
            for fam in p2_data["families"].values()
            for run in fam["runs"]
        )

        # Evaluate explicit crossing criterion on adversarial_feistel_tm
        adv_p1 = p1_data["families"]["adversarial_feistel_tm"]
        adv_p2 = p2_data["families"]["adversarial_feistel_tm"]
        adv_p1_t1024 = adv_p1["runs"][-1]
        adv_p2_t1024 = adv_p2["runs"][-1]

        crossing_achieved = bool(
            adv_p1_t1024["ratio_to_williams"] < 1.0
            and adv_p2_t1024["ratio_to_williams"] < 1.0
            and adv_p2_t1024["pi_norm"] < 1.0
            and adv_p1["beta_ols"] < 0.5
        )

        summary = {
            "moonshot_branch": "c_wall_2_multitape",
            "core_target": "C-Wall 2: Algebraic Polynomial-Commitment / Reed-Muller Compressed Williams TIME[t] Simulation",
            "branch_status": "OPEN",
            "research_gate": "diagnostic research audit only",
            "crossing_target": CROSSING_TARGET,
            "crossing_achieved": crossing_achieved,
            "all_pillar1_exact_and_sumcheck_verified": p1_all_exact,
            "all_pillar2_catalytic_restored": p2_all_restored,
            "python_cat_tape_sha256_verified": py_cat_match,
            "kill_controls": {
                "kill_commit_rc": kc_commit.returncode,
                "kill_commit_expected_rc": 2,
                "kill_tape_rc": kc_tape.returncode,
                "kill_tape_expected_rc": 3,
                "both_passed": (kc_commit.returncode == 2 and kc_tape.returncode == 3),
            },
            "obstruction_summary": {
                "family": "adversarial_feistel_tm",
                "T_max": adv_p1_t1024["T"],
                "p1_s_clean_bits": adv_p1_t1024["s_clean_bits"],
                "p1_sqrt_t_log2_t": adv_p1_t1024["sqrt_t_log2_t"],
                "p1_ratio_to_williams": adv_p1_t1024["ratio_to_williams"],
                "p1_pi_product": adv_p1_t1024["pi_product"],
                "p1_beta_ols": adv_p1["beta_ols"],
                "p1_beta_secant": adv_p1["beta_secant"],
                "p1_avg_poly_degree": adv_p1_t1024["avg_poly_degree"],
                "p1_max_eval_points": adv_p1_t1024["max_eval_points"],
                "p2_s_clean_bits": adv_p2_t1024["s_clean_bits"],
                "p2_s_cat_bits": adv_p2_t1024["s_cat_bits"],
                "p2_ratio_to_williams": adv_p2_t1024["ratio_to_williams"],
                "p2_pi_norm": adv_p2_t1024["pi_norm"],
                "p2_pi_raw": adv_p2_t1024["pi_raw"],
                "p2_avg_block_entropy_bits": adv_p2_t1024["avg_block_entropy_bits"],
                "p2_dag_rank": adv_p2_t1024["dag_rank"],
                "p2_effective_poly_degree": adv_p2_t1024["effective_poly_degree"],
                "p2_eval_points_required": adv_p2_t1024["eval_points_required"],
                "mechanism": (
                    "Full-entropy 4-round Feistel block transitions force full polynomial degree "
                    "d = b - 1 over F_p (p = 2^31 - 1) and near-full GF(2)/F_p block-dependency DAG rank, "
                    "so any sound Reed-Muller interpolation or polynomial commitment requires at least "
                    "d + 1 = b evaluation points per block boundary; algebraic linear-combination batching "
                    "cannot collapse incompressible block deltas without sacrificing soundness."
                ),
            },
            "pillar1": p1_data,
            "pillar2": p2_data,
            "pillar3": p3_data,
        }

        out_path = os.path.join(SCRIPT_DIR, "wall2_rm_polycommit_williams_tm_summary.json")
        with open(out_path, "w", encoding="ascii") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")

        print(f"Wrote {os.path.basename(out_path)}")
        print(f"crossing_achieved={crossing_achieved}")
        print(f"p1_exact={p1_all_exact}, p2_restored={p2_all_restored}, py_sha256_ok={py_cat_match}")
        print(f"kill_commit_rc={kc_commit.returncode}, kill_tape_rc={kc_tape.returncode}")
        print(f"combined_sha256={p3_data['combined_sha256']}")
        return 0
    finally:
        for bp in bin_paths:
            if os.path.exists(bp):
                os.remove(bp)


if __name__ == "__main__":
    raise SystemExit(main())
