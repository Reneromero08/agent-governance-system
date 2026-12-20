# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 2 (Bennett-Williams Reversible-Pebbling & Algebraic Checkpoint TM Attack)
# BRANCH_STATUS: OPEN
"""
Driver and verifier for C-Wall 2: Reversible-Pebbling / Bennett-Williams
Space-Time Trade-off with Algebraic Checkpointing on Incompressible Feistel TMs.
Pure Python stdlib only. Zero compiled binaries left behind.
"""

import json
import os
import subprocess
import sys

CROSSING_TARGET = (
    "Break Williams' S_clean = sqrt(T log2 T) space barrier "
    "(S_clean / sqrt(T log2 T) < 1 and scaling exponent beta < 0.5) "
    "with exact soundness and 100% reversible/catalytic restoration on "
    "incompressible adversarial Feistel TMs across T = 64, 128, 256, 512, 1024 "
    "via Bennett k-pebbling + Williams block-checkpointing with algebraic XOR-checkpoint compression."
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PILLARS = [
    ("pillar1", "pillar1_bennett_pebbling_feistel_tm.c", "pillar1_bennett_pebbling_feistel_tm_bin"),
    ("pillar2", "pillar2_algebraic_checkpoint_compression_barrier.c", "pillar2_algebraic_checkpoint_compression_barrier_bin"),
    ("pillar3", "pillar3_bennett_williams_sha256_verifier.c", "pillar3_bennett_williams_sha256_verifier_bin"),
]


def compile_pillar(src_name, bin_name):
    src_path = os.path.join(SCRIPT_DIR, src_name)
    bin_path = os.path.join(SCRIPT_DIR, bin_name)
    cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", src_path, "-o", bin_path, "-lm"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Compile failed for {src_name}: {proc.stderr}")
    return bin_path


def run_json_bin(bin_path, args=None, expected_rc=0):
    cmd = [bin_path] + (args or [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != expected_rc:
        raise RuntimeError(
            f"Unexpected exit code for {cmd}: got {proc.returncode}, expected {expected_rc}. "
            f"stderr={proc.stderr}"
        )
    return json.loads(proc.stdout), proc.returncode


def main():
    bins = {}
    try:
        for key, src, bin_name in PILLARS:
            bins[key] = compile_pillar(src, bin_name)

        p1, _ = run_json_bin(bins["pillar1"], expected_rc=0)
        p2, _ = run_json_bin(bins["pillar2"], expected_rc=0)
        p3, rc_clean = run_json_bin(bins["pillar3"], expected_rc=0)
        p3_kill_state, rc_kill_state = run_json_bin(bins["pillar3"], ["--kill-state"], expected_rc=2)
        p3_kill_tape, rc_kill_tape = run_json_bin(bins["pillar3"], ["--kill-tape"], expected_rc=3)

        # Evaluate crossing condition strictly on adversarial_feistel_tm
        adv_entry = None
        for fam in p1["families"]:
            if fam["family"] == "adversarial_feistel_tm":
                adv_entry = fam
                break
        if adv_entry is None:
            raise RuntimeError("Missing adversarial_feistel_tm in pillar1 output")

        crossing_achieved = False
        best_adv_ratio = None
        best_adv_beta_ols = None
        all_exact_match = True
        all_scratch_restored = True
        all_cat_restored = True

        for fam in p1["families"]:
            for k_block in fam["by_k"]:
                for run in k_block["runs"]:
                    if not run["exact_match"]:
                        all_exact_match = False
                    if not run["scratch_restored"]:
                        all_scratch_restored = False
                    if not run["cat_restored"]:
                        all_cat_restored = False

        for k_block in adv_entry["by_k"]:
            t1024 = k_block["runs"][-1]
            r = t1024["ratio"]
            b = k_block["beta_ols"]
            if best_adv_ratio is None or r < best_adv_ratio:
                best_adv_ratio = r
            if best_adv_beta_ols is None or b < best_adv_beta_ols:
                best_adv_beta_ols = b
            if r < 1.0 and b < 0.5 and all_exact_match and all_scratch_restored and all_cat_restored:
                crossing_achieved = True

        obstruction_summary = (
            "Bennett k-pebbling stores peak p = O(k * log_k(T)) full TM configurations simultaneously. "
            "On incompressible adversarial Feistel TMs with active space S_tm = Theta(sqrt(T)) bits, "
            "every checkpoint C_t has near-maximal Shannon entropy and full GF(2) rank, so algebraic "
            "F_2 XOR-linear sketching to m < S_ckpt bits creates a non-trivial kernel of dimension "
            "(rank - m) and non-zero soundness/reconstruction failure probability 1 - 2^(-(rank-m)). "
            "Consequently, S_clean(T) >= Omega(S_tm(T) * log T) = Omega(sqrt(T) * log T), keeping "
            "ratio S_clean / sqrt(T log2 T) > 1 and scaling exponent beta > 0.5."
        )

        summary = {
            "moonshot_branch": "c_wall_2_multitape",
            "core_target": "C-Wall 2 (Bennett-Williams Reversible-Pebbling & Algebraic Checkpoint TM Attack)",
            "branch_status": "OPEN",
            "research_gate": "diagnostic research audit only",
            "crossing_achieved": crossing_achieved,
            "crossing_target": CROSSING_TARGET,
            "best_adversarial_ratio_at_T1024": best_adv_ratio,
            "best_adversarial_beta_ols": best_adv_beta_ols,
            "all_exact_match": all_exact_match,
            "all_scratch_restored": all_scratch_restored,
            "all_cat_restored": all_cat_restored,
            "obstruction_summary": obstruction_summary,
            "fips_180_4_sha256": p3["fips_180_4_sha256"],
            "cat_tape_sha256": p3["cat_tape_sha256"],
            "kill_controls": {
                "clean_exit_code": rc_clean,
                "kill_state_exit_code": rc_kill_state,
                "kill_state_verified": (rc_kill_state == 2 and not p3_kill_state["states_verified"]),
                "kill_tape_exit_code": rc_kill_tape,
                "kill_tape_verified": (rc_kill_tape == 3 and not p3_kill_tape["cat_tape_restored"]),
            },
            "pillar1": p1,
            "pillar2": p2,
            "pillar3": p3,
        }

        out_path = os.path.join(SCRIPT_DIR, "wall2_bennett_williams_checkpoint_tm_summary.json")
        with open(out_path, "w", encoding="ascii") as fh:
            json.dump(summary, fh, indent=2)
            fh.write("\n")

        print(f"crossing_achieved={crossing_achieved}")
        print(f"best_adv_ratio_T1024={best_adv_ratio:.4f}")
        print(f"best_adv_beta_ols={best_adv_beta_ols:.4f}")
        print(f"all_exact_match={all_exact_match} all_scratch_restored={all_scratch_restored} all_cat_restored={all_cat_restored}")
        print(f"fips_180_4_sha256={p3['fips_180_4_sha256']}")
        print(f"kill_controls: clean={rc_clean} kill_state={rc_kill_state} kill_tape={rc_kill_tape}")
        return 0
    finally:
        for bin_path in bins.values():
            if os.path.exists(bin_path):
                os.remove(bin_path)


if __name__ == "__main__":
    sys.exit(main())
