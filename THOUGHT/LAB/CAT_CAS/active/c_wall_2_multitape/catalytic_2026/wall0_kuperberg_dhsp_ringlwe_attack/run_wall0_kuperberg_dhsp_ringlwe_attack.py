#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: Kuperberg-style subexponential sieve on general-secret Ring-LWE / Dihedral HSP (D_N)
BRANCH_STATUS: OPEN

Orchestrates compilation, execution, kill-control verification, binary cleanup,
and summary JSON generation for the C-Wall 0 Kuperberg/DHSP Ring-LWE attack.
Run with: python3 -B -W error run_wall0_kuperberg_dhsp_ringlwe_attack.py
"""

import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

CFLAGS = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror"]
LDFLAGS = ["-lm"]

TARGETS = [
    ("pillar1", "pillar1_kuperberg_dhsp_collimation.c", "pillar1_kuperberg_dhsp_collimation"),
    ("pillar2", "pillar2_regev_lwe_to_dhsp_barrier.c", "pillar2_regev_lwe_to_dhsp_barrier"),
    ("pillar3", "pillar3_kuperberg_dhsp_sha256_verifier.c", "pillar3_kuperberg_dhsp_sha256_verifier"),
]


def compile_pillar(src_name, bin_name):
    src_path = os.path.join(SCRIPT_DIR, src_name)
    bin_path = os.path.join(SCRIPT_DIR, bin_name)
    cmd = ["gcc"] + CFLAGS + [src_path, "-o", bin_path] + LDFLAGS
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "Compile failed for " + src_name + ":\n" + proc.stderr
        )
    return bin_path


def run_binary(bin_path, args=None, expect_rc=0):
    cmd = [bin_path] + (args if args else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != expect_rc:
        raise RuntimeError(
            "Unexpected exit code for "
            + os.path.basename(bin_path)
            + " "
            + str(args or [])
            + ": got "
            + str(proc.returncode)
            + ", expected "
            + str(expect_rc)
            + "\nstderr: "
            + proc.stderr
        )
    return proc


def main():
    built_bins = []
    try:
        bin_map = {}
        for key, src_name, bin_name in TARGETS:
            path = compile_pillar(src_name, bin_name)
            built_bins.append(path)
            bin_map[key] = path

        p1_proc = run_binary(bin_map["pillar1"], expect_rc=0)
        p1_data = json.loads(p1_proc.stdout)

        p2_proc = run_binary(bin_map["pillar2"], expect_rc=0)
        p2_data = json.loads(p2_proc.stdout)

        p3_proc = run_binary(bin_map["pillar3"], expect_rc=0)
        p3_data = json.loads(p3_proc.stdout)

        kill_dhsp_proc = run_binary(bin_map["pillar3"], ["--kill-dhsp"], expect_rc=2)
        kill_tape_proc = run_binary(bin_map["pillar3"], ["--kill-tape"], expect_rc=3)

        summary = {
            "moonshot_branch": "c_wall_0_dihedral",
            "core_target": "Kuperberg-style subexponential sieve on general-secret Ring-LWE / Dihedral HSP (D_N)",
            "branch_status": "OPEN",
            "research_gate": "diagnostic research audit only",
            "crossing_target": (
                "Achieve subexponential 2^{O(sqrt(n))} recovery or break BDGL 0.292 "
                "(c_eff < 0.292 classical, or < 0.265 quantum-inspired) on general "
                "full-support secrets (||s_odd|| > 0) at standard-modulus q=12289, "
                "sigma=3.2 Ring-LWE / Dihedral HSP (D_N) via Kuperberg-style "
                "coset-state collimation and Regev LWE-to-DHSP reduction."
            ),
            "crossing_achieved": False,
            "crossing_verdict": (
                "OPEN - Exact Kuperberg collimation achieves 100% slope recovery "
                "on D_{2^k} with empirical subexponential query complexity "
                "2^{gamma*sqrt(k)}, but lifting to general full-support Ring-LWE "
                "(N = q^n, q = 12289, sigma = 3.2) requires coherent quantum "
                "coset-state superpositions and O(sqrt(n*log2(q))) quantum "
                "memory/query resources; classical phase-less sampling achieves "
                "0% recovery and collapses to 2^{Omega(n)} collision search "
                "(c >= 6.7925 vs BDGL 0.292)."
            ),
            "compiler": "gcc -std=c99 -O3 -Wall -Wextra -Werror -lm",
            "sha256_transcript_digest": p3_data["sha256_transcript_digest"],
            "kill_controls": {
                "kill_dhsp_rc": kill_dhsp_proc.returncode,
                "kill_dhsp_stderr": kill_dhsp_proc.stderr.strip(),
                "kill_tape_rc": kill_tape_proc.returncode,
                "kill_tape_stderr": kill_tape_proc.stderr.strip(),
            },
            "pillar1": p1_data,
            "pillar2": p2_data,
            "pillar3": p3_data,
        }

        out_path = os.path.join(SCRIPT_DIR, "wall0_kuperberg_dhsp_ringlwe_summary.json")
        with open(out_path, "w", encoding="ascii") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")

    finally:
        for path in built_bins:
            if os.path.exists(path):
                os.remove(path)

    print("OK: all 3 C99 pillars compiled, executed, kill controls rc=2/3 verified, binaries removed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
