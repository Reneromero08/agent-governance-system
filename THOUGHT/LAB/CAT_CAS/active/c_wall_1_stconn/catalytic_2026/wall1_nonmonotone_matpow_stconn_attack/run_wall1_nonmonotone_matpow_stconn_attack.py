#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: c_wall_1_stconn
CORE_TARGET: Break Savitch's O(log^2 n) pure-clean-space barrier (alpha < 2.0) on Theta(n)-depth acyclic condensation DAGs and general directed YES/NO instances without catalytic tape via non-monotone algebraic matrix-powering compression.
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile

CROSSING_TARGET = (
    "Break Savitch's O(log^2 n) pure-clean-space barrier (alpha < 2.0) on "
    "Theta(n)-depth acyclic condensation DAGs and general directed YES/NO "
    "instances without catalytic tape via non-monotone algebraic "
    "matrix-powering compression."
)


def parse_kv(line):
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            if re.fullmatch(r"-?\d+", v):
                out[k] = int(v)
            elif re.fullmatch(r"-?\d+\.\d+", v):
                out[k] = float(v)
            else:
                out[k] = v
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    c_files = {
        "pillar1": os.path.join(here, "pillar1_nonmonotone_matpow_stconn.c"),
        "pillar2": os.path.join(here, "pillar2_dag_depth_compression_barrier.c"),
        "pillar3": os.path.join(here, "pillar3_nonmonotone_matpow_sha256_verifier.c"),
    }

    compile_flags = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror"]

    with tempfile.TemporaryDirectory() as tmpdir:
        bins = {}
        for name, src in c_files.items():
            out_bin = os.path.join(tmpdir, name)
            cmd = ["gcc"] + compile_flags + [src, "-o", out_bin, "-lm"]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                sys.stderr.write(f"Compile failed for {name}:\n{res.stderr}\n")
                return 1
            bins[name] = out_bin

        # Run Pillar 1
        p1 = subprocess.run([bins["pillar1"]], capture_output=True, text=True, check=False)
        if p1.returncode != 0:
            sys.stderr.write(f"Pillar 1 failed rc={p1.returncode}:\n{p1.stdout}\n{p1.stderr}\n")
            return 1

        p1_instances = []
        p1_summary = {}
        for line in p1.stdout.splitlines():
            if line.startswith("INST "):
                p1_instances.append(parse_kv(line[5:]))
            elif line.startswith("PILLAR1_SUMMARY "):
                p1_summary = parse_kv(line[len("PILLAR1_SUMMARY "):])

        # Run Pillar 2
        p2 = subprocess.run([bins["pillar2"]], capture_output=True, text=True, check=False)
        if p2.returncode != 0:
            sys.stderr.write(f"Pillar 2 failed rc={p2.returncode}:\n{p2.stdout}\n{p2.stderr}\n")
            return 1

        p2_rows = []
        p2_summary = {}
        for line in p2.stdout.splitlines():
            if line.startswith("BARRIER "):
                p2_rows.append(parse_kv(line[len("BARRIER "):]))
            elif line.startswith("PILLAR2_SUMMARY "):
                p2_summary = parse_kv(line[len("PILLAR2_SUMMARY "):])

        # Run Pillar 3 (normal + kill controls)
        p3 = subprocess.run([bins["pillar3"]], capture_output=True, text=True, check=False)
        if p3.returncode != 0:
            sys.stderr.write(f"Pillar 3 failed rc={p3.returncode}:\n{p3.stdout}\n{p3.stderr}\n")
            return 1
        p3_summary = {}
        for line in p3.stdout.splitlines():
            if line.startswith("PILLAR3_VERIFIED "):
                p3_summary = parse_kv(line[len("PILLAR3_VERIFIED "):])

        p3_kill_reach = subprocess.run(
            [bins["pillar3"], "--kill-reach"], capture_output=True, text=True, check=False
        )
        p3_kill_tape = subprocess.run(
            [bins["pillar3"], "--kill-tape"], capture_output=True, text=True, check=False
        )
        if p3_kill_reach.returncode != 2:
            sys.stderr.write(f"Expected kill-reach rc=2, got {p3_kill_reach.returncode}\n")
            return 1
        if p3_kill_tape.returncode != 3:
            sys.stderr.write(f"Expected kill-tape rc=3, got {p3_kill_tape.returncode}\n")
            return 1

    # Independently verify transcript SHA-256 against Pillar 1 instances
    fam_to_id = {
        "exp_path_dag": 0,
        "layered_expander": 1,
        "sparse_er_threshold": 2,
        "long_path_distractors": 3,
    }
    tx_lines = []
    for row in p1_instances:
        tx_lines.append(
            f"{row['n']}:{fam_to_id[row['family']]}:{row['label']}:{row['alg']}:{row['hash']}\n"
        )
    py_sha256_tx = hashlib.sha256("".join(tx_lines).encode("ascii")).hexdigest()
    sha256_cross_match = (py_sha256_tx == p3_summary.get("sha256_transcript"))
    if not sha256_cross_match:
        sys.stderr.write(
            f"SHA-256 mismatch: python={py_sha256_tx} vs c={p3_summary.get('sha256_transcript')}\n"
        )
        return 1

    # Crossing check: require exact BFS parity on all 40 instances AND genuine
    # asymptotic sub-log^2(n) clean space without catalytic tape.
    # For recursive repeated squaring: S_clean_sz(n) = L*(5L+3) = 5*L^2 + 3*L,
    # whose finite-size log-log slope approaches 2.0 from below (2 - 3/(5L+3))
    # while S_clean_sz / L^2 -> 5.0 (NOT 0).
    # For Krylov-Wiedemann/BM on Theta(n)-depth nilpotent DAGs: deg(minpoly(J_n)) = n,
    # requiring Omega(n log n) clean-space bits.
    exact_parity_all = (p1_summary.get("exact_matches") == 40)
    alpha_sz = p1_summary.get("ols_alpha_sz", 99.0)
    sec_sz = p1_summary.get("secant_alpha_sz_128_256", 99.0)
    jordan_full_rank = (p2_summary.get("jordan_all_full_rank") == 1)
    # Leading coefficient of S_clean_sz(n) / log2^2(n) at n=256 is > 5.0 and
    # nilpotency index / Hankel rank / minpoly degree = n across all sizes.
    n256_ratios = [r["ratio_sz_log2sq"] for r in p1_instances if r["n"] == 256]
    min_ratio_256 = min(n256_ratios) if n256_ratios else 99.0
    sub_log2sq_asymptotic = (min_ratio_256 < 1.0 and not jordan_full_rank)
    crossing_achieved = bool(exact_parity_all and sub_log2sq_asymptotic and alpha_sz < 1.85)

    summary = {
        "moonshot_branch": "c_wall_1_stconn",
        "branch_status": "OPEN",
        "research_gate": "diagnostic research audit only",
        "crossing_target": CROSSING_TARGET,
        "crossing_achieved": crossing_achieved,
        "compile_flags": "gcc " + " ".join(compile_flags) + " -lm",
        "instance_count": len(p1_instances),
        "exact_bfs_parity_count": p1_summary.get("exact_matches"),
        "pillar1_summary": p1_summary,
        "pillar1_instances": p1_instances,
        "pillar2_summary": p2_summary,
        "pillar2_barrier_rows": p2_rows,
        "pillar3_verifier": p3_summary,
        "python_sha256_transcript": py_sha256_tx,
        "sha256_cross_match": sha256_cross_match,
        "kill_controls": {
            "kill_reach_rc": p3_kill_reach.returncode,
            "kill_reach_expected": 2,
            "kill_reach_stdout": p3_kill_reach.stdout.strip(),
            "kill_tape_rc": p3_kill_tape.returncode,
            "kill_tape_expected": 3,
            "kill_tape_stdout": p3_kill_tape.stdout.strip(),
        },
        "pinned_obstruction": (
            "Non-monotone algebraic matrix-powering over F_p without catalytic tape "
            "fails to compress Theta(n)-depth acyclic condensation DAGs below Savitch's "
            "O(log^2 n) clean-space barrier. For nilpotent Jordan blocks J_n of size n, "
            "the nilpotency index is exactly n, the Hankel rank rank(H_n) = n, the Krylov "
            "subspace dimension is n, and deg(minpoly(A)) = n. Consequently, Krylov-Wiedemann "
            "or Berlekamp-Massey compression requires Omega(n log n) clean-space bits "
            "(exponent ~ 1.0 in n), while direct recursive repeated squaring over F_p "
            "retains Theta(log n) recursion depth with Theta(log n)-bit vertex and field "
            "registers per frame, yielding S_clean(n) = Theta(log^2 n) with alpha > 2.0."
        ),
    }

    out_json = os.path.join(here, "wall1_nonmonotone_matpow_stconn_summary.json")
    with open(out_json, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    print("RUN_OK")
    print(f"crossing_achieved={crossing_achieved}")
    print(f"exact_matches={p1_summary.get('exact_matches')}/{len(p1_instances)}")
    print(f"rec_verified_n16={p1_summary.get('rec_verified_n16')}/2")
    print(f"ols_alpha_sz={p1_summary.get('ols_alpha_sz')}")
    print(f"secant_alpha_sz_128_256={p1_summary.get('secant_alpha_sz_128_256')}")
    print(f"ols_alpha_fixed={p1_summary.get('ols_alpha_fixed')}")
    print(f"secant_alpha_fixed_128_256={p1_summary.get('secant_alpha_fixed_128_256')}")
    print(f"ols_alpha_bm={p1_summary.get('ols_alpha_bm')}")
    print(f"secant_alpha_bm_128_256={p1_summary.get('secant_alpha_bm_128_256')}")
    print(f"jordan_all_full_rank={p2_summary.get('jordan_all_full_rank')}")
    print(f"ols_bm_exp_n={p2_summary.get('ols_bm_exp_n')}")
    print(f"sec_bm_exp_128_256={p2_summary.get('sec_bm_exp_128_256')}")
    print(f"sha256_transcript={p3_summary.get('sha256_transcript')}")
    print(f"sha256_tape={p3_summary.get('sha256_tape_before')}")
    print(f"kill_reach_rc={p3_kill_reach.returncode} kill_tape_rc={p3_kill_tape.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
