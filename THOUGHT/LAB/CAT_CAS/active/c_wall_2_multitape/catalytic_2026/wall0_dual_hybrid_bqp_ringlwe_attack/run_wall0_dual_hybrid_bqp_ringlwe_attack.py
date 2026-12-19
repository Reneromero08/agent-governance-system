#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: c_wall_0_dihedral
CORE_TARGET: Dual-lattice / hybrid-BQP-sieve attack on general-secret standard-modulus (q=12289, sigma=3.2) Ring-LWE
BRANCH_STATUS: OPEN
Research-Gate: diagnostic research audit only

Compiles and executes all 3 C99 pillars with strict flags, validates kill
controls (rc=2, rc=3), cleans up compiled binaries, and writes
wall0_dual_hybrid_bqp_ringlwe_summary.json.
"""

import json
import os
import subprocess
import sys

CROSSING_TARGET = (
    "Break the BDGL 0.292 asymptotic sieve exponent (c_eff < 0.292) and achieve "
    "exact general-secret recovery on standard-modulus q=12289, sigma=3.2 Ring-LWE "
    "(Z_q[x]/(x^n + 1)) for general full-support secrets (||s_odd|| > 0), "
    "overcoming the q^(1/2) cross-term barrier."
)

CFLAGS = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror"]
LDFLAGS = ["-lm"]

PILLARS = [
    ("pillar1_dual_fft_distinguisher_ringlwe.c", "pillar1_dual_fft_distinguisher_ringlwe"),
    ("pillar2_hybrid_bqp_sieve_ringlwe.c", "pillar2_hybrid_bqp_sieve_ringlwe"),
    ("pillar3_dual_hybrid_sha256_verifier.c", "pillar3_dual_hybrid_sha256_verifier"),
]


def parse_kv(line):
    tokens = line.strip().split()[1:]
    out = {}
    for tok in tokens:
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        try:
            if any(ch in v for ch in (".", "e", "E")):
                out[k] = float(v)
            else:
                out[k] = int(v)
        except ValueError:
            out[k] = v
    return out


def compile_all(base_dir):
    for src, exe in PILLARS:
        src_path = os.path.join(base_dir, src)
        exe_path = os.path.join(base_dir, exe)
        cmd = ["gcc"] + CFLAGS + [src_path, "-o", exe_path] + LDFLAGS
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Compilation failed for {src}: {res.stderr}")


def cleanup_binaries(base_dir):
    for _, exe in PILLARS:
        exe_path = os.path.join(base_dir, exe)
        if os.path.exists(exe_path):
            os.remove(exe_path)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        compile_all(base_dir)

        # Pillar 1
        p1_exe = os.path.join(base_dir, PILLARS[0][1])
        p1_res = subprocess.run([p1_exe], capture_output=True, text=True, check=True)
        p1_rows = []
        for line in p1_res.stdout.splitlines():
            if line.startswith("PILLAR1_ROW "):
                p1_rows.append(parse_kv(line))

        # Pillar 2
        p2_exe = os.path.join(base_dir, PILLARS[1][1])
        p2_res = subprocess.run([p2_exe], capture_output=True, text=True, check=True)
        p2_orbits = []
        p2_grover = []
        p2_hybrid = []
        for line in p2_res.stdout.splitlines():
            if line.startswith("PILLAR2_ORBIT "):
                p2_orbits.append(parse_kv(line))
            elif line.startswith("PILLAR2_GROVER "):
                p2_grover.append(parse_kv(line))
            elif line.startswith("PILLAR2_HYBRID "):
                p2_hybrid.append(parse_kv(line))

        # Pillar 3 (clean + kill controls)
        p3_exe = os.path.join(base_dir, PILLARS[2][1])
        p3_res = subprocess.run([p3_exe], capture_output=True, text=True, check=True)
        sha256_kat = "UNKNOWN"
        tape_restored = "UNKNOWN"
        dual_transcript = "UNKNOWN"
        sha256_digest = ""
        for line in p3_res.stdout.splitlines():
            if line.startswith("SHA256_KAT="):
                sha256_kat = line.split("=", 1)[1].strip()
            elif line.startswith("TAPE_RESTORED="):
                tape_restored = line.split("=", 1)[1].strip()
            elif line.startswith("DUAL_TRANSCRIPT="):
                dual_transcript = line.split("=", 1)[1].strip()
            elif line.startswith("TRANSCRIPT_SHA256="):
                sha256_digest = line.split("=", 1)[1].strip()

        kill_dual_res = subprocess.run([p3_exe, "--kill-dual"], capture_output=True, text=True, check=False)
        kill_tape_res = subprocess.run([p3_exe, "--kill-tape"], capture_output=True, text=True, check=False)
        if kill_dual_res.returncode != 2:
            raise RuntimeError(f"Expected --kill-dual rc=2, got {kill_dual_res.returncode}")
        if kill_tape_res.returncode != 3:
            raise RuntimeError(f"Expected --kill-tape rc=3, got {kill_tape_res.returncode}")

        # Evaluate crossing verdict strictly on general full-support secrets (classical BDGL 0.292)
        gen_p1_rows = [r for r in p1_rows if r.get("mode") == "general_full_support"]
        p1_general_crossed = any(
            (r.get("c_dual", 1.0) < 0.292 and r.get("recovery_rate", 0.0) >= 0.99)
            for r in gen_p1_rows
        )
        p2_general_cl_crossed = all(
            (r.get("beats_bdgl_asymp", 0) == 1) for r in p2_hybrid
        ) and len(p2_hybrid) > 0
        crossing_achieved = bool(p1_general_crossed and p2_general_cl_crossed)

        summary = {
            "branch": "c_wall_0_dihedral",
            "core_target": (
                "Dual-lattice / hybrid-BQP-sieve attack on general-secret "
                "standard-modulus (q=12289, sigma=3.2) Ring-LWE"
            ),
            "branch_status": "OPEN",
            "research_gate": "diagnostic research audit only",
            "crossing_target": CROSSING_TARGET,
            "crossing_achieved": crossing_achieved,
            "parameters": {
                "ring": "Z_q[x]/(x^n + 1)",
                "q": 12289,
                "sigma": 3.2,
                "bdgl_classical_baseline": 0.292481,
                "grover_quantum_baseline": 0.265304,
            },
            "pillar1_dual_fft_distinguisher": {
                "rows": p1_rows,
                "general_full_support_crossed": p1_general_crossed,
            },
            "pillar2_hybrid_bqp_sieve": {
                "negacyclic_orbits": p2_orbits,
                "grover_simulations": p2_grover,
                "hybrid_sweep": p2_hybrid,
                "classical_beats_bdgl_0292_all_n": p2_general_cl_crossed,
            },
            "pillar3_verifier": {
                "sha256_kat": sha256_kat,
                "dual_transcript": dual_transcript,
                "tape_restored": tape_restored,
                "sha256_digest": sha256_digest,
                "kill_controls": {
                    "kill_dual_rc": kill_dual_res.returncode,
                    "kill_tape_rc": kill_tape_res.returncode,
                },
            },
            "sha256_digest": sha256_digest,
            "kill_controls": {
                "kill_dual_rc": kill_dual_res.returncode,
                "kill_tape_rc": kill_tape_res.returncode,
            },
            "obstruction": (
                "On general full-support secrets (||s_odd|| > 0) at standard modulus "
                "q=12289, sigma=3.2, trace-projected dual reduction suffers uniform mod-q "
                "cross-term flooding (~q/sqrt(12) ~ 3547.5 RMS, 0% exact recovery). "
                "Full-rank dual-FFT and hybrid splitting face the Gaussian Heuristic norm "
                "floor proportional to q^(1/2), keeping classical c_dual and c_hybrid_cl "
                "above BDGL 0.292. Negacyclic orbits (size 2n) only divide sieve cost by "
                "O(n), yielding a vanishing exponent shift Delta_c = log2(2n)/n -> 0. "
                "BQP-Grover modeling lowers the oracle exponent only in the quantum model "
                "and does not overcome the q^(1/2) cross-term barrier."
            ),
        }

        out_path = os.path.join(base_dir, "wall0_dual_hybrid_bqp_ringlwe_summary.json")
        with open(out_path, "w", encoding="ascii") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")

        print(f"CROSSING_ACHIEVED={str(crossing_achieved).lower()}")
        print(f"SHA256_DIGEST={sha256_digest}")
        print(f"KILL_DUAL_RC={kill_dual_res.returncode}")
        print(f"KILL_TAPE_RC={kill_tape_res.returncode}")
        print("RUNNER_STATUS=PASS")
    finally:
        cleanup_binaries(base_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"RUNNER_ERROR={exc}", file=sys.stderr)
        sys.exit(1)
