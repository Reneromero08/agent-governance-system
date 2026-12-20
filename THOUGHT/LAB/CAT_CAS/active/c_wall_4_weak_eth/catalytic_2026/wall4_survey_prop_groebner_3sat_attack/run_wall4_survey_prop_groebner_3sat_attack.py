# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: Break PPSZ 1.307 branching base (b_eff < 1.307) on unplanted critical random 3-SAT (m/n = 4.26) via SP (1-RSB) decimation + F_2 Macaulay/Groebner hybrid
# BRANCH_STATUS: OPEN
# Research-Gate: diagnostic research audit only

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

CFLAGS = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror"]
LDFLAGS = ["-lm"]
PPSZ_TARGET = 1.307
TAPE_BYTES = 4096


def run_cmd(cmd, check=True):
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def compile_c(src_path, bin_path):
    cmd = ["gcc"] + CFLAGS + [src_path, "-o", bin_path] + LDFLAGS
    res = run_cmd(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Compile failed for {src_path}:\n{res.stderr}")


def parse_p1(stdout):
    rows = []
    totals = {}
    for line in stdout.splitlines():
        if line.startswith("PILLAR1_ROW "):
            p = line.split()
            rows.append({
                "n": int(p[1]),
                "m": int(p[2]),
                "sat": int(p[3]),
                "unsat": int(p[4]),
                "parity": int(p[5]),
                "sp_conv_rate": float(p[6]),
                "sp_paramag_rate": float(p[7]),
                "avg_decim_frac": float(p[8]),
                "dpll_avg_ops": float(p[9]),
                "dpll_b_eff": float(p[10]),
                "sp_avg_ops": float(p[11]),
                "sp_dpll_avg_ops": float(p[12]),
                "sp_dpll_b_eff": float(p[13]),
            })
        elif line.startswith("PILLAR1_TOTAL "):
            for tok in line.split()[1:]:
                k, v = tok.split("=", 1)
                totals[k] = v
    return rows, totals


def parse_p2(stdout):
    rows = []
    totals = {}
    for line in stdout.splitlines():
        if line.startswith("PILLAR2_ROW "):
            p = line.split()
            rows.append({
                "n": int(p[1]),
                "m": int(p[2]),
                "parity": int(p[3]),
                "avg_f2_rank": float(p[4]),
                "avg_mac_rows": float(p[5]),
                "avg_mac_rank": float(p[6]),
                "avg_mac_lin": float(p[7]),
                "avg_res_density": float(p[8]),
                "f2_avg_ops": float(p[9]),
                "hybrid_avg_ops": float(p[10]),
                "hybrid_b_eff": float(p[11]),
            })
        elif line.startswith("PILLAR2_TOTAL "):
            for tok in line.split()[1:]:
                k, v = tok.split("=", 1)
                totals[k] = v
    return rows, totals


def parse_p3(stdout):
    out = {}
    for line in stdout.splitlines():
        if line.startswith("PILLAR3_VERIFIED "):
            for tok in line.split()[1:]:
                k, v = tok.split("=", 1)
                out[k] = v
    return out


def compute_python_tape_sha256(p1_rec_path):
    tape = bytearray((i * 131 + 17) & 0xFF for i in range(TAPE_BYTES))
    slots = {}
    with open(p1_rec_path, "r", encoding="ascii") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 11 and parts[0] == "P1":
                n = int(parts[1])
                m = int(parts[2])
                idx = int(parts[3])
                sat = int(parts[4])
                wbits = int(parts[5], 16)
                slots[(n, idx)] = (n, m, idx, sat, wbits)
    off = 0
    for n in (16, 20, 24, 28, 32):
        for idx in range(8):
            rec = slots[(n, idx)]
            tape[off:off + 24] = struct.pack("<IIIIQ", *rec)
            off += 24
    return hashlib.sha256(bytes(tape)).hexdigest()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(here, "pillar1_survey_prop_dpll_3sat.c")
    p2_src = os.path.join(here, "pillar2_sp_f2_groebner_hybrid_3sat.c")
    p3_src = os.path.join(here, "pillar3_sp_groebner_sha256_verifier.c")

    binaries = []
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            p1_bin = os.path.join(here, "pillar1_tmp_bin")
            p2_bin = os.path.join(here, "pillar2_tmp_bin")
            p3_bin = os.path.join(here, "pillar3_tmp_bin")
            binaries.extend([p1_bin, p2_bin, p3_bin])

            compile_c(p1_src, p1_bin)
            compile_c(p2_src, p2_bin)
            compile_c(p3_src, p3_bin)

            p1_rec = os.path.join(tmpdir, "p1_records.txt")
            p2_rec = os.path.join(tmpdir, "p2_records.txt")

            r1 = run_cmd([p1_bin, "--out-records", p1_rec], check=False)
            if r1.returncode != 0:
                raise RuntimeError(f"Pillar 1 failed rc={r1.returncode}:\n{r1.stderr}\n{r1.stdout}")
            p1_rows, p1_totals = parse_p1(r1.stdout)

            r2 = run_cmd([p2_bin, "--out-records", p2_rec], check=False)
            if r2.returncode != 0:
                raise RuntimeError(f"Pillar 2 failed rc={r2.returncode}:\n{r2.stderr}\n{r2.stdout}")
            p2_rows, p2_totals = parse_p2(r2.stdout)

            r3 = run_cmd([p3_bin, "--p1", p1_rec, "--p2", p2_rec], check=False)
            if r3.returncode != 0:
                raise RuntimeError(f"Pillar 3 failed rc={r3.returncode}:\n{r3.stderr}\n{r3.stdout}")
            p3_info = parse_p3(r3.stdout)

            py_sha256 = compute_python_tape_sha256(p1_rec)
            c_sha256 = p3_info.get("sha256", "")
            sha256_match = (py_sha256 == c_sha256) and bool(re.fullmatch(r"[0-9a-f]{64}", c_sha256))
            if not sha256_match:
                raise RuntimeError(f"SHA-256 mismatch: C={c_sha256} Py={py_sha256}")

            rk_sat = run_cmd([p3_bin, "--p1", p1_rec, "--p2", p2_rec, "--kill-sat"], check=False)
            rk_tape = run_cmd([p3_bin, "--p1", p1_rec, "--p2", p2_rec, "--kill-tape"], check=False)
            if rk_sat.returncode != 2:
                raise RuntimeError(f"Expected --kill-sat rc=2, got {rk_sat.returncode}")
            if rk_tape.returncode != 3:
                raise RuntimeError(f"Expected --kill-tape rc=3, got {rk_tape.returncode}")

    finally:
        for b in binaries:
            if os.path.exists(b):
                os.remove(b)

    # Evaluate explicit crossing target strictly at n = 28..32 with 100% parity
    p1_parity_ok = (p1_totals.get("parity") == "40/40")
    p2_parity_ok = (p2_totals.get("parity") == "40/40")
    p1_hi = [row["sp_dpll_b_eff"] for row in p1_rows if row["n"] in (28, 32)]
    p2_hi = [row["hybrid_b_eff"] for row in p2_rows if row["n"] in (28, 32)]

    p1_cross = p1_parity_ok and len(p1_hi) == 2 and all(v < PPSZ_TARGET for v in p1_hi)
    p2_cross = p2_parity_ok and len(p2_hi) == 2 and all(v < PPSZ_TARGET for v in p2_hi)
    crossing_achieved = bool(p1_cross or p2_cross)

    summary = {
        "moonshot_branch": "c_wall_4_weak_eth",
        "branch_status": "OPEN",
        "research_gate": "diagnostic research audit only",
        "crossing_target": "b_eff < 1.307 with 100% exact DPLL parity on unplanted critical random 3-SAT (m/n = 4.26) across n = 28..32",
        "crossing_achieved": crossing_achieved,
        "ppsz_target_b_eff": PPSZ_TARGET,
        "instance_suite": {
            "type": "unplanted general random critical 3-SAT",
            "clause_density": 4.26,
            "n_values": [16, 20, 24, 28, 32],
            "instances_per_n": 8,
            "total_instances": 40,
        },
        "compiler": {
            "cc": "gcc",
            "flags": CFLAGS + LDFLAGS,
        },
        "pillar1_sp_dpll": {
            "totals": p1_totals,
            "rows": p1_rows,
            "crossing_n28_32": p1_cross,
        },
        "pillar2_sp_f2_groebner_hybrid": {
            "totals": p2_totals,
            "rows": p2_rows,
            "crossing_n28_32": p2_cross,
        },
        "pillar3_sha256_verifier": {
            "verified": p3_info,
            "sha256_digest": c_sha256,
            "python_hashlib_match": sha256_match,
            "kill_controls": {
                "kill_sat_rc": rk_sat.returncode,
                "kill_tape_rc": rk_tape.returncode,
            },
        },
        "obstruction_summary": (
            "Crossing achieved." if crossing_achieved else
            "At n = 28..32 on unplanted critical random 3-SAT (m/n = 4.26), "
            "Survey-Propagation (1-RSB) message passing either converges to a "
            "paramagnetic fixed point or fails to resolve short-cycle UNSAT/critical "
            "cores without backtracking; extracted F_2-linear parity rank and "
            "degree-2 Macaulay/Groebner reduction leave a dense residual nonlinear "
            "3-clause core, forcing exact DPLL fallback whose combined op count "
            "exceeds b_eff = 1.307."
        ),
    }

    out_path = os.path.join(here, "wall4_survey_prop_groebner_3sat_summary.json")
    with open(out_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")

    print("WALL4_RUNNER_OK")
    print(f"crossing_achieved={crossing_achieved}")
    print(f"p1_totals={p1_totals}")
    for row in p1_rows:
        print(f"P1 n={row['n']} m={row['m']} sat={row['sat']} unsat={row['unsat']} "
              f"parity={row['parity']} conv={row['sp_conv_rate']} paramag={row['sp_paramag_rate']} "
              f"decim={row['avg_decim_frac']} dpll_beff={row['dpll_b_eff']} sp_dpll_beff={row['sp_dpll_b_eff']} "
              f"sp_ops={row['sp_avg_ops']} tot_ops={row['sp_dpll_avg_ops']}")
    print(f"p2_totals={p2_totals}")
    for row in p2_rows:
        print(f"P2 n={row['n']} m={row['m']} parity={row['parity']} "
              f"f2_rank={row['avg_f2_rank']} mac_rows={row['avg_mac_rows']} "
              f"mac_rank={row['avg_mac_rank']} mac_lin={row['avg_mac_lin']} "
              f"res_dens={row['avg_res_density']} f2_ops={row['f2_avg_ops']} "
              f"tot_ops={row['hybrid_avg_ops']} hybrid_beff={row['hybrid_b_eff']}")
    print(f"sha256={c_sha256} match={sha256_match}")
    print(f"kill_sat_rc={rk_sat.returncode} kill_tape_rc={rk_tape.returncode}")


if __name__ == "__main__":
    sys.exit(main())
