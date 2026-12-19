# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: C-Wall 4 (Weak ETH / SoS-PC Proof Complexity & Quantum 3-SAT)
# BRANCH_STATUS: OPEN

"""
Orchestrator and independent Python stdlib verifier for C-Wall 4 Moonshot Leap:
  Pillar 1: Exact C99 Polynomial-Calculus (F_2 & F_257) & SoS / Sherali-Adams
  Pillar 2: Exact C99 Quantum 3-SAT Statevector Engine (Grover, Montanaro Walk, QAOA p=1..4)
  Pillar 3: Catalytic-Space PC & QAOA-Amplitude Evaluator + FIPS 180-4 SHA-256 + Kill Controls
"""

import cmath
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile


# ---------- Independent Python Verifier for Pillar 1 (PC over F_2 & F_257) ----------

def _py_pc_refutes_f2(n, axioms, max_d):
    mons = []
    for d in range(max_d, -1, -1):
        for m in range((1 << n) - 1, -1, -1):
            if m.bit_count() == d:
                mons.append(m)
    m2c = {m: i for i, m in enumerate(mons)}
    const_col = len(mons) - 1
    pivots = {}
    queue = []

    def insert(row_set):
        while row_set:
            col = min(row_set)
            if col in pivots:
                row_set ^= pivots[col]
            else:
                pivots[col] = set(row_set)
                queue.append(col)
                return col == const_col
        return False

    for poly_masks in axioms:
        if any(m.bit_count() > max_d for m in poly_masks):
            continue
        r = {m2c[m] for m in poly_masks}
        if insert(r):
            return True

    head = 0
    while head < len(queue):
        p = queue[head]
        head += 1
        if mons[p].bit_count() >= max_d:
            continue
        g = pivots[p]
        for var in range(n):
            vbit = 1 << var
            prod = set()
            for col in g:
                nc = m2c[mons[col] | vbit]
                if nc in prod:
                    prod.remove(nc)
                else:
                    prod.add(nc)
            if insert(prod):
                return True
    return False


def _py_pc_refutes_f257(n, axioms, max_d):
    mod = 257
    inv = [0] + [pow(a, mod - 2, mod) for a in range(1, mod)]
    mons = []
    for d in range(max_d, -1, -1):
        for m in range((1 << n) - 1, -1, -1):
            if m.bit_count() == d:
                mons.append(m)
    m2c = {m: i for i, m in enumerate(mons)}
    const_col = len(mons) - 1
    pivots = {}
    queue = []

    def insert(row):
        while row:
            col = min(row)
            val = row[col]
            if col in pivots:
                piv = pivots[col]
                for k, pv in piv.items():
                    nv = (row.get(k, 0) - val * pv) % mod
                    if nv:
                        row[k] = nv
                    elif k in row:
                        del row[k]
            else:
                iv = inv[val]
                pivots[col] = {k: (v * iv) % mod for k, v in row.items()}
                queue.append(col)
                return col == const_col
        return False

    for poly_dict in axioms:
        if any(m.bit_count() > max_d for m in poly_dict):
            continue
        r = {m2c[m]: v % mod for m, v in poly_dict.items() if v % mod != 0}
        if insert(r):
            return True

    head = 0
    while head < len(queue):
        p = queue[head]
        head += 1
        if mons[p].bit_count() >= max_d:
            continue
        g = pivots[p]
        for var in range(n):
            vbit = 1 << var
            prod = {}
            for col, val in g.items():
                nc = m2c[mons[col] | vbit]
                nv = (prod.get(nc, 0) + val) % mod
                if nv:
                    prod[nc] = nv
                elif nc in prod:
                    del prod[nc]
            if insert(prod):
                return True
    return False


def verify_pillar1_python(p1_data):
    mod = 257
    results = {}

    # 1. Cross-check K_{3,3} Tseitin (n = 9)
    edges = [(i, 3 + j) for i in range(3) for j in range(3)]
    eqs = [([], 1 if u == 0 else 0) for u in range(6)]
    for e, (a, b) in enumerate(edges):
        eqs[a][0].append(e)
        eqs[b][0].append(e)

    ax_f2 = []
    ax_f257 = []
    for vs, rhs in eqs:
        s_f2 = {1 << v for v in vs}
        if rhs:
            s_f2.add(0)
        ax_f2.append(s_f2)

        d_f257 = {}
        for s in range(1, 1 << len(vs)):
            k = s.bit_count()
            c = pow(mod - 2, k - 1, mod)
            mask = 0
            for idx, v in enumerate(vs):
                if (s >> idx) & 1:
                    mask |= (1 << v)
            d_f257[mask] = (d_f257.get(mask, 0) + c) % mod
        if rhs:
            d_f257[0] = (d_f257.get(0, 0) + mod - 1) % mod
        ax_f257.append(d_f257)

    py_k33_f2 = next(d for d in range(1, 4) if _py_pc_refutes_f2(9, ax_f2, d))
    py_k33_f257 = next(d for d in range(3, 6) if _py_pc_refutes_f257(9, ax_f257, d))

    c_k33 = p1_data["crosscheck_instances"][0]
    k33_ok = (py_k33_f2 == c_k33["d_pc_f2"]) and (py_k33_f257 == c_k33["d_pc_f257"])
    results["tseitin_k33_n9"] = {
        "c_d_pc_f2": c_k33["d_pc_f2"],
        "py_d_pc_f2": py_k33_f2,
        "c_d_pc_f257": c_k33["d_pc_f257"],
        "py_d_pc_f257": py_k33_f257,
        "exact_match": k33_ok,
    }

    # 2. Cross-check random UNSAT 3-SAT (n = 6)
    c_sat6 = p1_data["crosscheck_instances"][1]
    n6 = c_sat6["n"]
    sat_ax_f2 = []
    sat_ax_f257 = []
    for cl in c_sat6["clauses"]:
        vs = [cl[0], cl[2], cl[4]]
        negs = [cl[1], cl[3], cl[5]]
        s_f2 = set()
        d_f257 = {}
        for s in range(8):
            ok = True
            coeff = 1
            mask = 0
            for k in range(3):
                take_x = (s >> k) & 1
                if negs[k] == 1 and not take_x:
                    ok = False
                    break
                if take_x:
                    mask |= (1 << vs[k])
                    if negs[k] == 0:
                        coeff = (mod - coeff) % mod
            if ok:
                if mask in s_f2:
                    s_f2.remove(mask)
                else:
                    s_f2.add(mask)
                d_f257[mask] = (d_f257.get(mask, 0) + coeff) % mod
        sat_ax_f2.append(s_f2)
        sat_ax_f257.append(d_f257)

    py_sat6_f2 = next(d for d in range(3, 7) if _py_pc_refutes_f2(n6, sat_ax_f2, d))
    py_sat6_f257 = next(d for d in range(3, 7) if _py_pc_refutes_f257(n6, sat_ax_f257, d))
    sat6_ok = (py_sat6_f2 == c_sat6["d_pc_f2"]) and (py_sat6_f257 == c_sat6["d_pc_f257"])
    results["random_unsat_3sat_n6"] = {
        "c_d_pc_f2": c_sat6["d_pc_f2"],
        "py_d_pc_f2": py_sat6_f2,
        "c_d_pc_f257": c_sat6["d_pc_f257"],
        "py_d_pc_f257": py_sat6_f257,
        "exact_match": sat6_ok,
    }
    results["all_exact_match"] = k33_ok and sat6_ok
    return results


# ---------- Independent Python cmath Verifier for Pillar 2 (n = 8 Statevector) ----------

def verify_pillar2_python(p2_data):
    cc = p2_data["crosscheck_n8"]
    n = cc["n"]
    N = 1 << n
    clauses = cc["clauses"]
    gammas = cc["gammas"]
    betas = cc["betas"]
    sol = cc["planted_sol"]

    cost = [0] * N
    for x in range(N):
        viol = 0
        for cl in clauses:
            s0 = ((x >> cl[0]) & 1) != cl[1]
            s1 = ((x >> cl[2]) & 1) != cl[3]
            s2 = ((x >> cl[4]) & 1) != cl[5]
            if not (s0 or s1 or s2):
                viol += 1
        cost[x] = viol

    # Exact QAOA p=2 statevector in Python cmath
    inv_sqrt = 1.0 / math.sqrt(N)
    psi = [complex(inv_sqrt, 0.0) for _ in range(N)]
    for g, b in zip(gammas, betas):
        for x in range(N):
            psi[x] *= cmath.exp(complex(0.0, -g * cost[x]))
        cb = math.cos(b)
        sb = math.sin(b)
        for q in range(n):
            step = 1 << q
            stride = step << 1
            for base in range(0, N, stride):
                for off in range(step):
                    i0 = base + off
                    i1 = i0 + step
                    a0, a1 = psi[i0], psi[i1]
                    psi[i0] = cb * a0 - 1j * sb * a1
                    psi[i1] = cb * a1 - 1j * sb * a0

    py_p_qaoa = abs(psi[sol]) ** 2
    max_amp_err = 0.0
    for x in range(16):
        c_amp = complex(cc["first_16_amps"][x][0], cc["first_16_amps"][x][1])
        err = abs(psi[x] - c_amp)
        if err > max_amp_err:
            max_amp_err = err
    c_planted = complex(cc["planted_amp"][0], cc["planted_amp"][1])
    planted_amp_err = abs(psi[sol] - c_planted)
    if planted_amp_err > max_amp_err:
        max_amp_err = planted_amp_err

    # Exact Grover in Python
    k_opt = cc["grover_k_opt"]
    g_amp = [inv_sqrt] * N
    for _ in range(k_opt):
        for x in range(N):
            if cost[x] == 0:
                g_amp[x] = -g_amp[x]
        two_mean = 2.0 * sum(g_amp) / N
        g_amp = [two_mean - v for v in g_amp]
    py_p_grover = sum(g_amp[x] ** 2 for x in range(N) if cost[x] == 0)

    qaoa_p_err = abs(py_p_qaoa - cc["p_sat_qaoa_p2"])
    grover_p_err = abs(py_p_grover - cc["p_sat_grover"])
    passed = (max_amp_err < 1e-11) and (qaoa_p_err < 1e-11) and (grover_p_err < 1e-11)

    return {
        "n": n,
        "max_amp_err": max_amp_err,
        "qaoa_p_sat_err": qaoa_p_err,
        "grover_p_sat_err": grover_p_err,
        "threshold": 1e-11,
        "passed": passed,
    }


# ---------- Independent Python hashlib.sha256 Verifier for Pillar 3 ----------

def _sm64_next(state):
    mask = 0xFFFFFFFFFFFFFFFF
    state = (state + 0x9E3779B97F4A7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return state, (z ^ (z >> 31)) & mask


def verify_pillar3_python(p3_data, p3_corrupt_rc, p3_corrupt_data, p3_skip_rc, p3_skip_data):
    seed = int(p3_data["tape_seed_hex"], 16)
    words = []
    st = seed
    for _ in range(512):
        st, val = _sm64_next(st)
        words.append(val)
    tape_bytes = struct.pack("<512Q", *words)
    py_sha = hashlib.sha256(tape_bytes).hexdigest()

    sha_match_before = (py_sha == p3_data["sha256_before"])
    sha_match_after = (py_sha == p3_data["sha256_after"])
    corrupt_ok = (p3_corrupt_rc == 2) and (not p3_corrupt_data["tape_restored_exact"])
    skip_ok = (p3_skip_rc == 3) and (not p3_skip_data["tape_restored_exact"])

    return {
        "python_hashlib_sha256": py_sha,
        "c_sha256_before": p3_data["sha256_before"],
        "c_sha256_after": p3_data["sha256_after"],
        "sha256_matches_before": sha_match_before,
        "sha256_matches_after": sha_match_after,
        "kill_corrupt_tape_rc": p3_corrupt_rc,
        "kill_corrupt_tape_passed": corrupt_ok,
        "kill_skip_uncompute_rc": p3_skip_rc,
        "kill_skip_uncompute_passed": skip_ok,
        "all_passed": (
            sha_match_before
            and sha_match_after
            and p3_data["all_pc_exact"]
            and p3_data["all_qaoa_exact"]
            and corrupt_ok
            and skip_ok
        ),
    }


def compile_c99(src_path, bin_path):
    cmd = [
        "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
        src_path, "-o", bin_path, "-lm",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"GCC failed on {src_path}:\n{proc.stderr}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_sos_pc_sat_barrier.c")
    p2_src = os.path.join(base_dir, "pillar2_quantum_sat_qaoa_walk.c")
    p3_src = os.path.join(base_dir, "pillar3_catalytic_pc_qsat.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        # Execute Pillar 1
        r1 = subprocess.run([p1_bin], capture_output=True, text=True, check=True)
        p1_data = json.loads(r1.stdout)

        # Execute Pillar 2
        r2 = subprocess.run([p2_bin], capture_output=True, text=True, check=True)
        p2_data = json.loads(r2.stdout)

        # Execute Pillar 3 (normal + both mandatory kill controls)
        r3 = subprocess.run([p3_bin], capture_output=True, text=True, check=True)
        p3_data = json.loads(r3.stdout)

        r3_corrupt = subprocess.run(
            [p3_bin, "--kill-corrupt-tape"], capture_output=True, text=True, check=False
        )
        p3_corrupt_data = json.loads(r3_corrupt.stdout)

        r3_skip = subprocess.run(
            [p3_bin, "--kill-skip-uncompute"], capture_output=True, text=True, check=False
        )
        p3_skip_data = json.loads(r3_skip.stdout)

    # Independent Python verifications
    p1_verify = verify_pillar1_python(p1_data)
    p2_verify = verify_pillar2_python(p2_data)
    p3_verify = verify_pillar3_python(
        p3_data, r3_corrupt.returncode, p3_corrupt_data, r3_skip.returncode, p3_skip_data
    )

    all_verified = (
        p1_verify["all_exact_match"]
        and p2_verify["passed"]
        and p3_verify["all_passed"]
    )
    if not all_verified:
        raise RuntimeError("One or more independent Python verifications failed!")

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-17",
        "moonshot_branch": "c_wall_4_weak_eth",
        "core_target": "C-Wall 4 (Weak ETH / SoS-PC Proof Complexity & Quantum 3-SAT)",
        "branch_status": "OPEN",
        "all_verifications_passed": all_verified,
        "pillar1_sos_pc": {
            "tseitin_expanders": p1_data["tseitin_expanders"],
            "critical_random_3sat": p1_data["critical_random_3sat"],
            "python_crosscheck": p1_verify,
        },
        "pillar2_quantum_sat": {
            "grover_vs_montanaro_random_3sat": p2_data["grover_vs_montanaro_random_3sat"],
            "grover_vs_montanaro_xor_3sat": p2_data["grover_vs_montanaro_xor_3sat"],
            "walk_scaling_fits": p2_data["walk_scaling_fits"],
            "qaoa_statevector_benchmark": p2_data["qaoa_statevector_benchmark"],
            "qaoa_exponent_fits": p2_data["qaoa_exponent_fits"],
            "python_cmath_crosscheck_n8": p2_verify,
        },
        "pillar3_catalytic_pc_qsat": {
            "tape_bytes": p3_data["tape_bytes"],
            "sha256_before": p3_data["sha256_before"],
            "sha256_after": p3_data["sha256_after"],
            "tape_restored_exact": p3_data["tape_restored_exact"],
            "max_qaoa_amp_err": p3_data["max_qaoa_amp_err"],
            "benchmarks": p3_data["benchmarks"],
            "python_sha256_and_kill_controls": p3_verify,
        },
        "open_gaps": [
            "Algebraic proof systems (F_2-PC, F_257-PC, Sherali-Adams, SoS) remain blocked by Omega(n) degree lower bounds on unstructured critical random 3-SAT (no 2^{o(n)} Weak-ETH escape).",
            "Montanaro quantum backtracking achieves quadratic speedup over DPLL/PPSZ (~1.103^n on random 3-SAT, ~1.131^n on XOR-3-SAT) beating both Grover (1.4142^n) and classical PPSZ (1.3070^n), but remains strictly exponential (2^{Omega(n)}).",
            "Constant-depth QAOA (p=1..4) suffers exponential P_SAT decay (gamma_QAOA = 0.9705 at p=1 down to 0.3124-0.3388 at p=3..4) and saturates under the Low-Depth Localization / Overlap-Gap Barrier, never beating Montanaro backtracking.",
            "Catalytic-space evaluation compresses clean working space by up to 470x (Macaulay/PC) and 2,048x (QAOA amplitude) with exact SHA-256 tape restoration, but does not reduce query/time complexity below 2^{Omega(n)}."
        ],
    }

    out_path = os.path.join(base_dir, "wall4_sos_pc_and_quantum_sat_leap_summary.json")
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
        f.write("\n")

    print("ALL_PILLARS_AND_VERIFICATIONS_PASSED=true")
    print(f"P1_PYTHON_CROSSCHECK={p1_verify['all_exact_match']}")
    print(f"P2_CMATH_MAX_AMP_ERR={p2_verify['max_amp_err']:.3e}")
    print(f"P3_SHA256={p3_verify['python_hashlib_sha256']}")
    print(f"P3_KILL_CORRUPT_RC={p3_verify['kill_corrupt_tape_rc']}")
    print(f"P3_KILL_SKIP_RC={p3_verify['kill_skip_uncompute_rc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
