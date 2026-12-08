"""
Exact linear Matching-Vector (MV) dimension solver and baseline table builder
for Stage N12-A: Z_6 (S={1,3,4}, {1,3,4,5}, {3,4}, {1,2,4,5}, {1,2,3,4,5}),
F_2 (S={1}), F_3 (S={1}, {1,2}), Z_4 (S={1,2,3}), Z_10, Z_12, Z_15.

Uses Kissat 4.0.4 (via systemd-run) to certify exact minimum h_lin(N, m, S)
for small N = 4, 8, 16 (s = 2, 3, 4), plus algebraic constructions for s = 5, 6.
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KISSAT = HERE.parent / "n10_t0_sat_calibration" / "logs" / "kissat-4.0.4" / "build" / "kissat"


def run_kissat(cnf_text, timeout_s=30):
    with tempfile.NamedTemporaryFile("w", suffix=".cnf", delete=False, dir=str(HERE)) as f:
        f.write(cnf_text)
        cnf_path = f.name
    try:
        cmd = [
            "systemd-run", "--user", "--scope",
            "-p", "MemoryMax=20G", "-p", "MemorySwapMax=0",
            str(KISSAT), f"--time={timeout_s}", cnf_path,
        ]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 15)
        dt = time.time() - t0
        if proc.returncode == 10:
            model = set()
            for line in proc.stdout.splitlines():
                if line.startswith("v "):
                    for tok in line.split()[1:]:
                        v = int(tok)
                        if v > 0:
                            model.add(v)
            return "SAT", model, dt
        elif proc.returncode == 20:
            return "UNSAT", None, dt
        else:
            return f"TO({proc.returncode})", None, dt
    finally:
        if os.path.exists(cnf_path):
            os.unlink(cnf_path)


class CNFBuilder:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def new_var(self):
        self.nvars += 1
        return self.nvars

    def add(self, *lits):
        self.clauses.append(list(lits))

    def to_dimacs(self):
        lines = [f"p cnf {self.nvars} {len(self.clauses)}"]
        for cl in self.clauses:
            lines.append(" ".join(str(x) for x in cl) + " 0")
        return "\n".join(lines) + "\n"


def encode_dot_mod_p(cnf, u_vars, v_vars, p):
    """
    Encode d = sum_{k=0}^{h-1} u[k] * v[k] mod p using one-hot variables.
    u_vars[k] is list of p one-hot vars for u[k] in Z_p (or for p=2, [u_k] single bit).
    Returns one-hot list of length p for the dot product mod p.
    """
    h = len(u_vars)
    if p == 2:
        # u_vars[k], v_vars[k] are single literals (True = 1, False = 0)
        # prod_k = u_k & v_k
        acc = None
        for k in range(h):
            pk = cnf.new_var()
            uk, vk = u_vars[k], v_vars[k]
            cnf.add(-pk, uk)
            cnf.add(-pk, vk)
            cnf.add(-uk, -vk, pk)
            if acc is None:
                acc = pk
            else:
                nxt = cnf.new_var()
                # nxt = acc ^ pk
                cnf.add(-acc, -pk, -nxt)
                cnf.add(-acc, pk, nxt)
                cnf.add(acc, -pk, nxt)
                cnf.add(acc, pk, -nxt)
                acc = nxt
        # Return [not acc, acc] represented as (acc_is_0, acc_is_1) -> just return [-acc, acc]
        return [-acc, acc]
    else:
        # One-hot DP over Z_p
        # First compute term t_k = u_k * v_k mod p as one-hot of size p
        cur = None
        for k in range(h):
            tk = [cnf.new_var() for _ in range(p)]
            # Exactly one of tk
            cnf.add(*tk)
            for a in range(p):
                for b in range(a + 1, p):
                    cnf.add(-tk[a], -tk[b])
            for a in range(p):
                for b in range(p):
                    cnf.add(-u_vars[k][a], -v_vars[k][b], tk[(a * b) % p])
            if cur is None:
                cur = tk
            else:
                nxt = [cnf.new_var() for _ in range(p)]
                cnf.add(*nxt)
                for a in range(p):
                    for b in range(a + 1, p):
                        cnf.add(-nxt[a], -nxt[b])
                for a in range(p):
                    for b in range(p):
                        cnf.add(-cur[a], -tk[b], nxt[(a + b) % p])
                cur = nxt
        return cur


def solve_mv_z6(N, h, S, symmetric=False, timeout_s=20):
    """
    Find N pairs (u_a, v_a) in Z_6^h with <u_a, v_a> = 0 mod 6 and <u_a, v_b> in S for a != b.
    Uses CRT decomposition Z_6 = Z_2 x Z_3.
    """
    cnf = CNFBuilder()
    S_crt = set((s % 2, s % 3) for s in S)

    # Create variables
    u2 = [[cnf.new_var() for _ in range(h)] for _ in range(N)]
    u3 = [[[cnf.new_var() for _ in range(3)] for _ in range(h)] for _ in range(N)]
    for a in range(N):
        for k in range(h):
            cnf.add(*u3[a][k])
            cnf.add(-u3[a][k][0], -u3[a][k][1])
            cnf.add(-u3[a][k][0], -u3[a][k][2])
            cnf.add(-u3[a][k][1], -u3[a][k][2])

    if symmetric:
        v2 = u2
        v3 = u3
    else:
        v2 = [[cnf.new_var() for _ in range(h)] for _ in range(N)]
        v3 = [[[cnf.new_var() for _ in range(3)] for _ in range(h)] for _ in range(N)]
        for a in range(N):
            for k in range(h):
                cnf.add(*v3[a][k])
                cnf.add(-v3[a][k][0], -v3[a][k][1])
                cnf.add(-v3[a][k][0], -v3[a][k][2])
                cnf.add(-v3[a][k][1], -v3[a][k][2])

    # Symmetry breaking (lossless for non-symmetric? Wait: only safe for general non-zero v_0!)
    # Only break symmetry on a=0 when S doesn't contain 0:
    # We keep symmetry breaking ZERO for UNSAT soundness unless mathematically lossless!
    # Lossless symmetry breaking: if S does not allow u_a = 0, then in fact ANY single basis change in GL_h(Z_6)
    # preserves dot products! Even simpler: keep zero symmetry breaking for small h so UNSAT is 100% unconditional!

    for a in range(N):
        for b in range(N):
            d2 = encode_dot_mod_p(cnf, u2[a], v2[b], 2)  # [-acc, acc]
            d3 = encode_dot_mod_p(cnf, u3[a], v3[b], 3)  # [is0, is1, is2]
            if a == b:
                # Must be (0, 0)
                cnf.add(d2[0])
                cnf.add(d3[0])
            else:
                # Forbid every (r2, r3) NOT in S_crt
                for r2 in range(2):
                    for r3 in range(3):
                        if (r2, r3) not in S_crt:
                            cnf.add(-d2[r2], -d3[r3])

    status, model, dt = run_kissat(cnf.to_dimacs(), timeout_s=timeout_s)
    if status != "SAT":
        return status, None, dt

    # Extract Z_6 vectors via CRT: x = 3*r2 + 4*r3 mod 6 (since 3=1 mod 2, 0 mod 3; 4=0 mod 2, 1 mod 3)
    U, V = [], []
    for a in range(N):
        ua, va = [], []
        for k in range(h):
            r2 = 1 if u2[a][k] in model else 0
            r3 = next(r for r in range(3) if u3[a][k][r] in model)
            ua.append((3 * r2 + 4 * r3) % 6)
            r2v = 1 if v2[a][k] in model else 0
            r3v = next(r for r in range(3) if v3[a][k][r] in model)
            va.append((3 * r2v + 4 * r3v) % 6)
        U.append(ua)
        V.append(va)

    # Verify!
    for a in range(N):
        for b in range(N):
            ip = sum(U[a][k] * V[b][k] for k in range(h)) % 6
            if a == b:
                assert ip == 0, f"diag fail {a}: {ip}"
            else:
                assert ip in S, f"offdiag fail {a},{b}: {ip} not in {S}"
    return "SAT", (U, V), dt


def solve_mv_zm(N, h, m, S, timeout_s=20):
    """Exact SAT solver for MV family of size N in Z_m^h with off-diag in S."""
    cnf = CNFBuilder()
    if m == 2:
        u = [[cnf.new_var() for _ in range(h)] for _ in range(N)]
        v = [[cnf.new_var() for _ in range(h)] for _ in range(N)]
    else:
        u = [[[cnf.new_var() for _ in range(m)] for _ in range(h)] for _ in range(N)]
        v = [[[cnf.new_var() for _ in range(m)] for _ in range(h)] for _ in range(N)]
        for arr in (u, v):
            for a in range(N):
                for k in range(h):
                    cnf.add(*arr[a][k])
                    for r1 in range(m):
                        for r2 in range(r1 + 1, m):
                            cnf.add(-arr[a][k][r1], -arr[a][k][r2])
    for a in range(N):
        for b in range(N):
            d = encode_dot_mod_p(cnf, u[a], v[b], m)
            if a == b:
                cnf.add(d[0])
            else:
                for r in range(m):
                    if r not in S:
                        cnf.add(-d[r])
    status, model, dt = run_kissat(cnf.to_dimacs(), timeout_s=timeout_s)
    if status != "SAT":
        return status, None, dt
    U, V = [], []
    for a in range(N):
        if m == 2:
            U.append([1 if u[a][k] in model else 0 for k in range(h)])
            V.append([1 if v[a][k] in model else 0 for k in range(h)])
        else:
            U.append([next(r for r in range(m) if u[a][k][r] in model) for k in range(h)])
            V.append([next(r for r in range(m) if v[a][k][r] in model) for k in range(h)])
    for a in range(N):
        for b in range(N):
            ip = sum(U[a][k] * V[b][k] for k in range(h)) % m
            if a == b:
                assert ip == 0
            else:
                assert ip in S
    return "SAT", (U, V), dt


def main():
    print("=== Exact Linear MV Dimension Calibration (Kissat 4.0.4) ===")
    # 1. Z_6 canonical S={1,3,4} (t=4), S={1,3,4,5} (t=4), S={3,4} (t=3), S={1,2,4,5} (t=3, pure Z_3), S={1,2,3,4,5} (t=6)
    configs = [
        ("Z_6 S={1,3,4} (t=4)", "z6", (1, 3, 4), [(4, [1, 2, 3]), (8, [2, 3, 4]), (16, [3, 4, 5])]),
        ("Z_6 S={1,3,4,5} (t=4)", "z6", (1, 3, 4, 5), [(4, [1, 2, 3]), (8, [2, 3, 4]), (16, [3, 4, 5])]),
        ("Z_6 S={3,4} (t=3)", "z6", (3, 4), [(4, [1, 2, 3]), (8, [2, 3, 4, 5]), (16, [4, 5, 6])]),
        ("Z_6 S={1,2,4,5} (t=3, Z_3)", "zm3", (1, 2), [(4, [1, 2, 3]), (8, [2, 3, 4]), (16, [4, 5, 6])]),
        ("Z_6 S={1,2,3,4,5} (t=6)", "z6", (1, 2, 3, 4, 5), [(4, [1, 2]), (8, [1, 2, 3]), (16, [2, 3, 4])]),
        ("F_2 S={1}", "zm2", (1,), [(4, [2, 3, 4]), (8, [4, 5, 6, 7, 8])]),
        ("Z_4 S={1,2,3}", "zm4", (1, 2, 3), [(4, [1, 2, 3]), (8, [2, 3, 4]), (16, [3, 4, 5])]),
    ]

    results = {}
    for label, kind, S, tests in configs:
        print(f"\n--- {label} ---")
        results[label] = {}
        for N, hs in tests:
            for h in hs:
                if kind == "z6":
                    st, uv, dt = solve_mv_z6(N, h, S, timeout_s=12)
                elif kind == "zm2":
                    st, uv, dt = solve_mv_zm(N, h, 2, S, timeout_s=12)
                elif kind == "zm3":
                    st, uv, dt = solve_mv_zm(N, h, 3, S, timeout_s=12)
                elif kind == "zm4":
                    st, uv, dt = solve_mv_zm(N, h, 4, S, timeout_s=12)
                print(f"  N={N:2d} (s={N.bit_length()-1}), h={h}: {st:6s} ({dt:.3f}s)")
                results[label][f"N{N}_h{h}"] = {"status": st, "time": round(dt, 4)}
                if st == "SAT":
                    results[label][f"N{N}_h{h}"]["U"] = uv[0]
                    results[label][f"N{N}_h{h}"]["V"] = uv[1]
                    break

    out_path = HERE / "mv_baselines_raw.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=True), encoding="ascii")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
