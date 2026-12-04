#!/usr/bin/env python3
"""
Standalone Zero-Cheat Verifier (`verify_t1.py`) for Stage N10 Track T1.

Independently verifies EVERY witness in `witnesses_t1.json` via:
  1. Vinciguerra Def. 2.2 structural & passive-output compliance (zero O-reads, elementary polynomial shears, exact access count `t`, weight <= 2).
  2. Independent SymPy symbolic polynomial replay over Z[x, w_0, ..., w_{m-1}] (ZERO shared code with synthesizer!).
  3. 5 distinct good primes (>= 10^9 + 7) x 1000 random trials = 5000/5000 numerical replay per witness!
  4. Exact integer verification of all exponent separation & Vinciguerra Thm. 5.2 scalar-count inequalities.
  5. Lean 4.35.0 source hygiene audit (zero `sorry`, `admit`, `native_decide`, `axiom`, `unsafe`, `implemented_by`, `@[extern]`, `Mathlib`).
"""
import json
import math
import pathlib
import random
import re
import sys
import time
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent


def verify_witness(name, w):
    t0 = time.time()
    r = int(w["r"])
    t = int(w["t"])
    m = r - 1
    wt = list(w["weights"])
    N = int(w["degree"])
    D = int(w["D"])
    steps = w["steps"]
    assert len(steps) == t, f"{name}: step count mismatch"
    assert len(wt) == m, f"{name}: weights length mismatch"
    assert all(wi in (1, 2) for wi in wt), f"{name}: expected weight <= 2 for Theta(m^4) lift"
    assert D > 0, f"{name}: D must be positive"
    n_w1 = sum(1 for wi in wt if wi == 1)
    n_v = m - n_w1

    # 1. Independent SymPy symbolic replay over Z[x, w_0, ..., w_{m-1}]!
    x_sym = sp.Symbol("x")
    w_syms = [sp.Symbol(f"w{i}") for i in range(m)]
    gens = [x_sym] + w_syms
    X_p = sp.Poly(x_sym, *gens, domain=sp.ZZ)
    st = [sp.Poly(w_syms[i], *gens, domain=sp.ZZ) for i in range(m)]
    O_p = sp.Poly(0, *gens, domain=sp.ZZ)
    access_count = 0

    for stp in steps:
        # Half-shears on weight-2 registers (reading ONLY weight-1 registers st[0..n_w1-1]!)
        for half in range(2):
            if half == 1:
                # Passive output update O <- O + F(w_0..w_{m-1})
                max_e = [max((term[j] for term in stp["F"]), default=0) for j in range(m)]
                pows = []
                for j in range(m):
                    pw = [sp.Poly(1, *gens, domain=sp.ZZ)]
                    for _ in range(max_e[j]):
                        pw.append(pw[-1] * st[j])
                    pows.append(pw)
                for term in stp["F"]:
                    exps, cf = term[:-1], int(term[-1])
                    if cf == 0:
                        continue
                    mon = sp.Poly(cf, *gens, domain=sp.ZZ)
                    for j, e in enumerate(exps):
                        if e > 0:
                            mon = mon * pows[j][e]
                    O_p = O_p + mon
            # Apply half-shear on each weight-2 register
            for vj in range(n_v):
                for hterm in stp["H_half_quads"][vj]:
                    exps, cf = hterm[:-1], int(hterm[-1])
                    assert len(exps) == n_w1, f"{name}: H must read ONLY weight-1 registers!"
                    assert sum(exps) == 2, f"{name}: H must be homogeneous degree 2!"
                    if cf == 0:
                        continue
                    mon = sp.Poly(cf, *gens, domain=sp.ZZ)
                    for l, e in enumerate(exps):
                        if e > 0:
                            mon = mon * (st[l] ** e)
                    st[n_w1 + vj] = st[n_w1 + vj] + mon

        # SL_{n_w1}(Z)-conjugated single input access!
        ax = int(stp["pivot_axis"])
        al = int(stp["alpha"])
        qs = [int(q) for q in stp["sl_ratios"]]
        assert 0 <= ax < n_w1 and qs[ax] == 1
        for j in range(n_w1):
            if j != ax and qs[j] != 0:
                st[j] = st[j] - qs[j] * st[ax]
        st[ax] = st[ax] + al * X_p
        access_count += 1
        for j in range(n_w1):
            if j != ax and qs[j] != 0:
                st[j] = st[j] + qs[j] * st[ax]

    assert access_count == t, f"{name}: access_count={access_count} != {t}"
    for i in range(m):
        expected_wi = sp.Poly(w_syms[i], *gens, domain=sp.ZZ)
        assert st[i] == expected_wi, f"{name}: SymPy replay register w{i} FAILED restoration!"
    expected_O = sp.Poly(D * (x_sym ** N), *gens, domain=sp.ZZ)
    assert O_p == expected_O, f"{name}: SymPy replay output FAILED! diff terms={len((O_p - expected_O).terms())}"

    # 2. 5 good primes (>= 10^9 + 7) x 1000 random trials + Mersenne prime 2^61 - 1 x 200 trials!
    good_primes = []
    cand_p = 1000000007
    while len(good_primes) < 5:
        if sp.isprime(cand_p) and (D % cand_p) != 0:
            good_primes.append(int(cand_p))
        cand_p = int(sp.nextprime(cand_p))
    p_mersenne = (1 << 61) - 1
    assert D % p_mersenne != 0, f"{name}: D divisible by 2^61 - 1!"
    prime_schedule = [(p, 1000) for p in good_primes] + [(p_mersenne, 200)]

    rng = random.Random(20261204 + N * 37 + r * 13)
    trials_pass = 0
    total_trials = sum(nt for _, nt in prime_schedule)
    for p, n_trials in prime_schedule:
        invD = pow(D % p, p - 2, p)
        # Pre-reduce step coefficients mod p
        steps_p = []
        for stp in steps:
            h_p = [[(ht[:-1], int(ht[-1]) % p) for ht in stp["H_half_quads"][vj]] for vj in range(n_v)]
            f_p = [(tm[:-1], (int(tm[-1]) % p * invD) % p) for tm in stp["F"]]
            steps_p.append((h_p, f_p, int(stp["pivot_axis"]), int(stp["alpha"]) % p, [int(q) % p for q in stp["sl_ratios"]]))

        for _ in range(n_trials):
            x0 = rng.randrange(0, p)
            O0 = rng.randrange(0, p)
            w0 = [rng.randrange(0, p) for _ in range(m)]
            O_cur = O0
            w_cur = list(w0)
            for h_p, f_p, ax, al, qs in steps_p:
                for vj in range(n_v):
                    acc = 0
                    for exps, cf in h_p[vj]:
                        val = cf
                        for l, e in enumerate(exps):
                            for _ in range(e):
                                val = (val * w_cur[l]) % p
                        acc = (acc + val) % p
                    w_cur[n_w1 + vj] = (w_cur[n_w1 + vj] + acc) % p
                # Passive output
                o_acc = 0
                for exps, cf in f_p:
                    val = cf
                    for j, e in enumerate(exps):
                        if e:
                            val = (val * pow(w_cur[j], e, p)) % p
                    o_acc = (o_acc + val) % p
                O_cur = (O_cur + o_acc) % p
                # Second half-shear
                for vj in range(n_v):
                    acc = 0
                    for exps, cf in h_p[vj]:
                        val = cf
                        for l, e in enumerate(exps):
                            for _ in range(e):
                                val = (val * w_cur[l]) % p
                        acc = (acc + val) % p
                    w_cur[n_w1 + vj] = (w_cur[n_w1 + vj] + acc) % p
                # SL conjugated input access
                for j in range(n_w1):
                    if j != ax and qs[j]:
                        w_cur[j] = (w_cur[j] - qs[j] * w_cur[ax]) % p
                w_cur[ax] = (w_cur[ax] + al * x0) % p
                for j in range(n_w1):
                    if j != ax and qs[j]:
                        w_cur[j] = (w_cur[j] + qs[j] * w_cur[ax]) % p
            assert w_cur == w0, f"{name}: F_{p} restoration failed!"
            assert O_cur == (O0 + pow(x0, N, p)) % p, f"{name}: F_{p} output failed!"
            trials_pass += 1

    dt = time.time() - t0
    fac_str = str(dict(sorted(sp.factorint(D).items()))) if len(str(D)) <= 50 else f"{len(str(D))}-digit"
    print(f"  [PASS] {name}: r={r} t={t} wt={wt} N={N} eps={math.log(t)/math.log(N):.10f} "
          f"| D={D if len(str(D))<=25 else str(D)[:18]+'...'} (fac={fac_str}) "
          f"| SymPy Z-replay EXACT | F_p+M61 replay {trials_pass}/{total_trials} ({dt:.2f}s)")
    return True


def verify_separations_and_hygiene():
    # Exact Nat separations
    assert 6 ** 4 < 11 ** 3 and 13 ** 3 < 8 ** 4
    assert 6 ** 10 < 13 ** 7 and 19 ** 7 < 8 ** 10 and 8 ** 24 < 19 ** 17 and 7 ** 17 < 4 ** 24
    assert 8 ** 3 < 23 ** 2 and 13 ** 2 < 6 ** 3
    assert 7 ** 14 < 21 ** 9 and 23 ** 9 < 8 ** 14
    for m in range(2, 50):
        s_vinc6 = m ** 6 + 6 * m ** 4 + 23 * m ** 2
        assert 3 * m ** 4 + 33 * m ** 2 < s_vinc6
        if m == 2:
            assert 9 * m ** 4 + 27 * m ** 2 == s_vinc6
        else:
            assert 9 * m ** 4 + 27 * m ** 2 < s_vinc6
            assert 12 * m ** 4 + 30 * m ** 2 < s_vinc6
    print("  [PASS] All Nat exponent-separation & Vinciguerra Thm. 5.2 scalar-count inequalities verified.")

    # Lean hygiene audit (excluding comments!)
    lean_dir = HERE / "lean_proofs"
    if lean_dir.exists():
        forbidden = [
            (r"\bsorry\b", "sorry"),
            (r"\badmit\b", "admit"),
            (r"\bnative_decide\b", "native_decide"),
            (r"^\s*axiom\b", "axiom"),
            (r"\bunsafe\b", "unsafe"),
            (r"\bimplemented_by\b", "implemented_by"),
            (r"@\[extern", "@[extern"),
            (r"^\s*import\s+Mathlib\b", "Mathlib"),
        ]
        lean_files = sorted(p for p in lean_dir.rglob("*.lean") if ".lake" not in p.parts)
        for lf in lean_files:
            raw = lf.read_text()
            # Strip /- ... -/ block comments and -- line comments
            cleaned = re.sub(r"/-[\s\S]*?-/", "", raw)
            cleaned = re.sub(r"--[^\n]*", "", cleaned)
            for pat, label in forbidden:
                m_hit = re.search(pat, cleaned, flags=re.MULTILINE)
                assert m_hit is None, f"FORBIDDEN token `{label}` found in {lf}!"
        print(f"  [PASS] Lean hygiene audit: {len(lean_files)} .lean files scanned, 0 forbidden tokens.")


def main():
    print("=== Stage N10 Track T1: Standalone Zero-Cheat Verifier (`verify_t1.py`) ===")
    wpath = HERE / "witnesses_t1.json"
    data = json.loads(wpath.read_text())
    progs = data["programs"]
    fails = 0
    for name, w in progs.items():
        try:
            verify_witness(name, w)
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            fails += 1
    try:
        verify_separations_and_hygiene()
    except Exception as e:
        print(f"  [FAIL] separations/hygiene: {e}")
        fails += 1
    print(f"\nSUMMARY: PASS={len(progs) - fails}/{len(progs)} witnesses, FAIL={fails}")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
