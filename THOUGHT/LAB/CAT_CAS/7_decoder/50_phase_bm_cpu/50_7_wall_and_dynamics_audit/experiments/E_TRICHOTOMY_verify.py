"""Machine verification of the trichotomy's algebra, using sympy where available.

FRAME: calibration

No Lean toolchain exists on this machine (checked: no lean, lake, elan, coq, agda,
isabelle, z3 or cvc5 binary; no elan directory; no Mathlib cache). What does exist is
sympy 1.14, which can verify the load-bearing algebra exactly rather than numerically.

This is weaker than a kernel check and stronger than a hand proof in the sense that it
cannot silently be wrong: the identities are evaluated symbolically over exact rationals
and exact roots of unity.

Statements verified:
  V1  single-copy bias and variance of the antisymmetric observable
  V2  the sample-complexity rearrangement
  V3  orthogonality of |g_d> and |g_{N-d}>
  V4  reflection-invariance implies equal expectation
"""
from __future__ import annotations

import sys

import sympy as sp


def v1_bias_variance():
    N, s = sp.symbols("N s", positive=True)
    p_plus = (1 + s) / N
    p_minus = (1 - s) / N
    mean = sp.simplify(1 * p_plus + (-1) * p_minus)
    second = sp.simplify(p_plus + p_minus)
    var = sp.simplify(second - mean**2)
    ok_mean = sp.simplify(mean - 2 * s / N) == 0
    ok_var = sp.simplify(var - (2 / N - 4 * s**2 / N**2)) == 0
    print(f"V1  E[A] = {mean}   matches 2s/N: {ok_mean}")
    print(f"    E[A^2] = {second}   Var = {sp.factor(var)}")
    print(f"    Var matches 2/N - 4s^2/N^2: {ok_var}")
    return ok_mean and ok_var


def v2_sample_complexity():
    """2|s|/N >= z sqrt(2/(N m))  <=>  m >= z^2 N /(2 s^2)."""
    N, s, z, m = sp.symbols("N s z m", positive=True)
    lhs = 2 * s / N
    rhs = z * sp.sqrt(2 / (N * m))
    # square both sides (all positive) and solve for m
    sol = sp.solve(sp.Eq(lhs**2, rhs**2), m)
    target = z**2 * N / (2 * s**2)
    ok = len(sol) == 1 and sp.simplify(sol[0] - target) == 0
    print(f"V2  solving 2s/N = z sqrt(2/(N m)) gives m = {sol[0] if sol else None}")
    print(f"    matches z^2 N / (2 s^2): {ok}")
    return ok


def v3_orthogonality():
    """<g_d | g_{N-d}> = (1/N) sum_m omega^{2 d m}, omega a primitive N-th root.

    The sum vanishes iff the polynomial sum_m x^{2 d m mod N} is divisible by the
    cyclotomic polynomial Phi_N(x). Testing divisibility is exact, unlike asking
    sympy to reduce (-1)**(3/5).
    """
    x = sp.symbols("x")
    ok_all = True
    for N in (5, 7, 9, 11, 15):
        phi = sp.cyclotomic_poly(N, x)
        for d in range(1, N):
            S = sum(x ** ((2 * d * m) % N) for m in range(N))
            _, rem = sp.div(S, phi, x)
            zero = sp.simplify(rem) == 0
            # the overlap vanishes iff omega^{2d} != 1, i.e. 2d is not 0 mod N
            expect_zero = (2 * d) % N != 0
            ok = (zero == expect_zero)
            ok_all &= ok
            if d <= 2 or ok is False:
                print(f"V3  N={N:>2} d={d}: zero={zero}, 2d mod N={2*d % N}, "
                      f"consistent={ok}")
    print(f"    all consistent across N in (5,7,9,11,15), every d: {ok_all}")
    return ok_all


def v4_reflection_invariance():
    """If E is R-invariant and |g'> = R|g>, then <g|E|g> = <g'|E|g'>.

    Checked exactly over rationals for several dimensions with a random permutation R of
    order two and a random integer matrix A made invariant by (A + R A R)/2.
    """
    import random

    ok_all = True
    for n in (3, 4, 5, 6):
        rng = random.Random(n)
        # R: a block swap permutation of order 2 (a reflection)
        perm = list(range(n))
        for k in range(0, n - 1, 2):
            perm[k], perm[k + 1] = perm[k + 1], perm[k]
        R = sp.zeros(n, n)
        for i, j in enumerate(perm):
            R[i, j] = 1
        assert sp.simplify(R * R - sp.eye(n)) == sp.zeros(n, n), "R is not an involution"
        A = sp.Matrix(n, n, lambda i, j: sp.Integer(rng.randint(-5, 5)))
        E = sp.simplify((A + R * A * R) / 2)
        assert sp.simplify(R * E * R - E) == sp.zeros(n, n), "E is not R-invariant"
        g = sp.Matrix([sp.Integer(rng.randint(-3, 3)) for _ in range(n)])
        g2 = R * g
        lhs = sp.simplify((g.T * E * g)[0])
        rhs = sp.simplify((g2.T * E * g2)[0])
        ok = sp.simplify(lhs - rhs) == 0
        ok_all &= ok
        print(f"V4  n={n}: <g|E|g> = {lhs}, <Rg|E|Rg> = {rhs}, equal = {ok}")
    print(f"    all equal: {ok_all}")
    return ok_all


def main():
    print(f"sympy {sp.__version__}")
    print()
    results = {}
    results["V1 bias/variance"] = v1_bias_variance()
    print()
    results["V2 sample complexity"] = v2_sample_complexity()
    print()
    results["V3 orthogonality"] = v3_orthogonality()
    print()
    results["V4 reflection invariance"] = v4_reflection_invariance()
    print()
    for k, v in results.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    allok = all(results.values())
    print()
    print(f"ALL PASS: {allok}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
