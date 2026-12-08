#!/usr/bin/env python3
"""THOUGHT/LAB/_lib/formula.py - shared non-v2_3 core formula primitives (Savant 3.5).

Pure Python stdlib only. No numpy, no scipy, no qgt. This module is the single
scalar implementation of the shared relation

    R = (E / grad_S) * sigma ** Df

for analysis and legacy code paths. It deliberately does NOT define E, grad_S,
sigma, or Df. Those five competing definitions are a recorded finding and must
not be unified by fiat; callers pass their own scalars in.

PRIME RULE: never import this module into FORMULA/active/v2_3/ verdict
verifiers. v2_3 writes its own implementation. See check_prime_rule_caller().

Usage:
  python3 THOUGHT/LAB/_lib/formula.py --self-test
  python3 THOUGHT/LAB/_lib/formula.py --prime-rule
"""
from __future__ import annotations

import argparse
import math
import sys

NAN = float("nan")

# Degenerate-dispersion floor. grad_S below this is treated as undefined so the
# ratio cannot explode into a meaningless large number.
GRAD_S_FLOOR = 1e-10

PRIME_RULE_WARNING = (
    "PRIME RULE - FORMULA/active/v2_3/ VERDICT VERIFIERS\n"
    "1. NEVER import THOUGHT/LAB/_lib/formula.py into a v2_3 verdict verifier.\n"
    "2. NEVER import any THOUGHT/LAB/_lib module into a v2_3 verdict verifier.\n"
    "3. A v2_3 verifier writes its own self-contained implementation.\n"
    "4. _lib is for analysis, comparison, and legacy reproduction only.\n"
    "5. No imports in either direction: v2_3/_meta is not a _lib consumer."
)

_PARAM_NAMES = ("E", "grad_s", "sigma", "df")
_ATTR_NAMES = ("E", "grad_S", "sigma", "Df")


def check_prime_rule_caller() -> str:
    """Return the Prime Rule warning header for non-v2_3 shared code.

    Returns:
        str: multi-line warning, ASCII only. Never raises.
    """
    return PRIME_RULE_WARNING


def _is_finite_number(x) -> bool:
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _components(values) -> tuple:
    """Normalize four formula components to floats, or NAN on any bad input."""
    if len(values) != 4:
        return (NAN, NAN, NAN, NAN)
    out = []
    for v in values:
        if not _is_finite_number(v):
            return (NAN, NAN, NAN, NAN)
        out.append(float(v))
    return tuple(out)


def r_simple(E, grad_s, sigma=1.0, df=0.0) -> float:
    """Compute R_simple = E / grad_S.

    sigma and df are accepted for call-site uniformity with r_full() and are
    intentionally ignored here; R_simple is the unscaled ratio by definition.

    Args:
        E: effect / signal scalar (caller-defined).
        grad_s: dispersion scalar, must be >= GRAD_S_FLOOR.
        sigma: unused, present so signatures line up with r_full().
        df: unused, present so signatures line up with r_full().

    Returns:
        float: E / grad_S, or NaN when E or grad_S is non-finite or grad_S is
        below the floor. Ignored sigma/df arguments never poison the result.
    """
    if not _is_finite_number(E) or not _is_finite_number(grad_s):
        return NAN
    e_f = float(E)
    g_f = float(grad_s)
    if g_f < GRAD_S_FLOOR:
        return NAN
    return e_f / g_f


def r_full(E, grad_s, sigma, df) -> float:
    """Compute R_full = (E / grad_S) * sigma ** Df.

    Args:
        E: effect / signal scalar (caller-defined).
        grad_s: dispersion scalar, must be >= GRAD_S_FLOOR.
        sigma: compression ratio in (0, 1] by convention. sigma <= 0 is NaN.
        df: fractal dimension exponent (caller-defined, may be 0).

    Returns:
        float: the scaled ratio, or NaN on any degenerate input.
    """
    E, grad_s, sigma, df = _components((E, grad_s, sigma, df))
    if math.isnan(E) or math.isnan(grad_s) or math.isnan(sigma) or math.isnan(df):
        return NAN
    if grad_s < GRAD_S_FLOOR or sigma <= 0.0:
        return NAN
    try:
        scaled = sigma ** df
    except (OverflowError, ValueError):
        return NAN
    if not math.isfinite(scaled):
        return NAN
    return (E / grad_s) * scaled


def feistel_sigma(h_bits) -> float:
    """Map Feistel half-width in bits to the sigma compression ratio 2**-h.

    Args:
        h_bits: non-negative integer number of bit slots in the half block.

    Returns:
        float: 2 ** (-h_bits), exactly 1.0 at h_bits == 0.

    Raises:
        TypeError: h_bits is not an integer (bools rejected).
        ValueError: h_bits is negative.
    """
    if isinstance(h_bits, bool) or not isinstance(h_bits, int):
        raise TypeError("feistel_sigma expects an integer bit count, got %r" % (h_bits,))
    if h_bits < 0:
        raise ValueError("feistel_sigma expects h_bits >= 0, got %d" % h_bits)
    return 2.0 ** (-h_bits)


def formula_terms(E, grad_s, sigma, df) -> dict:
    """Return both R forms plus the four inputs in one dictionary.

    Convenience wrapper for callers that report the full term set. Missing or
    degenerate terms surface as NaN in the corresponding output fields.
    """
    e_f, g_f, s_f, d_f = _components((E, grad_s, sigma, df))
    return {
        "E": e_f,
        "grad_S": g_f,
        "sigma": s_f,
        "Df": d_f,
        "R_simple": r_simple(e_f, g_f, s_f, d_f),
        "R_full": r_full(e_f, g_f, s_f, d_f),
    }


def _approx(a, b, tol=1e-12) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _self_test() -> int:
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    # r_simple: pure unscaled ratio, sigma/df ignored by contract.
    check("r_simple.basic", _approx(r_simple(2.0, 0.5), 4.0))
    check("r_simple.ignores_sigma", _approx(r_simple(2.0, 0.5, 0.25, 3.0), 4.0))
    check("r_simple.ignores_none_sigma_df", _approx(r_simple(2.0, 0.5, None, None), 4.0))
    check("r_simple.one_arg_sigma", _approx(r_simple(1.0, 1.0), 1.0))
    check("r_simple.zero_grad", math.isnan(r_simple(1.0, 0.0)))
    check("r_simple.floor_grad", math.isnan(r_simple(1.0, GRAD_S_FLOOR * 0.5)))
    check("r_simple.nan_E", math.isnan(r_simple(NAN, 1.0)))
    check("r_simple.none_grad", math.isnan(r_simple(1.0, None)))
    check("r_simple.bool_rejected", math.isnan(r_simple(True, 1.0)))
    check("r_simple.negative_ok", _approx(r_simple(-3.0, 2.0), -1.5))

    # r_full: (E / grad_S) * sigma ** Df.
    check("r_full.unit", _approx(r_full(2.0, 0.5, 0.5, 2.0), 1.0))
    check("r_full.df_zero", _approx(r_full(2.0, 0.5, 0.5, 0.0), 4.0))
    check("r_full.sigma_one", _approx(r_full(2.0, 0.5, 1.0, 7.0), 4.0))
    check("r_full.matches_simple_when_neutral", _approx(r_full(3.0, 1.5, 1.0, 0.0), r_simple(3.0, 1.5)))
    check("r_full.zero_sigma", math.isnan(r_full(1.0, 1.0, 0.0, 1.0)))
    check("r_full.negative_sigma", math.isnan(r_full(1.0, 1.0, -0.5, 1.0)))
    check("r_full.nan_df", math.isnan(r_full(1.0, 1.0, 0.5, NAN)))
    check("r_full.zero_grad", math.isnan(r_full(1.0, 0.0, 0.5, 1.0)))
    check("r_full.large_df_finite", math.isfinite(r_full(1.0, 1.0, 0.5, 4.0)))

    # feistel_sigma: 2 ** -h.
    check("feistel.h0", feistel_sigma(0) == 1.0)
    check("feistel.h1", feistel_sigma(1) == 0.5)
    check("feistel.h4", feistel_sigma(4) == 0.0625)
    check("feistel.h256_positive", feistel_sigma(256) > 0.0)
    check(
        "feistel.monotone",
        all(feistel_sigma(k) > feistel_sigma(k + 1) for k in range(0, 32)),
    )
    raised = False
    try:
        feistel_sigma(-1)
    except ValueError:
        raised = True
    check("feistel.negative_raises", raised)
    raised = False
    try:
        feistel_sigma(2.0)
    except TypeError:
        raised = True
    check("feistel.float_raises", raised)

    # Prime Rule header.
    warn = check_prime_rule_caller()
    check("prime_rule.never", "NEVER" in warn)
    check("prime_rule.v2_3", "v2_3" in warn)
    check("prime_rule.ascii", all(ord(c) < 128 for c in warn))

    # Aggregate helper.
    terms = formula_terms(2.0, 0.5, 0.5, 2.0)
    check("terms.keys", set(terms) == {"E", "grad_S", "sigma", "Df", "R_simple", "R_full"})
    check("terms.values", _approx(terms["R_simple"], 4.0) and _approx(terms["R_full"], 1.0))
    check("terms.bad_input", math.isnan(formula_terms(None, 0.5, 0.5, 2.0)["R_full"]))

    failed = [name for name, ok in checks if not ok]
    if failed:
        for name in failed:
            print("FORMULA_SELF_TEST_FAIL: " + name)
        return 1
    print("FORMULA_SELF_TEST_PASS")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Shared non-v2_3 core formula helpers.")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    parser.add_argument("--prime-rule", action="store_true", help="print the Prime Rule warning")
    args = parser.parse_args(argv)
    if args.prime_rule:
        print(check_prime_rule_caller())
        return 0
    if args.self_test:
        return _self_test()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
