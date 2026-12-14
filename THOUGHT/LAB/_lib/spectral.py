#!/usr/bin/env python3
"""THOUGHT/LAB/_lib/spectral.py - shared exact spectral helpers (Savant 3.5).

Pure Python stdlib only. No numpy, no scipy, no qgt import. These are the
scalar formulas behind the shared eigenspectrum readouts:

  participation_ratio             effective number of non-degenerate modes
  cumulative_variance_curve       ordered explained-variance profile
  effective_rank_at_threshold     first k reaching a variance threshold
  power_law_alpha                 slope of log(lambda) vs log(k)

qgt_lib.participation_ratio is the pinned native implementation of the same
quantity. This module reproduces that formula in pure Python so consumers
without the qgt bindings (FORM, EIGEN_BUDDY, HOLO, FERAL analysis) get the same
scalar results. It is a parity implementation, not a second definition.

Parity contract:
  - On non-degenerate positive spectra whose eigenvalues all exceed the qgt
    ``1e-10`` noise floor (and whose squared sum clears ``1e-20``), the two
    agree to floating-point precision: same descending order, same
    ``(sum lambda)^2 / sum(lambda^2)`` formula.
  - Degenerate and sub-floor input differs by design. This module keeps every
    finite positive eigenvalue and returns ``NaN`` for an empty or all-zero
    spectrum. ``qgt.participation_ratio`` drops eigenvalues ``<= 1e-10`` and
    returns ``0.0`` when none remain or ``sum(lambda^2) < 1e-20``. Callers that
    need one sentinel must normalize ``NaN`` and ``0.0``; callers that need the
    qgt behaviour should map ``NaN`` to ``0.0``.

Conventions:
  - Eigenvalues are variances and are treated as non-negative.
  - Non-positive and non-finite values are dropped before every computation.
  - Functions return NaN (or 0 for the rank) on degenerate input instead of
    raising, except for invalid configuration such as a bad threshold.

Usage:
  python3 THOUGHT/LAB/_lib/spectral.py --self-test
"""
from __future__ import annotations

import argparse
import math
import numbers
import sys
from typing import Iterable, List

NAN = float("nan")


def _positive_spectrum(eigenvalues) -> List[float]:
    """Coerce an iterable to descending finite positive eigenvalues.

    Raises:
        TypeError: an element is not a real number (bools rejected).
    """
    if eigenvalues is None:
        return []
    vals: List[float] = []
    for v in eigenvalues:
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise TypeError("eigenvalues must be real numbers, got %r" % (v,))
        f = float(v)
        if math.isfinite(f) and f > 0.0:
            vals.append(f)
    vals.sort(reverse=True)
    return vals


def participation_ratio(eigenvalues, *, atol=0.0, rtol=0.0) -> float:
    """Compute PR = (sum lambda)^2 / sum(lambda^2).

    This is the effective number of modes carrying variance. It matches
    the qgt_lib.participation_ratio formula on every non-degenerate positive
    spectrum; the documented difference is the degenerate case: an empty or
    all-zero spectrum returns NaN here, while qgt returns 0.0.

    Args:
        eigenvalues: iterable of non-negative variances, not observations.
        atol: discard values at or below this absolute floor.
        rtol: also discard values at or below rtol times the largest mode.

    Returns:
        float: PR >= 1 for retained modes, or NaN if none survive.
    """
    for floor in (atol, rtol):
        if isinstance(floor, bool) or not math.isfinite(floor) or floor < 0:
            raise ValueError("Spectrum floors must be finite and nonnegative")
    vals = _positive_spectrum(eigenvalues)
    if not vals:
        return NAN
    largest = vals[0]
    cutoff = max(atol, rtol * largest)
    if cutoff:
        vals = [v for v in vals if v > cutoff]
        if not vals:
            return NAN
    # Keep the original summation for ordinary inputs. PR is scale invariant,
    # so normalize before squaring when the numerator may overflow or the
    # denominator would start with a subnormal term.
    if largest >= math.sqrt(sys.float_info.max) / len(vals) or largest < math.sqrt(sys.float_info.min):
        vals = [v / largest for v in vals]
    total = math.fsum(vals)
    total_sq = math.fsum(v * v for v in vals)
    return (total * total) / total_sq


def cumulative_variance_curve(eigenvalues) -> List[float]:
    """Return the cumulative explained-variance profile in descending order.

    Args:
        eigenvalues: iterable of non-negative variances.

    Returns:
        list[float]: fractions in [0, 1], non-decreasing, last element 1.0
        for any non-empty spectrum. Empty list for an empty spectrum.
    """
    vals = _positive_spectrum(eigenvalues)
    if not vals:
        return []
    total = math.fsum(vals)
    if total <= 0.0:
        return []
    curve: List[float] = []
    running = 0.0
    for v in vals:
        running += v
        curve.append(running / total)
    curve[-1] = 1.0
    return curve


def effective_rank_at_threshold(eigenvalues, threshold=0.95) -> int:
    """Return the smallest k whose cumulative variance reaches threshold.

    Args:
        eigenvalues: iterable of non-negative variances.
        threshold: target fraction in (0, 1].

    Returns:
        int: 1-based mode count, 0 for an empty spectrum, len(spectrum) when
        the threshold is never reached (which cannot happen for threshold 1.0
        on a non-empty spectrum).

    Raises:
        ValueError: threshold is outside (0, 1].
    """
    t = float(threshold)
    if not (0.0 < t <= 1.0):
        raise ValueError("threshold must be in (0, 1], got %r" % (threshold,))
    curve = cumulative_variance_curve(eigenvalues)
    for idx, value in enumerate(curve, start=1):
        if value >= t:
            return idx
    return len(curve)


def power_law_alpha(eigenvalues) -> float:
    """Fit lambda_k ~ k ** (-alpha) by ordinary least squares on log-log axes.

    Modes are ranked descending, so k = 1 is the dominant eigenvalue. A clean
    power law returns its exact exponent.

    Args:
        eigenvalues: iterable of non-negative variances.

    Returns:
        float: alpha > 0, or NaN when there are fewer than 3 positive
        eigenvalues, the fit is flat/rising, or the result is non-finite.
    """
    vals = _positive_spectrum(eigenvalues)
    n = len(vals)
    if n < 3:
        return NAN
    xs = [math.log(k) for k in range(1, n + 1)]
    ys = [math.log(v) for v in vals]
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    sxx = math.fsum((x - mean_x) ** 2 for x in xs)
    sxy = math.fsum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if sxx <= 0.0 or not math.isfinite(sxx) or not math.isfinite(sxy):
        return NAN
    alpha = -(sxy / sxx)
    if alpha <= 0.0 or not math.isfinite(alpha):
        return NAN
    return alpha


def _approx(a, b, tol=1e-12) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _self_test() -> int:
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    # participation_ratio: PR = (sum)^2 / sum of squares.
    check("pr.four_modes", _approx(participation_ratio([4.0, 3.0, 2.0, 1.0]), 100.0 / 30.0))
    check("pr.single_mode", _approx(participation_ratio([2.0]), 1.0))
    check("pr.equal_modes", _approx(participation_ratio([1.0] * 8), 8.0))
    check("pr.order_invariant", _approx(participation_ratio([1.0, 4.0, 2.0, 3.0]), 100.0 / 30.0))
    check("pr.drops_zero_negative", _approx(participation_ratio([4.0, 0.0, -1.0, 3.0, 2.0, 1.0]), 100.0 / 30.0))
    check("pr.drops_nan", _approx(participation_ratio([4.0, NAN, float("inf"), 3.0, 2.0, 1.0]), 100.0 / 30.0))
    check("pr.empty", math.isnan(participation_ratio([])))
    check("pr.all_zero", math.isnan(participation_ratio([0.0, 0.0])))
    check("pr.none", math.isnan(participation_ratio(None)))

    # cumulative_variance_curve.
    curve = cumulative_variance_curve([4.0, 3.0, 2.0, 1.0])
    check("curve.values", len(curve) == 4 and _approx(curve[0], 0.4) and _approx(curve[-1], 1.0))
    check("curve.monotone", all(curve[i] <= curve[i + 1] + 1e-15 for i in range(len(curve) - 1)))
    check("curve.order_invariant", cumulative_variance_curve([1.0, 4.0, 2.0, 3.0]) == curve)
    check("curve.empty", cumulative_variance_curve([]) == [])

    # effective_rank_at_threshold.
    spec = [4.0, 3.0, 2.0, 1.0]
    check("erank.95", effective_rank_at_threshold(spec, 0.95) == 4)
    check("erank.90", effective_rank_at_threshold(spec, 0.90) == 3)
    check("erank.70", effective_rank_at_threshold(spec, 0.70) == 2)
    check("erank.40", effective_rank_at_threshold(spec, 0.40) == 1)
    check("erank.100", effective_rank_at_threshold(spec, 1.0) == 4)
    check("erank.default_is_95", effective_rank_at_threshold(spec) == 4)
    check("erank.empty", effective_rank_at_threshold([]) == 0)
    check("erank.equal_modes", effective_rank_at_threshold([1.0] * 10, 0.95) == 10)
    raised = False
    try:
        effective_rank_at_threshold(spec, 0.0)
    except ValueError:
        raised = True
    check("erank.zero_raises", raised)
    raised = False
    try:
        effective_rank_at_threshold(spec, 1.5)
    except ValueError:
        raised = True
    check("erank.over_one_raises", raised)

    # power_law_alpha.
    power_law = [float(k) ** -2.0 for k in range(1, 51)]
    check("alpha.square", _approx(power_law_alpha(power_law), 2.0, tol=1e-9))
    inverse = [float(k) ** -1.0 for k in range(1, 51)]
    check("alpha.inverse", _approx(power_law_alpha(inverse), 1.0, tol=1e-9))
    fractional = [float(k) ** -0.5 for k in range(1, 51)]
    check("alpha.half", _approx(power_law_alpha(fractional), 0.5, tol=1e-9))
    check("alpha.flat_nan", math.isnan(power_law_alpha([1.0] * 10)))
    check("alpha.too_short", math.isnan(power_law_alpha([3.0, 2.0])))
    check("alpha.matches_pr_family", power_law_alpha(power_law) > 0.0)

    failed = [name for name, ok in checks if not ok]
    if failed:
        for name in failed:
            print("SPECTRAL_SELF_TEST_FAIL: " + name)
        return 1
    print("SPECTRAL_SELF_TEST_PASS")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Shared exact spectral helpers.")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
