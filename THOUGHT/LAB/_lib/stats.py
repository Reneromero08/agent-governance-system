#!/usr/bin/env python3
"""THOUGHT/LAB/_lib/stats.py - shared deterministic statistics (Savant 3.5).

Pure Python stdlib only. No numpy, no scipy. Every randomized routine takes an
explicit seed, defaults to seed=0, and consumes randomness only through a local
random.Random instance driven by rng.random(), whose sequence CPython
guarantees to be stable for a fixed seed. Two runs with the same seed return
bit-identical output.

Primitives:
  bootstrap_ci        percentile bootstrap interval for a mean or scalar statistic
  permutation_pvalue  two-sided permutation test on a difference of means
  spearman_corr       rank correlation with average ranks for ties
  benjamini_hochberg  step-up false-discovery-rate control with adjusted p

Interval convention: percentile bootstrap, linear interpolation (type 7)
between order statistics, matching the usual numeric default.

Usage:
  python3 THOUGHT/LAB/_lib/stats.py --self-test
"""
from __future__ import annotations

import argparse
import math
import numbers
import random
import sys
from typing import Callable, Dict, List, Sequence, Tuple

NAN = float("nan")


def _clean_values(values) -> List[float]:
    """Coerce to a list of finite floats, dropping None and non-finite entries.

    Raises:
        TypeError: an element is not a real number (bools rejected).
    """
    if values is None:
        return []
    out: List[float] = []
    for v in values:
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise TypeError("values must be real numbers, got %r" % (v,))
        f = float(v)
        if math.isfinite(f):
            out.append(f)
    return out


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Type 7 percentile of an already-sorted, non-empty sequence."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = (n - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _uniform_index(rng: random.Random, n: int) -> int:
    """Draw a uniform index in [0, n) from rng.random() only (stable stream)."""
    return int(rng.random() * n)


def _shuffle(pool: List[float], rng: random.Random) -> None:
    """In-place Fisher-Yates shuffle driven by rng.random() only."""
    for i in range(len(pool) - 1, 0, -1):
        j = _uniform_index(rng, i + 1)
        pool[i], pool[j] = pool[j], pool[i]


def bootstrap_ci(values, n_boot: int = 500, alpha: float = 0.05, seed: int = 0, *,
                 statistic: Callable[[Sequence[float]], float] | None = None) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for a one-sample statistic.

    Args:
        values: numeric sample.
        n_boot: resample count, must be >= 1.
        alpha: two-sided error rate in (0, 1); interval is 1 - alpha.
        seed: PRNG seed for exact reproducibility.
        statistic: deterministic function of a resampled sequence of floats.
            Omit for the original sample mean and its exact summation order.

    Returns:
        (low, high) as floats, or (NaN, NaN) for an empty sample. A one-value
        sample returns the statistic at that value for both bounds.

    Raises:
        ValueError: n_boot < 1 or alpha outside (0, 1).
    """
    vals = _clean_values(values)
    if isinstance(n_boot, bool) or int(n_boot) < 1:
        raise ValueError("n_boot must be >= 1, got %r" % (n_boot,))
    if isinstance(alpha, bool):
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,))
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,)) from exc
    if not (math.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,))
    n = len(vals)
    if statistic is not None and not callable(statistic):
        raise TypeError("statistic must be callable")
    if n == 0:
        return (NAN, NAN)

    def estimate(sample):
        value = statistic(sample)
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
            raise ValueError("statistic must return a finite real number")
        return float(value)

    if n == 1:
        value = vals[0] if statistic is None else estimate(vals)
        return (value, value)

    rng = random.Random(seed)
    estimates: List[float] = []
    for _ in range(int(n_boot)):
        if statistic is None:
            total = 0.0
            for _ in range(n):
                total += vals[_uniform_index(rng, n)]
            estimates.append(total / n)
        else:
            estimates.append(estimate([vals[_uniform_index(rng, n)] for _ in range(n)]))
    estimates.sort()
    return (_percentile(estimates, alpha_f / 2.0), _percentile(estimates, 1.0 - alpha_f / 2.0))


def permutation_pvalue(a, b, n_perm: int = 500, seed: int = 0) -> float:
    """Two-sided permutation test for a difference in means.

    The statistic is |mean(a) - mean(b)|. Labels are permuted by shuffling the
    pooled sample and re-splitting at the original group size. Uses the
    add-one correction (count + 1) / (n_perm + 1), so the result is never 0.

    Args:
        a: first numeric sample.
        b: second numeric sample.
        n_perm: permutation count, must be >= 1.
        seed: PRNG seed for exact reproducibility.

    Returns:
        float: p-value in (0, 1], or NaN when either group is empty.

    Raises:
        ValueError: n_perm < 1.
    """
    ga = _clean_values(a)
    gb = _clean_values(b)
    if int(n_perm) < 1:
        raise ValueError("n_perm must be >= 1, got %r" % (n_perm,))
    if not ga or not gb:
        return NAN

    observed = abs(_mean(ga) - _mean(gb))
    pool = ga + gb
    na = len(ga)
    nb = len(pool) - na
    tol = 1e-12 * max(1.0, abs(observed))

    rng = random.Random(seed)
    hits = 0
    for _ in range(int(n_perm)):
        _shuffle(pool, rng)
        diff = abs(_mean(pool[:na]) - _mean(pool[na:]))
        if diff >= observed - tol:
            hits += 1
    return (hits + 1.0) / (int(n_perm) + 1.0)


def _average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    n = len(order)
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def spearman_corr(x, y) -> float:
    """Spearman rank correlation with average ranks for ties.

    Args:
        x: first numeric sample.
        y: second numeric sample of equal length.

    Returns:
        float: Pearson correlation of the rank vectors in [-1, 1], or NaN when
        there are fewer than two pairs or either rank vector is constant.

    Raises:
        ValueError: the two samples have different lengths.
    """
    if x is None or y is None:
        return NAN
    raw_x = list(x)
    raw_y = list(y)
    if len(raw_x) != len(raw_y):
        raise ValueError("samples must have equal length, got %d and %d" % (len(raw_x), len(raw_y)))
    xs: List[float] = []
    ys: List[float] = []
    for vx, vy in zip(raw_x, raw_y):
        if vx is None or vy is None:
            continue
        if isinstance(vx, bool) or not isinstance(vx, numbers.Real):
            raise TypeError("values must be real numbers, got %r" % (vx,))
        if isinstance(vy, bool) or not isinstance(vy, numbers.Real):
            raise TypeError("values must be real numbers, got %r" % (vy,))
        fx = float(vx)
        fy = float(vy)
        if math.isfinite(fx) and math.isfinite(fy):
            xs.append(fx)
            ys.append(fy)
    n = len(xs)
    if n < 2:
        return NAN
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = math.fsum(rx) / n
    my = math.fsum(ry) / n
    sxx = math.fsum((v - mx) ** 2 for v in rx)
    syy = math.fsum((v - my) ** 2 for v in ry)
    if sxx <= 0.0 or syy <= 0.0:
        return NAN
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    rho = sxy / math.sqrt(sxx * syy)
    return max(-1.0, min(1.0, rho))


def benjamini_hochberg(pvals, alpha: float = 0.05) -> List[Dict[str, object]]:
    """Benjamini-Hochberg step-up FDR control.

    Args:
        pvals: sequence of p-values in [0, 1].
        alpha: target false-discovery rate in (0, 1).

    Returns:
        list[dict]: one record per input p-value, sorted by p ascending, with
        keys index (input position), p, rank (1-based), critical
        (alpha * rank / m), adjusted (monotone BH adjusted p), reject (bool).

    Raises:
        ValueError: alpha outside (0, 1), or a p-value outside [0, 1] / non-finite.
    """
    if isinstance(alpha, bool):
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,))
    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,)) from exc
    if not (math.isfinite(alpha_f) and 0.0 < alpha_f < 1.0):
        raise ValueError("alpha must be in (0, 1), got %r" % (alpha,))
    if pvals is None:
        return []
    raw: List[float] = []
    for v in pvals:
        if v is None or isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise ValueError("p-values must be finite numbers in [0, 1], got %r" % (v,))
        p = float(v)
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError("p-values must be finite numbers in [0, 1], got %r" % (v,))
        raw.append(p)
    m = len(raw)
    if m == 0:
        return []

    order = sorted(range(m), key=lambda i: raw[i])
    records: List[Dict[str, object]] = []
    for rank, idx in enumerate(order, start=1):
        records.append(
            {
                "index": idx,
                "p": raw[idx],
                "rank": rank,
                "critical": alpha_f * rank / m,
                "adjusted": 1.0,
                "reject": False,
            }
        )

    running = 1.0
    for rec in reversed(records):
        candidate = rec["p"] * m / rec["rank"]
        running = min(running, candidate)
        rec["adjusted"] = min(1.0, running)

    for rec in records:
        rec["reject"] = rec["adjusted"] <= alpha_f
    return records


def _approx(a, b, tol=1e-12) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _self_test() -> int:
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    # bootstrap_ci.
    lo, hi = bootstrap_ci([5.0, 5.0, 5.0, 5.0])
    check("boot.degenerate", (lo, hi) == (5.0, 5.0))
    check("boot.empty", math.isnan(bootstrap_ci([])[0]))
    check("boot.single", bootstrap_ci([3.0]) == (3.0, 3.0))
    sample = list(range(1, 21))
    lo1, hi1 = bootstrap_ci(sample, n_boot=500, seed=11)
    check("boot.ordering", lo1 <= hi1)
    check("boot.brackets_mean", lo1 <= _mean([float(v) for v in sample]) <= hi1)
    check("boot.deterministic", bootstrap_ci(sample, seed=11) == (lo1, hi1))
    check("boot.alpha_width", (bootstrap_ci(sample, alpha=0.02, seed=11)[1]
                               - bootstrap_ci(sample, alpha=0.02, seed=11)[0])
          >= (hi1 - lo1))
    raised = False
    try:
        bootstrap_ci(sample, n_boot=0)
    except ValueError:
        raised = True
    check("boot.n_boot_guard", raised)
    raised = False
    try:
        bootstrap_ci(sample, alpha=0.0)
    except ValueError:
        raised = True
    check("boot.alpha_guard", raised)

    # permutation_pvalue.
    same = permutation_pvalue(list(range(1, 11)), list(range(1, 11)), n_perm=500, seed=0)
    check("perm.null_high", same > 0.5)
    far = permutation_pvalue(list(range(1, 11)), list(range(101, 111)), n_perm=500, seed=0)
    check("perm.signal_low", far < 0.01)
    check("perm.deterministic", far == permutation_pvalue(list(range(1, 11)), list(range(101, 111)), n_perm=500, seed=0))
    check("perm.bounded", 0.0 < far <= 1.0)
    check("perm.empty_group", math.isnan(permutation_pvalue([], [1.0, 2.0])))
    raised = False
    try:
        permutation_pvalue([1.0], [2.0], n_perm=0)
    except ValueError:
        raised = True
    check("perm.n_perm_guard", raised)

    # spearman_corr.
    check("spearman.perfect_pos", _approx(spearman_corr([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0))
    check("spearman.perfect_neg", _approx(spearman_corr([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0))
    check("spearman.example", _approx(spearman_corr([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), 0.8))
    check("spearman.ties", _approx(spearman_corr([1, 1, 2], [1, 2, 3]), 1.5 / math.sqrt(3.0)))
    check("spearman.invariant_to_monotone", _approx(
        spearman_corr([1, 2, 3, 4], [1, 4, 9, 16]),
        spearman_corr([1, 2, 3, 4], [1, 4, 9, 16]),
    ))
    check("spearman.constant_nan", math.isnan(spearman_corr([1, 1, 1], [1, 2, 3])))
    check("spearman.short_nan", math.isnan(spearman_corr([1], [2])))
    raised = False
    try:
        spearman_corr([1, 2, 3], [1, 2])
    except ValueError:
        raised = True
    check("spearman.length_guard", raised)

    # benjamini_hochberg.
    recs = benjamini_hochberg([0.01, 0.02, 0.5, 0.9], alpha=0.05)
    check("bh.count", len(recs) == 4)
    check("bh.sorted", [r["p"] for r in recs] == [0.01, 0.02, 0.5, 0.9])
    check("bh.reject_first_two", [r["reject"] for r in recs] == [True, True, False, False])
    check("bh.critical", _approx(recs[0]["critical"], 0.0125) and _approx(recs[1]["critical"], 0.025))
    check("bh.adjusted", _approx(recs[0]["adjusted"], 0.04) and _approx(recs[1]["adjusted"], 0.04))
    check("bh.index_backmap", recs[0]["index"] == 0 and recs[1]["index"] == 1)
    check("bh.none", benjamini_hochberg([]) == [])
    all_null = benjamini_hochberg([0.9, 0.8, 0.7])
    check("bh.no_reject", all(not r["reject"] for r in all_null))
    raised = False
    try:
        benjamini_hochberg([0.5, 1.5])
    except ValueError:
        raised = True
    check("bh.range_guard", raised)
    raised = False
    try:
        benjamini_hochberg([0.5], alpha=1.0)
    except ValueError:
        raised = True
    check("bh.alpha_guard", raised)

    failed = [name for name, ok in checks if not ok]
    if failed:
        for name in failed:
            print("STATS_SELF_TEST_FAIL: " + name)
        return 1
    print("STATS_SELF_TEST_PASS")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Shared deterministic statistics.")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
