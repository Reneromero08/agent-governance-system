"""Reconstruct all joint score counts and design a single distinguishing measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from collections import Counter
from itertools import combinations


def project(counts, n):
    """One histogram per omitted coordinate. Use the zero endpoint as the key."""
    return [{x: counts[x]+counts[x | (1 << i)] for x in range(1 << n) if not x >> i & 1}
            for i in range(n)]


def completions(histograms):
    """Solve the integer edge equations. No assumption about rarity, signs or parity."""
    n = len(histograms)
    if not n:
        raise ValueError("At least one coordinate required")
    if any(set(h) != {x for x in range(1 << n) if not x >> i & 1} or
           any(type(c) is not int or c < 0 for c in h.values()) for i, h in enumerate(histograms)):
        raise ValueError("Invalid projection")
    for root in range(1+min(h[0] for h in histograms)):
        counts = [root]
        for x in range(1, 1 << n):
            bit = x & -x
            u = x-bit
            counts.append(histograms[bit.bit_length()-1][u]-counts[u])
        if min(counts) >= 0 and project(counts, n) == histograms:
            yield counts


def observable(counts, menu):
    return {x & menu for x, mass in enumerate(counts) if mass}


def distinguish(models, n):
    """All smallest subsets whose single observed pattern identifies the model."""
    if len(models) < 2:
        raise ValueError("Need at least two models")
    for k in range(1, n+1):
        ok = []
        for axes in combinations(range(n), k):
            menu = sum(1 << i for i in axes)
            supports = [observable(model, menu) for model in models]
            if all(a.isdisjoint(b) for a, b in combinations(supports, 2)):
                ok.append(menu)
        if ok:
            return ok
    return []


def binary_instruments(models):
    """Enumerate every Boolean instrument on three scores."""
    if any(len(counts) != 8 for counts in models):
        raise ValueError("Expected eight input patterns")
    good = []
    for table in range(256):
        outputs = [{(table >> x) & 1 for x, count in enumerate(model) if count} for model in models]
        if all(a.isdisjoint(b) for a, b in combinations(outputs, 2)):
            good.append(table)
    return good


def spectrum(counts, n):
    # A menu loses two paths exactly when every action it contains is low.
    full = sum(counts)*(1 << n)
    losses = Counter()
    for menu in range(1, 1 << n):
        cost = 2*sum(c for x, c in enumerate(counts) if not x & menu)
        losses[(menu.bit_count(), cost)] += 1
    return [max(full-z for (k, z) in losses if k == size) for size in range(1, n+1)]
