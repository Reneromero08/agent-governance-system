"""Count every first passage, including sampling without replacement under a shuffle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from math import comb

from stopping import LIMIT, boundary


EVENTS = ("first", "second", "weak", "cap")


def terminals(cap):
    """m tracks observed labels in the first endpoint's orientation.

    The two forecasts reverse their predictions from one endpoint to
    the other. A first-model vote on an odd-numbered observation or a
    second-model vote on an even one counts a label of the first kind.
    """
    live = Counter({(0, 0): 1})
    iid, shuffled = Counter(), Counter()
    for n in range(1, cap+1):
        nxt = Counter()
        for (k, m), count in live.items():
            for vote in (0, 1):
                kk = k + vote
                mm = m + (vote == n % 2)
                decision = boundary(n, kk, cap)
                if decision is None:
                    nxt[kk, mm] += count
                else:
                    event = EVENTS[decision.answer] if decision.answer is not None else decision.reason
                    iid[n, kk, event] += count
                    shuffled[n, mm, event] += count
        live = nxt
    if live or sum(c * 2**(cap-n) for (n, _, _), c in iid.items()) != 2**cap:
        raise ValueError("Unaccounted paths")
    return iid, shuffled


def stats(by_time, den):
    counts = {e: sum(count for (_, key), count in by_time.items() if key == e) for e in EVENTS}
    if sum(counts.values()) != den:
        raise ValueError("Unnormalized distribution")
    mean = sum(n*count for (n, _), count in by_time.items()) / den
    return dict(**{e: c/den for e, c in counts.items()},
                answer=(counts["first"]+counts["second"])/den, mean=mean)


def independent(paths, p, cap):
    a, d = p.numerator, p.denominator
    den = d**cap
    times = Counter()
    for (n, k, event), count in paths.items():
        times[n, event] += count * a**k * (d-a)**(n-k) * d**(cap-n)
    return stats(times, den), times, den


def permutations(paths, total, cap):
    # A terminal prefix with m positive labels can be followed by any
    # suffix with total - m positives. All full strings have equal weight.
    times = Counter()
    for (n, m, event), count in paths.items():
        if 0 <= total-m <= cap-n:
            times[n, event] += count * comb(cap-n, total-m)
    den = comb(cap, total)
    return stats(times, den), times, den


def census(cap=LIMIT):
    iid, shuffled = terminals(cap)
    # The slow sign wins with this probability if correctly identified.
    clean = (1 + Fraction(92, 100)**4)/2
    laws = dict(clean=clean, inverted=1-clean, weak=Fraction(3, 10) + Fraction(2, 5)*clean,
                fair=Fraction(1, 2), design=Fraction(3, 4))
    rows, histograms, fingerprint = {}, [], sha256()

    def log(times, den):
        fingerprint.update(str((sorted(times.items()), den)).encode("ascii"))

    for name, p in laws.items():
        s, times, den = independent(iid, p, cap)
        log(times, den)
        rows[name] = dict(p_first=str(p), **s,
                          stop_mass=[sum(times[n, e] for e in EVENTS)/den
                                     for n in range(1, cap+1)])
    worst = Fraction(-1)
    for total in range(cap+1):
        s, times, den = permutations(shuffled, total, cap)
        log(times, den)
        answer = Fraction(sum(q for (_, e), q in times.items() if e in EVENTS[:2]), den)
        if answer > worst:
            worst, at = answer, total
        histograms.append(s)
    return dict(cap=cap, paths=2**cap, iid=rows, by_histogram=histograms, worst_at=at,
                worst_answer=float(worst), worst_fraction=str(worst),
                distribution_sha256=fingerprint.hexdigest())
