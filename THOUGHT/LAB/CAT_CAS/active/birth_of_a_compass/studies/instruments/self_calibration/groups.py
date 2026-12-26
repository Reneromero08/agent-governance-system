"""Post hoc census for the general condition under independent group reversals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B groups.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
EXTRA = HERE / "groups.json"
sys.path.insert(1, str(HERE.parent / "when_to_stop"))
from exact_paths import independent, terminals
from stopping import LIMIT


def partitions(n):
    """Restricted growth strings give one labeling of each set partition."""
    if n == 1:
        yield (0,)
        return
    for prefix in partitions(n-1):
        for code in range(max(prefix)+2):
            yield (*prefix, code)


def census(n):
    checks = successes = groups = 0
    forecasts = range(1 << n)
    for group in partitions(n):
        groups += 1
        # Enumerate complete observable transcripts given every possible
        # assignment of a fixed reversal to each group.
        flips = [sum(((mask >> g) & 1) << i for i, g in enumerate(group))
                 for mask in range(1 << (1+max(group)))]
        possible = [{f ^ bits for bits in flips} for f in forecasts]
        blocks = [sum(1 << i for i, v in enumerate(group) if v == g) for g in set(group)]
        mixed = [any(0 < (d & b) < b for b in blocks) for d in forecasts]
        for a in forecasts:
            for b in forecasts:
                disjoint = possible[a].isdisjoint(possible[b])
                if disjoint != mixed[a ^ b]:
                    raise ValueError((group, a, b))
                checks += 1
                successes += int(disjoint)
    return dict(inputs=n, partitions=groups, cases=checks, identifiable=successes,
                ambiguous=checks-successes)


def two_stage(cap=LIMIT):
    """Independent panels conditional on the clean coordinate being identified.

    Pair every reference stopping time with every query stopping time.
    The two stages share one cap. If their reversals match, two mistakes
    cancel and exactly one mistake gives the wrong forecast.
    """
    paths, _ = terminals(cap)
    p = (1 + Fraction(92, 100)**4)/2
    _, table, den = independent(paths, p, cap)
    total = [sum(table[n, e] for e in ("first", "second", "weak", "cap"))
             for n in range(cap+1)]
    right = wrong = spent = 0
    for i in range(1, cap+1):
        a, b = table[i, "first"], table[i, "second"]
        spent += i*total[i]*den
        for j in range(1, cap+1):
            spent += min(j, cap-i)*(a+b)*total[j]
            if i+j <= cap:
                u, v = table[j, "first"], table[j, "second"]
                right += a*u + b*v
                wrong += a*v + b*u
    return dict(correct_if_shared=right/den**2, wrong_if_shared=wrong/den**2,
                withheld=(den**2-right-wrong)/den**2, mean=spent/den**2)


def check_groups(write=False):
    rows = [census(n) for n in range(1, 7)]
    data = dict(rows=rows, cases=sum(r["cases"] for r in rows), two_stage=two_stage(),
                path_source_sha256=sha256((HERE.parent/"when_to_stop"/"exact_paths.py").read_bytes()).hexdigest(),
                identifiable=sum(r["identifiable"] for r in rows),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    raw = (json.dumps(data, indent=2, sort_keys=True)+"\n").encode("ascii")
    if write:
        EXTRA.write_bytes(raw)
    if EXTRA.read_bytes() != raw:
        raise ValueError("Group census changed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(check_groups(parser.parse_args().write))
