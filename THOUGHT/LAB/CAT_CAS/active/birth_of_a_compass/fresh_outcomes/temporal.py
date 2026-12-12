"""Post hoc exact order control at a fixed 96 observations, with paired commands intact.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B temporal.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning causal contact without exact event replay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import json
from math import comb

from fresh import HERE, RECORDS, RESULT, digest, encode, require
from fresh_world import unpack
from observer_fresh import PARITY, THRESHOLD, numerators


N = 96
EXTRA = HERE / "temporal.json"


def parts(bits, blocks):
    # Number of compositions into strictly positive runs of the same bit.
    if blocks == 0:
        return int(bits == 0)
    return comb(bits-1, blocks-1) if bits >= blocks else 0


def multiplicity(n, ones, runs):
    small, large = runs//2, (runs+1)//2
    return (parts(ones, large)*parts(n-ones, small) +
            parts(ones, small)*parts(n-ones, large))


def qualifies(n, ones, runs):
    static, dynamic = numerators(n, ones, n-runs)
    cutoff = THRESHOLD << (2*n+1)
    return dict(level=static >= cutoff, memory=dynamic >= cutoff, mixture=static+dynamic >= 2*cutoff)


@lru_cache(maxsize=None)
def shuffled(n, ones):
    sizes = Counter()
    total = 0
    for runs in range(1, n+1):
        count = multiplicity(n, ones, runs)
        total += count
        for rule, qualifies_here in qualifies(n, ones, runs).items():
            if qualifies_here:
                sizes[rule] += count
    require(total == comb(n, ones), "Run census is incomplete")
    return {k: Fraction(sizes[k], total) for k in ("level", "memory", "mixture")}


def analyze(write=False):
    original = json.loads(RESULT.read_bytes())
    require(original["records_sha256"] == digest(RECORDS), "Journal changed")
    records = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
    results = {}
    for name in ("steady", "drifting", "flat"):
        count, expected = Counter(), Counter()
        repeats = observations = cost = 0
        for row in records:
            if not row["valid"]:
                continue
            pairs = unpack(row["panels"][name][:N])
            z = [y ^ PARITY[x][row["truth"]] for x, y in pairs]
            ones = sum(z)
            runs = 1+sum(a != b for a, b in zip(z, z[1:]))
            repeats += N-runs
            observations += 1
            cost += sum(x.bit_count()+1 for x, _ in pairs)
            count.update(qualifies(N, ones, runs))
            expected.update(shuffled(N, ones))
        require(count["level"] == expected["level"], "Bias changed under permutation")
        results[name] = dict(worlds=observations, original=count,
                             mean_after_permutation={k: float(v) for k, v in expected.items()},
                             true_repeat_rate=repeats/((N-1)*observations), mean_cost=cost/observations)
    result = dict(n=N, diagnostic=results, primary_sha256=digest(RESULT),
                  code_sha256=digest(HERE / "temporal.py"))
    if write:
        EXTRA.write_bytes(encode(result))
    require(EXTRA.read_bytes() == encode(result), "Order control differs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(analyze(parser.parse_args().write))
