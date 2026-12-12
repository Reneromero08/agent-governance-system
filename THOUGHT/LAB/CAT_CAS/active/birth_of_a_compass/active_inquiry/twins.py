"""Post hoc two-world limit on perfect identification from noisy passive forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B twins.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from math import comb
from pathlib import Path
import json


HERE = Path(__file__).resolve().parent
TWIN_REPORT = HERE / "twins.json"


def twin(x):
    # Toggle the slowest and fastest bits together on the odd half.
    return x ^ (9 if x.bit_count() % 2 else 0)


def matrices():
    odd = [i for i in range(16) if i.bit_count() % 2]
    maps = set()
    for rows in permutations(odd, 4):
        table = tuple(sum((((x & r).bit_count() % 2) << j) for j, r in enumerate(rows))
                      for x in range(16))
        if len(set(table)) == 16:
            maps.add(table)
    for f in maps:
        g = tuple(twin(x) for x in f)
        if g not in maps or g == f or tuple(twin(x) for x in g) != f:
            raise ValueError("Twin is not a distinct admissible coordinate system")
    return len(maps)


def binomial(n, weight):
    # Probability of retaining the current sign after four drift steps.
    p = Fraction(100**4 + weight**4, 2*100**4)
    u, d = p.numerator, p.denominator
    return [comb(n, k)*u**k*(d-u)**(n-k) for k in range(n+1)], d**n


def risk(n):
    # Give the judge both world maps and target encodings. At each odd start
    # align the future signs to map A, then count matches on axes 1 and 4.
    # Under map B the two counts are reflected. The other axes cancel.
    a, da = binomial(n, 92)
    b, db = binomial(n, 20)
    if sum(a) != da or sum(b) != db:
        raise ValueError("Non-normalized sampling law")
    overlap = sum(min(a[i]*b[j], a[n-i]*b[n-j])
                  for i in range(n+1) for j in range(n+1))
    return Fraction(overlap, 2*da*db)


def check_twins(write=False):
    count = matrices()
    budgets = (0, 2, 4, 8, 16, 32, 128)
    risks = {str(n): risk(n) for n in budgets}
    data = dict(maps=count, twin_pairs=count//2, horizon=4, flipped_signs=[1, 4],
                equal_prior_error={k: float(v) for k, v in risks.items()},
                fraction_sha256=sha256("\n".join(map(str, risks.values())).encode()).hexdigest(),
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    raw = (json.dumps(data, sort_keys=True, indent=2)+"\n").encode("ascii")
    if write:
        TWIN_REPORT.write_bytes(raw)
    if TWIN_REPORT.read_bytes() != raw:
        raise ValueError("Two-world calculation changed")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(check_twins(parser.parse_args().write))
