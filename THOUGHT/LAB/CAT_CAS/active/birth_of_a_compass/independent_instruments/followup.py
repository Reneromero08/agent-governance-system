"""Test the cubic repair, alignment and exact target coincidence.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B followup.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json

from evaluate_cuts import balanced, compare, cut, degree, score
from run import HERE, RESULT, digest, encode
import switches
import third
import waves
from worlds import (RATES, STATES, coordinates, exchange, loans, observe, physical,
                    require, sample)


EXTRA = HERE / "extension.json"


def fresh(i):
    seed = 930000 + 100*i
    z = coordinates(seed, 3)
    a, b, old, audit = physical(seed)
    x = observe(a, sample(seed+3, z, RATES), loans(seed+5))
    y = observe(b, sample(seed+4, z, RATES), loans(seed+6))
    baseline, extended, other = switches.fit(x, True), third.fit(x), waves.fit(y)
    target = cut(z & 1)
    require(degree(target) == 3, "Wrong cubic target")
    left = score(baseline, a, old, target)
    upgraded = score(extended, a, old, target)
    right = score(other, b, old, target)
    return dict(seed=seed, target=target, products=left, extended=upgraded, real=right,
                old_pair=compare(left, right), new_pair=compare(upgraded, right),
                audit=audit)


def chance():
    # Independently enumerate the entire ordered family of latent changes.
    counts = [Counter() for _ in range(3)]
    for order in permutations([i for i in STATES if i.bit_count() % 2], 4):
        columns = [tuple((i & row).bit_count() % 2 for row in order) for i in STATES]
        if len(set(columns)) < 16:
            continue
        targets = [[], [], []]
        for a, b, c, d in columns:
            targets[0].append(a)
            targets[1].append(a ^ ((a ^ b) & (c ^ d)))
            targets[2].append(a ^ ((a ^ b) & (a ^ c) & (a ^ d)))
        for j, t in enumerate(targets):
            require(degree(cut(t)) == j+1, "Unexpected degree under relabeling")
            counts[j][cut(t)] += 1
    total = sum(counts[0].values())
    exact = [str(Fraction(sum(n*n for n in freq.values()), total**2)) for freq in counts]
    _, valid, _ = balanced()
    return dict(maps=total, distinct=list(map(len, counts)), same_independent_target=exact,
                uniform_valid=str(Fraction(1, int(valid.sum()))))


def align(rows):
    aligned = 0
    for seed, _, _, _, a, b in rows:
        if a is None or b is None:
            continue
        permutation = exchange(coordinates(seed, 1))
        # The inverse is the same swap. Reindex only at evaluation.
        transformed = cut([(b >> int(i)) & 1 for i in permutation])
        aligned += int(a == transformed)
    return aligned


def extension(write=False):
    require(digest(RESULT) == "73b69703c7b154f25e56083dfdfbe39b5de02be6a08327a8aea089f71d1123c2",
            "Primary report changed")
    require(digest(HERE / "FOLLOWUP.md") ==
            "637a239a0d987f19ae999b794b1496a1051c812fac306f671970118cd9dfdcc1",
            "Extension design changed")
    primary = json.loads(RESULT.read_bytes())
    files = ["FOLLOWUP.md", "followup.py", "third.py", "results.json"]
    sources = {f: digest(HERE / f) for f in files}
    require(all(digest(HERE / f) == value for f, value in primary["sha256"].items()),
            "Original implementation changed")
    rows = [fresh(i) for i in range(32)]
    values = {name: sum(row[name]["hit"] for row in rows)
              for name in ("products", "extended", "real")}
    values.update(old_agreement=sum(r["old_pair"]["agree"] for r in rows),
                  new_agreement=sum(r["new_pair"]["agree"] for r in rows),
                  shared_target=sum(r["real"]["hit"] and r["extended"]["hit"] for r in rows),
                  aligned=align(primary["arms"]["swap"]["results"]))
    out = dict(sources=sources, counts=values, chance=chance(), sample=rows[0],
               results=[[r["seed"], r["target"], *[r[k]["key"] if r[k]["valid"] else None
                         for k in ("products", "extended", "real")]] for r in rows],
               records_sha256=sha256(encode(rows)).hexdigest())
    require(sources == {f: digest(HERE / f) for f in files}, "Extension changed during run")
    raw = encode(out)
    if write:
        EXTRA.write_bytes(raw)
    require(EXTRA.read_bytes() == raw, "Extension replay differs")
    print(values, out["chance"], digest(EXTRA), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Regenerate the extension results")
    flags.add_argument("--check", action="store_true", help="Require exact replay (default)")
    extension(parser.parse_args().write)
