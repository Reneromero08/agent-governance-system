"""Reconstruct every remaining truth table independently of the polynomial solver.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
import json
from math import prod

import numpy as np

from invent import HERE, RECORDS, RESULT, digest, encode, require


EXTRA = HERE / "census.json"
WORDS = range(256)
ALL = (1 << 256) - 1
# For each input, explicitly enumerate the products that are true on it.
ACTIVE = [sum(1 << m for m in WORDS if m & x == m) for x in WORDS]


def evaluate(poly):
    return sum(((poly & active).bit_count() % 2) << x for x, active in enumerate(ACTIVE))


def projections(truth, hidden):
    checks = 0
    for mask in WORDS:
        if not 1 <= mask.bit_count() <= 3:
            continue
        signed = Counter()
        for x in WORDS:
            key = (hidden >> x & 1, x & mask)
            signed[key] += 1 if truth >> x & 1 else -1
        require(not any(signed.values()), "Unequal counts on projected taps")
        checks += 2
    return checks


def enumerate_family(row):
    f, spec = row["full"], row["family"]
    support, hidden = int(f["support"], 16), int(row["hidden"], 16)
    require(hidden.bit_count() == 64 and hidden ^ support == ALL, "Support discrepancy")
    require(int(spec["disputed"], 16) == hidden, "Wrong region disputed")
    columns = [int(m, 16) for m in [spec["base"], *spec["directions"]]]
    d = row["degree"]
    require(d == f["degree"] and len(columns)-1 == f["free"] == (1 if d == 2 else 7),
            "Wrong number of directions")
    require(f["rank"]+f["free"] == sum(m.bit_count() <= d for m in WORDS), "Wrong basis size")
    forbidden = sum(1 << m for m in WORDS if m.bit_count() > d)
    require(all(c & forbidden == 0 for c in columns), "Degree overflow")
    candidates = [evaluate(columns[0])]
    for direction in columns[1:]:
        diff = evaluate(direction)
        candidates += [v ^ diff for v in candidates]
    require(len(set(candidates)) == len(candidates), "Duplicate completion")
    require(all(v & support == int(f["labels"], 16) for v in candidates), "Changed calibration")
    return candidates, hidden


def plan(tables, hidden):
    # Branching on either answer gives translated subfamilies. Check all
    # transcripts below, including those that the noisy buyer never completed.
    remaining, chosen = tables, []
    while len(remaining) > 1:
        x = next(x for x in WORDS if len({v >> x & 1 for v in remaining}) == 2)
        require(hidden >> x & 1, "Planning on observed data")
        half = [v for v in remaining if not v >> x & 1]
        require(len(half)*2 == len(remaining), "Unequal split")
        chosen.append(x)
        remaining = half
    mask = sum(1 << x for x in chosen)
    require(len({v & mask for v in tables}) == len(tables), "Plan fails on some branch")
    for x in chosen:
        smaller = mask ^ (1 << x)
        require(set(Counter(v & smaller for v in tables).values()) == {2}, "Redundant question")
    return chosen


def distances(tables, hidden):
    """Post-run check of the geometry in hidden predictions, independent of the probes."""
    bank = set(tables)
    require(all(t ^ hidden in bank for t in tables), "Missing antipode")
    hist = Counter(((a ^ b) & hidden).bit_count() for a, b in combinations(tables, 2))
    n = len(tables)
    require(hist == Counter({64: n//2, 32: n*(n-2)//2}), "Unexpected pair distances")
    return hist


def random_comparison(row, tables, hidden, chosen):
    rng = np.random.default_rng(row["seed"]+95)
    keys = [x for x in WORDS if hidden >> x & 1]
    hist = Counter()
    for _ in range(128):
        mask = sum(1 << int(x) for x in rng.choice(keys, size=len(chosen), replace=False))
        n = len({v & mask for v in tables})
        require(n & (n-1) == 0, "Nonlinear answer counts")
        hist[str(n.bit_length()-1)] += 1
    original = row["probe_rank"]
    if original is not None:
        require(hist == original["random_hist"] and original["full"] == len(chosen)
                and original["omitted"] == [len(chosen)-1]*len(chosen), "Rank disagreement")
    return hist[str(len(chosen))]


def inspect_device(item, tables, target, hidden, chosen):
    questions = item["queries"]
    require([x for x, _ in questions] == chosen[:len(questions)], "Unexpected purchase order")
    remaining, reserved = tables, hidden
    for i, (x, ones) in enumerate(questions):
        reserved ^= 1 << x
        if max(ones, 256-ones) < 165:
            require(i+1 == len(questions) and not item["complete"], "Ignored abstention")
            break
        remaining = [v for v in remaining if (v >> x & 1) == (ones > 128)]
    require(item["reserved"] == reserved.bit_count(), "Wrong validation pool")
    require(item["complete"] == (len(remaining) == 1), "Nonunique completion")
    require(item["free_zero_correct"] == 64-((tables[0] ^ target) & hidden).bit_count(),
            "Bad no-purchase score")
    if item["complete"]:
        v, = remaining
        require(v == int(item["table"], 16) == evaluate(int(item["poly"], 16)), "Bad program")
        require(item["exact"] == (v == target) and item["passed"] == (item["hits"] >= 1366)
                and item["sealed_passed"] == (item["sealed_hits"] >= 1366), "Bad deployment")
        require(item["novel_correct"] == (reserved & ~(v ^ target)).bit_count()
                and item["hidden_correct"] == (hidden & ~(v ^ target)).bit_count(), "Bad scores")
    else:
        require(not item["passed"] and "table" not in item, "Incomplete deployment")


def analyze(write=False):
    data = json.loads(RESULT.read_bytes())
    require(digest(RECORDS) == data["records_sha256"], "Journal drift")
    rows = list(map(json.loads, RECORDS.read_text(encoding="ascii").splitlines()))
    require([r["index"] for r in rows] == list(range(96)), "Missing setup")
    stats = Counter()
    plans = []
    for row in rows:
        tables, hidden = enumerate_family(row)
        hist = distances(tables, hidden)
        chosen = plan(tables, hidden)
        n = random_comparison(row, tables, hidden, chosen)
        plans.append(dict(index=row["index"], chosen=chosen, random_unique=n,
                          complete_base_log=row["probe_rank"] is not None))
        stats["planned"] += 1
        stats["completions"] += len(tables)
        stats["omissions"] += len(chosen)
        if len(chosen) == 7:
            stats["orthogonal_pairs"] += hist[32]
            stats["opposite_pairs"] += hist[64]
            stats["seven"] += 1
            stats["random_seven"] += n
            stats["trials_seven"] += 128
        truths = [int(s, 16) for s in row["truth"]]
        require(truths[0] ^ truths[1] == hidden and (truths[0] ^ truths[2]).bit_count() == 16,
                "Wrong intervention")
        pivot = min(x for x in WORDS if not (hidden >> x & 1))
        for name, truth in zip(("base", "twin", "stress"), truths, strict=True):
            stats["projections"] += projections(truth, hidden)
            target = truth ^ (ALL if truth >> pivot & 1 else 0)
            require((target in tables) == (name != "stress") and
                    (target ^ tables[0]) & ~hidden == 0, "Bad family membership")
            item = row["devices"][name]
            inspect_device(item, tables, target, hidden, chosen)
            if name != "stress":
                policies = item["transfer"]["policies"]
                require(("learned" in policies) == item["passed"], "Unverified transfer")
                stats["exact"] += int(item["exact"])
                stats["held"] += int(not item["passed"])
                if item["passed"]:
                    stats["right"] += int(policies["learned"]["choice"] == [row["k"], row["delay"]])
                    stats["reserved"] += item["reserved"]
                    stats["novel_correct"] += item["novel_correct"]
            else:
                stats["outside_rejected"] += int(item["complete"] and not item["passed"])
    counts = data["measurement"]["all"]
    require(all(stats[k] == counts[k] for k in ("projections", "exact", "reserved", "novel_correct"))
            and stats["right"] == data["policies"]["learned"]["right"], "Summary mismatch")
    # First point fixes an origin, then six successive independent differences.
    chance = prod(Fraction(64-2**i, 63-i) for i in range(6))
    out = dict(summary=dict(stats), seven_random_probability=str(chance), plans=plans,
               source_sha256=digest(HERE / "census.py"), records_sha256=digest(RECORDS))
    if write:
        EXTRA.write_bytes(encode(out))
    require(EXTRA.read_bytes() == encode(out), "Census differs")
    print("Enumeration", out["summary"], "random seven", chance, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    analyze(parser.parse_args().write)
