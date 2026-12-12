"""Check every contradiction, program, ambiguity witness and purchase by direct evaluation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from functools import reduce
from itertools import combinations
import json
from math import comb
from operator import xor

from grow import HERE, RESULT, RECORDS, STABLE, TWIN_LOG, digest, encode, require


EXTRA = HERE / "census.json"
X = range(64)
ALL = (1 << 64)-1
TERMS = sorted(X, key=lambda i: (i.bit_count(), i))
COLS = {m: sum(1 << z for z in X if z & m == m) for m in TERMS}
SUBSETS = {m: sum(1 << z for z in X if z & m == z) for m in TERMS}


def evaluate(terms):
    return reduce(xor, (COLS[m] for m in terms), 0)


def coefficients(outputs):
    return [m for m in TERMS if (SUBSETS[m] & outputs).bit_count() % 2]


def restrict(table, chart):
    return sum((table >> x & 1) << z for z, x in enumerate(chart))


def minimum(mask, outputs):
    """Add complete degree layers by columns, independently of the learner's row pivots."""
    basis = {}
    target = outputs & mask
    for d in range(7):
        for term in TERMS:
            if term.bit_count() != d:
                continue
            col = COLS[term] & mask
            while col:
                p = col.bit_length()
                if p not in basis:
                    basis[p] = col
                    break
                col ^= basis[p]
        reduced = target
        while reduced and reduced.bit_length() in basis:
            reduced ^= basis[reduced.bit_length()]
        if not reduced:
            width = sum(m.bit_count() <= d for m in TERMS)
            return d, 1 << (width-len(basis))
    raise AssertionError("No interpolant")


def certify(record, used, outputs, features):
    for raw, term, work in record["added"]:
        w = int(raw, 16)
        require(not w & ~used and (w & outputs).bit_count() % 2 == 1, "Unobserved or even target")
        require(all((w & COLS[t]).bit_count() % 2 == 0 for t in features), "Not an obstruction")
        first = next(t for t in TERMS if (w & COLS[t]).bit_count() % 2)
        require(first == term and work > 0, "Nonminimal split")
        features.add(term)
    poly = record["poly"]
    require(set(poly) <= features and len(features) == record["size"], "Illegal feature")
    require(not (evaluate(poly) ^ outputs) & used, "Inconsistent fit")
    d, n = minimum(used, outputs)
    require(record["order"] == d and record.get("completions", 1) == n, "Degree or freedom")
    return len(record["added"])


def enumerate_example(original, observed, known):
    """Exhaust every balanced completion of the archive's first partial record."""
    holes = [z for z in X if not known >> z & 1]
    fixed = (original ^ observed) & known
    needed = 32-fixed.bit_count()
    frequencies, degrees = Counter(), Counter()
    for ones in combinations(holes, needed):
        candidate = fixed | sum(1 << z for z in ones)
        require(candidate.bit_count() == 32 and not (original ^ candidate ^ observed) & known,
                "Different evidence")
        poly = coefficients(original ^ candidate)
        degrees[poly[-1].bit_count()] += 1
        frequencies.update(ones)
    require(degrees == {5: 12870} and set(frequencies.values()) == {6435}, "Twin census")
    return dict(places=holes, completions=sum(degrees.values()), degree=5,
                ones_per_position=[frequencies[z] for z in holes])


def check_arm(row, arm, c, example):
    panel = row["arms"][arm]
    main, fast = panel["main"], panel["balance"]
    require(fast["queries"] == main["queries"][:len(fast["queries"])], "Policy panels differ")
    if arm == "sealed":
        require(not panel["scores"] and any(112 < n < 144 for _, n in main["queries"]),
                "Sealed gate error")
        c["sealed_held"] += 1
        return
    chart = row["native" if arm == "native" else "scrambled"]
    require(len(set(chart)) == 64 and set(chart) == set(row["native"]), "Chart domain")
    require(all(chart[x] ^ chart[y] == chart[0] ^ chart[x ^ y] for x, y in combinations(X, 2)),
            "Nonaffine chart")
    original = restrict(int(row["old"], 16), chart)
    target = restrict(int(panel["truth"], 16), chart)
    expected = original ^ target
    require(original.bit_count() == target.bit_count() == 32, "Balance violation")
    order = [z for z, n in main["queries"]]
    require(sorted(order) == list(X) and order[:32] == list(range(32)), "Invalid sample plan")
    values = sum((n >= 144) << z for z, n in main["queries"])
    require(all(0 <= n <= 112 or 144 <= n <= 256 for _, n in main["queries"]), "Ambiguous vote")
    require(values == expected, "Unexpected vote error")
    candidates = [[z+32 for z in range(32) if (z >> i & 1) == h]
                  for i in range(5) for h in range(2)]
    choice = max(candidates, key=lambda zs: sum(values >> (z-32) & 1 for z in zs))
    require(order[32:48] == choice, "Selection error")
    known = sum(1 << z for z in order[:48])
    features = {t for t in TERMS if t.bit_count() <= 2}
    c["witnesses"] += certify(main["early"], known, values, features)
    c["witnesses"] += certify(main["full"], ALL, values, features)
    poly = coefficients(expected)
    require(main["full"]["poly"] == main["widest"] == fast["poly"] == poly, "Coordinate mismatch")
    require(main["fixed"] == (poly if all(t.bit_count() <= 2 for t in poly) else None), "Fixed fit")
    remaining = 32-(target & known).bit_count()
    require(fast["completions"] == comb(16, remaining), "Wrong balanced count")
    if 0 < remaining < 16:
        # Swap one positive and one negative at two unqueried positions.
        swap = [next(z for z in order[48:] if target >> z & 1 == h) for h in (0, 1)]
        alternative = target ^ sum(1 << z for z in swap)
        require(alternative.bit_count() == 32 and not (alternative ^ target) & known,
                "Bad matched alternative")
        c["balanced_alternatives"] += 1
        if main["early"]["order"] == 5:
            require(coefficients(alternative ^ original)[-1].bit_count() == 5, "Order changed")
            c["same_order_swaps"] += 1
            if arm == "native":
                require(fast["completions"] == 12870, "Unexpected archive ambiguity")
                c["native_ambiguous_five"] += 1
    if row["index"] == 0 and arm == "native":
        example.update(enumerate_example(original, values, known))
        example.update(swap=swap, chart_packets=[chart[z] for z in swap])
    first_forced = next(i for i in range(48, 65)
                        if len({target >> z & 1 for z in order[i:]}) <= 1)
    require(first_forced == len(fast["queries"]) and order[first_forced:] == fast["inferred"],
            "Wrong stopping position")
    c["inferred"] += len(fast["inferred"])
    c["stable"] += 1
    c["early_correct"] += int(evaluate(main["early"]["poly"]) == expected)
    c["early_order"] += int(main["early"]["order"] == main["full"]["order"])
    c["positions"] += len(order)
    for policy, score in panel["scores"].items():
        predicted = evaluate(main["early"]["poly"]) if policy == "early" else expected
        hits = [n if predicted >> z & 1 else 128-n for z, n in enumerate(panel["verification"])]
        ok = min(hits) >= 72 and sum(hits) >= 5462
        require((sum(hits), min(hits), ok) == (score["hits"], score["worst"], score["passed"]),
                "Wrong validation")
        require(("transfer" in score) == ok, "Invalid transfer")
        if policy == "early":
            held = [hits[z] for z in order[48:]]
            require(score["novel_pass"] == (min(held) >= 72 and sum(held) >= 1366), "Early check")
        if policy == "full" and ok:
            c["right"] += int(score["transfer"]["choice"] == row["task"])
            c["forecast_pairs"] += score["forecast"]["pairs"]
            c["forecast_hits"] += score["forecast"]["task"]


def analyze(write=False):
    data = json.loads(RESULT.read_bytes())
    require(digest(RECORDS) == data["records_sha256"], "Stale report")
    prior = list(map(json.loads, TWIN_LOG.read_bytes().splitlines()))
    rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))
    c, example, masks = Counter(), {}, set()
    for i, (row, old) in enumerate(zip(rows, prior, strict=True)):
        twin = old["arms"]["deceptive"]
        require(row["index"] == i and row["native"] == old["chart"] and
                row["old"] == twin["policies"]["selective"]["table"], "Prior mismatch")
        require(row["arms"]["native"]["truth"] == row["arms"]["scrambled"]["truth"] ==
                twin["truth"], "Not the original sensor")
        require(row["task"] == [old["task"][0] ^ 3, 1+(old["task"][1]+102) % 384], "Wrong task")
        masks.add(restrict(int(row["old"], 16) ^ int(twin["truth"], 16), row["native"]))
        for arm in (*STABLE, "sealed"):
            check_arm(row, arm, c, example)
    c["archive_masks"] = len(masks)
    full = data["results"]["stable"]["full"]
    require((c["right"], c["witnesses"], c["positions"]) ==
            (full["right"], full["contradictions"], full["positions"]), "Summary mismatch")
    out = dict(totals=c, example=example, journal=digest(RECORDS), sha256=digest(HERE / "census.py"))
    if write:
        EXTRA.write_bytes(encode(out))
    require(encode(out) == EXTRA.read_bytes(), "Audit drift")
    print("Independent audit", dict(c), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    analyze(parser.parse_args().write)
