"""Verify the paired eligibility events, causal upper bounds and switch on saved decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from collections import Counter

from bank import ARMS, check, lines, read


def paired_checks():
    evidence = iter(lines("partners.jsonl"))
    counts = Counter()
    for entry in lines("actions.jsonl"):
        for arm in ARMS:
            paid = entry["purchases"][arm]
            # Test every endpoint, including times after an initial two-gap event.
            seen = set()
            words = [0]*96
            first = {}
            for end, failures in enumerate(paid, 1):
                words = [(w*2+(failures >> h & 1)) % 1024 for h, w in enumerate(words)]
                if end < 10:
                    continue
                current = set(words)
                check(all((1023 ^ w) in current for w in current), "Opposite row missing")
                seen.update(current)
                if end < 28:
                    continue
                for age in range(10):
                    x = 1 << age
                    # A single-age filter is fully identified iff its two
                    # opposite extremal examples are present. Otherwise at
                    # least the pair is missing. Check all their neighbors.
                    if x not in seen and all(x | (1 << i) in seen for i in range(10) if i != age):
                        first.setdefault(age, end)
            for age in sorted(first):
                item = next(evidence)
                check((item["age"], item["n"], item["s"], item["arm"]) == (age, first[age], entry["s"], arm),
                      "Wrong paired opportunity")
                check(item["gap"] == min(1 << age, 1023-(1 << age)), "Wrong missing input")
                counts[age, arm] += 1
    check(next(evidence, None) is None, "Extra paired case")
    for age, stats in read("relaxation.json")["by_age"].items():
        for arm in ARMS:
            check(counts[int(age), arm] == stats[arm]["cases"], "Wrong pair count")
    return sum(counts.values())


def summaries():
    count = paired_checks()
    for second in (False, True):
        original = (p for p in lines("cover_scores.jsonl" if second else "scores.jsonl") if p.get("primary", True))
        results = read("relaxation.json")["second" if second else "first"]
        extra = lines("shared_new.jsonl" if second else "shared_old.jsonl")
        tallies = Counter()
        def identify(p):
            return p["s"], p["arm"], p["name"]
        for point, shared in zip(sorted(original, key=identify), sorted(extra, key=identify), strict=True):
            check(all(point[key] == shared[key] for key in ("s", "arm", "name", "n", "gap")), "Cohort drift")
            arm = shared["arm"]
            tallies[arm, "cases"] += 1
            tallies[arm, "hits"] += int(shared["solved"])
            if arm == "fair":
                f = shared["fair"]
                check(f["actual"] <= point["fair"]["optimal"] == f["best"] <= f["upper"] <= point["fair"]["bound"],
                      "Nested bounds violated")
                for key in ("actual", "best", "upper"):
                    tallies[arm, key] += f[key]/16
        check(all(results[arm][key] == t for (arm, key), t in tallies.items()), "Different aggregate")
    print("Checked paired gaps", count, "and both sets of bounds")
