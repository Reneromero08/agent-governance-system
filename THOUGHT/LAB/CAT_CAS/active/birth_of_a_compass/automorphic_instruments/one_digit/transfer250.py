"""Check which calibration distinctions survive on the last 33 levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh transfer250.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""

from collections import Counter, defaultdict
from itertools import combinations
from math import comb, prod

from bound235 import load, pins
from peel227 import encoded, mode, save, need
from reader250 import Compass
from swarm249 import reference

SOURCES = ("transfer250.py", "reader250.py", "swarm249.py", "swarm249.json",
           "grade247.json", "grade247.py", "screen242.py", "inspect240.py")


def inspect(counts):
    # Column coincidences are invisible to every spare gate. Keep the
    # requirement that each row have a twin separate from identification.
    profiles = sorted(f for f, n in counts.items() if n)
    aliases = [(u, v) for u, v in combinations(range(8), 2)
               if all(f[u] == f[v] for f in profiles)]
    collisions = []
    for a in (1, 2, 4):
        hits = defaultdict(list)
        for q in range(8):
            hits[tuple(f[q] != f[a] for f in profiles)].append(q)
        for signature, qs in hits.items():
            if len(qs) > 1:
                collisions.append(dict(button=a, choices=qs, looks_clean=not any(signature)))
    return dict(rows=sum(counts.values()), distinct=len(profiles), aliases=aliases,
                collisions=collisions, unpaired=sum(n == 1 for n in counts.values()))


def repair(early, late, paired):
    # Search multiplicities instead of paying once for each permutation
    # of interchangeable profiles. Keep actual row IDs for a witness.
    by_type = defaultdict(list)
    for i, f in early.items():
        by_type[f].append(i)
    groups = sorted(by_type)
    copies = [j for j, f in enumerate(groups) for _ in range(min(len(by_type[f]), 2))]
    for k in range(len(copies)+1):
        count, basis, example = 0, [], None
        for subset in sorted(set(combinations(copies, k))):
            selected = Counter(groups[j] for j in subset)
            audit = inspect(Counter(late)+selected)
            if audit["aliases"] or (paired and audit["unpaired"]):
                continue
            ways = prod(comb(len(by_type[f]), n) for f, n in selected.items())
            count += ways
            basis.append([dict(copies=n, eligible=by_type[f]) for f, n in selected.items()])
            if example is None:
                example = sorted(i for f, n in selected.items() for i in by_type[f][:n])
        if count:
            return dict(minimum=k, ways=count, patterns=basis, example=example)
    raise ValueError("Unrepairable with early archive")


def run():
    rows, late, meta = reference()
    need(meta == load("swarm249.json")["meta"], "Reference drift")
    missing = inspect(late)
    one = repair(rows, late, False)
    paired = repair(rows, late, True)
    # Independent identity-level enumeration for the reported minima.
    for result, twins in ((one, False), (paired, True)):
        for k in range(result["minimum"]+1):
            good = 0
            for ids in combinations(rows, k):
                table = Counter(late)
                table.update(rows[i] for i in ids)
                if twins and min(table.values()) < 2:
                    continue
                if len(set(zip(*table))) == 8:
                    good += 1
            need(good == (result["ways"] if k == result["minimum"] else 0),
                 "Mistaken minimum")
    late_rows = [f for f, n in late.items() for _ in range(n)]
    attempts = {}
    for tag, ids in (("late", []), ("one", one["example"]), ("paired", paired["example"])):
        supplemented = late_rows + [rows[i] for i in ids]
        try:
            Compass(dict(enumerate(supplemented)))
        except ValueError as exc:
            attempts[tag] = str(exc)
        else:
            attempts[tag] = "accepted"
    # At each active singleton, enumerate effective column vectors including
    # no change. Compare every predicted answer against archived bits.
    u, v = missing["aliases"][0]
    eligible = [i for i, f in rows.items() if f[u] != f[v]]
    need(all(f[u] == f[v] for f in late_rows), "Not invisible")
    return dict(inputs=pins(*SOURCES), early=inspect(Counter(rows.values())),
                late=missing, identification=one, identification_and_twins=paired,
                distinguishers=eligible, schedule_attempts=attempts,
                historical_responses=7*len(late_rows))


if __name__ == "__main__":
    write = mode()
    result = run()
    save("transfer250.json", encoded(result), write)
    print({k: v for k, v in result.items() if k != "inputs"})
