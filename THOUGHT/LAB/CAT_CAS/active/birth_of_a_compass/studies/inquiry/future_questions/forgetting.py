"""Factor the effect of forgetting on initially equivalent questions, using paired replays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import Counter
from functools import reduce
from itertools import combinations
from operator import and_
import json

from assess import cells, equal_counts
from branching import HOME, ALL, TEST, columns, encode, levels, read, require, seal, source_hashes
from acquire import schedule


def agree(cols, b, j):
    col = cols[j]
    return col if col & (1 << b) else (ALL ^ col)


def balanced(pool, cols, q):
    n = pool.bit_count()
    return min(range(16), key=lambda j: (abs(n-2*(pool & cols[j]).bit_count()), (j-q) % 16))


def identities(mask):
    return [h for h in range(96) if mask & (1 << h)]


def menus(bank, thresholds):
    for row in bank:
        paid = iter(bytes.fromhex(row["paid"]))
        levels_used = levels(thresholds)
        n = len(row["paid"])//2 - max(levels_used) - len(levels_used)*16*4*7
        require(56 <= n <= 81, "Unmatched preparation")
        obs = row["public"]
        memory = schedule(row["s"])["b"]  # Independent audit requires this equals the archive.
        evidence = []

        def remember(i):
            x, q = obs[i]
            code = next(paid)
            require(q == code % 16, "Nonuniform intervention prefix")
            col = columns(x)[q]
            evidence.append(col if code >= 16 else (ALL ^ col))

        for i in range(n):
            remember(i)
        for r in range(max(levels_used)+1):
            if r in levels_used:
                yield (row["s"], n+r), (memory, evidence[-5:], obs[n+r:n+r+3])
                for _ in range(16*4*7):
                    next(paid)
            if r < max(levels_used):
                remember(n+r)
        require(next(paid, None) is None, "Trailing purchases")


def revisit(frames, history, b, first, d, rolling):
    keep = history.copy()
    trace = []
    for step, (cols, q) in enumerate(frames[:d]):
        before = reduce(and_, keep)
        j = balanced(before, cols, q) if step else first
        keep.append(agree(cols, b, j))
        if rolling:
            keep = keep[-5:]
        trace.append((j, reduce(and_, keep)))
    return trace


def analyze(write=False):
    data = cells("test")
    journals = map(json.loads, (HOME/"test_paid.jsonl").read_bytes().splitlines())
    prepared = dict(menus(journals, TEST))
    counts = Counter()
    example = None
    for c in data:
        d = c["d"]
        if d == 1:
            continue
        b, history, public = prepared[c["s"], c["i"]]
        frames = [(columns(x), q) for x, q in public]
        before = reduce(and_, history)
        mask = before & ~(1 << b)
        require(c["mask"] == mask, "Different rival pool")
        rolling = [revisit(frames, history, b, j, d, True) for j in range(16)]
        fixed = [revisit(frames, history, b, j, d, False) for j in range(16)]
        actual = [a[d-1] for a in c["aliases"]]
        retained = [path[-1][1] & mask for path in fixed]
        for j, trace in enumerate(rolling):
            selected = [j]+[int(val, 16) for val in c["later"][j][0][:d-1]]
            require(selected == [step[0] for step in trace] and
                    actual[j] == mask & reduce(and_, (p[1] for p in trace)), "Different path")
        counts["contexts"] += 1
        counts["keep_better"] += sum(a.bit_count() > z.bit_count() for a, z in zip(actual, retained, strict=True))
        counts["keep_worse"] += sum(a.bit_count() < z.bit_count() for a, z in zip(actual, retained, strict=True))
        different = 0
        for j, k in combinations(range(16), 2):
            if c["aliases"][j][0] != c["aliases"][k][0]:
                continue
            counts["same_first_subset"] += 1
            require(fixed[j][0][1] == fixed[k][0][1] and fixed[j][1:] == fixed[k][1:]
                    and retained[j] == retained[k], "Fixed-pool discrepancy")
            counts["kept_difference"] += int(retained[j] != retained[k])
            counts["rolling_subset_difference"] += int(actual[j] != actual[k])
            if actual[j].bit_count() == actual[k].bit_count():
                continue
            different += 1
            counts["rolling_count_difference"] += 1
            counts["rolling_d"+str(d)] += 1
            if example is None:
                def detail(u):
                    path = rolling[u]
                    details = [identities(p[1]) for p in path]
                    return dict(first=u, first_bit=(frames[0][0][u] >> b) & 1,
                                immediately=identities(c["aliases"][u][0]), rolling_pool=details,
                                next_sites=[p[0] for p in path[1:]], final=identities(actual[u]),
                                kept_next=[p[0] for p in fixed[u][1:]], kept_final=identities(retained[u]))
                example = dict(s=c["s"], t=c["t"], i=c["i"], d=d, memory=b, original=identities(before),
                               rivals=identities(mask), alternatives=[detail(j), detail(k)])
        counts["affected_contexts"] += different > 0
    require(counts["rolling_count_difference"] == equal_counts(data)["same_first_subset_changes"],
            "Pair totals differ")
    report = dict(exploratory=True, counts=dict(counts), example=example,
                  hashes=source_hashes(HOME, ["results.json", "forgetting.py", "test_audit.json"]))
    seal(HOME/"forgetting.json", encode(report), write)
    print(dict(counts), example)
    return report
