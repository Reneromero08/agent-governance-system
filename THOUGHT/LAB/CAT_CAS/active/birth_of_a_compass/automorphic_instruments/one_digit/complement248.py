"""Buy only missing answers for a fixed, previously paid transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh complement248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from collections import Counter, defaultdict

from blind247 import discover
from bound235 import load, pins
from learn246 import projected
from learn247 import WIDTH, sample, sockets
from peel227 import digest, encoded, mode, need, save
from pool247 import contradictions
from rewire247 import compile_audit, physical

INPUTS = ("complement248.py", "rewire247.py", "rewire247.json", "pool247.py", "pool247.json",
          "learn246.py", "learn247.py", "blind247.py")


def choose(width, baseline, actions, trace):
    """Use only the first observer's bits and the declared single-spare model."""
    laws, _, _ = compile_audit(width, baseline, actions, trace)
    paid = {(i, m): y for i, m, y in trace}
    spare = ((1 << width)-1) ^ sum(1 << a for a in actions)
    required = defaultdict(list)
    for i, clear in enumerate(baseline):
        if clear:
            continue
        def read(m):
            return paid[i, m] if m else baseline[i]
        for j, law in enumerate(laws):
            if law is None:
                continue
            a, _, b = law
            if read(a) == read(b):
                continue
            # A loss is at the new larger mask. A gain can be the small
            # mask only if a larger unchanged active request still fails.
            if not read(b) or any(not read(a | (1 << k)) for k in actions if a != 1 << k):
                need((i, a | spare) not in paid, "A seen mask cannot separate this alternative")
                required[i, a].append(j)
    plan = [(i, a | spare) for i, a in sorted(required)]
    return laws, required, plan


def run():
    data, layout, _, _ = sample()
    pos = sockets(layout)[:3]
    baseline = [row[0] for row in data]
    first = discover(WIDTH, baseline, lambda i, m: data[i][projected(m, pos)])
    history = load("pool247.json")
    need(digest(encoded(first["trace"])) == history["example"]["new_sha256"], "Different record")
    laws, lower, plan = choose(WIDTH, baseline, first["actions"], first["trace"])
    historical = load("rewire247.json")["wiring"]
    need(set(tuple(x) if x else None for x in historical) == set(physical(c, pos) for c in laws),
         "Inconsistent hypotheses")
    _, alone = contradictions(first["trace"])
    need(not alone, "Existing witness")
    totals = Counter()
    rows = Counter()
    example = None
    for j, law in enumerate(laws):
        mapping = physical(law, pos)
        def oracle(i, m):
            b = projected(m, pos)
            if mapping:
                a, k, q = mapping
                if b == a and (m >> k) & 1:
                    b = q
            return int(data[i][b])
        need(all(oracle(i, m) == v for i, m, v in first["trace"]), "Different instrument")
        extra = [[i, m, oracle(i, m)] for i, m in plan]
        _, second = contradictions(extra)
        n, pooled = contradictions(first["trace"] + extra)
        need(n == len(first["trace"]) + len(plan) and not second, "Redundant or local evidence")
        true_rows = set()
        if mapping:
            a, k, q = mapping
            for i, r in enumerate(data):
                # Grade via the full physical cube without the selection criterion.
                f = list(r) * 2
                f[8 | a] = r[q]
                if any(f[m] and not f[m | bit] for bit in (1, 2, 4, 8) for m in range(16)):
                    true_rows.add(i)
        need(set(pooled) == true_rows == {i for (i, _), ids in lower.items() if j in ids},
             "Missed or spurious witness")
        if mapping:
            rows[f"{a}->{q}"] += len(pooled)
            totals["alarms"] += int(bool(pooled))
            totals["rows"] += len(pooled)
            if mapping == (1, sockets(layout)[3], 7):
                example = dict(row=172, witnesses=pooled[172])
    need(all(rows[k] == v["reversing_rows"] for k, v in history["families"].items()),
         "Row totals differ from Study 247")
    need(example, "Missing original counterexample")
    # Each retained (row, anchor) has a possible panel differing from
    # clean ONLY on that anchor with its spare on, within that row.
    # These necessary sets of queries are disjoint across row and anchor.
    earlier = sum(v["rows_found_by_pool"] for v in history["families"].values())
    return dict(inputs=pins(*INPUTS), original=len(first["trace"]), prior_hits=earlier,
                old_example_extra=history["example"]["old"]-history["example"]["overlap"],
                wirings=len(laws), calls=len(plan), lower=len(lower),
                presses=sum(m.bit_count() for i, m in plan), addressed_rows=len({i for i, m in plan}),
                calls_by_anchor=dict(Counter(a for i, a in lower)), result=dict(totals),
                example=example, plan=plan, necessary=[[i, a, ids] for (i, a), ids in sorted(lower.items())])


if __name__ == "__main__":
    write = mode()
    d = run()
    print({k: v for k, v in d.items() if k not in ("inputs", "plan", "necessary")})
    save("complement248.json", encoded(d), write)
