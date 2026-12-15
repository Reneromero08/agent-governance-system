"""Ask a complementary observer for only the still-missing endpoints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repair248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from collections import Counter, defaultdict

from blind246 import discover as older
from blind247 import discover
from bound235 import load, pins
from complement248 import choose
from join248 import merge
from learn246 import projected
from learn247 import WIDTH, sample, sockets
from peel227 import digest, encoded, mode, need, save
from pool247 import contradictions
from rewire247 import physical, remapped

INPUTS = ("repair248.py", "complement248.py", "complement248.json", "join248.py",
          "blind246.py", "blind247.py", "learn246.py", "learn247.py", "pool247.py",
          "rewire247.py", "rewire247.json")


def policy(initial, first):
    laws, needed, requests = choose(WIDTH, initial, first["actions"], first["trace"])
    active = sum(1 << i for i in first["actions"])
    record = {(i, m): int(v) for i, m, v in first["trace"]}
    record.update({(i, 0): int(v) for i, v in enumerate(initial)})

    def forecast(j, i, m):
        if initial[i]:
            return 1
        return record[i, remapped(laws[j], m, active)]

    def supplement(previous, ask, adaptive):
        obs = first["trace"] + previous
        _, done = contradictions(obs)
        already = {(i, m) for i, m, _ in obs}
        possible = {j for j in range(len(laws))
                    if all(forecast(j, i, m) == y for i, m, y in previous)}
        need(possible, "The merged panel is outside the admitted model")
        initial_size = len(possible)
        remaining = {(i, m) for i, m in requests if i not in done and (i, m) not in already}
        extra = []
        while remaining:
            # Count each compatible hypothesis once. No result from the
            # evaluator, physical lookup or unmeasured response is available.
            weights = {p: len(possible.intersection(needed[p[0], p[1] & active]))
                       for p in remaining}
            i, m = min(remaining, key=lambda p: (-weights[p], p))
            if not weights[i, m]:
                break
            y = int(ask(i, m))
            extra.append([i, m, y])
            remaining.remove((i, m))
            if adaptive:
                possible = {j for j in possible if forecast(j, i, m) == y}
                need(possible, "New reply invalidated the model")
        return extra, initial_size

    return laws, supplement


def assemble(binding, histories):
    # These logs share one live simulated instrument. The grading routine
    # verifies this before any raw comparisons. Do not pool different rows.
    rows = defaultdict(lambda: defaultdict(list))
    for observer, history in enumerate(histories):
        for i, m, y in history:
            rows[i][observer].append((m, int(y)))
    hits = {}
    for i, packets in rows.items():
        d = merge(WIDTH, [(binding, i, o, log) for o, log in packets.items()])
        need(not d["local"], "A local reversal was already available")
        if d["witness"]:
            hits[i] = d["witness"]
    return hits


def run():
    data, layout, _, _ = sample()
    pos = sockets(layout)[:3]
    initial = [r[0] for r in data]
    first = discover(WIDTH, initial, lambda i, m: data[i][projected(m, pos)])
    laws, supplement = policy(initial, first)
    fixed = load("complement248.json")
    need(pins(*fixed["inputs"]) == fixed["inputs"], "Original portfolio changed")
    cases = []
    # Retrospective check after the first repair sweep. Apply exactly these
    # two additional probes to every panel, including clean.
    common = [(26, 14319), (52, 14319)]
    fixed_hits = 0
    fixed_distinct = Counter()
    for j, law in enumerate(laws):
        mapping = physical(law, pos)
        def ask(i, m):
            code = projected(m, pos)
            if mapping:
                a, s, q = mapping
                if code == a and m & (1 << s):
                    code = q
            return bool(data[i][code])
        need(all(ask(i, m) == y for i, m, y in first["trace"]), "Bindings differ")
        previous = older(WIDTH, initial, ask)["trace"]
        paid, before = contradictions(first["trace"] + previous)
        binding = f"instrument-{j}"
        need(set(assemble(binding, (first["trace"], previous))) == set(before), "Inconsistent pool")
        truth = set()
        for i, f in enumerate(data):
            if mapping:
                a, s, q = mapping
                full = list(f)*2
                full[8+a] = f[q]
                if any(full[x] and not full[y] for x in range(16)
                       for y in range(16) if x & y == x):
                    truth.add(i)
        row = dict(wiring=mapping, earlier=paid, prior_hits=len(before), required=len(truth),
                   missed=sorted(truth - set(before)))
        common_log = [[i, m, int(ask(i, m))] for i, m in common]
        pooled = assemble(binding, (first["trace"], previous, common_log))
        need(set(pooled) == truth, "The retrospective pair missed a reversal")
        fixed_hits += len(pooled)
        past = {(i, m) for i, m, y in first["trace"] + previous}
        fixed_distinct[len(set(common) - past)] += 1
        for mode, logs, adapt in (("adaptive", [], True), ("both", previous, False)):
            new, n = supplement(logs, ask, adapt)
            witnesses = assemble(binding, (first["trace"], logs, new))
            need(set(witnesses) == truth, "Incomplete adaptive transcript")
            row[mode] = dict(count=len(new), compatible=n, digest=digest(encoded(new)))
            if mode == "both" and new:
                row[mode]["extra"] = new
        cases.append(row)

    def summarize(mode, baseline):
        costs = Counter(c[mode]["count"] for c in cases)
        return dict(histogram=dict(costs), worst=max(costs), lower=max(map(baseline, cases)),
                    total=sum(k*v for k, v in costs.items()))
    return dict(inputs=pins(*INPUTS), cases=cases, common=common,
                common_hits=fixed_hits, common_distinct=dict(fixed_distinct),
                initial_only=summarize("adaptive", lambda c: c["required"]),
                both=summarize("both", lambda c: len(c["missed"])),
                prior_replies=[min(c["earlier"] for c in cases), max(c["earlier"] for c in cases)])


if __name__ == "__main__":
    write = mode()
    d = run()
    print(d["initial_only"], d["both"], d["prior_replies"])
    save("repair248.json", encoded(d), write)
