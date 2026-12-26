"""Audit exact residual families and resolve them with an optional sum.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B boundary.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import gcd, prod
from random import Random

import counterpart
import edge
import lab
from lab import bench, pop, require
import oracle
import swaps


def services(old, table, plan):
    compiled = {}
    for i, g in zip(plan.witnesses, plan.groups, strict=True):
        signals = tuple(tuple(r[j] for r in table[:len(old[i].effects)]) for j in g)
        compiled[i, g] = edge.prepare(old[i], signals)
    require(sum(bool(s.odds) for s in compiled.values()) == 1, "Unexpected exceptional level count")
    return compiled


def purchase(session, plan, compiled):
    device = session.device
    messages = []
    event = Counter()

    def query(i, group):
        service = compiled[i, group]
        pairs, kind = session.run(i, lambda ask: edge.measure(service, ask))
        if service.odds:
            event[kind] += 1
        messages.append((i, group, pairs))
        return pairs

    answers = edge.family(device.model, device.zero, plan, query)
    history = iter(messages)

    def replay(i, group):
        saved, levels, pairs = next(history)
        require((i, group) == (saved, levels), "Nonmatching local request")
        return pairs

    require(edge.family(device.model, device.zero, plan, replay) == answers and
            next(history, None) is None, "Family replay failed")
    return answers, event


def admissible(device, session, index):
    """Enumerate in true coordinates, rejecting changes moving over 16 labels."""
    post = session.laws[index]
    pre = device.laws[index]
    size = len(pre)
    for v in range(1, size):
        if gcd(v, size) != 1:
            continue
        rival = tuple(v*x % size for x in post)
        if sum(x != y for x, y in zip(pre, rival, strict=True)) > 16:
            continue
        if len(tuple(counterpart.swaps(pre, rival))) <= 8:
            yield v


def independently(session):
    """Intersect local outer sets. Exhibit each answer on the entire panel."""
    device = session.device
    widths, z = device.live.widths, device.origin
    factors = pop.powers(widths)
    units = [1]
    for p in sorted(set(factors.values())):
        m = max(w for w, prime in factors.items() if prime == p)
        possible = {}
        def signature(v):
            return tuple(gcd(z+v*(x-z), m) for x in session.shifts)

        for v in admissible(device, session, widths.index(m)):
            possible.setdefault(signature(v), v)
        # A mixed tray may constrain a small prime power more tightly
        # than its own tray. Intersect projected readings, not scales.
        for i, n in enumerate(widths):
            if len(possible) > 1 and n != m and n % m == 0:
                supported = {signature(v) for v in admissible(device, session, i)}
                possible = {k: v for k, v in possible.items() if k in supported}
        units = [t*oracle.lift(device.period, m, v) % device.period
                 for t in units for v in possible.values()]
    eligible = set()
    for u in units:
        x, changed = oracle.transform(device, session.laws, session.shifts, u)
        require(all(len(tuple(counterpart.swaps(a, b))) <= 8
                    for a, b in zip(device.laws, changed, strict=True)), "Incompatible lift")
        eligible.add(tuple(device.live.measure(t) for t in x))
    require(eligible, "No worlds")
    return eligible


def trial(device, plan, compiled, shifts, laws):
    session = lab.Session(device, *shifts, laws, sha256())
    answers, stats = purchase(session, plan, compiled)
    test = edge.design(plan, answers)
    truth = tuple(device.live.measure(x) for x in shifts)
    require(len(answers) == len(set(answers)) and set(answers) == independently(session),
            "Family mismatch")
    stats.update(cases=1, disputed=int(test is not None), exact_family=1)
    selected = answers[0]
    if test:
        i, side, j = test
        label = session.run(i, lambda ask: edge.scan(test, len(laws[i]), ask))
        stats["changed_sides"] = sum(x != y for x, y in zip(*answers, strict=True))
        require(answers[0][side][j] != answers[1][side][j], "Uninformative question")
        y = sum(shifts)
        control = lab.Session(device, y, y+32, laws, sha256())
        yes = control.hit(i, 0, (label,))
        shifted = control.hit(i, 1, (label,))
        selected = edge.choose(answers, device.zero, test, yes)
        stats.update(sum_pulses=1, control_pulses=1, control_wrong=int(
            edge.choose(answers, device.zero, test, shifted) != truth))
        require(control.cost["pulses"] == 2, "Extra sum purchase")
    else:
        yes = None
    stats.update(session.cost)
    stats["recovered"] = int(selected == truth)
    return stats, (session.digest.hexdigest(), answers), yes


def preparation_cases(device):
    uniform, rich, close, rng = (Random(device.seed+i) for i in range(10, 14))
    dims = pop.levels(device.live.widths)

    def draw():
        return prod(p**rich.randrange(depth+1) for p, depth in dims)

    for label, sample in (("uniform", lambda: uniform.randrange(device.period)),
                          ("rich", draw), ("near", lambda: 32*close.randrange(device.period//32))):
        for _ in range(8):
            yield label, (sample(), sample()), swaps.change(device.laws, 8, rng)

    i = device.live.widths.index(64)
    law = device.laws[i]
    for k in range(8):
        odds = [law.index((2*t+1+2*k) % 64) for t in range(16)]
        new = list(law)
        for a, b in zip(odds[::2], odds[1::2], strict=True):
            new[a], new[b] = new[b], new[a]
        laws = list(device.laws)
        laws[i] = tuple(new)
        yield "false_tie", (1, 64*k), tuple(laws)


def paired_cases(device):
    i = device.live.widths.index(64)
    law = device.laws[i]
    first = list(law)
    for x in Random(device.seed+14).sample(range(1, 32, 2), 8):
        a, b = law.index(x), law.index(x+32)
        first[a], first[b] = first[b], first[a]
    laws = list(device.laws)
    laws[i] = tuple(first)
    u = oracle.lift(device.period, 64, 33)
    for x in ((1, 0), (0, 1), (0, 0), (0, 32), (32, 32), (1, 1)):
        label = "silent" if x == (1, 1) else "coupled" if 1 not in x else "single"
        yield label, ((x, tuple(laws)), oracle.transform(device, laws, x, u))


def evaluate():
    totals = defaultdict(Counter)
    details, tape, digest, setup = [], pop.tape_state(), sha256(), Counter()
    for start in (1681000, 1781000):
        for index in range(12):
            device = lab.setup(index, start+1000*index, tape)
            table, old, extra = swaps.training(device, digest)
            setup["discovery"] += device.costs["discovery"]
            setup["archive"] += extra["pulses"]
            plan = swaps.plan_for(device, table, old, True)
            compiled = services(old, table, plan)
            groups = defaultdict(Counter)

            def run(label, x, laws):
                stats, trace, reply = trial(device, plan, compiled, x, laws)
                groups[label].update(stats)
                totals[label].update(stats)
                digest.update(bytes.fromhex(trace[0]))
                digest.update(bytes([reply if reply is not None else 2]))
                return trace, reply

            if start == 1681000:
                _, pair = counterpart.worlds(device, range(device.model.size))
                pairs = [("prior", pair)]
            else:
                for label, x, laws in preparation_cases(device):
                    run(label, x, laws)
                pairs = paired_cases(device)

            for label, worlds in pairs:
                (a, ra), (b, rb) = [run(label, x, laws) for x, laws in worlds]
                require(a == b, "Unequal pre-intervention transcript or answers")
                require((ra != rb) if len(a[1]) == 2 else (ra is rb is None),
                        "Wrong intervention response")
            details.append(dict(seed=device.seed, scores=groups))

    total = sum(totals.values(), Counter())
    primary = (total["recovered"] == total["exact_family"] == total["cases"] == 552
               and total["sum_pulses"] == total["disputed"]
               and totals["prior"]["disputed"] == 24 and totals["false_tie"]["broken_tie"] == 96
               and totals["coupled"]["changed_sides"] == 144 and totals["silent"]["disputed"] == 0)
    files = ("BOUNDARY.md", "edge.py", "boundary.py", "votes.json")
    return dict(primary=primary, setup=setup, devices=details, scores=totals, total=total,
                decisions_sha256=digest.hexdigest(), tape=pop.receipt(tape), sources=lab.sources(files))


if __name__ == "__main__":
    args = bench.options()
    data = evaluate()
    lab.save(data, "boundary.json", args.write)
    print("primary", data["primary"], "setup", data["setup"])
    print("total", data["total"])
    for name, row in data["scores"].items():
        print(name, dict(row))
