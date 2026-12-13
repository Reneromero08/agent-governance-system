"""Run the shuffled-record experiment, exact controls and deployment replays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
from random import Random

from question_plan import HERE, YES, Bench, Planner, Problem, bench, bits, insist, pop
from hard_answers import Hard, assignment, unrestricted
from octet_prior import anchored, population, reply_words, wirings
from octets import read_chart, size
from repair_deploy import Deploy
from response_order import schedules


def sources():
    names = ("PROTOCOL.md", "experiment.py", "hard_answers.py", "octet_prior.py",
             "question_plan.py", "repair_deploy.py", "response_order.py",
             "../collective_obstruction/proof.json", "../collective_obstruction/octets.py",
             "../calibration_stock/replay_stock.py", "../calibration_stock/stock_model.py",
             "../task_equivalence/apparatus_tasks.py")
    return {path: sha256((HERE/path).read_bytes()).hexdigest() for path in names}


def anonymous(r, arcs, reverse, rig, rng, digest):
    """Deliver only shuffled purchase and calibration data to Problem."""
    n = size(r)
    names = rng.sample(range(n), n)
    a, b = names[:r], names[r:2*r]
    # One actual tree producing the requested initial answers. Subsequent
    # replies are branched over every compatible possibility.
    order = assignment(r, tuple(range(r)), "far")
    perm = [0]*n
    for v, name in enumerate(names):
        perm[name] = order[v]
    chart = read_chart(perm, rig, rng, digest)
    rows = []
    for i in range(r):
        for j in range(r):
            if (i, j) in arcs:
                continue
            x, q = a[j], b[i]
            if rng.randrange(2):
                x, q = q, x
            bit = int(bool((1 << chart[2*x][q]) & YES))
            insist(bit == (i == j), "Off initial branch")
            rows.append(bytes([x, q, bit]))
    rng.shuffle(rows)
    if reverse:
        a, b = b, a
    bank = bytes(1 if i in a else 2 for i in range(n))
    record, = rig.store((bank+b"".join(rows),))
    digest.update(record)
    public = tuple(record[i:i+3] for i in range(n, len(record), 3))
    p = Problem(n, [i for i in range(n) if record[i] == 1], public)
    # Held-out names are used only after the inference.
    lookup = {name: i for i, name in enumerate(a)}
    insist(all(p.partners[i] == b[lookup[name]] for i, name in enumerate(p.names)),
           "Wrong partners")
    actual = {(lookup[p.names[i]], lookup[p.names[j]]) for i, row in enumerate(p.rows)
              for j in bits(row)}
    insist(actual == ({(j, i) for i, j in arcs} if reverse else arcs), "Wrong omission pattern")
    return p, record


def orientations(r):
    edges = tuple(combinations(range(r), 2))
    for word in product((0, 1, 2), repeat=len(edges)):
        yield {(i, j) if v == 1 else (j, i) for (i, j), v in zip(edges, word, strict=True) if v}


def order_check(r):
    """Brute force per-order costs independent of the last-vertex recurrence."""
    masks = []
    for order in permutations(range(r)):
        masks.append(sum(1 << (r*i+j) for j, i in combinations(order, 2)))
    return lambda graph: min((graph & m).bit_count() for m in masks)


def census(r, library, audit, rng, digest):
    order_cost = order_check(r)
    counts = Counter()
    sample = None
    for arcs in orientations(r):
        cost = order_cost(sum(1 << (r*i+j) for i, j in arcs))
        counts[cost] += 1
        if r == 5:
            if sample is None and cost == 2:
                sample = arcs
            continue
        for reverse in (False, True):
            p, _ = anonymous(r, arcs, reverse, audit.rig, rng, digest)
            z = Planner(p)
            library.challenge(z)
            # A diagonal alone cannot erase even one edge on its hard answer.
            insist(z.cells(p.full, 0)[0] == z.cost(p.full, 0) == cost <= 1, "Small discrepancy")
            questions = p.transactions(*z.fixed())
            audit.fixed(p, questions, range(1 << len(questions)))
            z.clear()
    record = dict(prices=dict(counts), graphs=sum(counts.values()))
    if r == 5:
        insist(sample and counts[2], "Missing two-question case")
        record["unrestricted"] = unrestricted(r)
        record["example"] = [list(e) for e in sorted(sample)]
        record["replays"] = [challenge(r, sample, rev, library, audit, rng, digest)
                             for rev in (False, True)]
    return record


def challenge(r, arcs, reverse, library, audit, rng, digest, dense=False, compare=False):
    p, public = anonymous(r, arcs, reverse, audit.rig, rng, digest)
    z = Planner(p)
    optima = library.challenge(z)
    full = p.full
    direct = z.finish(full, 0)
    pure = p.transactions(0, direct)
    d, cells = z.fixed()
    questions = p.transactions(d, cells)
    insist(len(questions) == z.cost(full, 0) and d in optima, "Policy disagrees with cost")
    insist(len(pure) == z.cells(full, 0)[0], "Unattained direct price")
    if len(pure) <= 1:
        words = list(range(1 << len(pure)))
    else:
        words = reply_words(p, direct)
    actual = audit.fixed(p, pure, words)
    all_words = audit.fixed(p, questions, range(1 << len(questions)))
    record = dict(public=public.hex(), partners=list(p.partners), low=list(p.names),
                  rows=list(p.rows), original=r*r-len(arcs), stock_one=4*p.n-r,
                  direct=len(pure), mixed=len(questions), direct_policy=[list(q) for q in pure],
                  mixed_policy=[list(q) for q in questions], optimal_masks=optima,
                  direct_outcomes=actual, mixed_strings=all_words,
                  direct_digest=sha256(repr(words).encode("ascii")).hexdigest())
    if compare or dense:
        counts = population(p)
        record["wirings"] = wirings(p, counts)
        record["status_count"] = len(counts)
        if compare:
            insist(counts == anchored(p), "Address-level census disagrees")
        if dense:
            info, trees = schedules(z, counts)
            insist(len(counts) == 1 << r, "Infeasible diagonal status")
            for name, plan in trees.items():
                info[name]["replay"] = audit.adaptive(p, plan)
            record["expected"] = info
            record["distribution"] = sha256(repr(sorted(counts.items())).encode("ascii")).hexdigest()
    z.clear()
    return record


def evaluate():
    pinned = sources()
    rig = Bench(12151201)
    audit = Deploy(rig)
    rng, digest = Random(12151199), sha256()
    results = {}
    for r in range(3, 13):
        library = Hard(r, rig)
        item = dict(lower=library.record)
        if r <= 5:
            item["census"] = census(r, library, audit, rng, digest)
            print(r, "census", item["census"]["prices"], flush=True)
        cycle = {(i, (i+1) % r) for i in range(r)}
        cases = dict(ring=cycle)
        if r in (7, 11):
            squares = {i*i % r for i in range(1, r)}
            cases.update(ordered=set(combinations(range(r), 2)),
                         squares={(i, j) for i, j in permutations(range(r), 2)
                                  if (j-i) % r in squares})
        for kind, arcs in cases.items():
            sides = [challenge(r, arcs, reverse, library, audit, rng, digest,
                               dense=kind == "squares", compare=r < 5) for reverse in (False, True)]
            insist(all(sides[0][key] == sides[1][key] for key in ("direct", "mixed")),
                   "Orientation affected price")
            if kind == "squares":
                for plan in ("fixed_stop", "adaptive", "adaptive_batch"):
                    insist(sides[0]["expected"][plan]["mean"] == sides[1]["expected"][plan]["mean"],
                           "Different means on isomorphic records")
            item[kind] = sides
            print(r, kind, sides[0]["direct"], sides[0]["mixed"], flush=True)
        results[r] = item
    insist(pinned == sources(), "Source drift")
    return dict(sources=pinned, data=results, charts=digest.hexdigest(),
                programs=audit.digest.hexdigest(), replay=dict(audit.total), worst_zero=audit.worst,
                tape=pop.receipt(rig.tape), registration=rig.archive["tape"])


if __name__ == "__main__":
    options = bench.options()
    report = evaluate()
    bench.write_or_check(report, str(HERE/"results.json"), options.write)
    print(report["replay"], report["tape"])
