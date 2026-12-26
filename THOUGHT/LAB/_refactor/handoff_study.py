"""One-way handoffs on the four-port Compass and the sparse clock."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
SOURCE = COMPASS / "studies/geometry/complementary_observers/results.json"
DIGEST = "55055f4325d4be07fa9f96b23c3dc385a30239f95e7a89a206504f13957e6170"
RECEIPT = HERE / "handoff.json"
sys.path[:0] = [str(LAB), str(COMPASS.parent), str(COMPASS / "studies/geometry/discovery_law")]
from _lib.handoff import Handoff
from _lib.clock_signatures import sparse_signatures
import independent
from birth_of_a_distinction import world

ANCHORS = tuple(zip(*((1, i, j) for i, j in product((1, -1), repeat=2))))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load():
    raw = SOURCE.read_bytes()
    require(sha256(raw).hexdigest() == DIGEST, "Different four-port record")
    data = json.loads(raw)
    for module, name in ((independent, "../discovery_law/independent.py"),
                         (world, "../../birth_of_a_distinction/world.py")):
        path = ((COMPASS / "complementary_observers" if module is world else SOURCE.parent) / name).resolve()
        require(Path(module.__file__).resolve() == path and
                sha256(path.read_bytes()).hexdigest() == data["sha256"][name],
                "Different sign or tape model")
    return data


def response(button, frame):
    act = independent.act
    return act(independent.inverse(frame), act(button, frame))


def traces(button):
    return tuple(v for s in ANCHORS for v in independent.act(button, s))


def curve(a, b, frames, labels):
    """Count exact confidence-one votes. All other classes must be balanced."""
    action = (1, 2, 3, 4)
    for button in (b, a, b, b):
        action = independent.act(button, action)
    votes = defaultdict(Counter)
    for m, label in zip(frames, labels, strict=True):
        votes[response(action, m)][label] += 1
    require(all(len(c) == 1 or c[0] == c[1] for c in votes.values()), "Another confidence level")
    return sum(sum(c.values()) for c in votes.values() if len(c) == 1)


def paired_rows():
    """Enumerate every button consistent with each unordered labeled log."""
    data = load()
    frames = independent.group(4)
    a, b = (tuple(data["buttons"][key]) for key in "AB")
    labels = [int(m[0]*m[1] > 0) for m in frames]

    def candidates(button):
        def log(r):
            return Counter((response(r, m), label) for m, label in zip(frames, labels, strict=True))
        marginal = log(button)
        # The identity frame occurs, so any compatible action is itself in this log.
        return sorted(r for r in {x for x, _ in marginal} if log(r) == marginal)

    left, right = candidates(a), candidates(b)
    require((len(frames), len(left), len(right)) == (384, 8, 16), "Different marginals")
    predicted = {(x, y): curve(x, y, frames, labels) for x in left for y in right}
    require(data["discovery"]["word"] == "BABB", "Different target")
    for row in data["evaluation"]["recouplings"]:
        p = Fraction(row["hist"].get("1", "0"))
        require(predicted[a, tuple(row["B"])] == len(frames)*p, "Frozen curve mismatch")

    logs = {r: [response(r, m) for m in frames] for r in (*left, *right)}
    answers = defaultdict(lambda: defaultdict(set))
    for (x, y), result in predicted.items():
        for u, v, label in zip(logs[x], logs[y], labels, strict=True):
            answers[u, label][v].add(result)
    good = {key for key, atlas in answers.items() if all(len(s) == 1 for s in atlas.values())}
    binary = {key for key, atlas in answers.items()
              if all(len({y == 384 for y in s}) == 1 for s in atlas.values())}
    require(good == binary, "Different decisive rows for certainty")
    require(good == {(u, t) for u, t in answers if not t and traces(u)[:4].count(-1) == 1},
            "Selector failed")
    require(all(sum((u, t) in good for u, t in zip(logs[x], labels, strict=True)) == 96 for x in left),
            "Different availability")
    pairs = sorted((u, v, next(iter(answers[u, t][v]))) for u, t in good for v in answers[u, t])
    summary = dict(placements=len(predicted), frames=len(frames), decisive_frames=96,
                   contexts=len(answers), decisive_contexts=len(good), paired_inputs=len(pairs),
                   ambiguous_inputs=sum(len(s) > 1 for atlas in answers.values() for s in atlas.values()),
                   confidence_one_counts=sorted(set(predicted.values())))
    return summary, pairs


def study(rows, stored=None, depth=None):
    """Check an upper witness and reject every smaller code at the specified depth."""
    problem = Handoff(rows)
    budget = problem.depth if depth is None else depth
    code = problem.minimum(budget) if stored is None else stored["code"]
    plan = problem.compile(code)
    require(plan.depth <= budget, "Code exceeds read budget")
    if plan.symbols > len(problem.clique()):
        require(problem.encode(plan.symbols-1, budget) is None, "Smaller code exists")
    for x, s, y in rows:
        reads = []
        def read(j):
            reads.append(j)
            return x[j]
        message = plan.send(read)
        require(plan.receive(message, s) == y and len(reads) <= budget, "Incorrect handoff")
    cost, columns = problem.fixed()
    record = dict(inputs=len(problem.inputs), fixed=cost, columns=columns, minimum_depth=problem.depth,
                  reads=plan.depth, symbols=plan.symbols, bits=plan.bits, clique=problem.clique(),
                  code=list(code))
    return record, plan


def read_sign(audit, action, j):
    """One port of the frozen four-port measurement, including all initial phases."""
    anchor, port = divmod(j, 4)
    swap = [1, 2, 3, 4]
    swap[0], swap[port] = swap[port], swap[0]
    forward = (action, tuple(swap), "U", "V", "u")
    backward = (world.inverse_route(action), tuple(swap), "u", "v", "U")
    values = set()
    for dirty in range(4):
        tape = bytearray([1, *(v % 4 for v in ANCHORS[anchor]), dirty])
        values.add(audit.observe(tape, forward, backward))
    require(len(values) == 1 and values <= {-1, 1}, "Unstable port")
    return values.pop()


def tape_check(name, plan, pairs):
    audit = world.Audit()
    for u, v, result in pairs:
        if name.startswith("public") and u != pairs[0][0]:
            continue

        def read(j):
            if name.endswith("_probes"):
                return tuple(read_sign(audit, v, 4*j+k) for k in range(4))
            return read_sign(audit, v, j)

        expected = result == 384 if "_certain_" in name else result
        require(plan.receive(plan.send(read), u) == expected, "Tape handoff failed")
    require(audit.calls and audit.pre.digest() == audit.post.digest(), "Tape not restored")
    return audit.calls


def four_port_tasks(pairs):
    # The reference is public and fixed across deployments in the second control.
    reference = pairs[0][0]
    for public in (False, True):
        for binary in (True, False):
            for whole in (False, True):
                name = ("public" if public else "private") + ("_certain" if binary else "_curve")
                name += "_probes" if whole else "_signs"
                rows = []
                for u, v, result in pairs:
                    if public and u != reference:
                        continue
                    t = traces(v)
                    features = tuple(t[i:i+4] for i in range(0, 12, 4)) if whole else t
                    rows.append((features, u, result == 384 if binary else result))
                yield name, rows, None
                if not public and not whole and not binary:
                    yield "private_curve_six_signs", rows, 6


def clock_tasks():
    words = [w for w in product((-1, 0, 1), repeat=11) if w.count(-1) == w.count(1) == 3]
    signatures = [tuple(map(int, row)) for row in sparse_signatures(words)]
    require(len(set(signatures)) == 230, "Different sparse clock")
    for lag in range(6):
        # D alone, then D with one of the five positive lags already known at the receiver.
        yield f"clock_{lag}", [((d, c[lag]) if lag else (d,), tuple(c), d)
                               for *c, d in signatures], 2 if lag else 1


def run(stored=None):
    summary, pairs = paired_rows()
    result = {}
    for cases in (four_port_tasks(pairs), clock_tasks()):
        for name, rows, depth in cases:
            record, plan = study(rows, None if stored is None else stored["tasks"][name], depth)
            if not name.startswith("clock"):
                record["tape_trials"] = tape_check(name, plan, pairs)
            result[name] = record
    return dict(record=DIGEST, four_port=summary, public_reference=pairs[0][0], tasks=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.check:
        expected = json.loads(RECEIPT.read_text())
        actual = run(expected)
        require(json.loads(json.dumps(actual)) == expected, "Handoff receipt differs")
        print("Verified all placements, sensor budgets, stored encoders and lower bounds.")
    else:
        data = run()
        tasks = data.pop("tasks")
        print(json.dumps(data, sort_keys=True, indent=2)[:-2] + ',\n  "tasks": {')
        print(",\n".join(f'    "{k}": ' + json.dumps(v, sort_keys=True)
                          for k, v in sorted(tasks.items())))
        print("  }\n}")
