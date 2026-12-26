"""Measure the cost and sharp limits of transfer under a common discrepancy.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B drift.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random

import numpy as np

import shifted_lab as lab
from shifted_lab import pop, require, bench
import messages
import peers
import witness_bit as bit
from run import P


def smooth(x):
    for p in P:
        while x % p == 0:
            x //= p
    return x == 1


def bank(digest):
    table = {}
    registrations = []
    cost, tape = Counter(), pop.tape_state()
    for j, t in enumerate(range(-15, 16)):
        seed = 2181000+j
        b = next(y for y in range(t % 64 or 64, 100000, 64) if smooth(y) and smooth(y+1))
        row = (1, b, b+1)
        law = tuple(Random(seed).sample(range(64), 64))
        answer, price, _ = peers.operate(row, law, (-t, -t), 0, messages.register, digest)
        cost.update(price)
        registrations.append((t, row, answer))
    stored = json.dumps(registrations).encode("ascii")
    data, = pop.transport((stored,), np.random.default_rng(2181000), tape)
    for t, row, answer in json.loads(data):
        require(answer == 1, "Origin not certified")
        table[t] = tuple(row)
    return table, dict(training=cost, rows=registrations, tape=pop.receipt(tape))


def omissions():
    """Check every possible peer origin against each required discrepancy."""
    archive = json.loads((lab.HERE/"transfer.json").read_bytes())["screening"]["records"]
    covered = sorted({-d["origin"] % 32 for d in archive if d["origin"] is not None})
    missing = [t for t in range(-15, 16) if t % 32 not in covered]
    protected, twins, sums = {}, 0, 0
    for t in range(-15, 16):
        exposed = []
        for z in range(64):
            # In the first world B=t. Shift both the operands and command
            # labels. The rival must have B=t+32 and give all the same hits.
            u = next((k for k in range(1, 64, 2) if ((k-1)*(z+t)-32) % 64 == 0), None)
            if u is None:
                exposed.append(z)
                continue
            twins += 1
            transform = [(z+u*(x-z)) % 64 for x in range(64)]
            require(len(set(transform)) == 64, "Not a permutation")
            for x in range(64):
                # y also represents an arbitrary total command effect.
                for y in range(64):
                    require(transform[(x+y+t) % 64] == (transform[x]+transform[y]+t+32) % 64,
                            "Composition distinguished an omitted pivot")
                    require(((x+y-z) % 64 == 0) == ((transform[x]+u*y-z) % 64 == 0),
                            "Ordinary observation leak")
                    sums += 1
        require(exposed == sorted({(-t) % 64, (32-t) % 64}), "Unexpected separating origins")
        protected[t] = exposed
    return dict(covered=covered, missing=missing, necessary=protected,
                transformations=twins, operand_pairs=sums)


class Network:
    def __init__(self, table, digest):
        self.table, self.digest = table, digest
        self.inputs = Random(2182000)
        self.wiring = Random(2182001)

    def trial(self, radius, a, d):
        states, history = {}, []
        costs, comparison = Counter(), Counter()

        def serve(pivot, policy, tally):
            if pivot not in states:
                pair = tuple(self.inputs.randrange(64) for _ in range(2))
                law = tuple(self.wiring.sample(range(64), 64))
                states[pivot] = (pair, law)
            pair, law = states[pivot]
            out, price, _ = peers.operate(self.table[pivot], law, pair, a+d, policy, self.digest)
            tally.update(price)
            tally["bits"] += 1
            return out

        def contact(q):
            require(q.pivot not in states, "Repeated contact")
            out = serve(q.pivot, lambda ask: messages.reply(q, ask), costs)
            history.append((q, out))
            return out

        answer = messages.decide(radius, contact)
        log = iter(history)

        def replay(q):
            prev, value = next(log)
            require(prev == q, "Unpaid query")
            return value

        require(messages.decide(radius, replay) == answer and next(log, None) is None, "Replay failed")
        for q, reply in history:
            w = (a+d-q.pivot) % 64
            expected = int(w == 0) if w % 32 == 0 else (
                q.inherited if w % (2 << q.level) else 1-q.inherited)
            require(reply == expected, "Physical query disagrees with target")
        simple = serve(0, bit.direct, comparison)
        comparison.update(cases=1, correct=int(simple == int(a == 0)))
        costs.update(cases=1, correct=int(answer == int(a == 0)))
        self.digest.update(bytes([answer, simple]))
        return answer, costs, comparison, history


def sweep(network):
    profiles = []
    for r in range(16):
        scores, comparison, depth = Counter(), Counter(), Counter()
        leaves = defaultdict(set)
        for d in range(-r, r+1):
            for a in (0, 32):
                for _ in range(4):
                    answer, cost, other, history = network.trial(r, a, d)
                    scores.update(cost)
                    comparison.update(other)
                    depth[len(history)] += 1
                    transcript = "".join(str(b) for _, b in history)
                    leaves[transcript].add(a)
        optimum = (2*r+1).bit_length()
        require(all(len(v) == 1 for v in leaves.values()) and max(depth) == optimum, "Leaf collision")
        profiles.append(dict(radius=r, origins=2*r+1, optimum=optimum, depth=depth, leaves=len(leaves),
                             scores=scores, previous=comparison))
    return profiles



def hard_limit(table):
    """Two primary worlds. All auxiliaries can keep exactly the same operation."""
    digest, tape = sha256(), pop.tape_state()
    device, plan, compiled, cost = lab.train(0, 1681000, tape, digest)
    _, worlds = peers.counterpart.worlds(device, range(device.model.size))
    h = device.period//2
    seen, actual = [], []
    for (pair, laws), c in zip(worlds, (0, h), strict=True):
        trial = lab.Instrument(device, pair, laws, c)
        family = lab.purchase(trial, plan, compiled)
        seen.append((trial.digest.hexdigest(), family))
        actual.append(tuple(device.live.measure(x) for x in (*pair, -c)))
        cost.update(trial.cost)
    require(seen[0] == seen[1] and actual[0] != actual[1] and actual[0][:2] != actual[1][:2],
            "Primary collision failed")
    require((h-16) % 64 == 16, "Common offset discrepancy")
    rng = Random(2182016)
    for t, row in table.items():
        law = tuple(rng.sample(range(64), 64))
        x = (rng.randrange(64), rng.randrange(64))
        for j in range(5):
            for inherited in (0, 1):
                q = messages.Query(t, j, inherited)
                results = []
                for offset in (16, h-16):
                    result = peers.operate(row, law, x, offset, lambda ask: messages.reply(q, ask), digest)
                    cost.update(result[1])
                    results.append(result)
                require(results[0] == results[1], "Mismatched peer transcript")
    return dict(radius=16, primary=seen[0][0], offsets=[0, h], errors=[16, -16], shared_residue=16,
                queries_each=10*len(table), costs=cost, digest=digest.hexdigest(), tape=pop.receipt(tape))


def transfer(network):
    original = json.loads((lab.HERE/"identity.json").read_bytes())
    baseline, tape = sha256(), pop.tape_state()
    own, setup, total, previous = Counter(), Counter(), Counter(), Counter()
    by_delta = defaultdict(Counter)
    for label, device, plan, family, pair, c in peers.stream(baseline, tape, own, setup):
        j = bit.question(family, plan, device.zero)
        if j is None:
            continue
        truth = tuple(device.live.measure(x) for x in (*pair, -c))
        require(c % 64 in (0, 32), "Peer question outside scope")
        for d in range(-15, 16):
            answer, cost, other, history = network.trial(15, c % 64, d)
            picked, = bit.refine(family, device.zero, j, answer)
            cost.update(exact_triple=int(picked == truth), exact_rows=int(picked[:2] == truth[:2]))
            total.update(cost)
            previous.update(other)
            by_delta[d].update(cost)
            require(len(history) == 5, "Depth changed")
    require(baseline.hexdigest() == original["results_sha256"], "Primary records changed")
    return dict(solo_sha256=baseline.hexdigest(), scores=total, previous=previous, by_delta=by_delta,
                original=own, setup=setup, tape=pop.receipt(tape))


def evaluate():
    digest = sha256()
    table, training = bank(digest)
    obstruction = omissions()
    limit = hard_limit(table)
    network = Network(table, digest)
    profiles = sweep(network)
    compared = transfer(network)
    result = compared["scores"]
    primary = (all(x["scores"]["cases"] == x["scores"]["correct"] == 8*x["origins"]
                   for x in profiles) and len(profiles) == 16 and
               result["correct"] == result["exact_rows"] == result["exact_triple"] ==
               result["cases"] == 576*31 and result["bits"] == 576*31*5)
    files = ("DRIFT.md", "drift.py", "messages.py", "transfer.json")
    return dict(primary=primary, training=training, geometry=obstruction, collision=limit,
                profiles=profiles, transfer=compared, peer_sha256=digest.hexdigest(), sources=lab.sources(files))


if __name__ == "__main__":
    args = bench.options()
    result = evaluate()
    lab.save(result, "drift.json", args.write)
    print("primary", result["primary"], "missing", result["geometry"]["missing"])
    for profile in result["profiles"]:
        print(profile["radius"], profile["depth"], profile["scores"]["correct"])
    print("transfer", result["transfer"]["scores"], result["transfer"]["previous"])
