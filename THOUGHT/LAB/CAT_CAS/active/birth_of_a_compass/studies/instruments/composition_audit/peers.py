"""Recover the missing composition bit using unrelated local inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B peers.py --check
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
from types import SimpleNamespace

import numpy as np

import shifted_lab as lab
from shifted_lab import bench, boundary, pop, require, swaps
import identities
import counterpart
import witness_bit as bit


def operate(row, laws, pair, offset, policy, digest):
    session = lab.Instrument(SimpleNamespace(row=row), pair, (laws,), offset)
    output = session.run(0, policy)
    trace = session.digest.digest()
    digest.update(trace)
    return output, session.cost, trace


def obstruction(z):
    """Find the cheapest scaling converting honest addition to bias 32."""
    choices = [(counterpart.price(64, u), u) for u in range(1, 64, 2)
               if (u-1)*z % 64 == 32]
    if not choices:
        return dict(z=z, radius=None)
    delta, best = min(choices)
    a, b, r, s = counterpart.split(tuple(range(64)), best)
    require(all(best*x % 64 == y for x, y in zip(a, b, strict=True)), "Unequal actions")
    transform = lambda x: (z+best*(x-z)) % 64
    for x in range(64):
        require((transform(x)-z-best*(x-z)) % 64 == 0, "Input mismatch")
        for y in range(64):
            require((transform(x+y)-transform(x)-transform(y)-32) % 64 == 0, "Addition leak")
    return dict(z=z, radius=(delta-1)//2, distance=delta, unit=best, rivals=[r, s])


def screening(digest):
    tape = pop.tape_state()
    archive = json.loads((lab.HERE.parent/"selective_resolution"/"faults.json").read_bytes())
    rows = [(record["cap"], tuple(row)) for record in archive["primes"]["twins"] for row in record["rows"]]
    pools = defaultdict(list)
    catalog, training, probes = [], Counter(), Counter()
    for j, (cap, row) in enumerate(rows):
        seed = 1981000+1000*j
        law = tuple(Random(seed).sample(range(64), 64))
        registration, cost, _ = operate(row, law, (0, 0), 0, bit.register, digest)
        training.update(cost)
        data, = pop.transport((bit.encode(registration),), np.random.default_rng(seed+1), tape)
        witness = bit.decode(data)
        require(registration == witness, "Registration transfer")
        a, b, _ = row
        z = -b*pow(a, -1, 64) % 64 if a % 2 else None
        mode = witness.mode
        require((z is None) == (mode == "dark"), "Dark classification")
        detail = dict(id=j, seed=seed, cap=cap, origin=z, mode=mode, training=cost)
        if z is not None:
            bound = obstruction(z)
            detail["guaranteed"] = bound["radius"]
            expected = "zero" if z == 0 else "half" if z == 32 else "bounded" if z % 2 == 0 else "uncertified"
            require(mode == expected, "Unexpected eligibility")
        if mode not in ("dark", "uncertified"):
            group = "bounded" if mode == "bounded" else "unrestricted"
            pools[group].append((row, law, witness))
            inputs, changes = Random(seed+10), Random(seed+11)
            suite = Counter()
            for c in range(64):
                pair = tuple(inputs.randrange(64) for _ in range(2))
                post = (swaps.change((law,), 8, changes)[0] if group == "bounded"
                        else tuple(changes.sample(range(64), 64)))
                # For the half origin, the raw observation tests equality to 32.
                policy = bit.direct if mode == "half" else lambda ask: bit.report(witness, ask)
                reply, cost, _ = operate(row, post, pair, c, policy, digest)
                suite.update(cost)
                suite.update(cases=1, exact=int(reply == int(c == (32 if mode == "half" else 0))))
            detail["tested"] = suite
            probes.update(suite)
        catalog.append(detail)
    study = dict(records=catalog, setup=training, scores=probes, tape=pop.receipt(tape),
                 counts=Counter(entry["mode"] for entry in catalog),
                 geometry=[obstruction(z) for z in range(64)])
    return pools, study


def again(device, start):
    """Reproduce the sealed order independently of the scoring code."""
    h = device.period//2
    if start == 1881000:
        operands = Random(device.seed+10)
        rewiring = Random(device.seed+11)
        offsets = Random(device.seed+12)
        for _ in range(4):
            pair = tuple(operands.randrange(device.period) for _ in range(2))
            laws = swaps.change(device.laws, 8, rewiring)
            for c in (0, 32, h, offsets.randrange(device.period)):
                yield "fresh", pair, laws, c
        return
    if start == 1681000:
        worlds = (counterpart.worlds(device, range(device.model.size))[1],)
    else:
        worlds = (pair for label, pair in boundary.paired_cases(device) if label != "silent")
    for first, second in worlds:
        for pair, laws in (second, first):
            for label, c in (("zero", 0), ("32", 32), ("half", h), ("half_plus_32", h+32), ("one", 1)):
                yield label, pair, laws, c


def stream(baseline, tape, own, before):
    for start in (1681000, 1781000, 1881000):
        for i in range(12):
            device, plan, compiled, cost = lab.train(i, start+1000*i, tape, baseline)
            before.update(cost)
            for label, pair, laws, c in again(device, start):
                trial = lab.Instrument(device, pair, laws, c)
                family = lab.purchase(trial, plan, compiled)
                own.update(trial.cost)
                baseline.update(trial.digest.digest())
                for triple in family:
                    for row in triple:
                        baseline.update(row)
                yield label, device, plan, family, pair, c


def outcome(selected, truth, zero):
    check = identities.verdict(selected, zero)
    honest = truth[2] == zero
    rows = {v[:2] for v in selected}
    return Counter(cases=1, correct_audit=int(check == ("faithful" if honest else "faulty")),
                   correct_inputs=int(rows == {truth[:2]}), unresolved_inputs=int(len(rows) > 1),
                   wrong_inputs=int(truth[:2] not in rows),
                   false_certificate=int(check == "faithful" and not honest),
                   false_accusation=int(check == "faulty" and honest))


def evaluate():
    prior = json.loads((lab.HERE/"identity.json").read_bytes())
    digest, baseline = sha256(), sha256()
    pools, training = screening(digest)
    inputs, perm, bounded = Random(2081000), Random(2081001), Random(2081002)
    totals, details = defaultdict(Counter), defaultdict(Counter)
    own, before, tape = Counter(), Counter(), pop.tape_state()
    sent = 0
    for label, device, plan, family, pair, c in stream(baseline, tape, own, before):
        request = bit.question(family, plan, device.zero)
        alternatives = {name: family for name in ("unrestricted", "bounded", "broken_link")}
        if request is not None:
            x = tuple(inputs.randrange(64) for _ in range(2))
            for key in ("unrestricted", "bounded"):
                pool = pools[key]
                row, law, witness = pool[sent % len(pool)]
                post = (tuple(perm.sample(range(64), 64)) if key == "unrestricted"
                        else swaps.change((law,), 8, bounded)[0])

                def send(name, offset):
                    reply, price, _ = operate(row, post, x, offset,
                                               lambda ask: bit.report(witness, ask), digest)
                    totals[name].update(price)
                    totals[name].update(bits=1)
                    alternatives[name] = bit.refine(family, device.zero, request, reply)
                    digest.update(bytes([reply]))
                    return reply

                answer = send(key, c)
                if key == "unrestricted":
                    require(send("broken_link", c+32) != answer, "Unexpected offset reply")
            sent += 1

        truth = tuple(device.live.measure(x) for x in (*pair, -c))
        for key, selected in alternatives.items():
            result = outcome(selected, truth, device.zero)
            totals[key].update(result)
            if key == "unrestricted":
                details[label].update(result)
                details[label]["bits"] += int(request is not None)

    require(baseline.hexdigest() == prior["results_sha256"], "Solo replay drift")
    require(prior["tape"] == pop.receipt(tape) and prior["setup"] == before, "Changed training")
    require(all(own[k] == prior["total"][k] for k in own), "Changed own costs")
    primary = (training["scores"]["exact"] == training["scores"]["cases"] == 640 and
               all(totals[k]["correct_audit"] == totals[k]["cases"] == 912 and
                   totals[k]["correct_inputs"] == 768 and totals[k]["unresolved_inputs"] == 144 and
                   totals[k]["wrong_inputs"] == 0 and totals[k]["bits"] == 576
                   for k in ("unrestricted", "bounded")) and details["one"]["unresolved_inputs"] == 144)
    files = ("PEERS.md", "peers.py", "witness_bit.py", "identity.json")
    return dict(primary=primary, screening=training, results=totals, groups=details, own=own,
                primary_setup=before, solo_sha256=baseline.hexdigest(), peer_sha256=digest.hexdigest(),
                sources=lab.sources(files), tape=pop.receipt(tape))


if __name__ == "__main__":
    args = bench.options()
    result = evaluate()
    lab.save(result, "transfer.json", args.write)
    print("primary", result["primary"], result["screening"]["counts"])
    for key, stats in result["results"].items():
        print(key, stats)
    print("groups", dict(result["groups"]))
