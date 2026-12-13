"""Score the locked prospective choices by buying every rival trajectory separately.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import reduce
from operator import and_
import json

import numpy as np

from branching import (ALL, HOME, columns, digest, encode, journal, library, read, require, seal, source_hashes)
from future_bank import T, blocks
from imagine import TIED, OPEN
from forgetting import balanced, identities, revisit
from CAT_CAS._lib.compass_beliefs import vote
from CAT_CAS._lib.compass_replay import buyer

PIN = "8ab94abc5306325641e28a33a18f0e5db8f957fd825065fbad4fbaca9d22db8e"


def mean(values):
    return sum(values, F()) / len(values)


def prior(ledger, index):
    keep = []
    for x, j, y in ledger[index-5:index]:
        mask = columns(x)[j]
        keep.append(mask if y else ALL ^ mask)
    require(len(keep) == 5, "Missing history")
    return keep


def trial(plan, rows, ledger, totals):
    b, i, d = plan["b"], plan["i"], plan["d"]
    history = prior(ledger, i)
    mask = reduce(and_, history) & ~(1 << b)
    require(mask == plan["rivals"], "Different initial evidence")
    boards = rows[i:i+d]
    frames = [(columns(v["public"]), v["q"]) for v in boards]
    words = [library.translations(v["public"]) for v in boards]
    require(all(len(set(w)) == 96 for w in words), "Indistinct signed translations")
    results, classes = [], defaultdict(list)
    for first in range(16):
        kept, initial = 0, 0
        # The true rule drives the sensor for this path only. The next site
        # is computed from that path's own answer, even after contradiction.
        for rival in identities(mask):
            evidence = list(history)
            streak = plan["t"]-d
            for step, (cols, q) in enumerate(frames):
                j = balanced(reduce(and_, evidence), cols, q) if step else first
                bit = vote(buyer(boards[step]["zero"], words[step][rival])(j))
                require(bit in (0, 1), "Ambiguous reading")
                match = bit == (words[step][b] >> j & 1)
                if not step and match:
                    initial |= 1 << rival
                streak = streak+1 if match else 0
                evidence = evidence[-4:]+[cols[j] if bit else (ALL ^ cols[j])]
                totals["rival_purchases"] += 1
            if streak >= plan["t"]:
                kept |= 1 << rival
            totals["rival_rollouts"] += 1
        classes[initial].append(first)
        forecast = revisit(frames, history, b, first, d, True)
        require(initial.bit_count() == plan["immediate"][first] and
                kept == (mask & reduce(and_, (p[1] for p in forecast))), "Activation mismatch")
        if d == 2 and forecast[0][1].bit_count() == 2 and forecast[0][1] & (1 << b):
            require(kept == 0, "Two-rule split failed")
            totals["two_rule_sites"] += 1
        results.append(kept)
    eligible = [(m, sites) for m, sites in classes.items() if m and len(sites)>1]
    require([(m, sites) for m, sites, _ in plan["ties"]] == eligible, "Incomplete tie data")
    totals["all_classes"] += len(classes)
    totals["eligible_classes"] += len(eligible)
    totals["contexts"] += 1
    totals["supported"] += bool(eligible)
    totals["eligible_sites"] += sum(map(lambda z: len(z[1]), eligible))
    tied = []
    for surviving, sites, choices in plan["ties"]:
        require(set(choices) <= set(sites) and choices[0] == choices[-1], "Not an equivalent question")
        rates = {j: F(results[j].bit_count(), surviving.bit_count()) for j in sites}
        tied.append(dict(zip(TIED, (rates[j] for j in choices), strict=True),
                         random=mean(list(rates.values())), oracle=min(rates.values())))
        totals["variable_classes"] += len(set(rates.values())) > 1
    equal = {p: mean([a[p] for a in tied]) if tied else F(0) for p in (*TIED, "random", "oracle")}
    rates = [F(m.bit_count(), mask.bit_count() or 1) for m in results]
    free = dict(zip(OPEN, (rates[j] for j in plan["open"]), strict=True),
                random=mean(rates), oracle=min(rates))
    return results, dict(tied=equal, free=free, t=plan["t"], d=d, supported=bool(tied))


def pair(raw, draws):
    n = len(raw)
    by_stream = [mean(v) for v in raw]
    wins, losses = sum(x<0 for x in by_stream), sum(x>0 for x in by_stream)
    data = np.array(list(map(float, by_stream)))
    q = np.quantile(data[draws].mean(axis=1), [.025, .975])
    require(draws.shape == (20000, n), "Bootstrap shape")
    return dict(delta=float(mean(by_stream)), interval=q.tolist(), wins=wins, losses=losses, ties=n-wins-losses)


def grade(streams):
    n = len(streams)
    require(all(len(row) == 6 and {(c["t"], c["d"]) for c in row} ==
                {(t, d) for t in T for d in (2, 3)} for row in streams), "Incomplete contexts")
    draws = np.random.default_rng(4300000000).integers(n, size=(20000, n))
    answer = {}
    flat = sum(streams, [])
    strata = {"all": flat, "supported": [c for c in flat if c["supported"]]}
    for f, indexes in (("t", T), ("d", (2, 3))):
        strata.update({f+str(k): [c for c in flat if c[f] == k] for k in indexes})
    for scope, first in (("tied", "cyclic"), ("free", "challenge")):
        metrics = {tag: dict(n=len(cases), **{name: float(mean([c[scope][name] for c in cases]))
                               for name in flat[0][scope]}) for tag, cases in strata.items()}
        tests, passed = {}, {}
        for method in ("fewest", "simulated"):
            for other in [first, "frozen"]+(["fewest"] if method == "simulated" else []):
                values = [[c[scope][method]-c[scope][other] for c in stream] for stream in streams]
                p = pair(values, draws)
                better = sum(mean([c[scope][method]-c[scope][other] for c in strata["t"+str(t)]])<0 for t in T)
                p.update(better_thresholds=better,
                         passed=n>=72 and p["delta"]<0 and p["wins"]>p["losses"] and better>=2)
                tests[method+"_vs_"+other] = p
            passed[method] = all(tests[method+"_vs_"+other]["passed"] for other in (first, "frozen"))
        passed["added_value"] = passed["simulated"] and tests["simulated_vs_fewest"]["passed"]
        answer[scope] = dict(metrics=metrics, tests=tests, passed=passed)
    return answer


def score_probe(write=False):
    lock = read("probe_lock.json")
    require(digest(HOME/"probe_choices.jsonl") == PIN and
            source_hashes(HOME, lock["hashes"]) == lock["hashes"], "Prospective choices changed")
    records = map(json.loads, (HOME/"probe_choices.jsonl").read_bytes().splitlines())
    streams, outcomes, totals = [], [], Counter()
    for (s, rows), entry in zip(blocks(), records, strict=True):
        require(s == entry["s"], "Order mismatch")
        if str(s) in lock["excluded"]:
            continue
        stream = []
        for plan in entry["choices"]:
            result, item = trial(plan, rows, entry["preparation"], totals)
            outcomes.append(dict(s=s, t=plan["t"], d=plan["d"], final=result))
            stream.append(item)
        streams.append(stream)
    require(len(streams) == lock["streams"], "Stream mismatch")
    seal(HOME/"probe_outcomes.jsonl", journal(outcomes), write)
    report = dict(**grade(streams), totals=dict(totals),
                  hashes=source_hashes(HOME, ["probe_lock.json", "probe_outcomes.jsonl", "probe_scores.py"]))
    seal(HOME/"probe_results.json", encode(report), write)
    print("Follow-up", totals)
    for k in ("tied", "free"):
        print(k, report[k]["passed"], report[k]["metrics"]["all"])
    return report
