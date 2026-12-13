"""Check all private decisions by a second spectrum and an exhaustive feasibility oracle.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from functools import lru_cache
from hashlib import sha256
from random import Random
import numpy as np

from inquiry_base import (FIRST, HOME, SOURCE, certificate, check, checked, cli,
                          hashes, ident, open_record, save)
from inquiry_core import origin, reopen, unpack
from inquiry_trial import ARMS, CONTROLS, install
from panels_inquiry import cases
from meter_inquiry import committed
from assessment import difference, retention

# Independent spectrum by direct row signs and independent frame projections.
SIGNS = np.array([[1-2*((x & m).bit_count() % 2) for x in range(256)]
                  for m in range(256)], dtype=np.int32)


@lru_cache(1024)
def inspect(deck):
    bits = np.array([int(v) for v in f"{deck:0256b}"[::-1]], dtype=np.int32)
    check(bits.size == 256 and bits.sum() == 128, "Invalid finite measure")
    marginals = [bits.reshape(4, 4, 4, 4).sum(axis=k) for k in range(4)]
    invisible = all((x == 2).all() for x in marginals)
    return SIGNS @ bits, invisible


def dictionary(world, familiar):
    addresses = []
    for k, col in enumerate(world.decks):
        response = [inspect(deck) for deck in col]
        check(all(flag != familiar for _,flag in response), "Old projection changed")
        matrix = np.stack([r for r,_ in response])
        for m in np.flatnonzero(matrix.max(0) != matrix.min(0)):
            addresses.append((k, int(m), world.prices[k], matrix[:,m].tolist()))
    return addresses


def feasible(roles, options, live, credit):
    # Try every affordable split of an actual conflict, with no learned preferences.
    conflict = any(roles[i][0] == roles[j][0] and roles[i][1] != roles[j][1]
                   for idx,i in enumerate(live) for j in live[:idx])
    if not conflict:
        return True
    for _, _, price, values in options:
        if price > credit:
            continue
        levels = set(values[i] for i in live)
        if len(levels)>1 and all(feasible(roles, options, [k for k in live if values[k]==v],
                                        credit-price) for v in levels):
            return True
    return False


def replay(world, available, plan, report, seed, hidden):
    if not plan["success"]:
        check(report is None, "Unresolved release")
        return 17
    tracks, costs, taps, total = [], [], 0, 0
    for state, (group, correct) in enumerate(world.roles):
        rand = Random(f"{seed}/{state}")
        steps, price = [], 0
        node = plan["tree"]
        while node[0] == "query":
            ix = node[1]
            check(0 <= ix < len(available), "Invalid address")
            j, m, charge, values = available[ix]
            check(not hidden or any(not (m & (3 << (k*2))) for k in range(4)), "Old access violated")
            price += charge
            check(price <= world.budget, "Overdraft")
            stamp = sha256(rand.getrandbits(128).to_bytes(16, "big")).hexdigest()
            value = values[state]
            steps.append([j, m, value, stamp])
            taps += 512*m.bit_count()
            total += 1
            node = dict(node[2])[value]
        check(node[0]=="output" and dict(node[1])[group] == correct, "Incorrect private action")
        tracks.append([steps, [[k,k ^ correct] for k in rand.sample(range(4), 4)]])
        costs.append(price)
    check(report == dict(receipt=ident(tracks), states=len(tracks), followups=4*len(tracks),
                         queries=total, maximum=max(costs), cost=sum(costs), rows=128*total,
                         tap_gates=taps), "Mismatched cold check")
    return max(costs)


def verify(world, item, reports, pin, kind):
    check(ident(vars(world)) == item["world"] and set(item["results"]) == set(reports) == set(ARMS),
          "Different question set")
    addresses = dictionary(world, kind=="familiar")
    possible = feasible(world.roles, addresses, list(range(len(world.roles))), world.budget)
    check(possible == (kind != "impossible"), "Wrong structural control")
    levels = {}
    for arm in ARMS:
        log = item["results"][arm]
        level = replay(world, addresses, log, reports[arm], pin+item["world"], arm=="old_access")
        if arm=="exact" or kind!="regular" and arm=="current":
            check((level <= world.budget) == possible, "Incorrect refusal")
        if kind == "silent":
            check(level == 0, "Unnecessary query")
        if kind == "impossible" or kind=="regular" and arm=="old_access":
            check(level == 17, "Claimed impossible separation")
        levels[arm] = level
    return levels


def bill(logs, reports, arm):
    plans = [x["results"][arm] for x in logs]
    buys = [x[arm] for x in reports if x[arm] is not None]
    out = {label:sum(row[label] for row in buys)
           for label in ("states", "queries", "cost", "rows", "tap_gates", "followups")}
    out["work"] = list(map(sum, zip(*(p["work"] for p in plans))))
    return out


def old_results(core):
    # Reconstruct prior policies from the final native parameters and
    # check their actual deployed paths. No earlier transfer labels enter training.
    import assessment as past
    from compete import run_trial
    from native_updates import extract, legacy
    original, old_rules, parent, old = origin(core["source"].encode())
    weights = core["weights"]
    rules = extract(parent["weights"], weights, original["journal"])
    check(all((i == j).all() for i,j in zip(old_rules, rules, strict=True)), "Lost an edit rule")
    old_scores = past.checked("scores.json", "fd1bd4aec5dfd0768cf890d70787c4a20fcc20649f7db40da7b86b2ed4a48805")
    summary = retention(dict(original, weights=weights))
    check(summary == old_scores["prior"], "Regression on previous readers")
    signed = past.checked("blind.json", old_scores["hashes"]["blind.json"])
    template, _ = legacy(weights)
    _, margin = legacy(parent["weights"])
    count = 0
    for rd, row in enumerate(signed["runs"], 1):
        raw = (past.ROOT/f"probes{rd}.holo").read_bytes()
        solved = open_record(raw, row["pin"], past.FOUND)["attempts"]["current"]
        for frame, log in zip(past.stream(rd, 20000, 128, template), solved, strict=True):
            check(run_trial("current", frame, rules[rd], margin)==log, "Older discovery changed")
            count += 1
    check(count == 384, "Missing earlier attempts")
    return dict(summary, previous_edits=count)


def run(write, chain, pin, cold_pin):
    lineage = checked("lineage.json", chain)
    locked = checked("blind.json", pin)
    cold = checked("cold.json", cold_pin)
    final, codes = reopen((HOME/"reader3.holo").read_bytes(), lineage["rounds"][-1]["pin"])
    previous, rounds = FIRST, []
    seen = set()
    for rd in range(1,4):
        row = lineage["rounds"][rd-1]
        event = final["events"][rd-1]
        old, history = reopen((HOME/f"reader{rd}.holo").read_bytes(), row["pin"])
        check(row["parent"] == previous == event["parent"] and history == codes[:rd+1] and
              old["events"] == final["events"][:rd], "Discontinuous inheritance")
        previous = row["pin"]
        entry = locked["rounds"][rd-1]
        reports = cold["rounds"][rd-1]
        check(entry["parent"] == previous and entry["pin"] == reports["pin"], "Disconnected test")
        plans = committed(entry)
        check(ident(plans) == ident(install(rd, final, codes)), "Final reader failed prior task")
        levels, controls = [], {}
        for world, item, answers in zip(cases(rd, 20000, 128), plans["tests"], reports["tests"], strict=True):
            seen.add(item["world"])
            levels.append(verify(world, item, answers, pin, "regular"))
        for kind, offset in CONTROLS:
            controls[kind] = [verify(w, t, r, pin, kind) for w,t,r in zip(cases(rd, offset, 16, kind),
                              plans["controls"][kind], reports["controls"][kind], strict=True)]
        times = {arm:[row[arm] for row in levels] for arm in ARMS}
        stats = {arm:dict(solved=sum(t<=2 for t in times[arm]), prices=times[arm],
                          costs=bill(plans["tests"], reports["tests"], arm)) for arm in ARMS}
        gains = {arm:difference(times["current"], times[arm], rd) for arm in ARMS[1:]}
        main = gains["previous"]
        passed = (event["kept"] and row["changes"]>0 and main["mean"]>=.10 and main["interval"][0]>0)
        print(rd, unpack(codes[rd]), {k:v["solved"] for k,v in stats.items()}, main, passed, flush=True)
        rounds.append(dict(arms=stats, comparisons=gains, passed=passed, controls=controls))
    check(len(seen)==384, "Repeated case")
    result = dict(hashes=hashes("lineage.json","blind.json","cold.json",
                               "../learning_edits/scores.json","../learning_edits/blind.json"),
                  rounds=rounds, proof=certificate(), retained=old_results(final),
                  admitted=all(q["passed"] for q in rounds))
    print("Audit", result["admitted"], save("scores.json", result, write), flush=True)


if __name__ == "__main__":
    run(*cli(3))
