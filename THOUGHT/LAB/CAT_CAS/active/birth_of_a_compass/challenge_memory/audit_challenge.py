"""Reconstruct the histories using signed margins and set intersections, then check the registered decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_challenge.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from statistics import mean

import numpy as np

from acquire import HERE, RAW, digest, encode, require, seal
from reconstruct import ALL, D, START, check_panel, old_schedule, recover, revise
from CAT_CAS._lib.compass_replay import source_hashes

RESULT, AUDIT = HERE / "results.json", HERE / "audit.json"
ARMS = ("return", "novel", "third", "shuffle")
METHODS = ("uniform", "challenge", "split", "late")


def lines(name):
    return iter(map(json.loads, (HERE / name).read_bytes().splitlines()))


def verify_query(action, cols, q, mode, evidence):
    _, h, run = action[:3]
    if run < 0:
        want = [-1, q, q, q]
    else:
        left = ALL.intersection(*evidence[-5:])
        yes = [len(left & c) for c in cols]
        n = len(left)
        agreement = [size if h in c else n-size for c, size in zip(cols, yes, strict=True)]
        test = min(range(16), key=lambda j: (agreement[j], (j-q) % 16))
        split = min(range(16), key=lambda j: (abs(n-2*yes[j]), (j-q) % 16))
        site = [q, test, split, test if run > 4 else q][mode]
        want = [n, test, split, site]
    require(action[8:] == want, "Different site selection")


def rebuild(s, data, raw, paid, actions):
    a, b, _, _ = old_schedule(s)
    cuts = np.random.default_rng(2900000000+s).integers(22, 29, size=2).cumsum()
    gap, fork = (16+cuts).tolist()
    other, = {0, 1, 2}-{a//32, b//32}
    third = 32*other+b%32
    require([data[k] for k in ("s", "a", "b", "third", "gap", "fork")] ==
            [s, a, b, third, gap, fork], "Different fork")
    history, log, warm = [], [], START
    evidence = [[] for _ in range(16)]
    for i in range(96):
        row = next(raw)
        words, cols = check_panel(row, s, i, a, b)
        x, q, pairs = next(paid)
        require(x == row["public"] and q == row["q"] and len(pairs) == 16, "Different public panel")
        if i >= fork:
            targets = [words[b], words[b ^ 2], words[third], row["truth"][1]]
        else:
            targets = [row["truth"][int(i >= gap)]]*4
        if i >= 16:
            choices = next(actions)
            require(len(choices) == 16 and (i > fork or choices[:4]*4 == choices), "Bad prefix")
            log.append(choices)
        for k, (j, y) in enumerate(pairs):
            require(y == targets[k//4] >> j & 1, "Different sign")
            if i < 16:
                require(j == q, "Adaptive warmup")
            else:
                entry = choices[k]
                verify_query(entry, cols, q, k % 4, evidence[k])
                require(j == entry[-1], "Unexpected purchase")
                if entry[2] >= 0:
                    evidence[k].append(cols[j] if y else ALL-cols[j])
        if i < 16:
            warm = revise(warm, cols[q], pairs[0][1])
        history.append((x, words, cols, targets, q, pairs))

    # Rebuild live and dormant forecasts independently for each different query history.
    traces = []
    for k in range(16):
        panels = [(x, w, c, [t[k//4]], p[k][0], [p[k][1]]) for x, w, c, t, _, p in history]
        traces.append(recover(warm, panels, 0, fork, [[r[k][:8]] for r in log]))
    return history, log, traces


def check_events(data, panels, log, traces):
    b, gap, fork = (data[k] for k in ("b", "gap", "fork"))
    storage = next((i+15 for i, row in enumerate(log) if row[0][1] >= 0), None)
    standby = next((i+15 for i, row in enumerate(log) if row[0][2] >= 0), None)
    require((data["stored"], data["slept"]) == (storage, standby), "Standby timing")
    expected = None
    for k, p in enumerate(METHODS):
        events = traces[k][fork-16:]
        _, h, run = events[0][0][:3]
        first = next((t for t, e in enumerate(events) if e[0][2] > 4), None)
        prompt = h == b and run < 5 and first in range(1, 6)
        event = dict(carried=run, recorded=h, first=first, prompt=prompt, strict=False)
        if first is not None:
            i = first+fork
            state, _, loss, left = events[first]
            x, words, cols, _, q, _ = panels[i]
            event["candidates"] = len(left)
            event["strict"] = (prompt and storage is not None and 16 <= storage < gap
                               and standby is not None and gap <= standby < fork
                               and x not in [r[0] for r in panels[:i]] and len(left) > 1
                               and state[4] != b and loss["recall"] == 0)
            if k == 0 and event["strict"]:
                sites = [j for j, c in enumerate(cols) if (left & c if b in c else left-c) == {b}]
                proposed = log[i-16][0][9]
                expected = dict(left=sorted(left), sites=sites, chosen=proposed, q=q,
                                possible=bool(sites), uniform=q in sites, challenge=proposed in sites)
        require(event == data["returns"][p], "Return timing or ambiguity")
    require(data["separation"] == expected, "Separating query")
    for arm, name in enumerate(ARMS[1:], 1):
        for label, threshold in (("standby", 0), ("risk", 4)):
            counts = Counter()
            for i in range(fork, 96):
                _, words, _, targets, q, _ = panels[i]
                entry = log[i-16][arm*4]
                if entry[2] >= threshold:
                    mask = targets[arm] ^ words[entry[1]]
                    u, c = mask >> q & 1, mask >> entry[9] & 1
                    counts.update(dict(n=1, uniform=u, challenge=c, only_uniform=int(u > c),
                                       only_challenge=int(c > u)))
            require(dict(counts) == data["matched"][name][label], "Matched counterfactuals")


def check_losses(data, panels, traces, commitment):
    fork, gap = data["fork"], data["gap"]
    totals = {name: {p: Counter() for p in METHODS} for name in data["scores"]}
    for i in range(16, 96):
        _, _, _, targets, q, pairs = panels[i]
        for k, trace in enumerate(traces):
            state, packet, _, _ = trace[i-16]
            a, b = packet.splitlines(keepends=True)[:2]
            commitment.update(a+b)
            arm, policy = divmod(k, 4)
            if i < gap or (i < fork and arm):
                continue
            target = targets[arm]
            lost = {site for site, _ in pairs[4*arm:4*arm+4]}
            def costs(raw):
                return [(D-t)**2 if target & 2**j else t*t for j, t in enumerate(json.loads(raw))]
            loss = costs(a)
            fields = dict(n=1, uses=int(state[2] > 4), changed=int(pairs[k][0] != q),
                          loss=sum(loss), parent=sum(costs(b)), common=16-len(lost),
                          held=sum(v for j, v in enumerate(loss) if j not in lost))
            key = ARMS[arm]
            for name in (["gap"] if i < fork else [key, ("early_" if i-fork < 10 else "late_")+key]):
                totals[name][METHODS[policy]].update(fields)
    require(totals == data["scores"], "Stream score mismatch")


def aggregates(data):
    streams = data["streams"]
    groups = data["summary"]
    for name, group in groups.items():
        records = [s["scores"][name] for s in streams]
        for p in METHODS:
            items = [r[p] for r in records]
            numbers = {key: sum(r[key] for r in items) for key in items[0]}
            n, count = numbers["n"], numbers["uses"]
            total = n*16*D**2
            require(group[p] == dict(n=n, uses=count, affected=sum(r["uses"] != 0 for r in items),
                    fraction=count/n, changed=numbers["changed"], common_sites=numbers["common"],
                    brier=numbers["loss"]/total, parent=numbers["parent"]/total,
                    held=numbers["held"]/(numbers["common"]*D**2)), "Aggregate loss")
        for key in ("loss", "held", "uses"):
            u, c = ([r[p][key] for r in records] for p in METHODS[:2])
            counts = Counter("equal" if x == y else "fewer" if x > y else "more"
                             for x, y in zip(u, c, strict=True))
            require(counts == Counter(group["paired"][key]), "Stream comparison")
    for p in METHODS:
        events = [s["returns"][p] for s in streams]
        delay = [e["first"] for e in events if e["first"] is not None]
        require(data["returns"][p] == dict(prompt=sum(e["prompt"] for e in events),
                strict=sum(e["strict"] for e in events), ever=len(delay),
                mean_delay=mean(delay) if delay else None,
                carried=Counter(str(e["carried"]) for e in events),
                delay=Counter(str(e["first"]) for e in events)), "Aggregate return")
    for arm in ARMS[1:]:
        for window in ("standby", "risk"):
            values = [Counter(s["matched"][arm][window]) for s in streams]
            require(sum(values, Counter()) == Counter(data["matched"][arm][window]), "Matched totals")
    cases = [r["separation"] for r in streams if r["separation"]]
    require(data["separation"] == dict(eligible=len(cases), **{
            k: sum(bool(r[k]) for r in cases) for k in ("possible", "uniform", "challenge")}),
            "Strict totals")

    def diff(name, field):
        return groups[name]["challenge"][field]-groups[name]["uniform"][field]

    def better(name):
        pair = groups[name]["paired"]["uses"]
        return (groups[name]["uniform"]["uses"] > 0 and diff(name, "affected") < 0
                and 2*diff(name, "uses") <= -groups[name]["uniform"]["uses"]
                and pair["more"] < pair["fewer"])

    outcome = dict(prevent=better("novel") and better("third"),
                   preserve=(diff("early_return", "brier") <= 1/50 and
                       data["returns"]["challenge"]["prompt"]+3 >= data["returns"]["uniform"]["prompt"]),
                   costs=max(diff("shuffle", "fraction"), *(diff(a, "brier") for a in ARMS[1:])) <= 1/50)
    require(outcome == data["criteria"] and all(outcome.values()) == data["combined"], "Decision")
    return outcome


def audit(write=False):
    data = json.loads(RESULT.read_bytes())
    require(data["scale"] == D**2 and data["policies"] == list(METHODS)
            and data["worlds"] == list(ARMS), "Different ordering or scale")
    raw, paid, actions = map(lines, ("records.jsonl", "observations.jsonl", "actions.jsonl"))
    key = sha256()
    for s, record in zip(range(1500, 1564), data["streams"], strict=True):
        panels, log, traces = rebuild(s, record, raw, paid, actions)
        check_events(record, panels, log, traces)
        check_losses(record, panels, traces, key)
    require(all(next(r, None) is None for r in (raw, paid, actions)), "Trailing journal")
    require(key.hexdigest() == json.loads((HERE / "blind.json").read_bytes())["commitment"],
            "Forecast digest")
    inputs = source_hashes(HERE, ("results.json", "audit_challenge.py", "../rule_recall/reconstruct.py",
                         "../adaptive_memory/independent.py", "../online_map/inspect_online.py",
                         "../partial_trust/inspect_trust.py"))
    result = dict(hashes=inputs, commitment=key.hexdigest(), criteria=aggregates(data),
                  query_decisions=64*80*16, probability_vectors=2*64*80*16, streams=64,
                  groups=len(data["summary"])*4)
    seal(AUDIT, encode(result), write)
    print("Independent replay", result["commitment"], result["criteria"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
