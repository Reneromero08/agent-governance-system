"""Reconstruct decision histories, intervention windows, censoring and registration gates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_memory.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from statistics import median

from independent import NAMES, SIZE, U, histories, rebuild, selection
from panels import HERE, digest, encode, load, require, seal

AUDIT = HERE / "audit.json"
RESULT = HERE / "results.json"


def check_streams(table, fixed, recorded):
    actions = iter(map(json.loads, (HERE / "actions.jsonl").read_bytes().splitlines()))
    commitment = sha256()
    all_groups, delays = defaultdict(Counter), defaultdict(list)
    streams, hits, identical = [], 0, 0
    indices = dict(learned=0, delayed=1, parent=NAMES.index("r12"), fixed=NAMES.index(f"r{fixed}"))
    for s, hit, left, right, paths in histories("test"):
        hits += hit
        series = rebuild(paths, table, actions, commitment)
        local, lag = defaultdict(Counter), {}
        for h, control in [(0, "rule"), (1, "shuffle")]:
            other = h+2
            one, stable = series[h], series[other]
            for i in range(left+1):
                require(paths[h][i].fingerprint == paths[other][i].fingerprint and
                        one[i][1] == stable[i][1], "Paired prefix mismatch")
            identical += 1
            for i in range(80):
                local["primary"].update(one[i][0])
                local[control].update(stable[i][0])
                if i >= 12:
                    local["mature_"+control].update(stable[i][0])
                if i > 12 and stable[i-1][0]["reset"]:
                    local["after_reset_"+control].update(stable[i][0])
            for segment, (start, stop) in enumerate(((left, right), (right, 80))):
                to_rule = h != segment
                direction = "to_rule" if to_rule else "to_shuffle"
                for offset in range(4):
                    step = str(offset+1)
                    keys = ["first4", direction, "step"+step, direction+"_"+step]
                    if offset:
                        keys += ["two_four", direction+"_two_four"]
                    if segment == 0:
                        keys.append("changed_"+direction)
                        local["continued_"+direction].update(stable[start+offset][0])
                        if offset == 0:
                            keys.append("instant_"+direction)
                            local["unchanged_"+direction].update(stable[start][0])
                    for k in keys:
                        local[k].update(one[start+offset][0])
                for name, idx in indices.items():
                    match = [(w[idx]-32768)*(1 if to_rule else -1) > 0 for c, w in one[start:stop]]
                    n = next((t for t in range(3, len(match)+1) if all(match[t-3:t])), None)
                    key = direction+"_"+name
                    lag.setdefault(key, [None, None])[segment] = n
                    delays[key].append(n)
        for c, _ in series[4]:
            local["coin"].update(c)
        streams.append(dict(s=s, switches=[left+16, right+16], lag=lag,
                            primary=local["primary"], first4=local["first4"]))
        for name, v in local.items():
            all_groups[name].update(v)
    require(next(actions, None) is None, "Trailing actions")
    require(json.loads((HERE / "public.json").read_bytes())["commitment"] == commitment.hexdigest(),
            "Mismatched blind forecasts")
    for left, right in zip(streams, recorded["streams"], strict=True):
        for k, value in left.items():
            require(value == right[k], f"Stream {left['s']} mismatch in {k}")
    require(all_groups.keys() == recorded["totals"].keys(), "Group labels")
    for name, g in all_groups.items():
        require(g == recorded["totals"][name], "Loss mismatch in "+name)
    timing = {}
    for key, vals in delays.items():
        ok = [t for t in vals if t is not None]
        timing[key] = dict(events=len(ok), censored=vals.count(None), median=median(ok) if ok else None)
    require(timing == recorded["delays"], "Incorrect delay summary")
    return all_groups, streams, hits, identical


def endpoints(data, groups, streams, table, fixed):
    for name, g in groups.items():
        n = g["n"]
        row = dict(n=n, reset=g["reset"], rapid=g["rapid"], weight=round(g["weight"]/(U*n), 10),
                   retention=round(g["retained"]/(n*16), 10),
                   brier={k: round(g[k]/(n*SIZE), 10) for k in NAMES})
        require(data["summary"][name] == row, "Summary mismatch")
    for region in ("primary", "first4"):
        total = groups[region]
        for k in NAMES[1:]:
            d = [v[region]["learned"]-v[region][k] for v in streams]
            wins = len([x for x in d if x < 0])
            require(data["paired"][region][k] == dict(wins=wins, ties=d.count(0),
                    losses=len(d)-wins-d.count(0), delta=round(sum(d)/(total["n"]*SIZE), 10)),
                    "Paired score mismatch")
    for key in ("primary", "first4", "mature_rule", "mature_shuffle", "coin"):
        require(data["hindsight"][key] == min((groups[key][f"r{i}"], i) for i in range(17))[1],
                "Hindsight comparator")
    def passes(k):
        a, b = groups["first4"], groups["primary"]
        return (a["learned"] < a[k] and b["learned"] <= b[k] and
                sum(v["first4"]["learned"] < v["first4"][k] for v in streams) >= 20)
    gates = dict(recovery=passes("r12"), timing=passes(f"r{fixed}") and min(table) < max(table)
                 and groups["first4"]["delayed"] > groups["first4"]["learned"],
                 stability=all(500*(v["learned"]-v["r12"]) <= SIZE*v["n"]
                               for v in (groups["mature_rule"], groups["mature_shuffle"])))
    require(data["gates"] == gates and data["passed"] == all(gates.values()), "Gate mismatch")
    return gates


def audit(write=False):
    for split in ("train", "test"):
        load(split)
    data = json.loads(RESULT.read_bytes())
    trained, table, fixed = selection()
    groups, streams, tested, identical = check_streams(table, fixed, data)
    gates = endpoints(data, groups, streams, table, fixed)
    n = sum(groups[k]["n"] for k in ("primary", "coin", "rule", "shuffle"))
    names = ["audit_memory.py", "independent.py", "../online_map/inspect_online.py",
             "../partial_trust/inspect_trust.py", "../prior_revision/crosscheck.py"]
    out = dict(trained=trained, tested=tested, prefixes=identical, faces=n,
               forecasts=n*len(NAMES), score_rows=len(groups)*len(NAMES), gates=gates,
               data=digest(RESULT), code={f: digest(HERE / f) for f in names})
    seal(AUDIT, encode(out), write)
    print("Checked", out["forecasts"], "forecasts", identical, "matched switches", gates, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
