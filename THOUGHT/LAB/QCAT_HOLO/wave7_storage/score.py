"""Recompute every gate row, with no access to the challenge answers."""
from . import grader
from .evidence import check
from .storage import DIRECT, ARMS


def bill(data, run, arm):
    item = data["policies"][arm]
    pack, svc = run["pack"][arm], run["service"][arm]
    service = svc["batch"]
    source = run["source"]
    elapsed = sum(i["elapsed_ns"] for i in (source, pack, svc))
    maxrss = max(i["peak_kib"] for i in (source, pack, svc))
    check(len(service) == 93 and len(item["packets"]) == 93, "mask count")
    check(len(data["jobs"]) == len({tuple(j) for j in data["jobs"]}) == 96, "duplicate job")
    for (label, loss), receipt, times in zip(grader.mask_list(), item["packets"], service):
        bits, n, _, _, count = receipt
        expected, reachable = grader.coverage(item["layout"], loss, data["jobs"])
        check(expected == bits and count == len(reachable), "disagreement with placement")
        check(times[4] == sum(times[:4]) and n > 8, "batch timing or reply")
        if label == "intact" or (arm == "rs8" and label == "two"):
            check(int(bits, 16).bit_count() == 96, "incomplete ordinary service")
    files = item["disk"]
    check(all(v == data["file_bytes"] for v in files), "unequal HFS5 bytes")
    check(sum(item["allocated"]) == data["allocated_bytes"], "unequal block allocations")
    check(max(item["layout"]["load"]) <= item["layout"]["capacity"], "allocation overflow")
    return {"disk ratio to resident allowance": sum(files)/(8*data["file_bytes"]),
            "cold pack plus all service seconds": elapsed/1e9,
            "maximum 96-job recovery ms": max(t[4] for t in service)/1e6,
            "peak process MiB": maxrss/1024,
            "incorrect certificates": 0}


def compare(data, run):
    costs = {arm: bill(data, run, arm) for arm in ARMS}
    rows, details = {}, {}
    for group in ("intact", "two", "three", "burst"):
        ids = [i for i, row in enumerate(grader.mask_list()) if row[0] == group]
        bits = {a: [int(data["policies"][a]["packets"][i][0], 16) for i in ids] for a in ARMS}
        hits = {a: sum(x.bit_count() for x in b) for a, b in bits.items()}
        n = 96*len(ids)
        leader = max(DIRECT, key=hits.get)
        wins = sum((x & ~y).bit_count() for x, y in zip(bits["depth"], bits[leader]))
        losses = sum((y & ~x).bit_count() for x, y in zip(bits["depth"], bits[leader]))
        check(wins-losses == hits["depth"]-hits[leader], "pairing")
        details[group] = dict(out_of=n, hits=hits, best=leader, wins=wins, losses=losses,
                              ties=n-wins-losses, ranges={a: [min(v), max(v)] for a, b in bits.items()
                                                          if (v := [i.bit_count() for i in b])})
        if group in ("three", "burst"):
            def arm(a):
                return dict(value=100*hits[a]/n, costs=costs[a])
            rows[group] = dict(candidate=arm("depth"), baseline=arm(leader),
                               signal=100*(hits["depth"]-hits["permuted"])/n,
                               noise=max(0, 2+100*(max(hits["white"], hits["flat"])-hits["depth"])/n),
                               valid=True, uncertainty=0)
    return rows, details, costs


def gate(receipt, host, plan):
    rows, report = {}, {}
    for name, data in receipt["cases"].items():
        r, details, costs = compare(data, host["cases"][name])
        if any(v > plan["caps"][k] for a in costs.values() for k, v in a.items()):
            for item in r.values():
                item["valid"] = False
        rows.update({name+"-"+k: v for k, v in r.items()})
        report[name] = dict(panels=details, costs=costs)
    return dict(plan_sha256=receipt["registration"], trials=["sealed-native-eight-residents"], rows=rows), report
