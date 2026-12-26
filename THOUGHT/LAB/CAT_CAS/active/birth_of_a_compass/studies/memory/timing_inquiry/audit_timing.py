"""Verify training selection, redacted commitment, losses and criteria by a second calculation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_timing.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from statistics import median

from independent_timing import HOME, ARMS, NAMES, D, check_stream, lines, require
from acquire import encode, seal, source_hashes

RESULT, AUDIT = HOME / "results.json", HOME / "audit.json"


def verify_selection():
    training = json.loads((HOME / "training.json").read_bytes())
    row = training["totals"]
    require(len(row) == 7 and training["scale"] == D**2 and
            all(r["n"] == 20480 and r["weighted"] == r["plain"]+r["misses"]*D**2 for r in row),
            "Unexpected training price")
    for key, name, expected in (("weighted", "threshold", 3), ("plain", "unweighted", 2)):
        winners = [t for t in range(7) if all(x[key] >= row[t][key] for x in row)]
        require(training[name] == winners[-1] == expected, "Training optimum")
    require(training["coin"] == [row[4]["challenge"], row[4]["standby"]] == [2299, 12440],
            "Control rate")


def check_totals(data):
    streams = data["streams"]
    summary, pairs = data["summary"], data["paired"]
    for g in ("gap", "early_return", *ARMS):
        amounts = [r["scores"][g] for r in streams]
        for p in NAMES:
            rows = [r[p] for r in amounts]
            totals = {k: sum(row[k] for row in rows) for k in rows[0]}
            n = totals["n"]
            full = 16*D**2*n
            require(summary[g][p] == dict(**totals, affected=sum(bool(r["uses"]) for r in rows),
                    fraction=totals["uses"]/n, brier=totals["loss"]/full,
                    held_brier=totals["held"]/(D*D*totals["common"]), parent_brier=totals["live"]/full),
                    "Pooled scores")
        for p in ("switch", "fitted"):
            for q in NAMES:
                for k in ("uses", "loss", "held"):
                    counts = Counter()
                    for r in amounts:
                        x, y = r[p][k], r[q][k]
                        counts["wins" if x < y else "losses" if x > y else "ties"] += 1
                    require(counts == Counter(pairs[g][p][q][k]), "Paired summary")

    def delay(values):
        ts = [x for x in values if x is not None]
        return dict(observed=len(ts), censored=values.count(None), median=median(ts) if ts else None)

    for p in NAMES:
        events = [r["events"][p] for r in streams]
        first = [r["first"] for r in events]
        require(data["events"][p] == dict(prompt=sum(r["prompt"] for r in events),
            active_at_fork=first.count(0), recall=delay(first),
            first80={w: delay([r["first80"][w] for r in events]) for w in ("novel", "third")}),
            "Recall or live acquisition")
    for w in ARMS:
        require(sum((Counter(r["matched"][w]) for r in streams), Counter()) ==
                Counter(data["matched"][w]), "Matched sites")

    for p in ("switch", "fitted"):
        protect, learn = {}, {}
        for w in ("novel", "third"):
            row = summary[w]
            x, split, test = row[p], row["split"], row["challenge"]
            improvement = split["uses"]-test["uses"]
            count = pairs[w][p]["split"]["uses"]
            better = pairs[w][p]["challenge"]["loss"]
            protect[w] = (improvement > 0 and split["uses"]-x["uses"] >= improvement/2
                          and count["wins"] > count["losses"] and x["affected"] < split["affected"])
            learn[w] = (x["brier"] < test["brier"] and x["brier"]-split["brier"] <= .005
                        and better["wins"] > better["losses"] and x["at80"] > test["at80"])
        changes = [summary[g][p][k]-summary[g]["uniform"][k] for g, k in (
            ("early_return", "brier"), ("shuffle", "brier"), ("shuffle", "fraction"))]
        keep = (max(changes) <= .020 and
                data["events"]["uniform"]["prompt"]-data["events"][p]["prompt"] <= 3)
        flag = all([keep, *protect.values(), *learn.values()])
        require(data["criteria"][p] == dict(protect=protect, learn=learn, preserve=keep, combined=flag),
                "Incorrect inference")


def audit(write=False):
    verify_selection()
    data = json.loads(RESULT.read_bytes())
    require(data["policies"] == list(NAMES) and data["fitted"] == "fitted" and data["scale"] == D**2,
            "Policy order")
    raw, paid, actions = map(lines, ("records.jsonl", "observations.jsonl", "actions.jsonl"))
    key = sha256()
    for s, entry in zip(range(1700, 1764), data["streams"], strict=True):
        check_stream(s, entry, raw, paid, actions, key)
    require(all(next(r, None) is None for r in (raw, paid, actions)), "Extra entries")
    require(key.hexdigest() == json.loads((HOME / "blind.json").read_bytes())["commitment"],
            "Different forecast commitment")
    check_totals(data)
    hashes = source_hashes(HOME, ("results.json", "independent_timing.py", "audit_timing.py",
        "../rule_recall/reconstruct.py", "../adaptive_memory/independent.py",
        "../online_map/inspect_online.py", "../partial_trust/inspect_trust.py"))
    n = len(data["streams"])*80*len(NAMES)*4
    verdict = dict(hashes=hashes, commitment=key.hexdigest(), queries=n, vectors=2*n,
                   groups=len(NAMES)*len(data["summary"]), criteria=data["criteria"])
    seal(AUDIT, encode(verdict), write)
    print("Independent reconstruction", n, "purchases", key.hexdigest(), flush=True)
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
