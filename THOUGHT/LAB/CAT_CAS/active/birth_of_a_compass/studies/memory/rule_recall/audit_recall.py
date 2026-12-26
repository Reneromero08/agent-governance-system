"""Verify the four histories, forecast commitment, recall events, controls and all registered criteria.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_recall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 recognizing a returning geometry after loss of trust
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from statistics import median

from acquisition import HERE, RAW, PAID, digest, encode, require, seal
from reconstruct import ARMS, NAMES, L, history, recover

AUDIT = HERE / "audit.json"
RESULT = HERE / "results.json"
ARCHIVE = ("recall", "swapped", "three", "seven", "always")


def one(s, rows, observed, actions, hash_log, totals):
    a, b, gap, fork, warm, panels = history(s, rows, observed)
    journal = [next(actions) for _ in range(80)]
    logs = [recover(warm, panels, k, fork, journal) for k in range(4)]
    for pos, entries in enumerate(zip(*logs, strict=True)):
        if pos+16 <= fork:
            require(all(row[1] == entries[0][1] for row in entries), "Different prefix")
        require(entries[0][1] == entries[3][1], "Alias forecast differs")
        for entry in entries:
            hash_log.update(entry[1])
    start = fork-16
    common, future = logs[0][:start+1], logs[0][start:]
    stored = next((k+15 for k, entry in enumerate(common) if entry[0][1] >= 0), None)
    slept = next((k+15 for k, entry in enumerate(common) if entry[0][2] >= 0), None)
    ref, h, old, _, _, mass, weak, w = future[0][0]
    first = next((k for k, entry in enumerate(future) if entry[0][2] >= 5), None)
    unique = next((k for k, entry in enumerate(future) if len(entry[3]) == 1), None)
    posterior = next((k for k, entry in enumerate(future) if entry[0][4] == b), None)
    event = None
    if first is not None:
        meta, _, values, possible = future[first]
        x = panels[fork+first][0]
        require(b in possible, "Lost true rule")
        event = dict(left=sorted(possible), mass=meta[5], before80=meta[4] != b,
                     unseen=all(row[0] != x for row in panels[:fork+first]), exact=values["recall"] == 0)
    encoded = h == b and stored is not None and stored in range(16, gap)
    asleep = encoded and slept is not None and slept in range(gap, fork)
    inactive = asleep and old in range(5)
    used = inactive and first in range(1, 6)
    ambiguous = used and len(event["left"]) >= 2
    low = ambiguous and event["before80"]
    correct = low and event["exact"]
    ok = correct and event["unseen"]
    dormant = inactive and bool(weak) and w <= 32768
    windows = {"gap": logs[0][gap-16:start]}
    for group, log in zip(ARMS, logs, strict=True):
        windows[group] = log[start:]
        windows["early_"+group] = log[start:start+10]
        windows["late_"+group] = log[start+10:]
        for t, entry in enumerate(log[start:start+24]):
            totals[f"{group}_{t}"].update(entry[2])
    table = {}
    for key, events in windows.items():
        counts = Counter()
        for item in events:
            counts.update(item[2])
        table[key] = dict(counts)
        totals[key].update(counts)
    return dict(s=s, a=a, b=b, gap=gap, fork=fork, reference=ref == a, recorded=h, stored=stored,
                slept=slept, carried=old, at_fork_mass=mass, at_fork_weight=w, first=first,
                unique=unique, posterior=posterior, event=event, encoded=encoded, asleep=asleep,
                inactive=inactive, used_early=used, ambiguous=ambiguous, below80=low, exact=correct,
                new_view=ok, strict=ok, no_carry=ok and old == 0, low_at_fork=dormant,
                strict_low=ok and dormant, scores=table)


def checks(data, streams, totals):
    require(data["streams"] == streams and data["totals"] == totals and data["scale"] == L,
            "Stream or loss mismatch")
    flags = ("reference", "encoded", "asleep", "inactive", "used_early", "ambiguous",
             "below80", "exact", "new_view", "strict", "no_carry", "low_at_fork", "strict_low")
    counts = {k: sum(s[k] for s in streams) for k in flags}
    require(dict(counts, paired=len(streams)) == data["counts"], "Counts")
    for k in ("first", "unique", "posterior"):
        values = [s[k] for s in streams if s[k] is not None]
        expected = dict(count=len(values), censored=len(streams)-len(values),
                        median=median(values) if values else None)
        require(expected == data["delays"][k], "Delay summary")
    for g in (*ARMS, "gap"):
        expected = {k: sum(bool(s["scores"][g]["uses_"+k]) for s in streams) for k in ARCHIVE}
        require(data["ever"][g] == expected, "Episode counts")
    summaries = {}
    for g, c in totals.items():
        n = c["n"]
        keys = NAMES if g == "gap" else (*NAMES, "fresh")
        summaries[g] = dict(n=n, uses={k: c["uses_"+k] for k in ARCHIVE},
                            brier={k: round(c[k]/(16*n*L**2), 10) for k in keys},
                            unpaid={k: round(c["unpaid_"+k]/(15*n*L**2), 10) for k in keys})
    require(summaries == data["summary"], "Scores")
    for g in (*ARMS, "early_return", "late_return"):
        for k in (*NAMES[1:], "fresh"):
            v = [s["scores"][g] for s in streams]
            changes = [r["recall"]-r[k] for r in v]
            require(data["paired"][g][k] == dict(wins=sum(d < 0 for d in changes),
                losses=sum(d > 0 for d in changes), ties=changes.count(0),
                difference=round(sum(changes)/(16*totals[g]["n"]*L**2), 10)), "Pairwise loss")
    rows = [s["scores"]["early_return"] for s in streams]
    benefit = all(sum(t["recall"] < t[k] for t in rows) >= 44 and sum(t["recall"]-t[k] for t in rows) < 0
                  for k in ("parent", "swapped"))
    specificity = all(c["uses_recall"]/c["n"] <= .075 and
                      (c["recall"]-c["parent"])/(16*c["n"]*L**2) <= .02
                      for c in (totals["shuffle"], totals["novel"]))
    rules = dict(early_recall=counts["strict"] >= 40, benefit=benefit, specificity=specificity)
    require(data["gates"] == rules and data["passed"] == all(rules.values()), "Registered tests")
    return rules


def audit(write=False):
    data = json.loads(RESULT.read_bytes())
    totals, commitment = defaultdict(Counter), sha256()
    sources = [RAW, PAID, HERE / "actions.jsonl"]
    iters = [iter(map(json.loads, f.read_bytes().splitlines())) for f in sources]
    streams = [one(s, *iters, commitment, totals) for s in range(1300, 1364)]
    require(all(next(it, None) is None for it in iters), "Extra records")
    meta = json.loads((HERE / "blind.json").read_bytes())
    require(meta["commitment"] == commitment.hexdigest() and meta["methods"] == list(NAMES),
            "Forecast commitment")
    gates = checks(data, streams, totals)
    files = ["reconstruct.py", "audit_recall.py", "../adaptive_memory/independent.py",
             "../online_map/inspect_online.py", "../partial_trust/inspect_trust.py",
             "../prior_revision/crosscheck.py"]
    result = dict(gates=gates, streams=len(streams), groups=len(totals), alias_faces=totals["alias"]["n"],
                  forecasts=len(streams)*80*4*len(NAMES), report=digest(RESULT),
                  commitment=commitment.hexdigest(), sources={f: digest(HERE / f) for f in files})
    seal(AUDIT, encode(result), write)
    print("Independent check", result["forecasts"], "forecasts", result["groups"], "groups", gates)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    audit(parser.parse_args().write)
