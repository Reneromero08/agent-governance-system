"""Rebuild the registered report. Only --write updates the stored result.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from census import census
from evaluate import PREFIXES, run_pair, summarize
from world import check

HERE = Path(__file__).resolve().parent
RESULT = HERE / "results.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    files = ("PROTOCOL.md","blind.py","world.py","teaching.py","evaluate.py",
             "census.py","run.py")
    return {f: digest(HERE/f) for f in files}


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False,default=str)+"\n").encode("ascii")


def study(d, n):
    rows = [run_pair(d, i) for i in range(n)]
    arms = ("cube","twin") if d == 4 else ("cube",)
    logs = [row[arm][m]["tape"] for row in rows for arm in arms for m in "AB"]
    for report in logs:
        cost = report["logical"]
        check(cost["bank"] == 64 and cost["experiments"] == 512 and
              cost["walk_before"] == cost["walk_after"] == 2049, "Sampling budget changed")
    teach = [r["transfer"] for r in rows]
    logs.extend(t["tape"] for t in teach)
    check(all(t["calls"] <= 96 for t in teach), "Message budget exceeded")
    means = {k: sum(t[k] for t in teach)/n for k in ("score","random_pairs","shuffled")}
    def fmt(z):
        return round(100*float(z),5)
    lessons = dict(credit=means, percent={k: fmt(v) for k,v in means.items()},
                   teacher_calls=576, recipient_calls=[t["calls"] for t in teach],
                   messages=[t["message_hex"] for t in teach],
                   untied_correct=sum(t["score"] == 1 for t in teach))
    # Small row-level receipts retain the failures and their sample seeds.
    compact = []
    for r in rows:
        def record(s):
            return [s["selected"],*[(v["states"],v["edges"],v["dimension"])
                                     for v in (s["steps"][str(l)] for l in PREFIXES)]]
        compact.append([r["seed"],*(record(r[arm][m]) for arm in arms for m in "AB")])
    result = dict(n=n, agreement=sum(r["agreement"] for r in rows), teaching=lessons,
                  uniform=F(1,8), tape_trials=sum(t["phase_trials"] for t in logs),
                  logical=sum(sum(t["logical"].values()) for t in logs),
                  streams_sha256=sha256(encode(rows)).hexdigest(),
                  sample=rows[0], outcomes=compact)
    for arm in arms:
        result[arm] = summarize(rows,arm)
    print("Q", d, "agreements", result["agreement"], "transfer", lessons["percent"], flush=True)
    for arm in arms:
        print(arm,{m: (r["hit"], r["after_only"], r["128"],r["512"], r["2048"])
                   for m,r in result[arm].items()},flush=True)
    return result


def replay(write=False):
    before = sources()
    runs = {str(d):study(d,n) for d,n in ((4,32),(3,8),(5,8))}
    audit = census()
    print("Double covers", audit, flush=True)
    data = dict(sha256=before, sessions=runs, census=audit,
                tape_trials=sum(v["tape_trials"] for v in runs.values()))
    check(sources() == before, "Inputs changed during measurement")
    blob = encode(data)
    if write:
        RESULT.write_bytes(blob)
    check(RESULT.read_bytes() == blob, "Report is different from replay")
    print("Exact replay", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    replay(parser.parse_args().write)
