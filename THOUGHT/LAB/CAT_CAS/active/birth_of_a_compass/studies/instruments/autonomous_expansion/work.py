"""Post hoc sensitivity of comparison work to reusing previous prefix counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B work.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing when to widen the time search using paid observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
import json

from expand import RESULT, RECORDS, HERE, digest, encode, require
from range_policy import LOOKS, POLICIES, word_count
from range_world import PANELS

EXTRA = HERE / "work.json"


def adaptive_path(record):
    # Count each comparison template only through its last purchase.
    # Store the preceding 384 bits and a running count per template.
    last_group = {}
    last_median = 0
    for step in record["steps"]:
        if step["groups"]:
            last_median = step["n"]
        for group in step["groups"]:
            last_group[group] = step["n"]
    exact = 1024 * word_count(record["discovery"]) * len(record["bands"])
    grouped = 8*(4*word_count(last_median)+43*sum(word_count(n) for n in last_group.values()))
    require(exact <= record["exact"] and grouped <= record["grouped"], "Invalid cached work")
    return exact + grouped + record["audit_words"]


def baseline(name, row):
    work = row["total"]
    if name in ("narrow", "wide"):
        return (1 if name == "narrow" else 3)*16*work["discovery"] + work["audit_words"]
    # In this sample every fallback opening happened at the first look.
    # Let A, B, C be band counts purchased at 512, 1024, 1536.
    # The charge was A+2B+3C in units of 8192. Reuse costs A+B+C.
    require(name == "fallback" and LOOKS == (512, 1024, 1536), "Schedule changed")
    require(row["expanded_at"][1:] == [0, 0] and not row["failed_setup"], "Later opening")
    streams = row["worlds"]
    first = streams + 2*row["expanded"]
    # One refusal cannot stop a policy. All stops at look one were answers.
    thirds = work["discovery"]//512 - 2*streams + row["issued_at"][0]
    require(thirds == 0 or streams == row["expanded"], "Need per-path third-look detail")
    last = 3*thirds
    require(0 <= last <= first, "Bad band count")
    return (work["exact"] + 8192*(first-last))//2 + work["audit_words"]


def analyze(write=False):
    data = json.loads(RESULT.read_bytes())
    require(digest(RECORDS) == data["records_sha256"], "Journal mismatch")
    costs = {key: Counter() for key in PANELS}
    for row in map(json.loads, RECORDS.read_bytes().splitlines()):
        for label, panel in row["panels"].items():
            costs[label]["adaptive"] += adaptive_path(panel["adaptive"])
    totals = Counter()
    for key, value in costs.items():
        for name in POLICIES[1:]:
            value[name] = baseline(name, data["summary"][key][name])
        totals.update(value)
    s = data["summary"]
    def difference(panel):
        a, b = (s[panel][p]["total"]["word_passes"] for p in ("adaptive", "fallback"))
        return a-b
    delta = difference("structured")
    require(delta > 0 and difference("flat") < 0, "Cost comparison changed")
    out = dict(primary_sha256=digest(RESULT), code_sha256=digest(HERE / "work.py"),
               reuse=costs, totals=totals,
               registered_flat_break_even=delta/(delta-3*difference("flat")))
    if write:
        EXTRA.write_bytes(encode(out))
    require(EXTRA.read_bytes() == encode(out), "Work diagnostic differs")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(analyze(parser.parse_args().write))
