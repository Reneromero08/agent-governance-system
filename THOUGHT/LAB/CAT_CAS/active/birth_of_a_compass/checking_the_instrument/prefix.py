"""Stop on a sufficient intervention prefix and score a second, untouched panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B prefix.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json

from run import (ALL, HERE, RECORDS, RESULT, TRACES, check_panel, digest, encode, forecast,
                 one, require, sound, sources, structural)
from audit_policy import (N, SCHEDULE, WORDS, act, actuators, candidate_codes, verdict)
from stopping import boundary


REPORT = HERE / "prefix.json"
HOLDOUT = HERE / "holdout.jsonl"
WIDTH = 4*len(ALL)


@lru_cache(maxsize=511)
def allowed(bits, length):
    possible = set()
    for k, word in enumerate(WORDS):
        d = (bits ^ (word & ((1 << length)-1))).bit_count()
        if min(d, length-d) <= 1:
            possible.add(k)
    return frozenset(possible)


def sample(roles, read):
    """The callback discloses a single bit at the requested row and tick."""
    picks = actuators(roles)
    candidates = list(zip(ALL, candidate_codes(picks), strict=True))
    possible = [allowed(0, 0)]*N
    bits = [0]*N
    paid = 0
    for t, commands in enumerate(SCHEDULE):
        paid += sum(commands)
        for i in range(N):
            if len(possible[i]) > 1:
                bits[i] |= read(i, t) << t
                possible[i] = allowed(bits[i], t+1)
                paid += 1
        candidates = [(p, code) for p, code in candidates
                      if all(k in s for k, s in zip(code, possible, strict=True))]
        family = tuple(p for p, _ in candidates)
        if not family:
            return "invalid", None, paid, t+1, family
        if any(0 in possible[j] for j in picks):
            continue
        kind, link = verdict(family, roles)
        if kind != "unresolved":
            return kind, link, paid, t+1, family
    return "unresolved", None, paid, len(SCHEDULE), family


def adaptive(row):
    audits = {}
    for key, traces in row["traces"].items():
        kind, pair, paid, tick, family = sample(row["learned"], lambda i, t: (traces[i] >> t) & 1)
        audits[key] = (kind, pair, len(family), tuple(row["groups"]) in family, paid, tick)
    return audits


def study(rows):
    checks = {k: Counter() for k in TRACES}
    touched = Counter()
    original_miss = []
    minimum = next(n for n in range(1, 129) if boundary(n, n, 128))
    history = []
    for row in rows:
        if not row["valid"]:
            continue
        audits = adaptive(row)
        for key, (kind, pair, size, fits, cost, ticks) in audits.items():
            c = checks[key]
            c[kind] += 1
            c["truth_survives"] += fits
            c["total_cost"] += cost
            if kind in ("link", "no_link"):
                c["correct" if sound(row, pair) else
                  ("false_refusal" if not pair else "false_link")] += 1
        kind, pair, _, _, cost, ticks = audits["working"]
        touched[ticks] += 1
        votes = [[(int(s, 16) >> i) & 1 for i in range(128)] for s in row["streams"]]
        out = row["outcomes"]["noisy"]
        row["outcomes"]["followup"] = dict(standard=row["alone"],
                early=act(kind, pair, cost, votes), original=out["trigger"])
        if out["passive"][2] == "no_link":
            shorter = act(kind, pair, N*out["stop"]+cost, votes)
            if row["mixed"]:
                original_miss.append(row)
        else:
            shorter = out["passive"]
        row["outcomes"]["followup"]["shorter"] = shorter
        history.append([row["seed"], audits, row["outcomes"]["followup"]])

    def scores(subset):
        return {m: forecast(subset, m, "followup")
                for m in ("original", "shorter", "standard", "early")}

    for c in checks.values():
        c["mean_cost"] = round(c["total_cost"]/len(history), 6)
    return dict(n=len(rows), mixed=sum(r["mixed"] for r in rows),
                comparison=scores(rows), checks=checks, ticks=touched,
                minimum_stage=minimum, missed=len(original_miss),
                too_late=sum(128-N*r["outcomes"]["noisy"]["stop"]-56 < 2*minimum
                             for r in original_miss),
                rescue=scores(original_miss), history_sha256=sha256(encode(history)).hexdigest(),
                noisy=check_panel(rows, "noisy"),
                full_controls={k: structural(rows, k) for k in TRACES})


def check_prefix(write=False):
    require(digest(HERE / "FOLLOWUP.md") == "3d9ccaba9f1afa9a263cba4ad89cd471e4ec5d42d2f85e2c8f27f410fda53e4c",
            "Follow-up differs from 43a85cb3")
    primary = json.loads(RESULT.read_bytes())
    require(primary["sha256"] == sources() and digest(RECORDS) == primary["records_sha256"],
            "Primary evidence changed")
    original = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
    fresh, logs = [], []
    for index in range(WIDTH, 2*WIDTH):
        r, log = one(index)
        fresh.append(r)
        logs.append(log)
    require(not set(r["seed"] for r in fresh).intersection(r["seed"] for r in original),
            "Repeated seeds")
    journal = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n"
                      for r in fresh).encode("ascii")
    report = dict(original=study(original), fresh=study(fresh),
                  holdout_sha256=sha256(journal).hexdigest(),
                  receipts_sha256=sha256(encode(logs)).hexdigest(),
                  primary_sha256=digest(RESULT), design_sha256=digest(HERE / "FOLLOWUP.md"),
                  code_sha256=digest(HERE / "prefix.py"))
    require(primary["sha256"] == sources(), "Changed during evaluation")
    for path, raw in ((HOLDOUT, journal), (REPORT, encode(report))):
        if write:
            path.write_bytes(raw)
        require(path.read_bytes() == raw, f"Changed {path.name}")
    for panel in ("original", "fresh"):
        s = report[panel]
        print(panel, "false refusals / too late", s["missed"], s["too_late"])
        print("rescued", {k: v["right"] for k, v in s["rescue"].items()})
        print("all correct", {k: v["right"] for k, v in s["comparison"].items()})
        print("prefix", s["checks"]["working"], "unbounded", s["checks"]["unbounded"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    check_prefix(cli.parse_args().write)
