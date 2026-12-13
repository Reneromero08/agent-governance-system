"""Verify all true accounts and compare release and alarm times on the same records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from collections import Counter
from hashlib import sha256
from math import log2

import numpy as np

from elapsed import (HOME, NO, READINGS, RULES, SCHEDULES, TRAIN, cases,
                     check, encode, read, scenario, seal, source_hashes)
from audit_accounts import endpoints, floor_log
from gap_trials import records
from alarm_ticks import (ARMS, THRESHOLD, boundaries, first, fold, generate,
                         records as fresh_records)

LOCK = {
    "scores.json": "630abf3b6c248ebc4aef1ace16f444d64c42933f280d3792ef00519f05909b37",
    "trials.jsonl": "6d2d3d1e19a9b26e1334f104f27ddb03fa8b8438130c70edde4f564c57e858e4",
    "alarms.jsonl": "83703b8461c8c568325221b0dba605d96f772ad5978981405b0c4d70037cc6d0",
    "alarm_scores.json": "784927f796a9ca91156fdf06aeb66eaf4a0005a25f93d220752efd597bb075ef",
    "walks.json": "c4874031df9ec106cfde149322260b52e6096c1822b31b948c8c7338f9cb2251",
}


def literal(items, prop, true, log):
    hit, num, den, balance, gain = [], 1, 1, 0, 0
    exact = rounded = NO
    for t, ((u, v), h) in enumerate(zip(items, bytes.fromhex(log["high"]), strict=True), TRAIN+1):
        q = {}
        for z in READINGS[u]:
            adj = not prop[u].isdisjoint(prop[z])
            q[z] = h*(15 if adj else 1)+(88-h)*(1 if adj else 9)
        check(sum(q.values()) == 67*88, "Unnormalized")
        hit.append(int(not prop[u].isdisjoint(prop[v])))
        gain += log2(11*q[v]/(67*88))
        group = [z for z in q if true[u].isdisjoint(true[z]) == true[u].isdisjoint(true[v])]
        a, b = len(group)*q[v], sum(q[z] for z in group)
        num *= a
        den *= b
        balance += floor_log(a, b)
        if num >= 100*den:
            exact = min(exact, t)
        if balance >= THRESHOLD:
            check(num >= 100*den, "Payout too large")
            rounded = min(rounded, t)
    check(rounded == log["true_exit"] and round(gain, 9) == log["bits"], "Wrong charge")
    return hit, rounded, exact


def checkpoints(bits, odds, stops, p):
    # At each announced alarm recompute null bounds from residue
    # histograms directly, with independently verified integer logs.
    hit_logs, miss_logs = [], []
    for mode in (0, 1):
        rates = [48+14*r if mode else 432-8*r for r in range(0, 49, 2)]
        hit_logs.append([-floor_log(804, a) for a in rates])
        miss_logs.append([-floor_log(804, 804-a) for a in rates])
    hi = np.array(hit_logs)
    lo = np.array(miss_logs)
    ncheck = 0
    for t in sorted({96, 192, 384, *[s for s in stops.values() if s is not None]}):
        total = sum(floor_log(4*(88+14*h) if v else 7*(792-8*h), 88*67)
                    for v, h in zip(bits[:t], odds[:t]))
        # Count intersections once by assigning each observation
        # to all 40 candidate periods in a single flattened list.
        lengths = np.arange(1, 41)
        index = np.arange(t)[:, None] % lengths + np.cumsum(lengths)-lengths
        a = np.bincount(index[np.asarray(bits[:t], dtype=bool)].ravel(), minlength=820)
        b = np.bincount(index.ravel(), minlength=820)-a
        best = (a[:, None, None]*hi+b[:, None, None]*lo).max(axis=1)
        count = np.add.reduceat(best, np.cumsum(lengths)-lengths, axis=0).max(axis=1)
        for k, null in (("broad", max(count)), ("informed", count[p-1])):
            signal = total-int(null) >= THRESHOLD
            check((not signal or (stops[k] and stops[k] <= t)) and
                  (stops[k] != t or signal), "Wrong trigger")
        ncheck += 1
    return ncheck


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK and floor_log(100, 1)+1 == THRESHOLD, "Pins")
    hashes, diagnostics, post = sha256(), Counter(), {s: Counter() for s in ARMS}
    examples, difference = {}, []
    known = read("location.json")["events"]
    for i, (data, fresh, (row, fit, word)) in enumerate(zip(records(), fresh_records(), cases(), strict=True)):
        paid, loan, gaps, _ = scenario(i)
        prop, true = endpoints(fit["chart"]), endpoints(row["truth"])
        check(data["tape"] == loan and loan["before"] == loan["after"], "Primary tape")
        for s in SCHEDULES:
            check(data[s]["trail"] == sha256(encode(paid[s])).hexdigest(), "Paid")
            for k in RULES:
                if k not in data[s]:
                    check(k == "timed" and s == "independent", "Missing procedure")
                    continue
                log = data[s][k]
                hit, t, e = literal(paid[s], prop, true, log)
                hashes.update(encode([i, s, k, t, e]))
                diagnostics["accounts"] += 1
                if t != e:
                    difference.append([i, s, k, t, e])
                if k != "tracking":
                    continue
                odds, alarm = fold(fit["word"], hit)
                check(bytes(odds).hex() == log["high"] and
                      (None if alarm is None else alarm-1) == log["alarm"], "Fold error")
                diagnostics["clock_paths"] += 1
                if s == "independent":
                    continue
                # Descriptive use of the later rule on the original
                # suffix, never on a different sample of moves.
                test = first(boundaries(hit, odds, len(word))[0])
                move = log["releases"].get("move", [0])[0]-TRAIN
                pos = gaps[s].index(1)+1 if any(gaps[s]) else None
                post[s]["alerts"] += test is not None
                post[s]["right"] += int(move > 0 and "move" not in log["wrong"])
                if s == "single" and known[i]["fitted"] != known[i]["actual"] and log["final_hit"]:
                    diagnostics["correct_count_wrong_date"] += 1
                    diagnostics["also_moved"] += int(move > 0 and "move" not in log["wrong"])
                if pos and move >= pos and "move" not in log["wrong"]:
                    post[s]["after_gap"] += 1
                    if test is None or move < test:
                        post[s]["earlier_or_silent"] += 1
                        post[s]["silent"] += test is None
                        if "move" not in data[s]["fixed"]["releases"]:
                            post[s]["extra_over_fixed"] += 1
                            examples.setdefault(s, dict(i=i, gap=pos, move=move, broad=test))
        steps, values, receipt = generate(i)
        check(receipt == fresh["receipt"] and receipt["before"] == receipt["after"] and
              sha256(encode(values)).hexdigest() == fresh["paid"], "Fresh tape")
        for j, key in enumerate(ARMS):
            y = fresh[key]
            bits = [int(not prop[a[0]].isdisjoint(prop[a[j+1]])) for a in values]
            check(bytes(bits).hex() == y["bits"] and
                  y["first"] == (steps[key].index(1)+1 if any(steps[key]) else None), "Data")
            diagnostics["level_checks"] += checkpoints(
                bits, bytes.fromhex(y["predictions"]), {k: y[k] for k in ("broad", "informed")}, len(word))
    out = dict(hashes=source_hashes(HOME, [*LOCK, "audit_ticks.py"]), digest=hashes.hexdigest(),
               counts=dict(diagnostics), differences=difference, examples=examples,
               retrospective={k: dict(v) for k, v in post.items()})
    seal("audit.json", out, write)
    print("Checked", out["counts"], "differences", difference, flush=True)
    return out
