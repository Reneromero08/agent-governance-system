"""Score the sealed choices on the true held-out intervention laws.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from statistics import mean

import numpy as np

from validation_source import COMPASS, HOME, check, digest, journal, rows, seal, source_hashes, verify
from freeze_validation import EXACT, PAID, PANELS
from learner_repair import Q, LIMIT
from private_repair import TYPES, secret
from score_repair import gram
from validate_law import POINTS
from world_repair import lower, physical, private

LOCK = "9f725b01e36f6edb2cdcd411837d53c23b95dab043801fcdced17f92bc19306e"
ARMS = ("center", "immediate", "half", "longer", "restart", "sample", "full", "partial")
G, DEN0 = gram()
DEN = DEN0*64
TARIFF = (55*1536+384)*352


def tag(p):
    # Reproduce the learnt order without the search. Each unseen phase
    # starts with a positive sign on its lexicographically first wiring.
    by_map = sorted((f, b, 1-2*parity) for parity, b, f in physical(*private(p)))
    order = {}
    t = np.zeros((11, 11), dtype=np.int64)
    b = np.zeros((len(by_map), 11), dtype=np.int64)
    for i, (_, phase, sign) in enumerate(by_map):
        j, base = order.setdefault(phase, (len(order), sign))
        t[phase, j] = base
        b[i, j] = sign*base
    return t, b, [f for f, _, _ in by_map]


def inspect(panel):
    p = panel["panel"]
    if p in PAID:
        truth, _ = lower(*private(p))
        if any(set(x["support"]) != truth[x["mask"]].keys() for x in panel["payments"]):
            return "wrong support"
        if panel.get("refusal"):
            return panel["refusal"]
        check(sum(x["tape"]["bytes"] for x in panel["payments"]) == TARIFF, "Calibration cost")
    t, b, maps = tag(p)
    if panel["maps"] != sha256(journal(maps)).hexdigest():
        return "wrong support completion"
    check(panel["basis"] == sha256(b.astype("<i8").tobytes()).hexdigest(), "Unknown coordinates")
    check(panel["matrix"] == sha256((t.T@G@t).astype("<i8").tobytes()).hexdigest(), "Target geometry")
    check(len(panel["slots"]) == 6 and panel["groups"] == 507, "Missing paths")
    return t


def logs():
    check(digest("locked.json") == LOCK, "Changed forecasts")
    g = verify()
    g.record(COMPASS/HOME.name/"locked.json", LOCK)
    g.verify()
    records = rows("predictions.jsonl")
    check([v["panel"] for v in records] == list(PANELS), "Missing chart")
    return records


def options(v, w, t):
    u = t @ np.array(w, dtype=np.int64)
    return dict(center=0*u, immediate=8*u, half=4*u, longer=8*(t @ v["longer"]),
                restart=8*(t @ v["restart"]), sample=v["sample"]*u, full=v["full"]*u,
                partial=v["partial"]*u)


def result(p, data, epoch, truth, t, k):
    target = 4*Q*truth
    best = int(target @ G @ target)
    if data["alarm"]:
        branch = data["branches"][k]
        state = branch["epochs"][POINTS.index(epoch)]
        check(epoch == state["m"], "Incorrect trial count")
        choices = options(state, data["weights"], t)
        stops = branch["stops"]
    else:
        choices = {a: 0*truth for a in ARMS}
        state, stops = dict(partial=0, harm=False, conflict=False), [0]*5
    gains = {}
    for arm, w in choices.items():
        check(max(abs(w)) <= 8*Q, "Outside cube")
        gains[arm] = best-int((target-w) @ G @ (target-w))
    return dict(panel=p, shift=k, best=best, gains=gains, n=data["n"],
                extra=epoch if data["alarm"] else 0, alarm=bool(data["alarm"]),
                harm=state["harm"], conflict=state["conflict"], size=state["partial"],
                dates=[u if u <= epoch else 0 for u in stops])


def collect():
    groups, failures, receipts = defaultdict(list), [], Counter()
    for panel in logs():
        p = panel["panel"]
        cohort = "supplied" if p in EXACT else "paid"
        t = inspect(panel)
        if isinstance(t, str):
            failures.append(dict(panel=p, issue=t))
            continue
        for j, data in enumerate(panel["slots"]):
            kind, bias = secret(p, j)
            check(data["n"] == (data["alarm"] or LIMIT) and
                  data["charged"] == data["n"]*132, "Detector bill")
            count = 11 if kind == "balanced" else 1
            check(len(data["branches"]) == (count if data["alarm"] else 0),
                  "Missing counterfactuals")
            receipts["sessions"] += 1
            receipts["branches"] += len(data["branches"])
            receipts["prefix_trials"] += data["n"]
            receipts["future_trials"] += len(data["branches"])*LIMIT
            for epoch in POINTS:
                rows_at_time = []
                for k in range(count):
                    future = np.roll(bias, k)
                    row = result(p, data, epoch, future, t, k)
                    if k == 0:
                        groups[cohort, kind, epoch].append(row)
                    if count > 1:
                        groups[cohort, "rotations", epoch].append(row)
                        rows_at_time.append(row)
                if rows_at_time:
                    # Check the best constant forecast (center) in the
                    # phase-erased control, including the unmodified shift.
                    u = 8*(t @ data["weights"])
                    check(sum(x["gains"]["immediate"] for x in rows_at_time) ==
                          -11*int(u @ G @ u), "Phase-blind bound")
    return groups, failures, receipts


def freq(items):
    return {str(k): v for k, v in sorted(Counter(items).items())}


def paired(deltas, reports):
    by_chart = defaultdict(list)
    for d, row in zip(deltas, reports, strict=True):
        by_chart[row["panel"]].append(d)
    x = [F(sum(v), len(v)*DEN) for v in by_chart.values()]
    avg = mean(x)
    se2 = sum((v-avg)**2 for v in x)/(len(x)*(len(x)-1)) if len(x) > 1 else 0
    return dict(avg=str(avg), se=round(float(se2)**0.5, 13), wins=sum(v > 0 for v in x),
                ties=sum(v == 0 for v in x), losses=sum(v < 0 for v in x))


def summarize(reports):
    n = len(reports)
    best = sum(v["best"] for v in reports)
    guides = [v for v in reports if v["alarm"]]
    counts = {}
    for sign, fn in (("helps", lambda x: x > 0), ("hurts", lambda x: x < 0),
                     ("ties", lambda x: x == 0)):
        relevant = [v for v in guides if fn(v["gains"]["immediate"])]
        counts[sign] = dict(n=len(relevant),
                            certified=sum(bool(v["dates"][3]) for v in relevant),
                            rejected=sum(v["harm"] for v in relevant),
                            conflicts=sum(v["conflict"] for v in relevant),
                            sizes=freq(v["size"] for v in relevant))
    costs = []
    for j in range(5):
        times = [r["dates"][j] for r in guides if r["dates"][j]]
        costs.append(dict(n=len(times), mean=mean(times) if times else None))
    arms = {}
    for a in ARMS:
        values = [v["gains"][a] for v in reports]
        delta = [x-v["gains"]["longer"] for v, x in zip(reports, values, strict=True)]
        cost = 132*sum(0 if a == "center" else v["n"] +
                       (0 if a in ("immediate", "half") else v["extra"]) for v in reports)
        arms[a] = dict(gain=str(F(sum(values), n*DEN)), bits=round(cost/n, 3),
                       recovered=round(sum(values)/best, 9) if best else None,
                       helpful=sum(x > 0 for x in values), hurt=sum(x < 0 for x in values),
                       unchanged=sum(x == 0 for x in values), versus_longer=paired(delta, reports))
    return dict(n=n, alarms=len(guides), best=str(F(best, n*DEN)), proposed=counts,
                first=costs, arms=arms)


def run(write=False):
    groups, failed, receipts = collect()
    result = {}
    for source in ("supplied", "paid"):
        result[source] = {kind: {str(n): summarize(groups[source, kind, n])
                                 for n in POINTS if groups[source, kind, n]}
                          for kind in (*TYPES, "rotations")}
    out = dict(hashes=source_hashes(HOME, ["score_validation.py", "locked.json"]),
               calibration_per_paid_chart=TARIFF, counts=dict(receipts), failures=failed,
               cohorts=result)
    seal("gains.json", out, write)
    print("Gains", digest("gains.json"), flush=True)
    return out
