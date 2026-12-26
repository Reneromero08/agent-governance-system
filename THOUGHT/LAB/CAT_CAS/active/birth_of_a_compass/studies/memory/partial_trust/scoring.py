"""Distinguish confidence in the reference from knowledge of individual exceptions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B trust.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from statistics import median

SCALE = 10**12
FIELDS = ("brier", "estimated", "actual", "mae", "mse", "floor")
COUNTS = ("correct", "confident_correct", "confident_wrong", "abstain")


def ratio(n, d):
    # Nearest trillionth for reporting. No rounding enters any decision.
    return (2*n*SCALE + d)//(2*d)


def score(p, truth, anchor):
    d = p.denominator
    retained = 16-(anchor ^ truth).bit_count()
    loss = mass = correct = right = wrong = 0
    for j, n in enumerate(p.numerators):
        y = truth >> j & 1
        loss += (n-d*y)**2
        mass += n if anchor >> j & 1 else d-n
        hit = (2*n >= d) == y
        sure = 10*max(n, d-n) >= 9*d
        correct += hit
        right += hit and sure
        wrong += not hit and sure
    difference = mass-retained*d
    return dict(devices=1, correct=correct, confident_correct=right, confident_wrong=wrong,
                abstain=16-right-wrong, brier=ratio(loss, 16*d*d), estimated=ratio(mass, 16*d),
                actual=ratio(retained, 16), mae=ratio(abs(difference), 16*d),
                mse=ratio(difference**2, 256*d*d), floor=ratio(retained*(16-retained), 256)), mass < 12*d


def summarize(c):
    n = c["devices"]
    return dict(devices=n, **{field: c[field] for field in COUNTS},
                **{field: round(c[field]/(n*SCALE), 10) for field in FIELDS},
                accuracy=round(c["correct"]/(16*n), 8),
                coverage=round(1-c["abstain"]/(16*n), 8),
                location_gain=round((c["floor"] + c["mse"] - c["brier"])/(n*SCALE), 10),
                totals={k: c[k] for k in FIELDS})


def timing(values):
    observed = [v for v in values if v is not None]
    return dict(events=len(observed), censored=len(values)-len(observed),
                median=median(observed) if observed else None)


def events(traces, plans, methods):
    result = {}
    for m in methods:
        by_stream = []
        for s, plan in plans.items():
            def delay(arm, metric, end):
                flags = traces[s, arm, m, metric]
                for i in range(plan["start"]+2, end):
                    if all(flags[i-k] for k in range(3)):
                        return i-plan["start"]+1
                return None
            by_stream.append(dict(replacement=delay("replace", "acquired", plan["back"]),
                                  scramble=delay("shuffle", "acquired", plan["back"]),
                                  sparse_drop=delay("two", "low", 96)))
        result[m] = dict(**{k: timing([x[k] for x in by_stream]) for k in by_stream[0]},
                         by_stream=by_stream)
    return result


def comparisons(per_stream, methods, times):
    result = {}
    for section in ("primary", "replace"):
        result[section] = {}
        for m in methods:
            if m == "partial":
                continue
            result[section][m] = {}
            for k in ("brier", "mse"):
                gaps = [stream[section]["partial"][k]-stream[section][m][k] for stream in per_stream]
                result[section][m][k] = dict(wins=sum(g < 0 for g in gaps), ties=gaps.count(0),
                                            losses=sum(g > 0 for g in gaps), difference=sum(gaps))
    main = all(v["wins"] >= 24 and v["difference"] < 0
               for v in result["primary"]["current"].values())
    structure = (times["partial"]["replacement"]["events"] >= 24 and
                 times["partial"]["scramble"]["events"] <= 2 and
                 result["replace"]["rate"]["brier"]["wins"] >= 24)
    return dict(paired=result, primary_passed=main, replacement_passed=structure)
