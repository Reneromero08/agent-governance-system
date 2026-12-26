"""Keep predictions separate from the truth and from the cases used to update.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revision.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter, defaultdict
from statistics import median

from beliefs import Forecast, MODES, SITES

SCALE = 10**12


def fixed(word):
    if word is None:
        return Forecast((1,)*16, 2)
    return Forecast(tuple(word >> j & 1 for j in SITES), 1)


def measures(forecast, truth, old, sites):
    c = Counter(positions=len(sites), devices=1)
    if forecast is None:
        c["missing"] = c["abstain"] = len(sites)
        return c
    d, loss = forecast.denominator, 0
    for j in sites:
        n = forecast.numerators[j]
        y = truth >> j & 1
        hit = int(2*n >= d) == y
        sure = 10*max(n, d-n) >= 9*d
        loss += (n-y*d)**2
        c["correct"] += hit
        c["abstain"] += not sure
        c["confident_correct"] += sure and hit
        c["confident_wrong"] += sure and not hit
        if (old >> j & 1) != y:
            c["changed"] += 1
            c["changed_correct"] += hit
            c["changed_abstain"] += not sure
            c["flips_called"] += sure and hit
            c["flips_missed"] += sure and not hit
    c["loss_scaled"] = (2*SCALE*loss + d*d)//(2*d*d)
    return c


def report(c):
    n = c["positions"] - c["missing"]
    return dict(**c, brier=round(c["loss_scaled"]/(SCALE*n), 10) if n else None,
                accuracy=round(c["correct"]/n, 8) if n else None,
                coverage=round(1-c["abstain"]/c["positions"], 8),
                flip_accuracy=round(c["changed_correct"]/c["changed"], 8) if c["changed"] else None)


def groups(arm, plan, i):
    start, back = plan["start"], plan["back"]
    if arm == "stationary":
        return ["stationary"]
    if arm == "switch":
        window = "before" if i < start else "B" if i < back else "return"
        parts = ["switch_all", "switch_"+window]
        if i in (start, back):
            parts.append("first_"+window)
        return parts
    return [arm+"_after"] if i >= start else []


def streak(levels):
    count = 0
    for end, level in enumerate(levels, 1):
        count = count+1 if level else 0
        if count == 3:
            return end
    return None


def tails(weights, plan):
    total = sum(weights)
    return tuple(1 if 5*weights[k] >= 4*total else -1 if 5*weights[k] <= total else 0
                 for k in (plan["a"], plan["b"], -1))


class Results:
    def __init__(self, plans):
        self.plans = plans
        self.metrics = defaultdict(lambda: defaultdict(Counter))
        self.losses = [defaultdict(Counter) for _ in plans]
        self.traces = [defaultdict(list) for _ in plans]
        self.pretrained = [None for _ in plans]

    def score(self, s, i, arm, runs, truth, old, minimum):
        parts = groups(arm, self.plans[s], i)

        def add(key, p, sites=SITES):
            c = measures(p, truth, old, sites)
            for label in parts:
                self.metrics[label][key].update(c)
                if label == "switch_B" and key in MODES:
                    self.losses[s][key].update(c)

        add("keep", fixed(old))
        add("minimum", fixed(minimum))
        add("fair", fixed(None))
        common = tuple(j for j in SITES if j not in (runs["adaptive"][0], runs["random"][0]))
        for m, (ask, _, prior, after, post) in runs.items():
            self.traces[s][arm, m].append(tails(post, self.plans[s]))
            add(m, prior)
            rest = tuple(j for j in SITES if j != ask)
            add(m+"_before15", prior, rest)
            add(m+"_after15", after, rest)
            if m in ("adaptive", "random"):
                add(m+"_common", after, common)

    def finish(self, train):
        timelines = []
        for s, p in enumerate(self.plans):
            record = dict(**p, stream=s, trained=self.pretrained[s],
                          interval_brier={m: report(c)["brier"] for m, c in self.losses[s].items()})
            start, back = p["start"]-train, p["back"]-train
            for m in MODES:
                def delay(arm, key, goal, lo=start, hi=None):
                    series = self.traces[s][arm, m][lo:hi]
                    return streak(row[key] == goal for row in series)

                record[m] = dict(false_drop=delay("stationary", 0, -1, 0),
                                 drop_a=delay("switch", 0, -1, start, back),
                                 acquire_b=delay("switch", 1, 1, start, back),
                                 drop_b=delay("switch", 1, -1, back),
                                 recover_a=delay("switch", 0, 1, back),
                                 fallback=delay("unstructured", 2, 1),
                                 matched_drop=delay("matched", 0, -1),
                                 matched_fallback=delay("matched", 2, 1))
            timelines.append(record)
        timing = {}
        for m in MODES:
            timing[m] = {}
            for k in timelines[0][m]:
                seen = [r[m][k] for r in timelines if r[m][k] is not None]
                timing[m][k] = dict(events=len(seen), censored=len(timelines)-len(seen),
                                    median=median(seen) if seen else None)
        counts = {g: {key: report(c) for key, c in d.items()} for g, d in self.metrics.items()}
        tests = dict(trained=sum(self.pretrained), **{
            "beats_"+m: sum(r["adaptive"]["loss_scaled"] < r[m]["loss_scaled"]
                            for r in self.losses) for m in MODES if m != "adaptive"})
        return dict(scores=counts, timings=timing, streams=timelines, comparisons=tests)
