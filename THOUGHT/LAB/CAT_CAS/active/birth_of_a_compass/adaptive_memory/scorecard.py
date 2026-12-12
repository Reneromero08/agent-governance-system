"""Pool pre-purchase Brier losses and score the three preregistered tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forget.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction
from statistics import median

from retention import DEN, METHODS, UNIT

SCALE = 16*DEN**2


def score(face, weights, truth, retention):
    target = truth ^ face.anchor
    y = [DEN*(1-(target >> j & 1)) for j in range(16)]
    values = dict(n=1, retained=retention, rapid=int(retention <= 4), reset=int(retention == 0),
                  weight=weights[0])
    for key, w in zip(METHODS, weights, strict=True):
        values[key] = sum((v-t)**2 for v, t in zip(face.predict(w), y, strict=True))
    return values


def summarize(counts):
    n = counts["n"]
    return dict(n=n, retention=round(counts["retained"]/(16*n), 10),
                weight=round(counts["weight"]/(UNIT*n), 10),
                rapid=counts["rapid"], reset=counts["reset"],
                brier={key: round(counts[key]/(n*SCALE), 10) for key in METHODS})


def delay(weights, coherent):
    streak = 0
    for i, w in enumerate(weights, 1):
        matches = 2*w > UNIT if coherent else 2*w < UNIT
        streak = streak+1 if matches else 0
        if streak == 3:
            return i
    return None


def compare(streams, group, method):
    d = [s[group]["learned"]-s[group][method] for s in streams]
    n = sum(s[group]["n"] for s in streams)
    return dict(wins=sum(v < 0 for v in d), ties=d.count(0), losses=sum(v > 0 for v in d),
                delta=round(sum(d)/(SCALE*n), 10))


def finish(totals, streams, lags, model):
    primary = totals["primary"]
    early = totals["first4"]
    scores = {k: summarize(v) for k, v in totals.items()}
    paired = {g: {k: compare(streams, g, k) for k in METHODS if k != "learned"}
              for g in ("first4", "primary")}
    def recovery(k):
        return (early["learned"] < early[k] and paired["first4"][k]["wins"] >= 20
                and primary["learned"] <= primary[k])
    mature = [totals["mature_rule"], totals["mature_shuffle"]]
    stability = all(Fraction(v["learned"]-v["r12"], SCALE*v["n"]) <= Fraction(1, 500)
                    for v in mature)
    fixed = "r"+str(model["constant"])
    timing = (len(set(model["table"])) > 1 and recovery(fixed)
              and early["learned"] < early["delayed"])
    gates = dict(recovery=recovery("r12"), stability=stability, timing=timing)
    hindsight = {name: min(range(17), key=lambda k: totals[name][f"r{k}"])
                 for name in ("primary", "first4", "mature_rule", "mature_shuffle", "coin")}
    delays = {}
    for key, vals in lags.items():
        seen = [v for v in vals if v is not None]
        delays[key] = dict(events=len(seen), censored=len(vals)-len(seen),
                           median=median(seen) if seen else None)
    return dict(gates=gates, passed=all(gates.values()), hindsight=hindsight, paired=paired,
                summary=scores, totals=totals, streams=streams, delays=delays, table=model["table"],
                trained_fixed=fixed)
