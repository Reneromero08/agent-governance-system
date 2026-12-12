"""Independent replay of Online Map's measured panels at 13629755.

FRAME: calibration. Carry all signed hypotheses and compare the issued
forecasts with the sealed transcript. Run from THOUGHT/LAB with
python3 -B -m CAT_CAS.tools.replay_online_map
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median

import numpy as np

from CAT_CAS._lib import compass_beliefs as beliefs
from CAT_CAS._lib.compass_replay import Evidence, buyer, encode, journal, ordered_rows, public_rules


HOME = Path(__file__).resolve().parents[1] / "active/birth_of_a_compass/online_map"
REPORT = "c8ed84f71ca1151fb2fefab380f359e43cbde50976f0687a78ec8b42e51b23c1"
BLIND = "c1504b989643facf22890764a5929f6da9c6d0b11b2c7137c04506630d89d900"
STREAMS = range(800, 832)
WARMUP = 16
ARMS = ("forward", "reverse", "only_rule", "only_shuffle", "random")

# Sixteen times a billion keeps the mean of 16 rounded probabilities exact.
SCALE = 16 * 10**9
AREA = 16 * SCALE**2
UNIT = 65536
DENOM = UNIT * SCALE
FIXED = dict(mean=0, quarter=UNIT // 4, half=UNIT // 2, three_quarters=3 * UNIT // 4, full=UNIT)
METHODS = (*FIXED, "online", "cumulative", "variance", "rate")


def nearest(n, d):
    whole, remainder = divmod(n, d)
    return whole + (2 * remainder >= d)


def aligned(prediction, anchor):
    d = prediction.denominator
    return tuple(16 * nearest((n if anchor >> j & 1 else d - n) * 10**9, d)
                 for j, n in enumerate(prediction.numerators))


@dataclass(frozen=True)
class History:
    """Accumulate gain and variance as exact fractions in probability units."""
    gain: Fraction = Fraction()
    variance: Fraction = Fraction()

    def weight(self):
        w = Fraction(1, 2) + self.gain / (2 * (self.variance + Fraction(1, 16)))
        return min(UNIT, max(0, nearest(UNIT * w.numerator, w.denominator)))

    def add(self, paid, spread, retention):
        return History(retention * self.gain + Fraction(paid, AREA),
                       retention * self.variance + Fraction(spread, AREA))


@dataclass(frozen=True)
class State:
    partial: tuple
    rate: tuple
    recent: History = History()
    total: History = History()

    def issue(self, rules, ref):
        """No site, answer, arm identity or switch schedule is available here."""
        local = rules.forecast("partial", self.partial, ref)
        scalar = rules.forecast("rate", self.rate, ref)
        anchor = rules.words[ref]
        values = aligned(local.prediction, anchor)
        mean = sum(values) // 16
        spread = sum((v - mean)**2 for v in values)
        weights = dict(FIXED, online=self.recent.weight(), cumulative=self.total.weight(),
                       variance=min(UNIT, nearest(4 * spread * UNIT, AREA)))
        forecasts = {k: tuple((UNIT - w) * mean + w * v for v in values) for k, w in weights.items()}
        forecasts["rate"] = tuple(UNIT * v for v in aligned(scalar.prediction, anchor))
        return Issued(local.weights, scalar.weights, mean, spread, weights, forecasts)


@dataclass(frozen=True)
class Issued:
    partial: tuple
    rate: tuple
    mean: int
    spread: int
    weights: dict
    forecasts: dict

    def fields(self):
        return [self.weights[k] for k in ("online", "cumulative", "variance")] + [self.mean, self.spread]

    def observe(self, state, rules, ref, site, bit):
        partial = rules.update(self.partial, site, bit, mode="partial", ref=ref)
        rate = rules.update(self.rate, site, bit, mode="rate", ref=ref)
        target = SCALE if (rules.words[ref] >> site & 1) == bit else 0
        full = self.forecasts["full"][site] // UNIT
        paid = 16 * ((self.mean - target)**2 - (full - target)**2)
        return State(partial, rate, state.recent.add(paid, self.spread, Fraction(3, 4)),
                     state.total.add(paid, self.spread, 1)), paid


def score(issued, anchor, truth, paid):
    """Convert agreement probabilities back to sign-one probabilities before scoring."""
    w = issued.weights["online"]
    c = Counter(n=1, weight=w, variance_sum=issued.spread, paid=paid,
                projected=issued.weights["variance"], above=int(w > UNIT // 2), neutral=int(w == UNIT // 2))
    for method, probabilities in issued.forecasts.items():
        loss = correct = wrong = held = 0
        for j, value in enumerate(probabilities):
            p = value if anchor >> j & 1 else DENOM - value
            bit = (truth >> j) & 1
            loss += (p - DENOM * bit)**2
            hit = (2 * p >= DENOM) == bit
            confident = 10 * min(p, DENOM - p) <= DENOM
            correct += hit
            wrong += confident and not hit
            held += not confident
        c[method], c[method + "_correct"] = loss, correct
        c[method + "_wrong"], c[method + "_held"] = wrong, held
    gain = c["gain"] = (c["mean"] - c["full"]) // UNIT**2
    if gain:
        side = "positive" if gain > 0 else "negative"
        c[side] = 1
        c[side + "_credit"] = 1 if 2 * w == UNIT else 2 * int((gain > 0) == (2 * w > UNIT))
    return c


def groups(arm, coherent, stage, age):
    label = "coherent" if coherent else "shuffled"
    if arm == "random":
        return [arm, "random_" + label]
    if arm.startswith("only_"):
        return [arm]
    names = ["primary", label]
    if age >= 12:
        names.append("late_" + label)
    if stage:
        names.append(("middle_" if stage == 1 else "returning_") + label)
        if age < 12:
            names.append("early_" + label)
        if age < 4:
            names.append("first4_" + label)
    return names


def delay(correct):
    """First third consecutive forecast on the new side, censored at a switch."""
    return next((i for i in range(3, len(correct) + 1) if all(correct[i - 3:i])), None)


def stream(s, rows, totals, counts, observations, decisions, commitment):
    rng = np.random.default_rng(2400000000 + s)
    first, second = int(rng.integers(39, 46)), int(rng.integers(65, 72))
    random = rng.integers(2, size=80).tolist()
    original = int(np.random.default_rng(810000000 + s).integers(96))
    warm = beliefs.BASE
    for _ in range(WARMUP):
        row = next(rows)
        rules = public_rules(row["zero"], row["public"])
        site = row["q"]
        bit = beliefs.vote(buyer(row["zero"], row["truth"][0])(site))
        warm = rules.update(warm, site, bit)
        observations.append([row["public"], [[site, bit]] * len(ARMS)])
        counts["warmup"] += 1

    ref = beliefs.reference(warm)
    counts["learned_A"] += ref == original
    states = {arm: State(beliefs.initialize("partial", warm), beliefs.initialize("rate", warm))
              for arm in ARMS}
    primary, late = Counter(), Counter()
    switches = defaultdict(list)
    for i in range(WARMUP, 96):
        row = next(rows)
        rules = public_rules(row["zero"], row["public"])
        issued = {arm: state.issue(rules, ref) for arm, state in states.items()}
        # Commit all five predictions before revealing even the first purchase.
        commitment.update(journal([choice.fields() + list(choice.forecasts["online"])
                                   for choice in issued.values()]))
        counts["sensors"] += 1
        counts["different_sites"] += row["q"] != row["mapped"]
        stage = (i >= first) + (i >= second)
        age = i - (WARMUP, first, second)[stage]
        active = (stage != 1, stage == 1, True, False, bool(random[i - WARMUP]))
        answers, outcomes, signals = [], {}, set()
        for arm, coherent in zip(ARMS, active, strict=True):
            site = row["q" if coherent else "mapped"]
            truth = row["truth"][int(not coherent)]
            count = buyer(row["zero"], truth)(site)
            bit = beliefs.vote(count)
            counts["purchases"] += 1
            answers.append([site, bit])
            signals.add((bit, rules.words[original] >> site & 1))
            choice = issued[arm]
            states[arm], paid = choice.observe(states[arm], rules, ref, site, bit)
            values = score(choice, rules.words[ref], truth, paid)
            outcomes[arm] = [site, count, *choice.fields(), paid, values["gain"]]
            for group in groups(arm, coherent, stage, age):
                totals[group].update(values)
                if group == "primary":
                    primary.update(values)
                elif group.startswith("late_"):
                    late[group] += values["weight"]
                    late[group + "_n"] += 1
            if stage and arm in ARMS[:2]:
                w = values["weight"]
                switches[stage, coherent].append(2 * w > UNIT if coherent else 2 * w < UNIT)
        if len(signals) != 1 or (ref == original and len({st.rate for st in states.values()}) != 1):
            raise ValueError(f"Unpaired observations at {(s, i)}")
        decisions.append(dict(s=s, i=i, ref=ref, outcomes=outcomes))
        observations.append([row["public"], answers])

    if late["late_coherent_n"] != late["late_shuffled_n"]:
        raise ValueError("Unequal late windows")
    delays = {label: [delay(switches[stage, active]) for stage in (1, 2)]
              for active, label in ((True, "coherent"), (False, "shuffled"))}
    return dict(s=s, ref=ref, switches=[first, second], delays=delays, late_n=late["late_coherent_n"],
                gap=late["late_coherent"] - late["late_shuffled"], **primary)


def summary(c):
    n = c["n"]
    scores = {}
    for method in METHODS:
        correct, wrong, held = (c[method + k] for k in ("_correct", "_wrong", "_held"))
        scores[method] = dict(correct=correct, wrong=wrong, held=held,
                              brier=round(c[method] / (16 * n * DENOM**2), 10),
                              accuracy=round(correct / (16 * n), 10),
                              coverage=round((16 * n - held) / (16 * n), 10))
    pos, neg = (round(c[k + "_credit"] / (2 * c[k]), 10) if c[k] else None
                for k in ("positive", "negative"))
    return dict(methods=scores, n=n, weight=round(c["weight"] / (n * UNIT), 10),
                above=c["above"], neutral=c["neutral"], positive=c["positive"], negative=c["negative"],
                zero=n - c["positive"] - c["negative"], positive_recall=pos, negative_recall=neg,
                balanced=None if None in (pos, neg) else round((pos + neg) / 2, 10),
                mean_variance_weight=round(c["projected"] / (n * UNIT), 10),
                actual_gain=round(c["gain"] / (n * AREA), 10), paid_gain=round(c["paid"] / (n * AREA), 10))


def report(totals, streams):
    main = totals["primary"]
    scale = 16 * DENOM**2 * main["n"]
    v = main["variance_sum"]
    best = min(1, max(0, Fraction(main["gain"] + v, 2 * v))) if v else 0

    def hindsight(c):
        # Interpolate the endpoint losses and subtract the squared-distance correction.
        return (1 - best) * c["mean"] + best * c["full"] - best * (1 - best) * c["variance_sum"] * UNIT**2

    paired = {}
    for method in (*METHODS, "hindsight"):
        if method == "online":
            continue
        gaps = [c["online"] - (hindsight(c) if method == "hindsight" else c[method]) for c in streams]
        paired[method] = dict(wins=sum(x < 0 for x in gaps), ties=gaps.count(0),
                              losses=sum(x > 0 for x in gaps), brier_delta=round(float(sum(gaps) / scale), 10))
    delays = {}
    for label in ("coherent", "shuffled"):
        values = [x for c in streams for x in c["delays"][label]]
        seen = [x for x in values if x is not None]
        delays[label] = dict(censored=values.count(None), events=len(seen), median=median(seen) if seen else None)
    positive = sum(c["gap"] > 0 for c in streams)
    delta = Fraction(sum(c["gap"] for c in streams), UNIT * sum(c["late_n"] for c in streams))
    balance = sum(Fraction(main[k + "_credit"], 4 * main[k]) for k in ("positive", "negative"))
    return dict(summary={k: summary(c) for k, c in totals.items()}, totals=totals, streams=streams,
                paired=paired, delays=delays, positive_streams=positive, late_difference=round(float(delta), 10),
                hindsight=dict(weight=round(float(best), 10), brier=round(float(hindsight(main) / scale), 10)),
                tracking_pass=positive >= 24 and delta >= Fraction(1, 5) and balance > Fraction(11, 20),
                forecast_pass=all(main["online"] < main[k] and paired[k]["wins"] >= 24
                                  for k in ("full", "mean", "half")))


def replay(records, sources):
    """Rebuild both journals and the report without any saved scores or decisions."""
    rows = ordered_rows(records, product(STREAMS, range(96)))
    totals, counts = defaultdict(Counter), Counter()
    observations, decisions = [], []
    commitment = sha256()
    streams = [stream(s, rows, totals, counts, observations, decisions, commitment) for s in STREAMS]
    if next(rows, None) is not None:
        raise ValueError("Extra sensor")
    trace = journal(decisions)
    result = report(totals, streams)
    result.update(sources=sources, trace=sha256(trace).hexdigest(), counts=counts)
    return {"decisions.jsonl": trace, "observed.jsonl": journal(observations),
            "results.json": encode(result)}, commitment.hexdigest(), counts["purchases"]


def check():
    evidence = Evidence(HOME)
    blind = json.loads(evidence.read("blind.json", BLIND))
    if blind["scores"] != REPORT:
        raise ValueError("Blind replay report mismatch")
    library = Evidence(Path(beliefs.__file__).parent)
    library.read("compass_beliefs.py", blind["library"])
    evidence.read("blind_replay.py", blind["engine"])
    evidence.read("project_observations.py", blind["projection"])
    expected = json.loads(evidence.read("results.json", REPORT))
    records = evidence.tape(expected["sources"])
    evidence.read("decisions.jsonl", expected["trace"])
    evidence.read("observed.jsonl", blind["observed"])

    outputs, commitment, purchases = replay(records, expected["sources"])
    if (commitment, purchases) != (blind["commitment"], blind["choices"]):
        raise ValueError("Blind forecast commitment differs")
    for name, raw in outputs.items():
        evidence.compare(name, raw)
    evidence.verify()
    library.verify()
    return outputs


if __name__ == "__main__":
    for name, raw in check().items():
        print(f"Verified {name} ({len(raw)} bytes) {sha256(raw).hexdigest()}")
