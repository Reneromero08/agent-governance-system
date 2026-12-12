"""FRAME: calibration. Replay Rule Recall without importing experiment code.

Run from THOUGHT/LAB with python3 -B -m CAT_CAS.tools.replay_rule_recall.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import lcm
from statistics import median

from CAT_CAS._lib import compass_beliefs as beliefs
from CAT_CAS._lib.compass_map import DENOM, UNIT
from CAT_CAS._lib.compass_measurements import ADAPTIVE, RECALL as HOME, Measurements
from CAT_CAS._lib.compass_recall import METHODS, RULES, THRESHOLDS, observer
from CAT_CAS._lib.compass_recall_panels import ARMS, STREAMS, WARM, observation, schedule
from CAT_CAS._lib.compass_replay import encode, journal, ordered_rows


BLIND = "4386cc836c789190eec53cb113c05967101f04699026d3131d82d4347a882438"
REPORT = "df20e0896454e0f78ac50b987b8ca13994aab1b19de605fe804f939da6a4955e"
SCALE = lcm(DENOM, *range(1, 97))
AREA = SCALE**2
FLAGS = ("reference", "encoded", "asleep", "inactive", "used_early", "ambiguous",
         "below80", "exact", "new_view", "strict", "no_carry", "low_at_fork", "strict_low")


def blind(paid, table, streams=STREAMS):
    """Hash all seven forecasts for all four observers before each purchase."""
    lines = paid.splitlines()
    if len(lines) != 96 * len(streams):
        raise ValueError("Unexpected number of paid observations")
    rows = map(json.loads, lines)
    batches, actions = [], []
    digest = sha256()
    for _ in streams:
        warm = beliefs.BASE
        for _ in range(WARM):
            public, j, bits = next(rows)
            if len(bits) != len(ARMS) or len(set(bits)) != 1:
                raise ValueError("Different warmup histories")
            warm = beliefs.Rules(public).update(warm, j, bits[0])
        players = [observer(warm, table) for _ in ARMS]
        for player in players:
            next(player)
        for _ in range(WARM, 96):
            public, j, bits = next(rows)
            rules = beliefs.Rules(public)
            batch = tuple(p.send(rules) for p in players)
            for prediction in batch:
                digest.update(journal(prediction.forecasts))
            batches.append(batch)
            actions.append([p.log() for p in batch])
            if len(bits) != len(ARMS) or batch[0] != batch[3] or bits[0] != bits[3]:
                raise ValueError("Return and alias histories diverged")
            for player, bit in zip(players, bits, strict=True):
                player.send((j, bit))
    return batches, digest.hexdigest(), journal(actions)


def score(issue, face, site, candidates=None):
    """Integer loss for all 16 sites and for just the 15 unpaid sites."""
    out = Counter(n=1)
    forecasts = [(name, probs, DENOM) for name, probs in zip(METHODS, issue.forecasts, strict=True)]
    if candidates is not None:
        # Uniform over compatible rules before the purchase, fair if empty.
        votes = [sum(word >> k & 1 for word in candidates) if candidates else 1 for k in beliefs.SITES]
        forecasts.append(("fresh", votes, len(candidates) or 2))
    for name, probs, den in forecasts:
        unit = SCALE // den
        errors = [(p * unit - SCALE * (face >> k & 1)) ** 2 for k, p in enumerate(probs)]
        out[name] = sum(errors)
        out["unpaid_" + name] = out[name] - errors[site]
    for method in THRESHOLDS:
        out["uses_" + method] = int(issue.active(method))
    return out


def stream(s, rows, batches, totals):
    spec = schedule(s)
    gap, fork, target = spec["gap"], spec["fork"], spec["b"]
    scores = defaultdict(Counter)
    seen = set()
    compatible = [list(RULES) for _ in ARMS]
    stored = slept = first = unique = posterior = event = None
    for i in range(96):
        row = next(rows)
        public, site, faces = row["public"], row["q"], row["faces"]
        if i < WARM:
            seen.add(public)
            continue
        batch = next(batches)
        original = batch[0]
        if i <= fork:
            if any(issue != original for issue in batch):
                raise ValueError("Separation before the first fork answer")
            if original.rule >= 0 and stored is None:
                stored = i - 1
            if original.hits >= 0 and slept is None:
                slept = i - 1
        if i < fork:
            if i >= gap:
                scores["gap"].update(score(original, faces[0], site))
            seen.add(public)
            continue

        age = i - fork
        if age == 0:
            entry = original
        words = beliefs.translations(public)
        left = compatible[0]
        if target not in left or words[target] != faces[0]:
            raise ValueError("Inconsistent return rule")
        if len(left) == 1 and unique is None:
            unique = age
        if original.top == target and posterior is None:
            posterior = age
        if first is None and original.active("recall"):
            first = age
            forecast = original.forecasts[METHODS.index("recall")]
            exact = all(p == DENOM * (faces[0] >> k & 1) for k, p in enumerate(forecast))
            event = dict(left=left, mass=original.mass, before80=original.top != target,
                         unseen=public not in seen, exact=exact)
        for k, (arm, issue, face) in enumerate(zip(ARMS, batch, faces, strict=True)):
            options = compatible[k]
            values = score(issue, face, site, [words[h] for h in options])
            scores[arm].update(values)
            scores[("early_" if age < 10 else "late_") + arm].update(values)
            if age < 24:
                totals[f"{arm}_{age}"].update(values)
            compatible[k] = [h for h in options if ((words[h] ^ face) >> site & 1) == 0]
        seen.add(public)

    for group, counts in scores.items():
        totals[group].update(counts)
    encoded = entry.rule == target and stored in range(WARM, gap)
    asleep = encoded and slept in range(gap, fork)
    inactive = asleep and entry.hits in range(5)
    used = inactive and first in range(1, 6)
    ambiguous = used and len(event["left"]) > 1
    below = ambiguous and event["before80"]
    exact = below and event["exact"]
    strict = exact and event["unseen"]
    low = inactive and entry.weak and 2 * entry.weight <= UNIT
    return dict(s=s, **spec, reference=entry.ref == spec["a"], recorded=entry.rule,
                stored=stored, slept=slept, carried=entry.hits, at_fork_mass=entry.mass,
                at_fork_weight=entry.weight, first=first, unique=unique, posterior=posterior,
                event=event, encoded=encoded, asleep=asleep, inactive=inactive, used_early=used,
                ambiguous=ambiguous, below80=below, exact=exact, new_view=strict, strict=strict,
                no_carry=strict and entry.hits == 0, low_at_fork=low, strict_low=strict and low,
                scores=scores)


def summarize(c):
    n = c["n"]
    names = [*METHODS, "fresh"] if "fresh" in c else METHODS
    return dict(n=n, uses={m: c["uses_" + m] for m in THRESHOLDS},
                brier={m: round(c[m] / (16 * n * AREA), 10) for m in names},
                unpaid={m: round(c["unpaid_" + m] / (15 * n * AREA), 10) for m in names})


def report(streams, totals):
    counts = {key: sum(row[key] for row in streams) for key in FLAGS}
    counts["paired"] = len(streams)
    delays = {}
    for key in ("first", "unique", "posterior"):
        values = [row[key] for row in streams if row[key] is not None]
        delays[key] = dict(count=len(values), censored=len(streams) - len(values),
                           median=median(values) if values else None)
    ever = {arm: {m: sum(row["scores"][arm]["uses_" + m] > 0 for row in streams)
                  for m in THRESHOLDS} for arm in (*ARMS, "gap")}
    paired = defaultdict(dict)
    for arm in (*ARMS, "early_return", "late_return"):
        for m in (*METHODS[1:], "fresh"):
            diffs = [row["scores"][arm]["recall"] - row["scores"][arm][m] for row in streams]
            paired[arm][m] = dict(wins=sum(d < 0 for d in diffs), ties=diffs.count(0),
                                  losses=sum(d > 0 for d in diffs),
                                  difference=round(sum(diffs) / (16 * AREA * totals[arm]["n"]), 10))
    early = totals["early_return"]
    benefit = all(early["recall"] < early[m] and paired["early_return"][m]["wins"] >= 44
                  for m in ("parent", "swapped"))
    specificity = all(40 * c["uses_recall"] <= 3 * c["n"]
                      and 50 * (c["recall"] - c["parent"]) <= 16 * AREA * c["n"]
                      for c in (totals["novel"], totals["shuffle"]))
    gates = dict(early_recall=counts["strict"] >= 40, benefit=benefit, specificity=specificity)
    return dict(counts=counts, gates=gates, passed=all(gates.values()), ever=ever, paired=paired,
                delays=delays, scale=SCALE, summary={k: summarize(v) for k, v in totals.items()},
                totals=totals, streams=streams)


def check(inputs=None):
    inputs = Measurements() if inputs is None else inputs
    public = inputs.record(HOME / "blind.json", BLIND)
    model = inputs.record(ADAPTIVE / "policy.json")
    paid = inputs.read(HOME / "observations.jsonl")
    issued, digest, actions = blind(paid, model["table"])
    if (digest, len(issued), list(METHODS)) != (public["commitment"], public["panels"], public["methods"]):
        raise ValueError("Rule Recall forecast commitment differs")
    inputs.compare(HOME / "actions.jsonl", actions)

    # Only now open the evaluator's raw panels and original score report.
    expected = inputs.record(HOME / "results.json", REPORT)
    inputs.record(HOME / "tape.json")
    inputs.verify()
    raw = inputs.read(HOME / "records.jsonl")
    rows = list(ordered_rows(raw, product(STREAMS, range(96))))
    if journal(map(observation, rows)) != paid:
        raise ValueError("Rule Recall paid projection differs")
    totals = defaultdict(Counter)
    panels, batches = iter(rows), iter(issued)
    streams = [stream(s, panels, batches, totals) for s in STREAMS]
    if next(panels, None) is not None or next(batches, None) is not None:
        raise ValueError("Trailing Rule Recall panels")
    result = report(streams, totals)
    result.update({k: expected[k] for k in ("tape", "blind", "evaluation", "arithmetic")})
    raw = encode(result)
    inputs.compare(HOME / "results.json", raw)
    inputs.verify()
    return {"actions.jsonl": actions, "results.json": raw}


if __name__ == "__main__":
    outputs = check()
    for name, raw in outputs.items():
        print(f"Verified {name} ({len(raw)} bytes) {sha256(raw).hexdigest()}")
    data = json.loads(outputs["results.json"])
    print("Strict early recall", data["counts"]["strict"], "of", data["counts"]["paired"])
    print("Shuffled streams with false recall", data["ever"]["shuffle"]["recall"])
