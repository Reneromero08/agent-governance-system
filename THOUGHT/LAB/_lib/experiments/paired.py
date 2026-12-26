"""Paired external measurements. No pooling, I/O, replay or claim authorization."""
from copy import deepcopy
from hashlib import sha256
import math

from _lib.experiments import decode


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, names):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), f"expected fields {names}")


def label(value):
    require(isinstance(value, str) and value.strip() == value and value
            and value.casefold() not in {"todo", "tbd", "none", "n/a", "unknown", "?"},
            f"missing or placeholder text {value!r}")
    return " ".join(value.casefold().split())


def number(value, minimum=None):
    require(type(value) in (float, int) and math.isfinite(value)
            and (minimum is None or value >= minimum), f"invalid measurement {value!r}")
    return value


def assess(plan, evidence):
    """Compare each paired stratum directly. No pooling or internal score enters the decision."""
    fields(evidence, "plan_sha256 trials rows")
    trials = evidence["trials"]
    require(isinstance(trials, list) and trials and len({label(t) for t in trials}) == len(trials),
            "list unique trial IDs, including failed attempts")
    reasons = ["trial budget"] if len(trials) > plan["trial_limit"] else []
    rows = evidence["rows"]
    require(isinstance(rows, dict) and set(rows) == set(plan["holdouts"]), "holdouts do not match")
    direction = 1 if plan["direction"] == "max" else -1
    comparisons = {}
    for case, row in rows.items():
        fields(row, "candidate baseline signal noise valid uncertainty")
        for arm in ("candidate", "baseline"):
            record = row[arm]
            fields(record, "value costs")
            number(record["value"])
            costs = record["costs"]
            require(isinstance(costs, dict) and costs.keys() == plan["caps"].keys(),
                    f"{case} {arm} cost ledger mismatch")
            for key, cap in plan["caps"].items():
                if number(costs[key], 0) > cap:
                    reasons.append(f"{case} {arm} over {key}")
        require(type(row["valid"]) is bool, f"{case} needs a correctness check")
        if not row["valid"]:
            reasons.append(f"{case} failed correctness")
        if number(row["signal"], 0) < plan["min_signal"]:
            reasons.append(f"{case} weak intervention")
        if number(row["noise"], 0) > plan["max_noise"]:
            reasons.append(f"{case} negative control")
        delta = number(row["candidate"]["value"] - row["baseline"]["value"])
        gain = direction * delta
        adjusted = number(gain - number(row["uncertainty"], 0))
        comparisons[case] = dict(gain=gain, adjusted=adjusted, signal=row["signal"],
                                 noise=row["noise"], valid=row["valid"], uncertainty=row["uncertainty"],
                                 costs={k: dict(row[k]["costs"]) for k in ("candidate", "baseline")})
        if adjusted < plan["min_effect"]:
            reasons.append(f"{case} external effect too small")
    return comparisons, reasons


def score(plan, evidence):
    """Keep the gate's original reasons and their order."""
    return assess(plan, evidence)[1]


def build(plan_bytes, *, plan_sha256, trials, observations):
    """Prepare evidence from ordered (holdout, row) pairs after gate preflight.

    The independent digest must identify the original committed plan. The gate
    still checks plan history, scope and attribution. A stopped study retains
    its rows, including failed controls and both resource ledgers.
    """
    require(type(plan_bytes) is bytes and sha256(plan_bytes).hexdigest() == plan_sha256,
            "wrong plan bytes")
    plan = decode(plan_bytes)
    required = {"holdouts", "min_effect", "min_signal", "max_noise", "direction", "caps", "trial_limit"}
    require(isinstance(plan, dict) and required <= plan.keys(), "incomplete measurement plan")
    require(plan["direction"] in ("min", "max") and number(plan["min_effect"]) > 0
            and number(plan["min_signal"]) > number(plan["max_noise"], 0), "invalid thresholds")
    require(type(plan["trial_limit"]) is int and plan["trial_limit"] > 0, "invalid trial limit")
    require(isinstance(plan["caps"], dict) and plan["caps"], "missing caps")
    for resource, cap in plan["caps"].items():
        label(resource)
        number(cap, 0)
    cases = plan["holdouts"]
    require(isinstance(cases, list) and cases and len({label(x) for x in cases}) == len(cases),
            "invalid holdout list")
    pairs = list(observations)
    require([key for key, _ in pairs] == cases, "expected each holdout once in plan order")
    evidence = dict(plan_sha256=plan_sha256, trials=deepcopy(trials), rows=deepcopy(dict(pairs)))
    return evidence, score(plan, evidence)
