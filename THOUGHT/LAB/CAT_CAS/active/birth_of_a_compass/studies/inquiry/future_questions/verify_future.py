"""Check exact normal equations, held-out loss differences and live Lean proof dependencies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from collections import defaultdict
from fractions import Fraction as F
import json
import subprocess

from branching import HOME, digest, read, require
from bank import model
from assess import cells
from matched import UNIT
from CAT_CAS._lib.compass_measurements import COMPASS, Measurements

EXPECTED = ("upper", "earliest", "included", "same_pool", "same_future", "two_rules", "after_drop", "release_code")


def verify_lean():
    source = HOME/"Horizon.lean"
    kernel = subprocess.run(["lean", str(source)], capture_output=True, text=True, timeout=60, check=True)
    output = kernel.stdout.strip().splitlines()
    for line, name in zip(output, EXPECTED, strict=True):
        prefix = "'Horizon."+name+"' depends on axioms: "
        require(line.startswith(prefix), "Missing theorem report")
        deps = line.removeprefix(prefix)
        require(deps.startswith("[") and deps.endswith("]") and
                set(deps[1:-1].split(", ")) <= {"propext", "Classical.choice", "Quot.sound"},
                "Unapproved dependencies")
    print("Lean checked", len(output), "statements", digest(source))


def costs(c, goal):
    if goal == "blind":
        return [F(len([k for k in range(96) if z[c["d"]-1] & 2**k]), c["n"] or 1)
                for z in c["aliases"]]
    return [F(sum(v[0]+v[1] for v in outcomes), UNIT) for outcomes in c["scores"]]


def verify_training(fit):
    data = cells("train")
    for g in ("blind", "error"):
        goal = fit["targets"][g]
        baselines = {p: F() for p in ("random", "challenge", "split", "one_before")}
        grads = {}
        for d in range(4):
            w = goal["weights"][str(d)]
            grads[d] = [value*256**2*16**2*10**6 for value in w["numerators"]]
        for c in data:
            y = costs(c, g)
            for method in baselines:
                option = {"random": "q", "one_before": "challenge" if c["d"] == 1 else "split"}.get(method, method)
                baselines[method] += y[c[option]]
            target = [int(v*10**6+F(1, 2)) for v in y]
            for d in [0, c["d"]]:
                w = goal["weights"][str(d)]
                residual = [10**6*sum(b*z for b, z in zip(w["numerators"], x, strict=True))-a*w["denominator"]
                            for x, a in zip(c["x"], target, strict=True)]
                # The centered residuals sum to zero, so raw features work here.
                total = sum(residual)
                for j in range(5):
                    grads[d][j] += 16*sum((16*v-total)*x[j] for v, x in zip(residual, c["x"], strict=True))
        require(all(not any(r) for r in grads.values()), "Frozen coefficients are not stationary")
        require(min(baselines, key=baselines.get) == goal["best"] and
                {k: float(v/len(data)) for k, v in baselines.items()} == goal["fixed"], "Fixed training comparator")


def verify_assessment(fit):
    report = read("results.json")
    data = cells("test")
    decisions = map(json.loads, (HOME/"choices.jsonl").read_bytes().splitlines())
    differences, residuals = defaultdict(list), defaultdict(list)
    for c, decision in zip(data, decisions, strict=True):
        require(all(c[k] == decision[k] for k in ("s", "t", "d")), "Choice row mismatch")
        picks = decision["picks"]
        require([picks[k] for k in ("challenge", "random", "split", "one_before")] ==
                [c["challenge"], c["q"], c["split"], c["challenge"] if c["d"] == 1 else c["split"]],
                "Different comparator")
        for g in ("blind", "error"):
            targets = costs(c, g)
            for name, k in (("learned", c["d"]), ("rotated", c["d"]%3+1), ("pooled", 0)):
                w = fit["targets"][g]["weights"][str(k)]
                predicted = [F(sum(v*a for v, a in zip(w["numerators"], x, strict=True)), w["denominator"])
                             for x in c["x"]]
                j = min([(c["q"]+b)%16 for b in range(16)], key=predicted.__getitem__)
                require(j == picks[g+"_"+name], "Decision mismatch")
                if c["d"] > 1:
                    err = [p-y for p, y in zip(predicted, targets, strict=True)]
                    residuals[g, name].append(sum(v*v for v in err)/16-(sum(err)/16)**2)
            for ref in report["criteria"][g]["control"]:
                delta = targets[picks[g+"_learned"]]-targets[picks[ref]]
                differences[g, ref].append(delta)
    for (g, name), values in residuals.items():
        require(float(sum(values)/len(values)) == report["groups"]["later"]["mse"][g][name], "MSE drift")
    for (g, ref), values in differences.items():
        require(float(sum(values)/len(values)) == report["criteria"][g]["control"][ref]["delta"],
                "Test difference drift")
    print("All eight fits and primary control differences verified")


def verify_inputs():
    sources = Measurements()
    for name in ("results.json", "clock.json", "train_audit.json"):
        sources.record(COMPASS/HOME.name/name, digest(HOME/name))
    sources.verify()
    print("Evidence graph verified")


def verify():
    verify_inputs()
    verify_lean()
    fit = model()
    verify_training(fit)
    verify_assessment(fit)
