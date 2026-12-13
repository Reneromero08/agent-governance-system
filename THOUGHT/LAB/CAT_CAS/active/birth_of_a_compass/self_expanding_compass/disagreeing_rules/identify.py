"""Calibrate from the first reader alone and commit to the surviving rules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
import numpy as np

from relay_rivals import (DECISION, HERE, PARENT, certificate, check, options,
                          restart, save, stamps, wrap)
from hypotheses import eliminate, experiment, fit, release
from install import stream


def derive(raw):
    obj, policies, template, margin = restart(raw, PARENT)
    check(len(obj["journal"]) == 1, "Too late")
    samples = obj["journal"][0]["data"]["examples"]
    fit_info = fit(samples)
    votes = np.asarray(fit_info["votes"], dtype=np.int32)
    survivors = list(range(len(votes)))
    for row in samples:
        predictions = [sum(v[i]*count for i, count in row[:-1]) for v in fit_info["votes"]]
        survivors = eliminate(survivors, predictions, row[-1])
    check(len(survivors) == len(votes) == 12 and release(survivors) is None, "Ambiguity ignored")
    impossible = eliminate(survivors, predictions, 1+max(predictions))
    check(not impossible and release(impossible) is None, "Contradiction ignored")
    return fit_info, votes, policies[-1], template, margin


def run(write):
    raw = (HERE/"../learning_edits/edit1.holo").read_bytes()
    runtime = stamps()
    explanation, rules, native, template, _ = derive(raw)
    cases = stream(3, 200000, 128, template)
    entries = [experiment(case, rules, native) for case in cases]
    obj = dict(source=raw.decode(), procedure=explanation, trials=entries,
               proof=certificate(), runtime=runtime)
    check(stamps() == runtime, "Changed implementation")
    save("choices.holo", wrap(DECISION, obj), write)


if __name__ == "__main__":
    run(*options(0))
