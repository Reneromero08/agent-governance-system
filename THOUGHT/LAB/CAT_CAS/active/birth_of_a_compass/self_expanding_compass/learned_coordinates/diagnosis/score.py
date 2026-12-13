"""Score the locked banks and all policies before interpreting any observed differences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from shared import HOME, archive, check, hashes, mode, read, retain
from commission import ARMS, BANKS, PROPOSALS
from propose import FORECAST, validate
from analysis_rules import analyze
from measure import census, evaluate
from panels import prepare, public

CERTIFICATES = "d53764ec537c7f30e02051f12f54b9a7867dc0558ddd7f0a93babc51848f0d64"


def run(write):
    archive()
    inputs = hashes("certificates.json", "analysis_rules.py", "measure.py", "score.py",
                    "../../evaluation.py", "../../reader.py", "PROTOCOL.md")
    data = read("forecasts.json", FORECAST)
    plans = read("proposals.json", PROPOSALS)["plans"]
    receipt = read("certificates.json", CERTIFICATES)
    cases, _, initial = prepare()
    check(cases == data["cases"], "Case order")
    validate(data, public(cases, initial), plans)
    rows = data["rows"]
    limits = [census(c, r) for c, r in zip(cases, rows, strict=True)]
    outcomes, bindings = {}, {}
    for m in ARMS:
        raw = (HOME/BANKS[m]).read_bytes()
        outcomes[m], bindings[m] = evaluate(cases, raw, receipt["histories"][-1][m], limits)
        print("Assessed", m, flush=True)
    actual = [r for group in outcomes.values() for r in group]
    controls = dict(copies=sum(r["copies"] for r in actual),
                    false_splits=sum(r["false_splits"] for r in actual),
                    sealed=sum(r["sealed"] for r in actual),
                    sealed_installs=sum(r["installed"] for r in actual if r["sealed"]),
                    twins=48, exhaustive_subsets=sum(t["subsets"] for t in limits),
                    verified=sum(r["installed"] for r in actual))
    check(controls["verified"] == receipt["proof"]["all_installed"] and
          controls["copies"] == 4*352*3 and controls["sealed"] == 88*3 and
          controls["false_splits"] == controls["sealed_installs"] == 0, "Control failure")
    results = analyze(cases, rows, plans, outcomes, receipt, limits)
    report = dict(**results, cases=cases, limits=limits, outcomes=outcomes,
                  bindings=bindings, controls=controls, hashes=inputs)
    check(hashes(*inputs) == inputs, "Scoring inputs changed")
    print("Scores", retain("scores.json", report, write), flush=True)
    print(results["verdict"], controls, flush=True)


if __name__ == "__main__":
    run(mode())
