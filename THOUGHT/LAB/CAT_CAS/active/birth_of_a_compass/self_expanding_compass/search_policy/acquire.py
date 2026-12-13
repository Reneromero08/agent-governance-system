"""Learn to order restrictions on development receipts while the parent stays frozen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from random import Random

from lineage import DEV, PARENT, check, ident, mode, parent, pins, retain
from market import Bench, diagnose, practice
from search_policy.editor import SEEDS, estimate, fit, infer, search_order

INPUTS = ("PROTOCOL.md", "lineage.py", "market.py", "agenda.py", "editor.py", "acquire.py",
          "../learned_coordinates/closure/successor.holo", "../learned_coordinates/closure/answers.json",
          "../learned_coordinates/closure/compose.py", "../learned_coordinates/discovery/views.py",
          "../learned_coordinates/discovery/native.py", "../ledger.py")


def fixed_programs(counts):
    pred = estimate(counts)
    return dict(deep=(0, list(range(16))), broad=(0, list(range(15, -1, -1))),
                informed=(pred, list(range(16))),
                cheapest=(pred, list(range(0, 16, 2))+list(range(1, 16, 2))))


def study(train, valid, pattern, keep, weights):
    feedback = diagnose(train)
    if not feedback["trigger"]:
        return dict(trigger=False, fits=0, feedback=feedback)
    initial = infer(weights, keep)
    controls = dict(collector=None, frozen=initial, **fixed_programs(feedback["counts"]))
    scores = {k: valid.score(v) for k, v in controls.items()}
    runs, best = [], None
    print("Validation baselines", scores, flush=True)
    for seed in SEEDS:
        subset = Random(seed+30253).sample(train.episodes, 32)
        trial = Bench(subset, pattern)
        order, search = search_order(initial, feedback["counts"], seed, trial)
        random = Bench(subset, pattern)
        null, search_null = search_order(initial, feedback["counts"], seed, random, True)
        check(trial.calls == random.calls and trial.trials == random.trials, "Unmatched exploration")
        control = Bench(valid.episodes, pattern)
        baseline, fixed = fit(weights, keep, order, control, adaptive=False)
        selection = Bench(valid.episodes, pattern)
        winner, adaptive = fit(weights, keep, order, selection)
        counterfactuals = dict(symbolic=order, random=null, fixed=baseline["policy"],
                               prices_only=(order[0], initial[1]),
                               order_only=(initial[0], winner["policy"][1]))
        compared = {k: valid.score(v) for k, v in counterfactuals.items()}
        runs.append(dict(seed=seed, subset=ident([(d.tags, phase) for d, phase in subset]),
                         candidates=search, matched=search_null, adaptive=adaptive, fixed=fixed,
                         score=winner["score"], step=winner["step"], policy=winner["policy"],
                         weights=ident(winner["weights"]), controls=counterfactuals, scores=compared,
                         exploration=trial.usage(), uniform=random.usage(), adaptive_cost=selection.usage(),
                         fixed_cost=control.usage()))
        print("Seed", seed, winner["step"], winner["score"], compared, flush=True)
        if best is None or (winner["score"], -winner["step"]) > (best["score"], -best["step"]):
            best = dict(winner, seed=seed)
    return dict(trigger=True, fits=len(runs), selected=best, runs=runs, controls=controls,
                scores=scores, feedback=feedback, initial=ident(weights),
                diagnostic=train.usage(), comparisons=valid.usage())


def run(write):
    before = pins(*INPUTS)
    pattern, keep, weights = parent()
    data = practice()
    check(len(data) == 96 and before[INPUTS[6]] == PARENT and before[INPUTS[7]] == DEV,
          "Wrong source run")
    fitting = Bench([(d, j) for i, d in enumerate(data) if i%4 != 3 for j in (0, 1)], pattern)
    validation = Bench([(d, j) for i, d in enumerate(data) if i%4 == 3 for j in (0, 1)], pattern)
    clean = Bench([(d, j) for d in data if d.dim < 2 for j in (0, 1)], pattern)
    quiet = study(clean, None, pattern, keep, weights)
    check(clean.episodes and not quiet["trigger"] and not quiet["fits"], "Unexpected edit")
    result = study(fitting, validation, pattern, keep, weights)
    check(result["trigger"] and result["fits"] == 5, "No diagnostic signal")
    record = dict(hashes=before, quiet=quiet, pattern=pattern, combination=keep, **result)
    check(before == pins(*INPUTS), "Learning inputs changed")
    promoted = result["selected"]
    print("Candidate", promoted["seed"], promoted["policy"], promoted["score"],
          retain("training.json", record, write), flush=True)


if __name__ == "__main__":
    run(mode())
