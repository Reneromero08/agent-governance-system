"""Train, freeze, replay and audit The Birth of a Compass.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: reusable direction, foresight and calibrated abstention
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-rotor observer
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random

import numpy as np

from compass_eval import boundary, replay_world24, score, verify_panel
from compass_policy import OPTIONS, Table, decide, training_rows
from compass_world import (Audit, HERE, N, QUESTIONS, draw,
                           input_reading, panel, recode)

SIZE = 256
SEEDS = dict(source=31001, recipient=31002, test=31003, frames=31004,
             shuffle=31005, bootstrap=31006)


def train(audit, seen, which):
    rng = Random(SEEDS[which])
    noise = Random(SEEDS["shuffle"])
    table, shuffled = Table(), Table()
    for i in range(SIZE):
        w = draw(rng, seen)
        x = input_reading(audit, w)
        measured = panel(audit, w)
        verify_panel(w, x, measured)
        for h in OPTIONS:
            rows = training_rows(w.routes, x, measured, h)
            table.fit(rows)
            if which == "source":
                labels = [r for _, r in rows]
                noise.shuffle(labels)
                shuffled.fit(zip([k for k, _ in rows], labels, strict=True))
        if i == 7:
            few = Table.restore(table.export())
    return table, few, shuffled


def decisions(case, x, models):
    return {h: decide(case.routes, x, h, models) for h in OPTIONS}


def transfer(audit, w, plans, outcomes, rng, models):
    order = rng.sample(range(4), 4)
    other, qmap = recode(w, rng.randrange(N), rng.randrange(N), order)
    x = input_reading(audit, other)
    moved = decisions(other, x, models)
    measured = panel(audit, other)
    rewards, results, _, _ = score(other, x, measured, moved)
    flips = {}
    for h, choices in OPTIONS.items():
        rows = [choices.index(tuple(sorted(order.index(i) for i in choice))) for choice in choices]
        selection = np.ix_(rows, qmap)
        if not np.array_equal(abs(outcomes[h]), abs(results[h][selection])):
            raise ValueError("Recoding changed attainable certificates")
        # Rotating the question INDEX is deliberately frame dependent.
        flips[h] = {}
        for name, old in plans[h].weights.items():
            if name != "wrong_question":
                new = moved[h].weights[name][selection]
                flips[h][name] = int((new != old).any(axis=0).sum())
    return flips, rewards


def display_case(w, x, i, observed, plans, outcomes, hard, strict):
    return {
        "index": i, "routes": list(w.routes), "state": x, "measured": list(observed),
        "secret_for_verification": w.secret,
        "synergy": np.flatnonzero(hard).tolist(),
        "zero_information_synergy": np.flatnonzero(strict).tolist(),
        "licensed_answers": {h: out.tolist() for h, out in outcomes.items()},
        "learned_choices": {
            h: [np.flatnonzero(col).tolist() for col in plan.weights["learned"].T]
            for h, plan in plans.items()
        },
    }


def mean(a):
    return round(float(np.mean(a)), 8)


def compare(a, b, boot):
    delta = (a-b).mean(axis=1)
    estimates = delta[boot].mean(axis=1)
    lo, hi = np.percentile(estimates, (2.5, 97.5))
    return {"delta": mean(delta), "interval": [round(float(v), 8) for v in (lo, hi)],
            "wins_ties_losses": [int(f(delta.round(10), 0).sum())
                                 for f in (np.greater, np.equal, np.less)]}


def summarize(samples, masks, boot):
    data = {k: np.array(v) for k, v in samples.items()}
    result = {
        "rates": {k: mean(v) for k, v in data.items()},
        "learned_minus": {k: compare(data["learned"], data[k], boot)
                          for k in ("random", "blind", "small_orbit", "recipient_8",
                                    "wrong_question", "planner", "question_information")},
    }
    for label, mask in masks.items():
        keep = np.array(mask, dtype=bool)
        result[label] = {"count": int(keep.sum()), "rates": {
            k: mean(v[keep]) if keep.any() else None for k, v in data.items()}}
    return result


def receipt(audit):
    if audit.pre.digest() != audit.post.digest() or audit.calls != audit.disturbed:
        raise ValueError("Incomplete restoration or untouched borrowed cells")
    return {"calls": audit.calls, "disturbed": audit.disturbed,
            "moves_including_inverse": audit.moves, "pre": audit.pre.hexdigest(),
            "post": audit.post.hexdigest()}


def digests():
    files = [HERE / name for name in ("PROTOCOL.md", "run.py", "compass_world.py",
                                      "compass_policy.py", "compass_eval.py")]
    files += [HERE.parent / "birth_of_a_distinction/world.py", HERE.parents[2] / "_lib/formula.py"]
    return {str(f.relative_to(HERE.parents[2])): sha256(f.read_bytes()).hexdigest()
            for f in files}


def sweep():
    seen = set()
    training, evaluation, renamed, anchors = Audit(), Audit(), Audit(), Audit()
    source, _, noise = train(training, seen, "source")
    native, few, _ = train(training, seen, "recipient")
    # Only the learned counts travel. Use a new instance in the second frame.
    models = {"learned": source, "shuffled": noise, "recipient_8": few, "recipient": native}
    packet = json.dumps(source.export())
    second = dict(models, learned=Table.restore(json.loads(packet)))
    target, frame = Random(SEEDS["test"]), Random(SEEDS["frames"])
    stats = {h: defaultdict(list) for h in OPTIONS}
    prior = {h: defaultdict(list) for h in OPTIONS}
    diagnostics = {h: Counter() for h in OPTIONS}
    changes = {h: Counter() for h in OPTIONS}
    imported = {h: defaultdict(list) for h in OPTIONS}
    masks = defaultdict(list)
    extra = defaultdict(Counter)
    records = []

    for i in range(SIZE):
        w = draw(target, seen)
        x = input_reading(evaluation, w)
        plans = decisions(w, x, models)
        observed = panel(evaluation, w)
        rewards, outcomes, hard, strict = score(w, x, observed, plans)
        flips, moved = transfer(renamed, w, plans, outcomes, frame, second)
        summary, witnesses = boundary(anchors, w, x, observed)
        for k, values in summary.items():
            extra[k].update(values)
        row = display_case(w, x, i, observed, plans, outcomes, hard, strict)
        row["conflicting_maps"] = witnesses
        records.append(row)
        masks["synergy"].append(hard)
        masks["zero_information_synergy"].append(strict)
        # Post-run diagnostic. Keep the full denominator, including cases
        # that no pair policy can solve, alongside the predeclared subset.
        masks["zero_information_all"].append(
            plans[1].scores["question_information"].max(axis=0) < 1e-12)
        for h, plan in plans.items():
            changes[h].update(flips[h])
            for name, values in rewards[h].items():
                stats[h][name].append(values)
            for name, weights in plan.weights.items():
                prior[h][name].append((weights * plan.scores["planner"]).sum(axis=0))
            for name in ("learned", "recipient", "recipient_8"):
                imported[h][name].append(moved[h][name])
            d = diagnostics[h]
            d["grad_floor"] += plan.floor_count
            d["scores"] += len(OPTIONS[h])*6
            d["projector_violations_1e-10"] += int(plan.projector_error > 1e-10)
            d["cosine_eigen_choice_differences"] += int(np.any(
                plan.weights["cosine"] != plan.weights["eigenalignment"], axis=0).sum())
            for name in ("learned", "planner"):
                d[name+"_tied"] += int(((plan.weights[name] > 0).sum(axis=0) > 1).sum())
    if len(seen) != 3*SIZE or source.export() != second["learned"].export():
        raise ValueError("Split overlap or altered training state")
    if any(changes[h]["learned"] for h in OPTIONS):
        raise ValueError("The learned policy changed under a signed recoding")
    boot = np.random.default_rng(SEEDS["bootstrap"]).integers(SIZE, size=(4000, SIZE))
    traces = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records)
    report = {
        "seeds": SEEDS, "menus_per_split": SIZE, "unique_menus": len(seen),
        "questions_per_budget": SIZE*6, "question_order": QUESTIONS,
        "choices": OPTIONS, "world_24": replay_world24(), "sha256": digests(),
        "records_sha256": sha256(traces.encode()).hexdigest(),
        "source_counts": source.export(),
        "test": {h: summarize(stats[h], masks if h == 2 else {}, boot) for h in OPTIONS},
        "supplementary_uniform_prior": {
            h: {name: mean(rows) for name, rows in prior[h].items()} for h in OPTIONS},
        "diagnostics": diagnostics,
        "transfer": {
            "changed_choice_distributions": changes,
            "recipient_frame_rates": {h: {k: mean(v) for k, v in imported[h].items()}
                                      for h in OPTIONS},
        },
        "boundary": {group: {k: round(v, 8) for k, v in counts.items()}
                     for group, counts in extra.items()},
        "tape": {name: receipt(audit) for name, audit in
                 zip(("training", "test", "recoded", "boundary"),
                     (training, evaluation, renamed, anchors), strict=True)},
    }
    return report, traces


def show(report):
    one, two = (report["test"][h]["rates"] for h in OPTIONS)
    print(f"{'Fraction certified':26} {'one':>8} {'two':>8}")
    for name in two:
        first = f"{one[name]:.2%}" if name in one else "-"
        print(f"{name:26} {first:>8} {two[name]:8.2%}")
    for k in ("synergy", "zero_information_synergy"):
        print(k, report["test"][2][k])
    print("Boundary", report["boundary"])
    print("Tape trials", sum(r["calls"] for r in report["tape"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Replay the World 24 calculation")
    modes.add_argument("--write", action="store_true", help="Save the full sweep beside this file")
    modes.add_argument("--check", action="store_true", help="Require identical report and trace")
    args = parser.parse_args()
    if args.demo:
        print(json.dumps(replay_world24(), indent=2))
        return
    report, traces = sweep()
    show(report)
    payloads = {"results.json": json.dumps(report, indent=2) + "\n", "records.jsonl": traces}
    for name, data in payloads.items():
        path = HERE / name
        if args.write:
            path.write_bytes(data.encode())
        if args.check and path.read_bytes() != data.encode():
            raise SystemExit(f"{name} differs from replay")
    if args.check:
        print("Report and per-menu records match byte for byte.")


if __name__ == "__main__":
    main()
