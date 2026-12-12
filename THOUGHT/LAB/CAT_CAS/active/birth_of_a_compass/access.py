"""Exploratory follow-up on selecting a single new reference port.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B access.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: identify missing access when an informative channel is scarce
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-rotor routing blocks with supplied instruments
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from random import Random

import numpy as np

from compass_eval import check_answers, references, verify_panel
from compass_policy import Table, certificates, consistent, distributions, priority
from compass_world import (AXES, GROUP, HERE, IDS, N, READINGS, STATES, Audit, Case,
                           draw, input_reading, menu_key, panel, sense_port, witness_values)
from run import SEEDS, SIZE, compare, digests, mean, receipt


def exclusions():
    seen = set()
    for split in ("source", "recipient", "test"):
        rng = Random(SEEDS[split])
        for _ in range(SIZE):
            draw(rng, seen)
    return seen


def blocked(rng, seen, block_size):
    """Preserve the specified partition. Further disconnections are allowed."""
    while True:
        block = set(rng.sample(AXES, block_size))
        pool = [j for j, a in enumerate(GROUP)
                if all(abs(a[i])-1 in block for i in block)]
        routes = tuple(rng.sample(pool, 4))
        key = menu_key(routes)
        if key not in seen:
            seen.add(key)
            m, x = rng.randrange(N), rng.randrange(len(STATES))
            return Case(routes, m, x), rng.choice(references(x))


def links(routes):
    counts = np.zeros((4, 4), dtype=int)
    for a in routes:
        edges = np.zeros_like(counts)
        for i, v in enumerate(GROUP[a]):
            j = abs(v)-1
            if i != j:
                edges[i, j] = edges[j, i] = 1
        counts += edges
    return counts


def choices(routes, predictions, targets, table):
    """Rows are candidate reference ports. Columns are the requested ports."""
    counts = links(routes)
    connected = np.linalg.matrix_power(np.eye(4, dtype=int) + counts, 3) > 0
    np.fill_diagonal(connected, False)
    expected = []
    for j in AXES:
        means, mass = distributions(predictions[:, j], targets)
        expected.append(mass @ (abs(means) == 1))
    scores = {
        "learned": np.array([[table.score((int(n),)) for n in row] for row in counts]),
        "random": np.zeros((4, 4)),
        "max_links": counts.copy(),
        "same_component": connected.astype(float),
        "planner": np.array(expected),
    }
    for values in scores.values():
        np.fill_diagonal(values, -1)
    return {k: priority(v) for k, v in scores.items()}, counts


def evaluate(w, ref, table, audit):
    x = input_reading(audit, w)
    old = panel(audit, w)
    verify_panel(w, x, old)
    family = IDS[consistent(w.routes, old)]
    targets = READINGS[x, family]
    if np.any(certificates(targets)):
        raise ValueError("Unexpected signed orientation before access")
    predicted = READINGS[ref, family]
    policies, counts = choices(w.routes, predicted, targets, table)
    # A full counterfactual panel for the evaluator. Each arm receives just
    # the selected scalar for its question. Other columns never filter it.
    measured = np.array([sense_port(audit, GROUP[w.secret], STATES[ref], j) for j in AXES])
    if x == ref or ref not in references(x) or not np.array_equal(
            measured, READINGS[ref, w.secret]):
        raise ValueError("Invalid reference reading")
    truth = np.array(witness_values(w)[6:])
    matches = predicted == measured
    rewards = []
    for j in AXES:
        answer = certificates(targets[matches[:, j]])
        check_answers(answer, truth)
        rewards.append(abs(answer))
    rewards = np.stack(rewards)
    values = {k: (p*rewards).sum(axis=0) for k, p in policies.items()}
    values["any_single"] = np.where(np.eye(4, dtype=bool), 0, rewards).max(axis=0)
    all_three = []
    witnesses = {}
    for i in AXES:
        keep = matches[:, np.arange(4) != i].all(axis=1)
        column = targets[keep, i]
        answer = certificates(column)
        check_answers(answer, truth[i])
        all_three.append(int(abs(answer)))
        if answer == 0:
            ids = family[keep]
            opposite = np.flatnonzero(column != column[0])[0]
            witnesses[i] = [int(ids[0]), int(ids[opposite])]
    values["all_three"] = np.array(all_three)
    isolated = counts.sum(axis=0) == 0
    if np.any(values["all_three"][isolated]) or np.any(
            values["all_three"] < values["any_single"]):
        raise ValueError("Inconsistent access bound")
    examples = [((int(counts[i, j]),), rewards[j, i]) for i in AXES for j in AXES if j != i]
    return values, examples, isolated, witnesses


def test_split(seed, block_size, seen, table, boot):
    rng, audit = Random(seed), Audit()
    samples, isolated, records = defaultdict(list), [], []
    for _ in range(SIZE):
        case, ref = blocked(rng, seen, block_size)
        values, _, alone, witnesses = evaluate(case, ref, table, audit)
        for k, v in values.items():
            samples[k].append(v)
        isolated.append(alone)
        records.append([case.routes, case.state, ref, case.secret, witnesses])
    data = {k: np.array(v) for k, v in samples.items()}
    isolated = np.array(isolated)
    stats = {}
    for label, keep in (("all", np.ones_like(isolated)), ("isolated", isolated),
                        ("connected_to_another", ~isolated)):
        stats[label] = {"questions": int(keep.sum()), "rates": {
            k: mean(v[keep]) if keep.any() else None for k, v in data.items()}}
    stats["learned_minus"] = {k: compare(data["learned"], data[k], boot)
                              for k in ("random", "max_links", "same_component", "planner")}
    stats["seed"] = seed
    stats["tape"] = receipt(audit)
    return stats, records


def sweep_access():
    seen = exclusions()
    rng, audit, table = Random(31101), Audit(), Table()
    for _ in range(128):
        w, ref = blocked(rng, seen, 2)
        _, rows, _, _ = evaluate(w, ref, table, audit)
        table.fit(rows)
    boot = np.random.default_rng(31104).integers(SIZE, size=(4000, SIZE))
    report = {"training_seed": 31101, "training_tape": receipt(audit),
              "training_counts": table.export(), "sha256": digests()}
    for name in ("FOLLOWUP.md", "access.py"):
        report["sha256"][name] = sha256((HERE / name).read_bytes()).hexdigest()
    traces = []
    for label, seed, size in (("two_plus_two", 31102, 2), ("one_plus_three", 31103, 1)):
        report[label], records = test_split(seed, size, seen, table, boot)
        traces.extend([[label, *r] for r in records])
    if len(seen) != 5*SIZE + 128 or table.export() != report["training_counts"]:
        raise ValueError("Overlapping menus or table changed during evaluation")
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in traces)
    report["trace_sha256"] = sha256(data.encode()).hexdigest()
    return report, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report, traces = sweep_access()
    print("Training counts", report["training_counts"])
    for split in ("two_plus_two", "one_plus_three"):
        print(split, report[split]["all"], "isolated", report[split]["isolated"])
    for name, data in (("access_results.json", json.dumps(report, indent=2) + "\n"),
                       ("access_records.jsonl", traces)):
        if args.write:
            (HERE / name).write_bytes(data.encode())
        if args.check and (HERE / name).read_bytes() != data.encode():
            raise SystemExit(f"{name} differs from replay")
    if args.check:
        print("Access report and per-menu records match byte for byte.")


if __name__ == "__main__":
    main()
