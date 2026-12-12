"""Independent scoring after discovery. The training panel is never a target oracle.

FRAME: readout
OFF-FRAME: the scorer resolves pair equalities only after probes freeze.
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_distinction
CORE_TARGET: held-out relational prediction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibration, no unrestricted complexity result
"""

from collections import Counter
from itertools import combinations, product
from math import prod

from observer import Discovery, Signature, classes, stable, words
from world import Audit, COS, Rows, World, panel, pilot

Rule = tuple[int, tuple[int, ...]]


def equality(rows: Rows, left: int, right: int) -> Signature:
    return tuple(1 if row[left] == row[right] else -1 for row in rows)


def predict(rule: Rule, readings: tuple[int, ...]) -> int:
    sign, selected = rule
    return sign * prod(readings[i] for i in selected)


def fit(columns: list[Signature], target: Signature) -> Rule | None:
    """Smallest signed product fitting all labeled calibration rows (binary affine)."""
    for length in range(len(columns) + 1):
        for indices in combinations(range(len(columns)), length):
            for sign in (1, -1):
                rule = sign, indices
                if all(predict(rule, tuple(col[i] for col in columns)) == label
                       for i, label in enumerate(target)):
                    return rule
    return None


def score(world: World, frozen: list[Discovery], audit: Audit) -> dict:
    """Re-execute all programs over the full cube. Reject tape or reflection leaks."""
    states = world.states
    reader = panel(world, states, audit)
    replay = []
    for probe in frozen:
        column = stable(reader, probe.word, len(states))
        if column is None or column != column[::-1]:
            raise RuntimeError("Probe failed dirty independence or reflection symmetry")
        if tuple(column[states.index(row)] for row in world.train) != probe.column:
            raise RuntimeError("Discovery transcript did not replay")
        replay.append(column)

    fitted = 0
    correct = 0
    pairs = list(combinations(range(len(states[0])), 2))
    indices = [states.index(row) for row in world.test]
    for pair in pairs:
        rule = fit([probe.column for probe in frozen], equality(world.train, *pair))
        if rule is not None:
            fitted += 1
            correct += sum(predict(rule, tuple(col[i] for col in replay)) == label
                           for i, label in zip(indices, equality(world.test, *pair), strict=True))
    possible = len(pairs)*len(indices)
    groups = classes(replay)
    return {"classes": groups, "rules_fitted": fitted, "test_correct": correct,
            "test_total": possible, "complete": groups == len(states)//2 and correct == possible}


def single_read_ceiling(states: Rows) -> dict:
    # Every word leaves A with coefficient 1. U/u add an evolving D that
    # depends only on B, C, initial D. Thus this superset covers arbitrary length.
    signatures = set()
    for k, l, m in product(range(4), repeat=3):
        values = [{COS[(a + k*b + l*c + m*dirty) % 4] for dirty in range(4)}
                  for a, b, c in states]
        if all(len(v) == 1 for v in values):
            signatures.add(tuple(next(iter(v)) for v in values))
    target = equality(states, 1, 2)

    def best_classifier(column):
        return sum(max(Counter(label for reading, label in zip(column, target)
                               if reading == value).values()) for value in set(column))

    return {"coefficient_triples": 64, "stable_signatures": len(signatures),
            "best_correct_of_8": max(map(best_classifier, signatures))}


def pilot_result(audit: Audit) -> dict:
    """Replay the original depth sweeps and then infer the downstream rule."""
    world = pilot()
    sensor = panel(world, world.train, audit)
    buttons = tuple(world.buttons)
    learned = []
    stages = []
    for depth in (3, 2):
        vocab = buttons + tuple(probe.word for probe in learned)
        history = [probe.column for probe in learned]
        best = classes(history)
        selected = None
        count = 0
        for length in range(1, depth+1):
            for word in words(vocab, length):
                count += 1
                column = stable(sensor, word, len(world.train))
                if column is not None and classes(history + [column]) > best:
                    best = classes(history + [column])
                    selected = Discovery(word, column, best, 0)
            if selected:
                break
        if selected is None:
            raise RuntimeError("No distinguishing probe")
        learned.append(selected)
        stages.append({"word": selected.word, "proposals": count,
                       "training_readings": selected.column})

    first, second = learned
    rule = fit([first.column, second.column], equality(world.train, 1, 2))
    if rule is None:
        raise RuntimeError("No downstream rule fits the teaching examples")
    reader = panel(world, world.states, audit)
    base = stable(reader, "", 8)
    left = stable(reader, first.word, 8)
    right = stable(reader, second.word, 8)
    # Moving the route after the coupling keeps the restoration contract
    # but destroys the second distinction.
    late = stable(reader, first.word + "S", 8)
    if any(col is None for col in (base, left, right, late)):
        raise RuntimeError("Unstable calibration")
    late_correct = sum(predict(rule, pair) == truth
                       for pair, truth in zip(zip(left, late), equality(world.states, 1, 2)))
    blind = panel(world, world.states, audit, disconnected=True)
    disconnected = [stable(blind, probe.word, 8) for probe in learned]
    if any(col is None for col in disconnected):
        raise RuntimeError("Disconnected null became tape dependent")

    held = panel(world, world.test, audit)
    correct = 0
    for i, label in enumerate(equality(world.test, 1, 2)):
        for x, y in product(range(4), repeat=2):
            values = held(first.word, i, x), held(second.word, i, y)
            correct += predict(rule, values) == label

    return {"stages": stages, "classes": [classes([base]), classes([left]), classes([left, right])],
            "fitted_sign_and_indices": rule, "held_out_states": len(world.test),
            "correct_of_80": correct, "late_swap_correct_of_8": late_correct,
            "disconnected_classes": classes(disconnected),
            "single_read": single_read_ceiling(world.states),
            "table": [{"rotors": "".join("+" if v == 1 else "-" for v in state),
                       "teach": state in world.train, "readings": [a, b],
                       "predicted_equal": predict(rule, (a, b)) == 1}
                      for state, a, b in zip(world.states, left, right, strict=True)],
            "verification": score(world, learned, audit)}
