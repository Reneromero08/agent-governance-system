"""Verification and boundary calibration. Truth enters only on this side.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: test signed certificates, foresight and a missing reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: complete enumeration of a finite observation family
"""
from itertools import combinations

import numpy as np

from compass_policy import (OPTIONS, certificates, consistent, distributions,
                            greedy_second, priority, responses)
from compass_world import (CONJ, GROUP, IDS, INDEX, INV, MULT, N, PAIR_VALUES, PROBES,
                           QUESTIONS, READINGS, STATES, predict, sense, witness_values)


def check_answers(answers, truth):
    if np.any((answers != 0) & (answers != truth)):
        raise ValueError("False certificate")


def verify_panel(case, x, observed):
    if (x != case.state or len(observed) != len(case.routes)
            or not all(CONJ[a, case.secret] == b for a, b in zip(case.routes, observed))):
        raise ValueError("Panel disagrees with private world")


def score(case, x, observed, plans):
    """Score every allowed choice on common data, using only its own entries."""
    verify_panel(case, x, observed)
    truth = np.array(witness_values(case)[:6])
    rewards, outcomes = {}, {}
    for h, choices in OPTIONS.items():
        rows = []
        for pick in choices:
            mask = consistent([case.routes[j] for j in pick], [observed[j] for j in pick])
            answer = certificates(PAIR_VALUES[x, mask])
            check_answers(answer, truth)
            rows.append(answer)
        outcomes[h] = np.stack(rows)
        rewards[h] = {name: (weights * np.abs(outcomes[h])).sum(axis=0)
                      for name, weights in plans[h].weights.items()}

    first = plans[1].weights["question_information"]
    greedy = np.zeros(len(QUESTIONS))
    for i in range(4):
        second = greedy_second(case.routes, x, i, observed[i])
        for j in range(4):
            if i == j:
                continue
            k = OPTIONS[2].index(tuple(sorted((i, j))))
            greedy += first[i] * second[j] * np.abs(outcomes[2][k])
    rewards[2]["adaptive_information"] = greedy
    synergy = ~outcomes[1].any(axis=0) & outcomes[2].any(axis=0)
    zero = plans[1].scores["question_information"].max(axis=0) < 1e-12
    return rewards, outcomes, synergy, synergy & zero


def references(x):
    # c and -c define the same split. Exclude both copies of the query.
    target = STATES[x]
    return [i for i, c in enumerate(STATES) if c[0] == 1
            and c != target and c != tuple(-v for v in target)]


def reference_plan(x, candidates, values):
    """Expected certificates before any paired calibration is observed."""
    rates = []
    for c in references(x):
        codes = READINGS[c, candidates] @ np.array([1, 2, 4, 8])
        means, weights = distributions(codes, values)
        rates.append(weights @ (np.abs(means) == 1))
    return priority(rates)


def boundary(audit, case, x, observed):
    """Use all old evidence. Probe each legal reference for paired evaluation."""
    verify_panel(case, x, observed)
    candidates = IDS[consistent(case.routes, observed)]
    values = np.column_stack((PAIR_VALUES[x, candidates], READINGS[x, candidates]))
    truth = np.array(witness_values(case))
    before = certificates(values)
    check_answers(before, truth)
    if before[6:].any():
        raise ValueError("A route-only measurement broke the global sign symmetry")
    witnesses = {}
    for q in np.flatnonzero(before == 0):
        opposite = np.flatnonzero(values[:, q] != values[0, q])[0]
        witnesses[int(q)] = [int(candidates[0]), int(candidates[opposite])]

    weights = reference_plan(x, candidates, values)
    after = []
    for c in references(x):
        shared = sense(audit, GROUP[case.secret], STATES[c])
        keep = np.all(READINGS[c, candidates] == shared, axis=1)
        if not np.any(candidates[keep] == case.secret):
            raise ValueError("Reference excluded the true frame")
        answer = certificates(values[keep])
        check_answers(answer, truth)
        after.append(answer)
    resolved = np.abs(np.array(after))
    if not np.all(resolved >= np.abs(before)):
        raise ValueError("Previously certified relation lost")
    # Spend the same 16 trials on one previously disclosed calibration input.
    b = CONJ[case.routes[0], case.secret]
    repeat = sense(audit, GROUP[b], PROBES[0])
    projected = READINGS[STATES.index(PROBES[0]), CONJ[case.routes[0], candidates]]
    if not np.all(projected == repeat):
        raise ValueError("Replay changed the family")

    result = {}
    for kind, indices in (("pairs", slice(6)), ("reference", slice(6, 10))):
        unknown = before[indices] == 0
        successes = resolved[:, indices][:, unknown]
        result[kind] = {
            "total": len(unknown),
            "before": int((~unknown).sum()),
            "unresolved": int(unknown.sum()),
            "new_planned": float((weights[:, indices][:, unknown] * successes).sum()),
            "new_random": float(successes.sum()/len(after)),
            "new_replay": 0,
            "new_possible": int(successes.any(axis=0).sum()),
        }
    return result, witnesses


def replay_world24():
    """Independent fixture from the two-action display. Outcomes are known."""
    d = INDEX[(1, 3, 2, -4)]
    left = ((2, 1, 4, 3), (3, -2, 4, 1))
    right = ((4, 3, 2, 1), (-2, 3, -1, -4))
    routes = tuple(int(MULT[d, MULT[INDEX[r], INV[d]]]) for r in left)
    readings = tuple(INDEX[r] for r in right)
    x = STATES.index((1, 1, -1, -1))
    values = PAIR_VALUES[x]
    result = {}
    for n in (0, 1, 2):
        for choice in combinations(range(2), n):
            selected = tuple(routes[i] for i in choice)
            mask = consistent(selected, tuple(readings[i] for i in choice)) if n else IDS >= 0
            scores, _ = responses(predict(selected), values)
            result["".join(str(i+1) for i in choice) or "none"] = {
                "maps": int(mask.sum()),
                "answers": certificates(values[mask]).tolist(),
                "prior_successes_of_384": np.rint(N * scores["planner"]).astype(int).tolist(),
            }
    return result
