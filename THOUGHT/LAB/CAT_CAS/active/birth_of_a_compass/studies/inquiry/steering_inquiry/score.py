"""Reveal the withheld signs only after the decisions and forecast records are frozen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from bank import (ARMS, FILTERS, HOME, blocks, digest, encode, journal, lines, panel,
                  read, seal, source_hashes, word)
from bounds import attainable, fair, initial
from fit import frozen
from learner import ALL, SITES, check, row_patterns

PIN = "16974274f1a0d70299094b1b79cb2fd63dd62c1ec1cd5aea143cf9c33e7327d8"


def validate():
    decision = read("decisions.json")
    check(digest("decisions.json") == PIN and source_hashes(HOME, decision["hashes"]) == decision["hashes"],
          "Changed test decisions")


def evaluate(s, arm, name, attempt, prefix, past_patterns, boards, outcomes, slope):
    gap = attempt["gap"]
    k = FILTERS[name]
    live = initial(prefix[-10:], gap)
    winning = attainable(live, gap, outcomes)
    total, values = attempt["total"], attempt["first"]
    errors = []
    for j in SITES:
        answer = int(boards[0][j] != outcomes[0][j])
        errors.append((total*answer-values[j])**2)
    actions = {}
    for method, record in attempt["methods"].items():
        path = record["path"]
        hit = record["label"] is not None
        check(not hit or record["label"] == int(not k & gap), "False certainty")
        check(hit or len(path) == 4, "Inconsistent abstention")
        check(not hit or winning, "Impossible reported success")
        actions[method] = dict(solved=int(hit), cost=len(path),
                               all_tied=sum(int(step["ties"] == 16) for step in path),
                               unique=sum(int(step["ties"] == 1) for step in path))
    point = dict(s=s, arm=arm, name=name, n=len(prefix), gap=gap, live=[b.bit_count() for b in live],
                 winning=winning, brier=sum(errors)/(16*total**2), actions=actions)
    if arm == "fair":
        point["fair"] = fair(live, gap, boards, k, prefix, past_patterns, slope)
    return point


def compare(write=False):
    validate()
    slope = frozen()
    output = []
    for (s, rows), item in zip(blocks(), lines("decisions.jsonl"), strict=True):
        check(s == item["s"], "Misaligned predictions")
        views = [panel(s, r) for r in rows[92:96]]
        boards = [v.table for v in views]
        patterns = [row_patterns(panel(s, r).table) for r in rows[16:64]]
        for arm in ARMS:
            evidence = item["purchases"][arm]
            outcomes = []
            for r, view in zip(rows[92:96], views, strict=True):
                hidden = word(s, r, arm)
                outcomes.append([view.table[j] ^ (ALL*view.buy(hidden, j)) for j in SITES])
            for name in FILTERS:
                results = item["outcomes"][arm][name]
                for i, attempt in enumerate(results["attempts"]):
                    prefix = evidence[:attempt["n"]]
                    point = evaluate(s, arm, name, attempt, prefix, patterns, boards, outcomes, slope)
                    point.update(primary=i == 0, final=(attempt["n"] == 60))
                    output.append(point)
    seal("scores.jsonl", journal(output), write)
    hashes = source_hashes(HOME, ["decisions.json", "scores.jsonl", "score.py", "bounds.py"])
    seal("scores.json", encode(dict(cases=len(output), hashes=hashes)), write)
    print("Scored", len(output), digest("scores.json"), flush=True)
