"""Evaluate fixed decisions, all fair answer paths and the lookahead benchmark.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from bank import (ALL, ARMS, FILTERS, HOME, digest, encode, journal, lines, panel, read, seal,
                  source_hashes, word)
from bounds import attainable, fair_policy, ideal, initial, move
from cover import winners
from cover_trials import BASIC, SCHEDULES
from fit import frozen
from fresh import blocks
from learner import Model, check, row_patterns

POLICIES = (*BASIC, "cover", "switch")

PIN = "340a079960b984531d0bcc2c1856e350b23d5242225df6b5b9a283da64c4dd1e"


def validate():
    info = read("actions.json")
    check(digest("actions.json") == PIN and source_hashes(HOME, info["hashes"]) == info["hashes"],
          "Changed follow-up choices")


def causal(live, gap, boards, explain=None, prefix=""):
    if not any(live):
        return 0
    current = boards[4-len(live)]
    targets = [(bits, gap >> j & 1) for j, bits in enumerate(live)]
    choices = winners(targets, current)
    selected = choices[0]
    total = 0
    for bit in (0, 1):
        hit, new = move(live, gap, current[selected] ^ (ALL*bit))
        total += 2**len(new) if hit else causal(new, gap, boards, explain, prefix+str(bit))
    if explain is not None:
        # Only the evaluator uses these continuation values.
        scores = []
        for col in current:
            value = 0
            for failures in (col, ALL ^ col):
                hit, new = move(live, gap, failures)
                value += 2**len(new) if hit else ideal(new, gap, boards)[0]
            scores.append(value)
        if scores[selected] != max(scores):
            explain.append(dict(prefix=prefix, eligible=[v.bit_count() for v in live], chosen=selected,
                                ties=choices, attainable=scores,
                                tied_optimum=any(scores[j] == max(scores) for j in choices)))
    return total


def expected(live, gap, boards, k, past, patterns, slope, mode):
    model = Model.start(past[:12], slope)
    for i, bad in enumerate(past[12:]):
        model = model.observe(patterns[i], bad)
    totals = {m: fair_policy(live, gap, boards, k, past, model, m) for m in BASIC}
    totals["cover"] = causal(live, gap, boards)
    totals["switch"] = totals[mode]
    best, average = ideal(live, gap, boards)
    bound = min(16, sum(bits.bit_count() << (3-i) for i, bits in enumerate(live)))
    check(max(totals.values()) <= best <= bound, "Exceeds oracle")
    missed = []
    if totals["cover"] < best:
        causal(live, gap, boards, missed)
        check(bool(missed), "Missing decision witness")
    return dict(scores=totals, optimal=best, uniform=average, bound=bound, missed=missed)


def compare(write=False):
    validate()
    slope = frozen()
    output = []
    for (s, rows), entry in zip(blocks(), lines("actions.jsonl"), strict=True):
        check(s == entry["s"], "Observer mismatch")
        views = [panel(s, r) for r in rows[92:96]]
        boards = [v.table for v in views]
        patterns = [row_patterns(panel(s, r).table) for r in rows[16:64]]
        for arm in ARMS:
            truth = [word(s, r, arm) for r in rows[92:96]]
            signs = [[c ^ (v.buy(w, j)*ALL) for j, c in enumerate(v.table)] for w, v in zip(truth, views, strict=True)]
            for name, k in SCHEDULES.items():
                trial = entry["outcomes"][arm][name]
                if trial is None:
                    continue
                n, gap, mode = trial["n"], trial["gap"], trial["switch"]
                past = entry["purchases"][arm][:n]
                live = initial(past[-10:], gap)
                wins = attainable(live, gap, signs)
                record = dict(s=s, arm=arm, name=name, group="original" if name in FILTERS else "new",
                              n=n, gap=gap, live=[x.bit_count() for x in live], mode=mode, winning=wins)
                actions = {}
                for m, choice in trial["methods"].items():
                    label = choice["label"]
                    check(label is None or (wins and label == int(not k & gap)), "False discovery")
                    actions[m] = dict(solved=int(label is not None), cost=len(choice["path"]))
                actions["switch"] = actions[mode]
                record["actions"] = actions
                if arm == "fair":
                    record["fair"] = expected(live, gap, boards, k, past, patterns, slope, mode)
                output.append(record)
    seal("cover_scores.jsonl", journal(output), write)
    hashes = source_hashes(HOME, ["actions.json", "cover_scores.jsonl", "cover_score.py"])
    seal("cover_scores.json", encode(dict(cases=len(output), hashes=hashes)), write)
    print("Cover scores", digest("cover_scores.json"), len(output), flush=True)
