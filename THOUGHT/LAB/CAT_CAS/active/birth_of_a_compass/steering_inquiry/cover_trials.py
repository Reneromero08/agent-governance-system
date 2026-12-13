"""Collect causal decisions and verify the actions under independent relabeling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from random import Random

from bank import ARMS, FILTERS, HOME, digest, encode, journal, panel, seal, source_hashes, visible_pool, word
from cover import check_chart, use_forecast, winners
from fit import frozen
from fresh import blocks
from learner import ALL, Model, Tables, check, row_patterns, target_sets
from trials import follow, offer

NEW = {"6": 63, "148": 274, "013579": 683, "age9": 512}
SCHEDULES = {**FILTERS, **NEW}
BASIC = ("equal", "split", "forecast")


def cover_path(past, gap, reveal, chart):
    path = []
    for step in range(4):
        cols, buy = reveal(step)
        layers = target_sets(past, gap, 4-step)
        top = winners(layers, cols)
        site = top[0]
        check_chart(layers, cols, *chart[step])
        y, admitted = buy(site, past)
        bad = cols[site] ^ (ALL*y)
        path.append(dict(site=site, y=y, pool=admitted, best=top))
        past = past[1:]+[bad]
        candidates = ALL
        for age, failures in enumerate(reversed(past)):
            candidates &= failures if gap >> age & 1 else ~failures
        if candidates:
            yes = (candidates & admitted).bit_count()
            check(yes in (0, candidates.bit_count()), "Inconsistent new response")
            return dict(path=path, label=int(yes > 0))
    return dict(path=path, label=None)


def trial(paid, feedback, models, reveal, chart):
    table = Tables()
    for i, (failures, pool) in enumerate(zip(paid, feedback, strict=True)):
        unknown = table.update(failures, pool)
        if i < 27 or unknown.bit_count() != 1:
            continue
        model = models[i]
        past = paid[i-9:i+1]
        gap = unknown.bit_length()-1
        mode = "forecast" if use_forecast(model) else "cover"
        records = {m: follow(m, table, past, pool, gap, model, reveal) for m in BASIC}
        records["cover"] = cover_path(past, gap, reveal, chart)
        return dict(n=i+1, gap=gap, switch=mode, methods=records)
    return None


def stage(s, rows, slope):
    views = [panel(s, r) for r in rows[4:64]]
    future = [panel(s, r) for r in rows[92:96]]
    patterns = [row_patterns(view.table) for view in views[12:]]
    draw = Random(5600000000+s)
    chart = [(draw.sample(range(96), 96), draw.sample(range(16), 16), draw.getrandbits(16)) for i in range(4)]
    outputs, purchases = {}, {}
    for arm in ARMS:
        paid = [v.mismatches(word(s, r, arm), r["q"] ^ 7) for r, v in zip(rows[4:64], views, strict=True)]
        purchases[arm] = paid
        model = Model.start(paid[:12], slope)
        models = {}
        for i in range(12, 60):
            model = model.observe(patterns[i-12], paid[i])
            models[i] = model
        results = {}
        for name, k in SCHEDULES.items():
            feedback = [None]*9+[visible_pool(paid[i-9:i+1], k) for i in range(9, 60)]
            results[name] = trial(paid, feedback, models, offer(s, rows, future, arm, k), chart)
        outputs[arm] = results
    return dict(s=s, outcomes=outputs, purchases=purchases)


def run(write=False):
    slope = frozen()
    log = []
    for i, (s, rows) in enumerate(blocks(), 1):
        log.append(stage(s, rows, slope))
        if i % 96 == 0:
            print("New decisions", i, flush=True)
    seal("actions.jsonl", journal(log), write)
    hashes = source_hashes(HOME, ["panels.json", "cover_trials.py", "actions.jsonl"])
    coverage = {arm: {name: sum(x["outcomes"][arm][name] is not None for x in log) for name in SCHEDULES}
                for arm in ARMS}
    checks = sum(len(t["methods"]["cover"]["path"]) for x in log for arm in ARMS
                 for t in x["outcomes"][arm].values() if t is not None)
    seal("actions.json", encode(dict(hashes=hashes, coverage=coverage, relabelings=checks)), write)
    print("Frozen new actions", digest("actions.json"), checks, coverage, flush=True)
