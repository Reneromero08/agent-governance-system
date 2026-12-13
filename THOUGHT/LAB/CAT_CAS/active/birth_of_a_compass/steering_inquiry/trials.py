"""Run the frozen question policies using paid signs and local approval sets only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
from copy import copy

from bank import HOME, FILTERS, blocks, digest, encode, journal, panel, seal, source_hashes, visible_pool, word
from fit import frozen
from learner import ALL, ARMS, METHODS, Model, Tables, check, choice, row_patterns, target_sets


def measure(s, rows, views, arm):
    purchases = [v.mismatches(word(s, r, arm), r["q"] ^ 7) for r, v in zip(rows[4:64], views, strict=True)]
    feedback = [[visible_pool(purchases[end-10:end], k) for end in range(10, 61)] for k in FILTERS.values()]
    return purchases, feedback


def prepare(warm, boards, slope):
    return Model.start(warm, slope), tuple(row_patterns(cols) for cols in boards)


def follow(method, start, comparisons, pool, gap, model, get_next):
    memory = copy(start)
    memory.words = start.words.copy()
    past = comparisons[-10:]
    path = []
    for i in range(4):
        cols, buy = get_next(i)
        patterns = row_patterns(cols)
        p, total = model.forecast(cols, patterns)
        layers = target_sets(past, gap, 4-i)
        site, ties = choice(method, cols, pool, layers, (p, total))
        y, pool = buy(site, past)
        failures = cols[site] ^ (y*ALL)
        remaining = memory.update(failures, pool)
        check(remaining in (0, 1 << gap), "Additional observation enlarged uncertainty")
        path.append(dict(site=site, ties=ties, p=p[site], total=total, y=y, pool=pool))
        if not remaining:
            return dict(path=path, label=memory.yes >> gap & 1)
        past = past[1:]+[failures]
        model = model.observe(patterns, failures)
    return dict(path=path, label=None)


def offer(s, rows, future, arm, k):
    def reveal(i):
        v = future[i]
        def buy(site, past):
            y = v.buy(word(s, rows[92+i], arm), site)
            bad = v.table[site] ^ (ALL*y)
            return y, visible_pool(past[1:]+[bad], k)
        return v.table, buy
    return reveal


def discovery(evidence, feedback, pre, reveal):
    memory, (model, patterns) = Tables(), pre
    attempts = []
    for i, failures in enumerate(evidence):
        pool = feedback[i-9] if i >= 9 else None
        unknown = memory.update(failures, pool)
        if i >= 12:
            model = model.observe(patterns[i-12], failures)
        if i < 27 or unknown.bit_count() != 1 or (attempts and i != 59):
            continue
        gap = unknown.bit_length()-1
        actions = {method: follow(method, memory, evidence[:i+1], pool, gap, model, reveal)
                   for method in METHODS}
        first, _ = reveal(0)
        numerator, denominator = model.forecast(first, row_patterns(first))
        attempts.append(dict(n=i+1, gap=gap, first=numerator, total=denominator, methods=actions))
    return dict(open_final=unknown.bit_count(), attempts=attempts)


def stage(s, rows, slope):
    views = [panel(s, row) for row in rows[4:64]]
    future = [panel(s, row) for row in rows[92:96]]
    boards = [v.table for v in views[12:]]
    results, paid = {}, {}
    for arm in ARMS:
        evidence, feedback = measure(s, rows, views, arm)
        pre = prepare(evidence[:12], boards, slope)
        trials = {}
        for (name, k), approvals in zip(FILTERS.items(), feedback, strict=True):
            trials[name] = discovery(evidence, approvals, pre, offer(s, rows, future, arm, k))
        results[arm] = trials
        paid[arm] = evidence
    return dict(s=s, purchases=paid, outcomes=results)


def run(write=False):
    slope = frozen()
    log = []
    for i, (s, rows) in enumerate(blocks(), 1):
        log.append(stage(s, rows, slope))
        if i % 96 == 0:
            print("Paid streams", i, flush=True)
    seal("decisions.jsonl", journal(log), write)
    hashes = source_hashes(HOME, ["tape.json", "decisions.jsonl", "trials.py"])
    coverage = {}
    for arm in ARMS:
        trials = [t for e in log for t in e["outcomes"][arm].values()]
        coverage[arm] = dict(first=sum(bool(t["attempts"]) for t in trials),
                            final=sum(t["open_final"] == 1 for t in trials),
                            all_refusals=sum(t["open_final"] > 0 for t in trials))
    seal("decisions.json", encode(dict(hashes=hashes, coverage=coverage)), write)
    print("Frozen decisions", digest("decisions.json"), coverage, flush=True)
