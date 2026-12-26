"""Audit the journal with signed margins, independent thresholds and subset parity tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B crosscheck.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
import json
from statistics import median

import numpy as np

from revision import ARCHIVE, HERE, RECORDS, RESULT, digest, encode, require, sources

EXTRA = HERE / "audit.json"
NAMES = ("adaptive", "frozen", "random", "cumulative")
J = range(16)
START = (1,)*96 + (32,)
SUBSETS = {m: sum(1 << j for j in range(64) if j | m == m) for m in range(64)}
FIVE = [v for k, v in SUBSETS.items() if k.bit_count() == 5]


def degree_five(bits):
    # A degree-six monomial would require odd total parity.
    return bits.bit_count() % 2 == 0 and any((bits & sub).bit_count() % 2 for sub in FIVE)


def schedule(s):
    r = np.random.default_rng(810000000+s)
    a = int(r.integers(96))
    b = int(r.choice([k for k in range(96) if k >> 5 != a >> 5]))
    return a, b, int(r.integers(32, 40)), int(r.integers(60, 68))


def draw(s, i):
    rand = np.random.default_rng(820000000+s*1000+i)
    q = int(rand.integers(16))
    pick = lambda: sum(2**int(k) for k in rand.choice(16, 8, replace=False))
    while True:
        faces = [pick() for _ in range(3)]
        tags = {int(np.bitwise_xor.reduce([j for j in J if f >> j & 1])) for f in faces}
        if 0 in tags or len(tags) < 3:
            continue
        copies = [sum((((faces[h//32] >> (j ^ (h//2 % 16))) ^ h) % 2) * (2**j)
                      for j in J) for h in range(96)]
        if len(set(copies)) == 96:
            break
    return q, sum(f << (16*k) for k, f in enumerate(faces)), copies, pick(), rand


def alter(rand, base, site):
    chosen = []
    for val in [0, 1]:
        pool = [j for j in J if j != site and base >> j & 1 == val]
        chosen.extend(rand.choice(pool, 4, replace=False).tolist())
    diff = sum(2**k for k in chosen)
    require(diff.bit_count() == 8 and not diff & (1 << site), "Hidden differences")
    return base ^ diff


def check_minimum(row, low, old):
    x = low ^ old
    # Setting every term containing both high chart bits to zero fits the observations.
    tail = (x ^ (x >> 16) ^ (x >> 32) ^ (x >> 48)) % 65536
    complete = x ^ (tail << 48)
    terms = [m for m, sub in SUBSETS.items() if (sub & complete).bit_count() % 2]
    require(tail == row["minimum"] and all(m & 48 != 48 for m in terms)
            and max(m.bit_count() for m in terms) == row["degree"] == 4, "Degree comparator")


def margins(w, columns, answer=None):
    # Predictions are signed margins in [-1,1]. Fallback goes to +/-1/15.
    d = sum(w)
    changes = [2*sum(w[h] for h in ones) - (d-w[-1]) for ones in columns]
    if answer is None:
        return changes, d
    return [v*15 + (1-2*answer)*w[-1] for v in changes], 15*d


def revise(w, ones, y):
    return tuple(w[h] * (1 + 126*int((h in ones) == y)) for h in range(96)) + (w[-1] << 6,)


def check_weights(w, a, b, trace):
    best = max(range(97), key=w.__getitem__)
    t = sum(w)
    rounded = [(2*10**9*w[j]+t)//(2*t) for j in (a, b, 96)]
    require([best, *rounded] == trace, "Reported posterior")
    return [5*w[j] >= 4*t for j in (a, b, 96)] + [5*w[j] <= t for j in (a, b)]


def policy(row, trace, w, cols, name, truth, a, b):
    t = sum(w)
    if name in ("adaptive", "random"):
        w = tuple((v << 12) - (v << 7) + t*k for v, k in zip(w, START, strict=True))
        require(sum(w) == t*4096, "Invalid total after refresh")
    prior = margins(w, cols)
    j = row["q"] if name == "random" else min(J, key=lambda k: abs(prior[0][k]))
    y = (truth >> j) % 2
    zero = row["zero"][48+j]
    n = 256-zero if y else zero
    require(trace[:2] == [j, n] and y == int(n >= 144), "Purchased observation")
    post = revise(w, cols[j], y)
    flags = check_weights(post, a, b, trace[2:])
    return j, prior, margins(post, cols, y), post, flags


def measure(pred, truth, old, skip=()):
    z, t = pred
    n = correct = called = right = flips = true_flips = detected = missed = loss = 0
    for j in J:
        if j in skip:
            continue
        y = truth >> j & 1
        n += 1
        v = z[j] if y else -z[j]
        loss += (t-v)**2
        hit = (z[j] >= 0) == y
        sure = abs(v)*5 >= 4*t
        correct += hit
        called += sure
        right += sure and hit
        if (old ^ truth) >> j & 1:
            flips += 1
            true_flips += hit
            detected += sure and hit
            missed += sure and not hit
    return dict(devices=1, positions=n, correct=correct, abstain=n-called,
                confident_correct=right, confident_wrong=called-right,
                changed=flips, changed_correct=true_flips, flips_called=detected,
                flips_missed=missed, changed_abstain=flips-detected-missed,
                loss_scaled=(loss*10**12+2*t*t)//(4*t*t))


def check_report(c, report):
    n = c["positions"]
    require(dict(**c, accuracy=round(c["correct"]/n, 8), brier=round(c["loss_scaled"]/(n*10**12), 10),
                 coverage=round(1-c["abstain"]/n, 8),
                 flip_accuracy=round(c["changed_correct"]/c["changed"], 8)) == report,
            "Forecast totals")


def labels(arm, i, first, back):
    if arm == "stationary":
        return [arm]
    if arm != "switch":
        return [] if i < first else [arm+"_after"]
    if i < first:
        return ["switch_all", "switch_before"]
    if i < back:
        return ["switch_all", "switch_B"] + ["first_B"]*(i == first)
    return ["switch_all", "switch_return"] + ["first_return"]*(i == back)


def grade(row, scores, interval, results, arm, truth, first, back):
    names = labels(arm, row["i"], first, back)
    if not names:
        return
    old = int(row["old"], 16) >> 48

    def add(m, pred, skip=()):
        tally = measure(pred, truth, old, skip)
        for section in names:
            scores[section][m].update(tally)
        if "switch_B" in names and m in NAMES:
            interval[m].update(tally)

    for key, word in [("keep", old), ("minimum", row["minimum"])]:
        add(key, ([2*(word >> j & 1)-1 for j in J], 1))
    add("fair", ([0]*16, 1))
    exclude = (results["adaptive"][0], results["random"][0])
    for m, (ask, prior, after, _, _) in results.items():
        add(m, prior)
        add(m+"_before15", prior, (ask,))
        add(m+"_after15", after, (ask,))
        if m in ("random", "adaptive"):
            add(m+"_common", after, exclude)


def check_timing(stream, flags, times, first, back, interval, comparisons):
    for m in NAMES:
        def end(arm, idx, lo, hi=96):
            ys = [flags[arm, m, j][idx] for j in range(lo, hi)]
            return next((k+3 for k in range(len(ys)-2) if all(ys[k:k+3])), None)
        delays = dict(false_drop=end("stationary", 3, 16),
                      drop_a=end("switch", 3, first, back), acquire_b=end("switch", 1, first, back),
                      drop_b=end("switch", 4, back), recover_a=end("switch", 0, back),
                      fallback=end("unstructured", 2, first), matched_drop=end("matched", 3, first),
                      matched_fallback=end("matched", 2, first))
        require(stream[m] == delays, "Incorrect episode length")
        for k, t in delays.items():
            if t is not None:
                times[m, k].append(t)
        loss = interval[m]["loss_scaled"]
        require(round(loss/(10**12*(back-first)*16), 10) == stream["interval_brier"][m],
                "Interval score")
        if m != "adaptive":
            comparisons["beats_"+m] += interval["adaptive"]["loss_scaled"] < loss

def analyze(write=False):
    data = json.loads(RESULT.read_bytes())
    rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))
    native = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    require(data["sha256"] == sources() and data["records_sha256"] == digest(RECORDS)
            and len(rows) == 16*96 and len(native) == 96, "Journal mismatch")
    times, counts, comparisons = defaultdict(list), Counter(), Counter()
    scores = defaultdict(lambda: defaultdict(Counter))
    example = None
    for s, stream in enumerate(data["streams"]):
        a, b, first, back = schedule(s)
        require([stream[k] for k in ["stream", "a", "b", "start", "back"]] == [s, a, b, first, back]
                and a//32 != b//32, "Plan mismatch")
        state, trained, flags, interval = {}, START, {}, defaultdict(Counter)
        for i in range(96):
            row = rows[16*i+s]
            q, low, copies, loose, rand = draw(s, i)
            table = int(native[i]["old"], 16)
            old = sum((table >> x & 1) << j for j, x in enumerate(native[i]["native"]))
            require((row["s"], row["i"], row["q"], row["public"], row["old"]) ==
                    (s, i, q, hex(low), hex(old)), "Inputs or RNG changed")
            require(len(row["zero"]) == 64 and min(row["zero"]) >= 0 and max(row["zero"]) <= 112,
                    "Ambiguous or wrong potential comparison")
            require(all(degree_five(old ^ (low | (w << 48))) for w in copies), "Unequal degree")
            counts["sensors"] += 1
            counts["degree_five"] += len(copies)
            counts["public"] += 48
            cols = [frozenset(h for h, w in enumerate(copies) if w >> j & 1) for j in J]
            same = copies[a]
            if i < 16:
                y = same >> q & 1
                zero = row["zero"][48+q]
                require(row["train"][:2] == [same, 256-zero if y else zero], "Training answer")
                trained = revise(trained, cols[q], y)
                high = check_weights(trained, a, b, row["train"][2:])[0]
                counts["training"] += 1
                if i == 15:
                    require(stream["trained"] == high, "Training result")
                    comparisons["trained"] += high
                continue
            check_minimum(row, low, old)
            counts["balanced_minimum"] += row["minimum"].bit_count() == 8
            counts["evaluation"] += 1
            active = None
            for arm in ("stationary", "switch", "unstructured", "matched"):
                truth = same
                if arm == "switch" and first <= i < back:
                    truth = copies[b]
                elif arm == "unstructured" and first <= i:
                    truth = loose
                elif arm == "matched" and first <= i:
                    truth = alter(rand, same, active[0])
                entry = row["arms"][arm]
                require(truth == entry["truth"] and truth.bit_count() == 8, "Incorrect target")
                runs = {}
                for m in NAMES:
                    w = state.get((arm, m), trained)
                    runs[m] = policy(row, entry["calls"][m], w, cols, m, truth, a, b)
                    if m != "frozen":
                        state[arm, m] = runs[m][3]
                    flags[arm, m, i] = runs[m][-1]
                    counts["bought"] += 1
                if arm == "stationary":
                    active = runs["adaptive"]
                if arm == "matched":
                    require(active == runs["adaptive"], "Different matched posteriors")
                    counts["identical"] += 1
                    if i >= first:
                        changed = same ^ truth
                        counts["matched"] += 1
                        counts["differences"] += changed.bit_count()
                        counts["random_hits"] += changed >> q & 1
                        counts["adaptive_hits"] += changed >> active[0] & 1
                        if example is None:
                            example = dict(stream=s, index=i, rule=a, stationary=same, matched=truth,
                                           flipped=[j for j in J if changed >> j & 1],
                                           site=active[0], random=q,
                                           votes=entry["calls"]["adaptive"][1])
                grade(row, scores, interval, runs, arm, truth, first, back)
        check_timing(stream, flags, times, first, back, interval, comparisons)
    require(len(data["streams"]) == 16 and data["comparisons"] == comparisons, "Pairing")
    require(data["observation"] == dict(training_bought=counts["training"], test_bought=counts["bought"],
            minimum_degree_4=counts["evaluation"], wrong_public=0, unreadable_view=0, training_wrong=0,
            test_wrong=0, training_skipped=0, test_skipped=0), "Vote counts")
    require(scores.keys() == data["scores"].keys(), "Missing groups")
    for group, section in scores.items():
        require(section.keys() == data["scores"][group].keys(), "Missing policy")
        for key, c in section.items():
            check_report(c, data["scores"][group][key])
            counts["score_rows"] += 1
    for m in NAMES:
        for k, report in data["timings"][m].items():
            seen = times[m, k]
            require(report == dict(events=len(seen), censored=16-len(seen),
                    median=median(seen) if seen else None), "Censoring")
    result = dict(totals=counts, example=example, report_sha256=digest(RESULT),
                  verifier_sha256=digest(HERE / "crosscheck.py"))
    if write:
        EXTRA.write_bytes(encode(result))
    require(EXTRA.read_bytes() == encode(result), "Audit receipt changed")
    print("Independent replay", counts, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    analyze(parser.parse_args().write)
