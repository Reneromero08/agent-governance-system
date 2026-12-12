"""Replay the registered learning and revision experiment from the pinned physical setups.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B revision.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter
from hashlib import sha256
import json

from beliefs import BASE, MODES, prepare, take, translations, update, visible, vote
from scores import Results, tails
from shift_world import (ARCHIVE, ARMS, HERE, LENGTH, ORIGINAL_LOG, PREV, STREAMS, TRAIN,
                         Panel, Source, counterpart, digest, earlier_sources, encode,
                         experiment, least_degree, plan, require)

PROTOCOL = "4f5055236a3e45a86732a8f7fad09530e5232c9a476b92517637ec873f2a164d"
JOURNAL = "89cb61427f3f8cf3ac028d6fc135304bc88c5c727f71b60dbb8d7c712c5ebbce"
RECORDS, RESULT = HERE / "records.jsonl", HERE / "results.json"


def sources():
    hashes = {"../"+str((PREV / name).resolve().relative_to(HERE.parent)): v
              for name, v in earlier_sources().items()}
    hashes["../language_growth/records.jsonl"] = digest(ARCHIVE)
    for name in ("PROTOCOL.md", "revision.py", "shift_world.py", "scores.py", "beliefs.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == PROTOCOL and digest(ARCHIVE) == JOURNAL,
            "Registration 7b06521b or upstream measurements changed")
    return hashes


def summary(weights, p):
    # Only these display values are rounded. Replay uses the full integers.
    total = sum(weights)
    return [weights.index(max(weights)),
            *((10**9*weights[j]+total//2)//total for j in (p["a"], p["b"], -1))]


def step(s, i, src, state, scores, counts):
    p = scores.plans[s]
    public, library, q, loose, rng = experiment(s, i)
    same = library[p["a"]]
    zero, one = src.sample(s)
    require(all(x+y == 256 for x, y in zip(zero, one, strict=True)), "Unpaired observations")
    panel = zero, one
    shown = [panel[public >> j & 1][j] for j in range(48)]
    view = visible(shown)
    rules = translations(view) if view is not None else None
    counts["unreadable_view"] += view is None
    counts["wrong_public"] += sum(vote(n) not in (None, public >> j & 1) for j, n in enumerate(shown))
    row = dict(i=i, s=s, old=hex(src.initial), public=hex(public), zero=zero, q=q)
    if i < TRAIN:
        weights = state[s]
        n = Panel(panel, same).buyer()(q) if rules else None
        y = vote(n) if n is not None else None
        if y is not None:
            weights = update(weights, rules, q, y)
        counts["training_bought"] += n is not None
        counts["training_skipped"] += y is None
        counts["training_wrong"] += y not in (None, same >> q & 1)
        state[s] = weights
        if i+1 == TRAIN:
            scores.pretrained[s] = tails(weights, p)[0] == 1
            state[s] = {arm: {m: weights for m in MODES} for arm in ARMS}
        return dict(**row, train=[same, n, *summary(weights, p)])

    states = state[s]
    avoid = prepare("adaptive", states["stationary"]["adaptive"], rules, q)[2] if rules else 0
    change = i >= p["start"]
    truths = dict(stationary=same,
                  switch=library[p["b"]] if change and i < p["back"] else same,
                  unstructured=loose if change else same,
                  matched=counterpart(rng, same, avoid) if change else same)
    minimum, degree = least_degree(view, src.initial) if rules else (None, None)
    row.update(minimum=minimum, degree=degree, arms={})
    counts["minimum_degree_"+str(degree)] += 1
    histories = {}
    for arm, truth in truths.items():
        buyer = Panel(panel, truth)
        runs = {}
        for m, w in states[arm].items():
            if rules:
                states[arm][m], runs[m] = take(m, w, rules, q, buyer.buyer())
            else:
                runs[m] = None, None, None, None, w
            j, n, prior, after, post = runs[m]
            counts["test_bought"] += n is not None
            counts["test_skipped"] += after is None
            counts["test_wrong"] += n is not None and vote(n) not in (None, truth >> j & 1)
        histories[arm] = runs
        row["arms"][arm] = dict(truth=truth, calls={
            m: [j, n, *summary(w, p)] for m, (j, n, _, _, w) in runs.items()})
        scores.score(s, i, arm, runs, truth, src.initial >> 48, minimum)
    require(histories["stationary"]["adaptive"] == histories["matched"]["adaptive"],
            "A matched observation, prediction or exact posterior differs")
    if not change:
        require(all(history == histories["stationary"] for history in histories.values()),
                "Policies leaked a future assignment")
    return row


def replay(write=False):
    hashes = sources()
    sources_old = list(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()))
    rows = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    require([r["index"] for r in rows] == list(range(LENGTH)), "Missing setup")
    scores = Results([plan(s) for s in range(STREAMS)])
    state = [BASE for _ in scores.plans]
    lines, logs, keys, totals, counts = [], [], set(), Counter(), Counter()
    for i, pair in enumerate(zip(sources_old, rows, strict=True)):
        src = Source(*pair)
        for s in range(STREAMS):
            row = step(s, i, src, state, scores, counts)
            lines.append(json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False))
        log = src.receipt()
        require(log["before"] == log["after"] and log["pre"] == log["post"]
                and log["phase"]["pre"] == log["phase"]["post"], "Unrestored loan")
        stream_ids = {log["seed"] + offset for offset in log["streams"]}
        require(not keys & stream_ids, "Duplicate world stream")
        keys.update(stream_ids)
        logs.append(log)
        totals["rows"] += log["phase"]["phase_rows"]
        for k in ("reads", "toggles", "packet_bytes"):
            totals[k] += log[k]
        if (i+1) % 16 == 0:
            print(i+1, "setups,", len(lines), "logged sensors", flush=True)
    raw = ("\n".join(lines)+"\n").encode("ascii")
    data = dict(sha256=hashes, records_sha256=sha256(raw).hexdigest(), observation=counts,
                **scores.finish(TRAIN), restoration=dict(**totals, streams=len(keys),
                sample=logs[0], sha256=sha256(encode(logs)).hexdigest()))
    require(hashes == sources(), "Source drift during run")
    for path, value in ((RECORDS, raw), (RESULT, encode(data))):
        if write:
            path.write_bytes(value)
        require(path.read_bytes() == value, f"Replay differs for {path.name}")
    print("Report", digest(RESULT), data["comparisons"], counts, flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
