"""Buy measurements, commit trajectories and score all interventions on matched worlds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from hashlib import sha256
import json

from branching import (HOME, PREV, DEN, SCALE, TEST, TRAIN, columns, digest, encode, frozen_policy,
                       histories, journal, paid_only, read, require, seal, source_hashes)
from acquire import apply_rule, schedule, provenance
from CAT_CAS._lib.compass_beliefs import vote, visible
from CAT_CAS._lib.compass_replay import buyer, ordered_rows

PINS = {
    "PROTOCOL.md": "1019b1bf697806107a7e573e6742f06553b2a8e5f312bc42c5e441c03ff45124",
    "../commitment_distance/records.jsonl": "ecb22ff76be9574cd7aa144d05a76e19daf7917168a9b7b4c9330bf4f9658430",
    "../commitment_distance/results.json": "54ccc9f70d8f6fb4922c7968f63cf90097b514af77fae5644a81baa19dd6fab8",
    "../commitment_distance/tape.json": "a00b3bf462ecfa7bbc6d0b0b078342687297b785a7abb0ce9953f014f795f073",
    "../commitment_distance/paths.py": "668715069b315645ba072e32984e3be661061870439e7d18cd1c9cf37abead37",
    "../commitment_distance/rebuild.py": "b773a457e6ba78be90c1dc2eb88d6da09f795a0241dcef5444feea0eb0290041",
    "../challenge_memory/questions.py": "f0266015d9707840bd15d82e6c3f14b2dc5d2dab0a3b6ba08e36e4fc0c83ebc4",
    "../challenge_memory/acquire.py": "89315cb6bdaf2c37c08069592e65a5f6667e697e487538154008574a0881f42e",
    "../rule_recall/slot.py": "4151abac3fcfd2f9eacd27001789ce8a8ec6c76856351648fffeefd8f18a7e4b"
}
NAMES = ("return", "shift", "face", "shuffle")
UNIT = 16*4*6*SCALE


def origins():
    require(source_hashes(HOME, PINS) == PINS, "Unregistered input")
    local = source_hashes(HOME, ["branching.py", "matched.py", "ranking.py",
                                 "../adaptive_memory/policy.json", "../adaptive_memory/retention.py",
                                 "../online_map/shrinkage.py", "../timing_inquiry/timing.py"])
    return dict(hashes={**PINS, **local}, libraries=provenance()["libraries"])


def blocks(split):
    training = split == "train"
    low = 1900 if training else 2100
    path = PREV if training else HOME
    raw = (path / "records.jsonl").read_bytes()
    info = json.loads((path / "tape.json").read_bytes())
    require(info["records"] == sha256(raw).hexdigest() and info["streams"] == list(range(low, low+64)),
            "Changed tape")
    it = ordered_rows(raw, ((s, i) for s in range(low, low+64) for i in range(96)))
    for s in range(low, low+64):
        yield s, [next(it) for _ in range(96)]
    require(next(it, None) is None, "Trailing records")


def environment(rows, spec):
    public, worlds = [], []
    for row in rows:
        x = visible([256-v if row["public"] >> j & 1 else v for j, v in enumerate(row["zero"][:48])])
        require(x == row["public"], "Bad sign")
        public.append((x, row["q"]))
        b, noise = row["truth"]
        worlds.append((b, apply_rule(spec["b"] ^ 2, x), apply_rule(spec["third"], x), noise))
    return public, worlds


def collect(s, rows, thresholds, table, key):
    spec = schedule(s)
    public, faces = environment(rows, spec)
    log = bytearray()

    def pay(i, arm, j):
        if arm < 0:
            arm = 3 if arm == -1 and i >= spec["gap"] else 0
        answer = vote(buyer(rows[i]["zero"], faces[i][arm])(j))
        require(answer in (0, 1), "Ambiguous bit")
        log.append(j + 16*answer)
        return answer

    trace = histories(public, thresholds, pay, table, key)
    return dict(s=s, public=public, paid=log.hex()), trace, faces


def alias_path(arms, x, candidates):
    # Follow the memory path. A rival is invisible until its first disagreement.
    kept = []
    for rec, word in zip(arms[0][:3], x[:3], strict=True):
        _, _, memory, j, bit = rec
        require((memory >> j & 1) == bit, "Return mismatch")
        col = columns(word)[j]
        candidates &= col if bit else ~col
        kept.append(candidates)
    return kept


def outcome(path, truth, threshold):
    loss, extra, uses, first = 0, 0, 0, 0
    for step, ((run, live, word, _, _), face) in enumerate(zip(path[1:], truth[1:], strict=True), 1):
        if run >= threshold:
            first = first or step
            uses += 1
            err = (word ^ face).bit_count()*SCALE
            loss += err
            extra += err
        else:
            loss += sum((p-DEN*(face >> j & 1))**2 for j, p in enumerate(live))
    return [loss, extra, uses, first]


def evaluate(s, trace, rows, faces, thresholds):
    if trace is None:
        return "no_reset"
    if trace["h"] != schedule(s)["b"]:
        return "wrong_storage"
    require("invalid" not in trace, "Failed controlled confirmations")
    cells = []
    for t in thresholds:
        for d in (1, 2, 3):
            r = t-d
            i = trace["start"]+r
            menu, mask, choices = trace["points"][r]
            xs = [row["public"] for row in rows[i:i+3]]
            truths = list(zip(*faces[i:i+7], strict=True))
            aliases, outcomes, later = [], [], []
            for arms in choices:
                aliases.append(alias_path(arms, xs, mask))
                scores = [outcome(path, y, t) for path, y in zip(arms, truths, strict=True)]
                require(scores[0][3] == d, "Genuine return delayed")
                outcomes.append(scores)
                later.append(["".join(format(v[3], "x") for v in path[1:]) for path in arms])
            cells.append(dict(s=s, i=i, t=t, d=d, **menu, mask=mask, aliases=aliases,
                              scores=outcomes, later=later))
    return cells


def gather(split, write=False, redacted=False):
    training = split == "train"
    thresholds = TRAIN if training else TEST
    table = frozen_policy()
    key = sha256()
    ledger = HOME / (split+"_paid.jsonl")
    paid = iter(map(json.loads, ledger.read_bytes().splitlines())) if redacted else None
    entries, cells, skipped, count = [], [], {}, 0
    for s, rows in blocks(split):
        if redacted:
            entry = next(paid)
            require(entry["s"] == s, "Stream mismatch")
            trace = paid_only(entry, thresholds, table, key)
            public, faces = environment(rows, schedule(s))
            require(entry["public"] == list(map(list, public)), "Different public data")
        else:
            entry, trace, faces = collect(s, rows, thresholds, table, key)
        entries.append(entry)
        count += len(entry["paid"])//2
        scored = evaluate(s, trace, rows, faces, thresholds)
        if isinstance(scored, str):
            skipped[str(s)] = scored
        else:
            cells.extend(scored)
        if (s+1) % 16 == 0:
            print(split, s, len(cells), "cells", flush=True)
    require(not redacted or next(paid, None) is None, "Extra payment stream")
    seal(ledger, journal(entries), write)
    seal(HOME / (split+"_cells.jsonl"), journal(cells), write)
    meta = dict(excluded=skipped, streams=64-len(skipped), cells=len(cells),
                commitment=key.hexdigest(), purchases=count, worlds=NAMES,
                fields=["brier_sum", "archive_extra", "uses", "first_use_or_zero"],
                scale=UNIT, hashes=source_hashes(HOME, [ledger.name, split+"_cells.jsonl"]))
    seal(HOME / (split+"_paths.json"), encode(meta), write)
    print(split, "paid" if redacted else "online", meta["commitment"], meta["excluded"], count, flush=True)
    return cells
