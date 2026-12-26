"""Fix sensor panels and reference histories before drawing private test actions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B strategy.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "prior_revision"
sys.path.insert(1, str(PREV))
from revision import RECORDS as PARENT_LOG, sources as earlier_sources
from shift_world import (ARCHIVE, ORIGINAL_LOG, Source, digest, encode, experiment, plan, require)
from beliefs import BASE, SITES, mix, predict, translations, update, visible, vote

REGISTRATION = "95acdd35f0b215d54faf41b055f7f41ec17277f45d163c0d377ab449829eb336"
PARENT = "7d6b607530b5adbf790a27533ef5307eff1199e9a9e00bfcf1493219fb9a3d94"
ARMS = ("stationary", "switch", "independent", "matched", "weak")
WARM, LENGTH = 16, 96
LEARN, EVAL = range(200, 264), range(400, 424)


def sources():
    hashes = {"../"+str((PREV / name).resolve().relative_to(HERE.parent)): v
              for name, v in earlier_sources().items()}
    hashes["../prior_revision/records.jsonl"] = digest(PARENT_LOG)
    for name in ("PROTOCOL.md", "arena.py", "policy.py", "train.py"):
        hashes[name] = digest(HERE / name)
    require(hashes["PROTOCOL.md"] == REGISTRATION and digest(PARENT_LOG) == PARENT,
            "Protocol or apparatus changed")
    return hashes


def swap(rng, ref, avoid, library, width):
    while True:
        word = ref
        for bit in (0, 1):
            options = [j for j in SITES if j != avoid and ref >> j & 1 == bit]
            word ^= sum(1 << int(k) for k in rng.choice(options, width, replace=False))
        if word not in library:
            return word


def warm_site(s, i):
    return int(np.random.default_rng(1600000000+1000*s+i).integers(16))


def private(s, i):
    rng = np.random.default_rng(1700000000+1000*s+i)
    return int(rng.integers(65536)), int(rng.integers(16))


def count(row, truth, j):
    n = row["zero"][48+j]
    return 256-n if truth >> j & 1 else n


def buyer(row, truth):
    spent = False

    def buy(j):
        nonlocal spent
        if spent or j not in SITES:
            raise ValueError("Only one valid purchase allowed")
        spent = True
        return count(row, truth, j)
    return buy


def view(row):
    x = row["public"]
    return visible([256-n if x >> j & 1 else n for j, n in enumerate(row["zero"][:48])])


def panels(training):
    # No private action RNG in this phase. Common warmup, then a deterministic
    # stationary reference that can never depend on the new policy.
    ids = LEARN if training else EVAL
    rows = list(map(json.loads, ARCHIVE.read_bytes().splitlines()))
    originals = list(map(json.loads, ORIGINAL_LOG.read_bytes().splitlines()))
    require(len(rows) == LENGTH, "Template count")
    plans = {s: plan(s) for s in ids}
    blocks, ref = {s: [] for s in ids}, {s: BASE for s in ids}
    logs, used, totals = [], set(), Counter()
    for i, pair in enumerate(zip(originals, rows, strict=True)):
        src = Source(*pair)
        src.seed = (1400000000 if training else 1500000000) + 10000*i
        src.lab.seed = src.seed
        src.lab.tape.w = replace(src.lab.tape.w, seed=src.seed)
        src.lab.packet_loan = np.random.default_rng(src.seed+61)
        for offset, s in enumerate(ids):
            p = plans[s]
            public, words, _, loose, rng = experiment(s, i)
            zero, one = src.sample(offset)
            require(all(x+y == 256 for x, y in zip(zero, one, strict=True)), "Coupling")
            totals["ambiguous"] += sum(vote(n) is None for n in zero)
            totals["incorrect"] += sum(vote(n) == 1 for n in zero)
            row = dict(s=s, i=i, public=public, zero=zero)
            x = view(row)
            same = words[p["a"]]
            weights = ref[s] if i < WARM else mix(ref[s])
            rules = translations(x) if x is not None else None
            if i < WARM:
                j = warm_site(s, i)
            else:
                j = predict(weights, rules).dispute() if rules else 0
            y = vote(count(row, same, j))
            if rules and y is not None:
                ref[s] = update(weights, rules, j, y)
            truths = [same]*5
            if i >= p["start"]:
                truths[1] = words[p["b"]] if i < p["back"] else same
                truths[2] = loose
                truths[3] = swap(rng, same, j, words, 4)
                if not training:
                    truths[4] = swap(rng, same, j, words, 1)
            row.update(ref=j, truth=truths[:4] if training else truths)
            blocks[s].append(row)
        log = src.receipt()
        require(log["before"] == log["after"] and log["pre"] == log["post"] and
                log["phase"]["pre"] == log["phase"]["post"], "Unrestored apparatus")
        keys = {log["seed"]+k for k in log["streams"]}
        require(keys.isdisjoint(used), "Repeated draw")
        used.update(keys)
        logs.append(log)
        totals["rows"] += log["phase"]["phase_rows"]
        for k in ("reads", "packet_bytes", "toggles"):
            totals[k] += log[k]
        if (i+1) % 24 == 0:
            print("Tapes", len(ids), "x", i+1, flush=True)
    require(not (totals["ambiguous"] or totals["incorrect"]), f"Matched audit invalid: {totals}")
    return blocks, dict(**totals, keys=len(used), sha256=sha256(encode(logs)).hexdigest())


def journal(rows):
    return b"".join((json.dumps(r, sort_keys=True, separators=(",", ":"))+"\n").encode("ascii")
                    for r in rows)


def seal(path, raw, write):
    if write and not path.exists():
        with path.open("xb") as file:
            file.write(raw)
    require(path.read_bytes() == raw, f"Replay differs for {path.name}")
