"""Choose a veto policy or change it online after a single packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
from hashlib import sha256
import json

from calibration import FILTERS, View, row_names, visible_pool
from handoff import frozen
from message import receive, update
from observers import ALL, RULES, WORDS, balance
from tapes import (HOME, blocks, check_file, digest, encode, journal, plan, public, read,
                   require, source_hashes)

PIN = "f5cf302adfc4c582c2c881a0f5bb20d99649676af3a4a5f2753a6bdc1c66e54f"
PREFIXES = [(1 << n)-1 for n in range(9, -1, -1)]


def menu(classes):
    n = len(set(classes))
    table, refused = {}, {}
    for k in range(WORDS):
        row = [None]*n
        examples = {}
        for w, c in enumerate(classes):
            approve = not k & w
            if row[c] is not None and row[c] != approve:
                refused[k] = [examples[c], w]
                break
            row[c] = approve
            examples[c] = w
        else:
            table[k] = row
    return table, refused


def select(k, lookup):
    if k is None:
        for b in PREFIXES:
            candidates = lookup(b)
            if candidates.bit_count() >= 2:
                return b, candidates
        raise ValueError("Missing empty policy")
    return k, lookup(k)


def recipient(initial, steps, table, k, panels, truth):
    state = initial
    trace = []

    def lookup(mask):
        return sum(1 << h for h, c in enumerate(state) if table[mask][c])

    for panel, word in zip(panels, truth, strict=True):
        b, pool = select(k, lookup)
        site = balance(pool, panel.table)
        y = panel.buy(word, site)
        trace.append([b, pool, site, y])
        state = update(state, steps, panel.table[site] ^ (ALL*y))
    trace.append(list(select(k, lookup)))
    return trace


def reference(history, k, panels, truth):
    trace = []
    for panel, word in zip(panels, truth, strict=True):
        b, pool = select(k, lambda u: visible_pool(history, u))
        site = balance(pool, panel.table)
        y = panel.buy(word, site)
        trace.append([b, pool, site, y])
        history = history[1:]+[panel.table[site] ^ (ALL*y)]
    trace.append(list(select(k, lambda u: visible_pool(history, u))))
    return trace


def compare(write=False):
    require(digest("sender.json") == PIN, "Changed packet dictionary")
    info = read("sender.json")
    require(source_hashes(HOME, info["hashes"]) == info["hashes"], "Changed packet")
    table, refused = menu(info["classes"])
    for b, (x, y) in refused.items():
        require(info["classes"][x] == info["classes"][y] and bool(x & b) != bool(y & b),
                "Invalid refusal")
    require(set(PREFIXES) <= set(table) and set(FILTERS.values()) <= set(table), "Missing target")
    messages = map(json.loads, (HOME/"messages.jsonl").read_bytes().splitlines())
    logs, changed, switched, count = [], 0, 0, 0
    for (s, rows), fitted, msg in zip(blocks(), frozen(), messages, strict=True):
        require(s == msg["s"], "Wrong packet order")
        link = fitted["links"]["honest"]
        require(link["accepted"], "Unregistered recipient")
        initial = receive(bytes.fromhex(msg["packet"]), link["mapping"], len(info["steps"]))
        # The preparation below is available only to the full-history comparator.
        actual, labels = plan(s)["b"], row_names(s, 1)
        history = []
        for r in rows[78:88]:
            words = public(r)
            history.append(sum(1 << labels[h] for h in RULES if (words[h] ^ words[actual]) >> r["q"] & 1))
        boards = [public(r) for r in rows[88:92]]
        panels = [View(s, 1, r, w) for r, w in zip(rows[88:92], boards, strict=True)]
        for h in (actual, actual ^ 2):
            truth = [words[h] for words in boards]
            static = []
            for k in [*table, None]:
                observed = recipient(initial, info["steps"], table, k, panels, truth)
                expected = reference(history, k, panels, truth)
                require(observed == expected, "Late transfer failed")
                count += 1
                if k is None:
                    n = sum(observed[i][0] != observed[i-1][0] for i in range(1, 4))
                    changed += n
                    switched += int(n > 0)
                    logs.append(dict(s=s, shift=h != actual, adaptive=observed,
                                     fixed_sha256=sha256(journal(static)).hexdigest()))
                else:
                    static.append(observed)
    check_file("late.jsonl", journal(logs), write)
    hashes = source_hashes(HOME, ["late.py", "sender.json", "late.jsonl"])
    report = dict(hashes=hashes, supported=list(table), other=sorted(table.keys()-set(FILTERS.values())),
                  refused=refused, exact=count, fixed=count-len(logs), adaptive=len(logs),
                  switch_opportunities=3*len(logs), switches=changed, switched_paths=switched)
    check_file("late.json", encode(report), write)
    print("Late policy", len(table), "supported", len(refused), "refused", count, "paths",
          switched, "switching paths", changed, "switches")
    return report
