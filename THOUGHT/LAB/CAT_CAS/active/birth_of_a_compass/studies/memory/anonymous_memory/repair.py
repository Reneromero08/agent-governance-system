"""Seek missing truth-table entries with real questions on the last four panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer transferable memory from local evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite observers on reversible sign panels
"""
import json

from calibration import FILTERS, View, visible_pool
from observers import (ALL, FULL, RULES, WORDS, balance, examples, monotone, words_from)
from tapes import (HOME, blocks, check_file, digest, encode, journal, public,
                   read, require, source_hashes)


def unresolved(pos, neg):
    return {w for w in range(WORDS) if w not in pos and w not in neg
            and not any(w & y == w for y in pos) and not any(w & n == n for n in neg)}


def seek(words, gaps, cols, left):
    # A gap can still occur d ticks after the new answer only if its
    # oldest 10-d bits are present in the updated history.
    wanted = [{w >> d for w in gaps} for d in range(left)]
    def score(site):
        rank = []
        both = [[((w*2) & FULL) | ((cols[site] >> h ^ y) & 1) for h, w in enumerate(words)]
                for y in (0, 1)]
        for d, goal in enumerate(wanted):
            hits = [len(goal.intersection(w & (FULL >> d) for w in answers)) for answers in both]
            rank.extend((sum(hits), min(hits)))
        return rank
    return max(range(16), key=score)


def inquiry(trace, feedback, panels, method):
    past = trace[-10:]
    pool = feedback[-1]
    pos, neg = examples(trace, feedback)
    gaps = unresolved(pos, neg)
    initial = sorted(gaps)
    path = []
    for i, (cols, buy) in enumerate(panels):
        if not gaps:
            break
        if method == "seek":
            site = seek(words_from(past), gaps, cols, 4-i)
        else:
            site = balance(pool, cols)
        failures, pool, y = buy(site, past)
        past = past[1:]+[failures]
        for h, w in enumerate(words_from(past)):
            if pool >> h & 1:
                pos.add(w)
            else:
                neg.add(w)
        gaps = unresolved(pos, neg)
        path.append(dict(site=site, answer=y, pool=pool, gaps=sorted(gaps)))
    learned = monotone(pos, neg)
    require(bool(gaps) == (learned is None), "Refusal disagrees with monotone bounds")
    return dict(start=initial, path=path, solved=learned is not None), learned


def offer(panel, truth, k):
    def buy(j, past):
        y = panel.buy(truth, j)
        failures = panel.table[j] ^ (ALL*y)
        return failures, visible_pool(past[1:]+[failures], k), y
    return panel.table, buy


def enumeration(words, future, needed):
    """Represent the 16**4 site sequences as bits of one integer."""
    size = 16**4
    every = (1 << size)-1
    masks = []
    for t in range(4):
        block = 16**t
        repeated = every // ((1 << (16*block))-1)
        masks.append([(((1 << block)-1) << (j*block))*repeated for j in range(16)])
    wins = 0
    for depth in range(1, 5):
        for h in RULES:
            if (words[h] & (FULL >> depth)) != needed >> depth:
                continue
            valid = every
            for i in range(depth):
                goal = needed >> (depth-1-i) & 1
                valid &= sum(masks[i][j] for j, failures in enumerate(future[i]) if failures >> h & 1 == goal)
            wins |= valid
    return wins


def trial(s, item, panels, kernel, index):
    trace, feedback = item["purchases"], item["feedback"][index]
    offered = [offer(panel, truth, kernel) for panel, truth in panels]
    evidence = dict(s=s, kernel=kernel)
    truth = tuple(int(not w & kernel) for w in range(WORDS))
    for method in ("seek", "split"):
        record, table = inquiry(trace, feedback, offered, method)
        require(table is None or table == truth, "Incorrect repaired table")
        evidence[method] = record
    # Evaluation only. On a veto filter a complete monotone table needs
    # the maximal positive and all minimal negatives. Here just one is absent.
    pos, neg = examples(trace, feedback)
    boundary = {FULL ^ kernel} | {1 << i for i in range(10) if kernel >> i & 1}
    needed, = boundary-(pos | neg)
    extra = {needed}
    require(monotone(pos | (extra if truth[needed] else set()),
                     neg | (extra if not truth[needed] else set())) == truth, "Insufficient example")
    future = [[panel.table[j] ^ (ALL*panel.buy(word, j)) for j in range(16)] for panel, word in panels]
    wins = enumeration(words_from(trace[-10:]), future, needed)
    for method in ("seek", "split"):
        rec = evidence[method]
        seq = sum(t["site"] << (4*i) for i, t in enumerate(rec["path"]))
        require(bool(wins >> seq & 1) == rec["solved"], "Oracle disagreement")
    evidence.update(boundary=needed, winning_sequences=wins.bit_count())
    return evidence


def diagnose(write=False):
    require(digest("REPAIR.md") == "0ae0bf9f223e9bac9bcc21841c488840902085545fc4750086136ec48ce83d2f"
            and digest("audit.json") == "8ee7ddaee34e17310fe18252f935849848aed3892e70d592b5f6403b1c3e651a",
            "Changed repair setup")
    cases = read("audit.json")["missing_boundaries"]
    paid = map(json.loads, (HOME/"calibration.jsonl").read_bytes().splitlines())
    records = []
    for (s, rows), observed in zip(blocks(), paid, strict=True):
        relevant = [case for case in cases if case["stream"] == s]
        if relevant:
            panels = [(View(s, 1, r, public(r)), r["truth"][1]) for r in rows[92:96]]
            for case in relevant:
                k = case["kernel"]
                result = trial(s, observed["data"][1], panels, k, list(FILTERS.values()).index(k))
                require(case["missing"] == [result["boundary"]], "Different extremal example")
                records.append(result)
    check_file("repair.jsonl", journal(records), write)
    summary = dict(streams=len({r["s"] for r in records}), cases=len(records),
                   gaps=sum(len(r["seek"]["start"]) for r in records),
                   seek=sum(r["seek"]["solved"] for r in records),
                   split=sum(r["split"]["solved"] for r in records),
                   uniform_numerator=sum(r["winning_sequences"] for r in records),
                   sequences_per_case=16**4,
                   reachable=sum(r["winning_sequences"] > 0 for r in records))
    hashes = source_hashes(HOME, ["audit.json", "REPAIR.md", "repair.py", "repair.jsonl"])
    check_file("repair.json", encode(dict(hashes=hashes, summary=summary)), write)
    print("Challenge", summary)
