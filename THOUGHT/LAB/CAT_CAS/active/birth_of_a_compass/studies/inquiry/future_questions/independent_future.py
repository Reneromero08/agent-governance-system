"""Rebuild signed margins and explicitly run every live rival to its earliest boundary.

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

import numpy as np

from branching import HOME, PREV, encode, journal, read, require, seal, source_hashes
from rebuild import ALL, BASE, D, START, Archive, advance, check_panel, old_schedule, prepare, revise, start


def binary_column(cols, rule, j):
    return int(rule in cols[j])


def compatible(cols, j, y):
    return cols[j] if y else ALL-cols[j]


def split(evidence, cols, q):
    pool = ALL.intersection(*evidence)
    return min(range(16), key=lambda j: (abs(len(pool)-2*len(pool & cols[j])), (j-q) % 16))


def rivals_at(board, first, evidence, candidates, memory, r, steps):
    """Follow the rival's *own* history after a miss too, then test for actual activation."""
    reachable = 0
    for rival in candidates:
        hist = list(evidence)
        streak = r
        for age in range(steps):
            _, cols, q, _ = board[age]
            site = first if age == 0 else split(hist, cols, q)
            y = binary_column(cols, rival, site)
            hist = (hist+[compatible(cols, site, y)])[-5:]
            streak = streak+1 if binary_column(cols, memory, site) == y else 0
        if streak >= r+steps:
            reachable |= 1 << rival
    return reachable


def independent_x(live, cols, pool, stored, ref):
    def scale(a, b):
        return (512*a+b)//(2*b)
    result = []
    for j, col in enumerate(cols):
        support = len(pool & (col if stored in col else ALL-col))
        f = len(pool) or 1
        p = D-live[j] if stored in col else live[j]
        result.append([scale(support, f), scale(4*support*(f-support), f*f),
                       scale(p, D), scale(4*p*(D-p), D*D), 256*int((stored in col) != (ref in col))])
    return result


def controls(board, i, ref, state, matches):
    words, cols, q, _ = board[i]
    live, _, action, _ = prepare(state, words, cols, ref, q)
    h, r, _, challenge, partition = action
    pool = ALL.intersection(*state[-1])-{h}
    require(matches == r and all(c["n"] == len(pool) and c["mask"] == sum(2**v for v in pool)
            and c["q"] == q and c["x"] == independent_x(live, cols, pool, h, ref)
            and c["challenge"] == challenge and c["split"] == partition for c in board.cells[i]),
            "Different geometry at decision")
    return pool


class Sequence(list):
    """Public boards with score rows indexed by the panel of the intervention."""

    def __init__(self):
        super().__init__()
        self.cells = {}


def rebuild(s, records, log, cells, key, stats, thresholds, excluded):
    a, b, _, _ = old_schedule(s)
    gap = 16+int(np.random.default_rng(2900000000+s).integers(22, 29, 2)[0])
    face, = {0, 1, 2}-{a//32, b//32}
    third = face*32+b%32
    board = Sequence()
    for i in range(96):
        row = next(records)
        words, cols = check_panel(row, s, i, a, b)
        truths = [words[b], words[b ^ 2], words[third], row["truth"][1]]
        board.append((words, cols, row["q"], truths))
        require(log["public"][i] == [row["public"], row["q"]], "Public view")
    require(log["s"] == s and len(log["public"]) == 96, "Wrong buyer")
    payments = iter(bytes.fromhex(log["paid"]))

    def check(j, y):
        require(next(payments) == 16*y+j, "Changed branch purchase")
        stats["purchases"] += 1

    warm = START
    for words, cols, q, _ in board[:16]:
        bit = binary_column(cols, a, q)
        check(q, bit)
        warm = revise(warm, cols[q], bit)
    ref = warm.index(max(warm[:96]))
    state = (start(warm, "partial"), BASE, Archive(), [])
    for i in range(16, 82):
        words, cols, q, truth = board[i]
        if i >= 56 and state[2].hits == 0 and len(state[3]) == 5:
            break
        work = prepare(state, words, cols, ref, q)[-1]
        bit = (truth[3 if i >= gap else 0] >> q) % 2
        check(q, bit)
        state = advance(state, work, ref, words, cols, q, bit)
    else:
        require(excluded.get(str(s)) == "no_reset" and next(payments, None) is None, "Reset exclusion")
        return
    begin = i
    require(state[2].rule == b and str(s) not in excluded, "Unverified storage or exclusion")
    for t in thresholds:
        for d in (1, 2, 3):
            cell = next(cells)
            pivot = begin+t-d
            require([cell[k] for k in ("s", "i", "t", "d")] == [s, pivot, t, d], "Cell order")
            board.cells.setdefault(pivot, []).append(cell)
    for i in range(begin, max(board.cells)+1):
        if i in board.cells:
            candidates = controls(board, i, ref, state, i-begin)
            for first in range(16):
                for steps in (1, 2, 3):
                    reached = rivals_at(board[i:i+3], first, state[-1], candidates, b, i-begin, steps)
                    require(all(c["aliases"][first][steps-1] == reached for c in board.cells[i]),
                            "Rival path disagrees with the mask")
                    stats["rival_rollouts"] += len(candidates)
                for arm in range(4):
                    branch = state
                    trace, losses = [], []
                    for age in range(7):
                        words, cols, q, truths = board[i+age]
                        live, signed, actions, work = prepare(branch, words, cols, ref, q)
                        site = first if age == 0 else actions[-1]
                        face_now = truths[arm]
                        bit = face_now >> site & 1
                        check(site, bit)
                        trace.append((actions[1], live, signed, site, bit))
                        if age:
                            raw = sum((p-D*(face_now >> z & 1))**2 for z, p in enumerate(live))
                            losses.append((actions[1], raw, (face_now ^ signed).bit_count()*D*D))
                        if age < 6:
                            branch = advance(branch, work, ref, words, cols, site, bit)
                    key.update(journal(trace))
                    for c in board.cells[i]:
                        active = [idx for idx, (streak, _, _) in enumerate(losses) if streak >= c["t"]]
                        extra = sum(losses[k][2] for k in active)
                        loss = extra+sum(raw for k, (_, raw, _) in enumerate(losses) if k not in active)
                        require(c["scores"][first][arm] == [loss, extra, len(active), min(active)+1 if active else 0]
                                and c["later"][first][arm] == "".join("%x"%z[3] for z in trace[1:]),
                                "Different branch or score")
                        stats["scored_forecasts"] += 6
        if i != max(board.cells):
            words, cols, q, _ = board[i]
            bit = binary_column(cols, b, q)
            check(q, bit)
            state = advance(state, prepare(state, words, cols, ref, q)[-1], ref, words, cols, q, bit)
    require(next(payments, None) is None, "Unspent entry")


def audit(split, write=False):
    training = split == "train"
    low, bank, thresholds = (1900, PREV, (4, 5, 6, 8)) if training else (2100, HOME, (3, 7, 9))
    paths = read(split+"_paths.json")
    stats = dict(purchases=0, rival_rollouts=0, scored_forecasts=0)
    key = sha256()
    rows, ledger, cells = [iter(map(json.loads, p.read_bytes().splitlines())) for p in
                           (bank/"records.jsonl", HOME/(split+"_paid.jsonl"), HOME/(split+"_cells.jsonl"))]
    for s in range(low, low+64):
        rebuild(s, rows, next(ledger), cells, key, stats, thresholds, paths["excluded"])
        if (s-low+1) % 16 == 0:
            print("Audited", split, s-low+1, flush=True)
    require(all(next(it, None) is None for it in (rows, ledger, cells)), "Trailing inputs")
    require(paths["commitment"] == key.hexdigest() and stats["purchases"] == paths["purchases"]
            and stats["scored_forecasts"] == 384*paths["cells"], "Audit totals")
    names = ["independent_future.py", split+"_paths.json", "../commitment_distance/rebuild.py",
             "../online_map/inspect_online.py", "../adaptive_memory/independent.py",
             "../partial_trust/inspect_trust.py", "../rule_recall/reconstruct.py"]
    report = dict(**stats, hashes=source_hashes(HOME, names), commitment=key.hexdigest())
    seal(HOME/(split+"_audit.json"), encode(report), write)
    print("Independent", split, stats, flush=True)
    return report
