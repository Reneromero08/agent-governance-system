"""Only the purchased stream enters the synthesis process. The clock is read-only.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "learning_to_audit"))
from clean43 import vote
from phase43 import Phase

TEST = 128
WIDTH = 4
DEPTH = 4
BUDGET = 4096


def check(ok):
    if not ok:
        raise ValueError("invalid induction input or budget")


def data(rows):
    """Use each paid event as both a raw vote and a possible source of predicates."""
    check(len(rows) == 639)
    out = []
    for a, s, f in rows:
        check(type(f) is int and 0 <= f < 1024)
        out.append((vote(a, s), (a, 1024+s, 2048+f)))
    return out


def transform(record, atoms):
    x, fields = record
    for op in atoms:
        if op % 4096 in fields:
            x = -x if op >= 4096 else 0
    return x


def evaluate(stream, program, inherited):
    """Score an existing clock's prospective predictions against raw purchased votes."""
    support, *atoms = program
    g = Phase((support, *inherited[1:]))
    cut = len(stream) - TEST
    for row in stream[:cut]:
        g.feed(transform(row, atoms))
    val = 0
    used = 0
    # Hold the prediction fixed before seeing any part of the quiz.
    if g.cycle:
        for t in range(cut, len(stream)):
            val += g.lookup(t) * stream[t][0]
        used = TEST
    drops = g.work["drop"]
    for row in stream[cut:]:
        g.feed(transform(row, atoms))
    table = g.export()
    eligible = bool(used and table and g.work["drop"] == drops and 0 not in table[1])
    # Include every old feed, the new predicates, looking up the quiz and exporting.
    cost = sum(g.work.values()) + len(stream)*(len(atoms)+1) + 2*used
    cost += len(g.cycle) + 1
    return val, eligible, table, cost, g.work["write"], g.work["drop"]


def encode(program, gate):
    support, *atoms = program
    return [support, gate] + [v for op in atoms for v in divmod(op, 256)]


def decode(payload, inherited):
    check(2 <= len(payload) <= 2+2*DEPTH and len(payload)%2 == 0)
    check(all(type(x) is int and 0 <= x < 256 for x in payload))
    support, gate, *body = payload
    atoms = tuple(a*256 + b for a,b in zip(body[::2], body[1::2]))
    check(0 < gate <= TEST+1 and support in settings(inherited))
    check(list(atoms) == sorted(atoms) and len({v%4096 for v in atoms}) == len(atoms))
    for op in atoms:
        check(op < 8192 and (op%4096 in (16,17) or
               1024 <= op%4096 <= 1028 or 2048 <= op%4096 < 3072))
    return (support, *atoms), gate


def settings(inherited):
    return [x for x in (2,4,8,12,16) if x <= inherited[0]]


def propose(stream, program, gate, inherited):
    v, ok, table, bill, written, drops = evaluate(stream, program, inherited)
    return dict(program=table if ok and v >= gate else None, val=v, eligible=ok,
                bill=bill, draft_cells=written, drops=drops)


def fit(records, inherited):
    check(len(records) == 51)
    streams = [data(rows) for rows in records]
    # All literals come from fitting events, never the quiz or a grader table.
    fields = {f for s in streams for x, fs in s[:-TEST] if x for f in fs}
    alphabet = sorted(fields | {4096+f for f in fields})
    # The rotating screen uses one of three correlated histories per bag.
    screen = [streams[3*i+i%3] for i in range(len(streams)//3)]
    charges = Counter()
    history = []
    def rank(program, sample):
        signal = eligible = gross = work = 0
        for stream in sample:
            val, ok, _, cost, _, _ = evaluate(stream, program, inherited)
            signal += val*int(ok)
            gross += val
            eligible += ok
            work += cost
        charges.update(programs=1, streams=len(sample), work=work)
        check(charges["programs"] <= BUDGET)
        return (-signal, -gross, -eligible, work, program)

    beam = [()]
    finalists = set()
    for depth in range(DEPTH+1):
        if depth:
            proposals = {tuple(sorted((*base, x))) for base in beam for x in alphabet
                         if x%4096 not in {t%4096 for t in base}}
        else:
            proposals = {()}
        candidates = sorted((s,*p) for p in proposals for s in settings(inherited))
        # Bound the worst case even if there are many distinct field values.
        room = (BUDGET-charges["programs"]-100)//(DEPTH+1-depth)
        if len(candidates) > room:
            candidates = sorted(Random(4400+depth).sample(candidates, room))
        scores = sorted(rank(p, screen) for p in candidates)
        beam = list(dict.fromkeys(p[-1][1:] for p in scores))[:WIDTH]
        finalists.update(x[-1] for x in scores[:16])
        history.append(dict(depth=depth, size=len(candidates), best=scores[0], beam=beam,
                            ledger=sha256(json.dumps(scores).encode()).hexdigest()))
        print("depth",depth,"tested",len(scores),"top",scores[0],file=sys.stderr,flush=True)
    finals = sorted(rank(p, streams) for p in sorted(finalists))
    winner = finals[0][-1]
    rng = Random(440092)
    nulls = []
    for stream in streams:
        shuffled = rng.sample(stream, len(stream))
        val, ok, _, cost, _, _ = evaluate(shuffled, winner, inherited)
        charges.update(null_streams=1, work=cost+len(stream))
        nulls.append(val if ok else 0)
    gate = max([0, *nulls])+1
    code = encode(winner, gate)
    check(decode(code, inherited) == (winner,gate))
    return dict(code=code, history=history, alphabet=alphabet, costs=charges,
                ranking=finals, null=nulls, input_digest=sha256(json.dumps(records).encode()).hexdigest())


if __name__ == "__main__":
    records, inherited = json.load(sys.stdin)
    print(json.dumps(fit(records, tuple(inherited)), sort_keys=True))
