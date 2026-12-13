"""Decide from the first drafts, then generate only the requested continuation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B switch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from random import Random
import sys

from labio import check, decode
from challenge_reader import CAP
from editor import choose, reload, student
from frames import independent
from geometry import import_memory
from ledger import ident, pack, span
from newblind import DECORRELATED
from pointer import scores
from rank_trigger import COUNT_RULE
from relative import advantage
from trigger import count, draw, load

RANK_RULE = "d6703a70ac015805db2b48bc6bb7a7e6c8aae158ab4f7db2c8667c0666142965"


def continuation(obs, first, reader, table, stream, enabled):
    if enabled:
        edited, log = choose(table, obs)
    else:
        edited, log = obs, dict(trace=[], inspected=0, reason="skip")
    second = draw(reader, edited, 3275000+stream)
    stable = independent(obs, first+second)
    queue = list(stable)
    for w in first+second:
        if len(queue) >= CAP:
            break
        if w not in queue:
            queue.append(w)
    return dict(**log, frame=ident(edited["response"]), queue=queue[:CAP], enumerated=0,
                generated=32, drafts=ident(first+second), combined=len(stable),
                initial=len(independent(obs, first)), invoked=enabled)


def propose(data):
    check(set(data) == {"survey", "pin", "streams", "reader", "editor", "count",
                        "rank", "controls"}, "Extra worker input")
    episodes = import_memory(data["survey"].encode(), data["pin"])
    reader = student(data["reader"].encode())
    table = advantage(scores(reload(data["editor"].encode(), DECORRELATED)))
    count_rule = load(data["count"].encode(), COUNT_RULE)
    rank_rule = load(data["rank"].encode(), RANK_RULE)
    firsts, switches = [], []
    for ep, s in zip(episodes, data["streams"], strict=True):
        check(not ep["trials"], "Expected a new survey")
        obs = ep["survey"]
        first = draw(reader, obs, 3175000+s)
        firsts.append(first)
        amount = count(obs, first)
        rank = len(independent(obs, first))
        capacity = len(obs["response"])-span(obs["response"])
        switches.append(dict(stable=amount, rank=rank, capacity=capacity,
                             decisions=dict(learned=rank_rule[rank], count=count_rule[amount],
                                            alarm=rank < capacity, always=True, never=False)))
    if data["controls"]:
        order = list(range(len(switches)))
        Random(840105).shuffle(order)
        for i, j in enumerate(order):
            source = switches[j]["decisions"]
            switches[i]["decisions"].update(shuffled=source["learned"], count_shuffled=source["count"])
    commitment = ident(switches)
    plans = []
    for ep, s, first, row in zip(episodes, data["streams"], firsts, switches, strict=True):
        use = row["decisions"]["learned"]
        opts = dict(learned=continuation(ep["survey"], first, reader, table, s, use))
        if data["controls"]:
            opts["other"] = continuation(ep["survey"], first, reader, table, s, not use)
        plans.append(opts)
    check(ident(switches) == commitment, "Choice changed during drafting")
    return dict(switches=switches, plans=plans, decision=commitment, table=table, reader=reader)


if __name__ == "__main__":
    sys.stdout.buffer.write(pack(propose(decode(sys.stdin.buffer.read()))))
