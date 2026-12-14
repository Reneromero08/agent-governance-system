"""Compact sealed transcripts for repeated arrival trials.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from hashlib import sha256

from arrival242 import check_members, final_groups, price
from bound235 import load
from check_gap242 import exact
from peel227 import digest, encoded, need


def pack(log):
    record = bytearray()
    for i,group,calls in log:
        record.extend((i,len(group),len(calls)))
        record.extend(group)
        for pair in calls:
            record.extend(pair)
    return bytes(record)


def unpack(record):
    seq = iter(record)
    for i in seq:
        size,count = next(seq),next(seq)
        group = tuple(next(seq) for _ in range(size))
        calls = [(next(seq),next(seq)) for _ in range(count)]
        yield i,group,calls


def seal(logs):
    h = sha256()
    for key,prefix,failed,raw in logs:
        h.update(encoded([key,prefix,failed,digest(raw)]))
    return h.hexdigest()


class Grade:
    def __init__(self):
        ref = load("mera242.json")
        self.xs = ref["x_ticks"]
        self.incident = [[] for _ in self.xs]
        for t in sorted({tuple(sorted(i//2 for i in t)) for t in ref["guard"]}):
            need(len(set(t))==3,"Mirror overlap")
            for i in t:
                self.incident[i].append(tuple(j for j in t if j!=i))
        final = exact(self.xs)
        self.expected = [tuple(sorted(g)) for j,g in enumerate(final) if j==min(g)]

    def cost(self,log):
        check_members(log,self.incident)
        need(final_groups(log)==self.expected,"Changed island")
        return price(log)
