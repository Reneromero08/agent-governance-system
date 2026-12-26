"""Construct a controller from outer supports and verify the entire decision tree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256

from octets import YES, insist
from replay_stock import verify


def compile_policy(table, low, queries, equal):
    """Every used pivot loses all definite opposites on the chosen branch."""
    def private(i):
        return bytes([i, 2, 128+2*i, 129+2*i])

    def reduce_group(live, available):
        if len(live) == 1:
            return private(live[0])
        options = []
        for q in available:
            left = tuple(i for i in live if table[q][i] & ~YES)
            right = tuple(i for i in live if table[q][i] & YES)
            if max(len(left), len(right)) >= len(live):
                continue
            if equal and len(left)+len(right) != len(live):
                continue
            options.append((max(len(left), len(right)), q, left, right))
        insist(options, ("No reducing pivot", low, live, equal))
        _, q, left, right = min(options)
        rest = tuple(j for j in available if j != q)
        return bytes([q, YES])+reduce_group(left, rest)+reduce_group(right, rest)

    result = reduce_group(low, queries)
    for i in reversed(range(len(table))):
        if i not in low:
            result = bytes([i, 3])+result+private(i)
    return result


class Audit:
    def __init__(self, rig):
        self.rig = rig
        self.programs = sha256()
        self.totals = Counter()

    def run(self, table, low, queries, equal):
        n = len(table)
        bank = bytes(1 if i in low else 2 for i in range(n))
        code = compile_policy(table, low, queries, equal)
        packet, = self.rig.store((bank+code,))
        self.programs.update(len(packet).to_bytes(4, "big")+packet)
        row = verify(table, packet[:n], packet[n:])
        insist(row["base"] == 2*n-len(low) and row["one"] == 4*n-len(low), "Stock drift")
        if equal:
            insist(row["unequal"] == 0, "Different honest paths")
        self.totals.update(programs=1, equal=int(equal), assignments=row["assignments"],
                           paths=row["paths"], fault_paths=row["fault_paths"])
        return dict(row, low=list(low), packet=sha256(packet).hexdigest())
