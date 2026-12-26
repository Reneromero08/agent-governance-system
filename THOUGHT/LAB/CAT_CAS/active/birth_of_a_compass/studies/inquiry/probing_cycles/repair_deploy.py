"""Synthesize each deployment and replay its honest and faulty paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import product

from question_plan import LONG, SHORT, YES, bits, insist
from replay_stock import verify


def restore_record(p, rig, record):
    """Rebuild letter bounds from public facts and that leaf's additional bits."""
    n = p.n
    raw = (1 << (n.bit_length()+1))-4
    table = [[3 if i == q else raw for i in range(n)] for q in range(n)]
    for i, q in enumerate(p.partners):
        for j, x in enumerate(p.names):
            table[q][x] = table[x][q] = (YES if i == j else
                                          raw if p.rows[i] >> j & 1 else raw ^ YES)
    if record:
        data, = rig.store((b"".join(bytes(v) for v in record),))
        for start in range(0, len(data), 4):
            q, x, test, bit = data[start:start+4]
            insist(q in p.partners and x in p.names and bit < 2 and test in (SHORT, LONG, YES),
                   "Test outside menu")
            table[q][x] &= test if bit else ~test
            table[x][q] = table[q][x]
            insist(table[q][x], "Impossible local record")
    masks = [table[q][x] for q, x in zip(p.partners, p.names, strict=True)]
    for i, q in enumerate(p.partners):
        for j, x in enumerate(p.names):
            if i == j:
                continue
            if masks[i] == SHORT:
                # A family has one sibling.
                table[q][x] &= ~SHORT
            if masks[i] == masks[j] == LONG:
                # Two known long pairs cannot be parallel across the same
                # octet split. Parallel pairs would need reciprocal arrows.
                table[q][x] &= ~LONG
            table[x][q] = table[q][x]
            insist(table[q][x], "Unreachable combination")
    return table, masks


def program(p, table, masks):
    def private(i):
        return bytes([i, 2, 128+2*i, 129+2*i])

    def route(live, used):
        if len(live) == 1:
            return private(p.names[live[0]])
        options = []
        for i in live:
            if i in used:
                continue
            q, mask = p.partners[i], masks[i]
            row = table[q]
            yes = tuple(j for j in live if row[p.names[j]] & mask)
            no = tuple(j for j in live if row[p.names[j]] & ~mask)
            if yes and no and len(yes)+len(no) == len(live):
                options.append((max(len(yes), len(no)), i, no, yes))
        insist(options, ("No safe split", live, used))
        _, i, no, yes = min(options)
        return (bytes([p.partners[i], masks[i]]) +
                route(no, used | {i})+route(yes, used | {i}))

    code = route(tuple(range(p.r)), set())
    for i in reversed(range(p.n)):
        if i not in p.names:
            code = bytes([i, 3])+code+private(i)
    return code


class Deploy:
    def __init__(self, rig):
        self.rig = rig
        self.digest = sha256()
        self.total = Counter()
        self.worst = 0

    def replay(self, p, record):
        table, masks = restore_record(p, self.rig, record)
        bank = bytes(1 if i in p.names else 2 for i in range(p.n))
        packet, = self.rig.store((bank+program(p, table, masks),))
        report = verify(table, packet[:p.n], packet[p.n:])
        insist(report["unequal"] == 0 and report["one"] == 4*p.n-p.r and
               report["paths"] == 2*p.n, "Transcript leak or inventory drift")
        self.digest.update(bytes([len(record)])+b"".join(map(bytes, record))+packet)
        self.total.update(programs=1, assignments=report["assignments"],
                          fault_paths=report["fault_paths"], honest=report["paths"])
        self.worst = max(self.worst, report["worst"])

    def fixed(self, p, questions, words):
        total = 0
        for word in words:
            self.replay(p, tuple((*q, (word >> j) & 1) for j, q in enumerate(questions)))
            total += 1
        return total

    def adaptive(self, p, decisions):
        """Enumerate both diagonal answers and all terminal batch bits."""
        counts, log = Counter(), []
        def visit(known, short, record):
            choice = decisions[known, short]
            if isinstance(choice, int):
                q = p.ask(choice, choice, SHORT)
                log.append([*q])
                for bit in range(2):
                    visit(known | (1 << choice), short | (bit << choice), record+((*q, bit),))
            else:
                batch = tuple(p.ask(i, j, LONG if known >> i & 1 else YES) for i, j in choice)
                log.append([list(x) for x in batch])
                for answers in product((0, 1), repeat=len(batch)):
                    suffix = tuple((*q, bit) for q, bit in zip(batch, answers, strict=True))
                    self.replay(p, record+suffix)
                    counts[len(record)+len(batch)] += 1
        visit(0, 0, ())
        return dict(depths=dict(counts), policy=sha256(repr(log).encode("ascii")).hexdigest())
