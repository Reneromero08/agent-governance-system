"""Ordered full validation, local elimination, one-record transfer, and unlimited controls.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from panel74 import bits
from rank74 import FIXED,NAMES,rank

BASE = ("local73","carry73","orbit73","local6","all6")
ARMS = BASE+NAMES


def search(P,C,mode,arm,weights):
    # Order is fixed by the parent. Never discard a plan based on a
    # prediction. A score only decides which rejected pair to remember.
    literal = arm in ("local73","carry73")
    single = arm in NAMES
    coeff = weights if arm=="learned" else FIXED.get(arm)
    counts = dict(tests=0,profiles=0,reps=0,contacts=0,proposals=0,peak=0,tables=0)
    memory = []
    trace = []
    for j in range(len(P.tables)):
        alive = P.all^int(j==0)
        best = None

        def project(pos):
            nonlocal alive,best
            counts["profiles"] += 1
            counts["contacts"] += len(P.members)
            if literal:
                allowed = C.literal(pos,j,mode)
                counts["reps"] += 1
            else:
                allowed,feat,n,_ = C.measure(pos,j,mode)
                counts["reps"] += n
                if single:
                    value = rank(feat,coeff)
                    if best is None or value>best[0]:
                        best = value,pos
            alive &= allowed

        def add(fail):
            if arm in ("local73","carry73","orbit73"):
                block = [next(bits(fail))]
            else:
                block = P.slate(fail)
            counts["proposals"] += len(block)
            for pos in block:
                key = pos if literal else pos//P.q
                project(key)
                if arm in ("carry73","orbit73","all6") and key not in memory:
                    memory.append(key)

        if not j:
            add(P.u.failed)
            if single:
                trace.append(best[1])
        else:
            for pos in memory:
                project(pos)
                if not alive:
                    break
        counts["tables"] += int(bool(alive))
        while alive:
            k = (alive&-alive).bit_length()-1
            fail = P.fail(j,mode,k)
            counts["tests"] += 1
            if not fail:
                return dict(out=[j,k],counts=counts,trace=trace)
            add(fail)
            assert not alive>>k&1
        if single:
            assert best is not None
            memory = [best[1]]
            trace.append(best[1])
        counts["peak"] = max(counts["peak"],len(memory))
    return dict(out=None,counts=counts,trace=trace)


def enumerate_order(P,mode):
    n = 0
    for j in range(len(P.tables)):
        for k in range(int(j==0),len(P.wires)):
            n += 1
            if P.fail(j,mode,k)==0:
                return [j,k],n
    return None,n


def stale(P,C,mode):
    # Negative control. A single-table certificate reused as a permanent
    # veto without remeasurement. Still require a full check to accept.
    exclusions = P.all
    for j in range(len(P.tables)):
        alive = exclusions& (P.all^int(j==0))
        if not j:
            exclusions &= C.literal(next(bits(P.u.failed)),j,mode)
            alive &= exclusions
        while alive:
            k = (alive&-alive).bit_length()-1
            fail = P.fail(j,mode,k)
            if not fail:
                return [j,k]
            exclusions &= C.literal(next(bits(fail)),j,mode)
            alive &= exclusions
            assert not alive>>k&1
    return None
