"""Infer characters of a binary kernel from the support filtration, with no task labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from collections import defaultdict
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"constructing_a_quotient"
sys.path.insert(0,str(PREVIOUS))
from families import Family,indices,check


class Constraints:
    def __init__(self,n):
        self.n = n
        self.rows = {}
        self.witnesses = []

    def impose(self,entries,order):
        z = 0
        for j in entries:
            z ^= 1<<j
        while z:
            k = z.bit_length()-1
            if k not in self.rows:
                self.rows[k] = z
                if order:
                    self.witnesses.append(tuple(entries))
                return
            z ^= self.rows[k]

    def state(self):
        d = self.n-len(self.rows)
        if d!=1:
            return d,None
        x = 1<<next(i for i in range(self.n) if i not in self.rows)
        for k in sorted(self.rows):
            if (self.rows[k]&x).bit_count()%2:
                x |= 1<<k
        check(x and all(not (x&row).bit_count()%2 for row in self.rows.values()),"Broken lift")
        return d,x


def triples(mapping,work):
    # Every nonzero A in A+B+C=0 has a hit where exactly one of
    # B and C also hits. Look at the sparsest such bucket for A.
    buckets = defaultdict(list)
    for col in mapping:
        for k in indices(col):
            buckets[k].append(col)
    trials = 0
    for a,i in mapping.items():
        bucket = min((buckets[k] for k in indices(a)),key=len)
        for b in bucket:
            if mapping[b]<=i:
                continue
            trials += 1
            j = mapping.get(a^b)
            if j is not None and i<j:
                yield i,mapping[b],j
    work["lookups"] = trials


def infer(columns,period):
    base = Family(columns,period)
    n = len(columns)
    # Normalize a representative of each character by choosing its
    # value zero on the pivot records. This changes no kernel value.
    variables = sorted(range(n),key=lambda j:(columns[j].bit_count(),j))
    slot = {j:i for i,j in enumerate(variables)}
    system = Constraints(n)
    for i in base.pivots:
        system.impose([slot[i]],0)
    dimensions = [len(base.free)]
    chosen = None
    predictions = None
    work = dict(zero=0,duplicates=0,triples=0)
    def checkpoint(order):
        nonlocal chosen,predictions
        d,x = system.state()
        dimensions.append(d)
        if d==1 and chosen is None:
            chosen = order
            predictions = sum(1<<variables[i] for i in indices(x))
    for i,x in enumerate(variables):
        if not columns[x]:
            system.impose([i],1)
            work["zero"] += 1
    checkpoint(1)
    rep = {}
    for i,x in enumerate(variables):
        v = columns[x]
        if v and rep.setdefault(v,i)!=i:
            system.impose([i,rep[v]],2)
            work["duplicates"] += 1
    checkpoint(2)
    for t in triples(rep,work):
        system.impose(t,3)
        work["triples"] += 1
    checkpoint(3)
    check(len(system.witnesses)==dimensions[0]-dimensions[-1],"Bad rank certificate")
    cert = [[variables[i] for i in row] for row in system.witnesses]
    return dict(shape=dimensions,order=chosen,work=work,cert=cert,
                character=None if predictions is None else hex(predictions))
