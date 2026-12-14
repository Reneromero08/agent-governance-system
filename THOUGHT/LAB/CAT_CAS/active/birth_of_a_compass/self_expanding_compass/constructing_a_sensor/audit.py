"""Check frozen programs and the exact attainable dimension by eliminating tap responses to repeats.

FRAME: readout
OFF-FRAME: verification of frozen sensors on reserved observations
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from random import Random
import numpy as np
from spaces import check,indices


class Eliminate:
    # Independent low-pivot elimination, recording dependencies in input order.
    def __init__(self,rows=()):
        self.rows = {}
        self.free = []
        for j,row in enumerate(rows):
            value,recipe = self.reduce(row,1<<j)
            if value:
                self.rows[value & -value] = value,recipe
            else:
                self.free.append(recipe)

    def reduce(self,row,m=0):
        while row:
            step = self.rows.get(row & -row)
            if step is None:
                break
            value,c = step
            m ^= c
            row ^= value
        return row,m

    def rank(self):
        return len(self.rows)

    def silent(self,x):
        # Assign the free bits uniformly and solve backwards for pivots.
        for k in self.rows:
            x &= ~k
        for k in sorted(self.rows,reverse=True):
            if (x&self.rows[k][0]).bit_count()&1:
                x |= k
        return x


def synthesize(A,N,base):
    responses = [sum((((x&y).bit_count()&1)<<i) for i,y in enumerate(N)) for x in A]
    elimination = Eliminate(responses)
    single = next((1<<j for j,v in enumerate(responses)
                   if not v and base.reduce(A[j])[0]),None)
    exact = []
    independent = Eliminate([row for row,_ in base.rows.values()])
    for mask in elimination.free:
        x = row_of(mask,A)
        z,_ = independent.reduce(x)
        if z:
            independent.rows[z & -z] = z,0
            exact.append(mask)
    return single,exact


def row_of(mask,A):
    row = 0
    for j in indices(mask):
        row ^= A[j]
    return row


def tap_only(readings):
    return np.logical_xor.reduce(readings,axis=1)


def apply(mask,A,raw):
    # The parity instrument receives only the requested columns of tap values.
    readings = [np.logical_xor.reduce(raw[:,list(indices(A[t]))],axis=1)
                for t in indices(mask)]
    return tap_only(np.column_stack(readings))


def panel(i,name,A,N,D,L,proposals,raw,logical):
    base = Eliminate(D)
    single,exact = synthesize(A,N,base)
    labels = Eliminate(D+L)
    dimension = labels.rank()-base.rank()
    model = proposals[-1]
    measured = len(exact)
    expected = ("missing_access" if measured<dimension else
                "multiple" if dimension>1 else "ready" if dimension else "already_visible")
    result = dict(expected=expected,exact_dimension=measured,taps=len(A),variants=[])
    for p in proposals:
        candidates = []
        costs = []
        for r in p["basis"]:
            mask = int(r["taps"],16)
            row = row_of(mask,A)
            check(row==int(r["row"],16),"Wrong port construction")
            candidates.append(row)
            costs.append(mask.bit_count())
        rank = Eliminate(D+candidates).rank()-base.rank()
        covered = (all(not labels.reduce(c)[0] for c in candidates)
                   and rank==measured==len(candidates))
        result["variants"].append(dict(status=p["status"],costs=costs,spans=covered,
            correct=covered and p["status"]==expected and p.get("need")==dimension))
    result["single_distinguishes"] = single is not None
    result["exact_costs"] = [z.bit_count() for z in exact]
    if dimension!=1 or measured!=1:
        return result
    truth = logical[0::2,0]^logical[1::2,0]
    result["positive"] = int(truth.sum())
    result["trials"] = len(truth)
    result["always_equal"] = int((~truth).sum())
    result["scores"] = {}
    result["guaranteed"] = {}
    def compare(label,mask):
        x = row_of(mask,A)
        verdicts = apply(mask,A,raw)
        hits = (verdicts[0::2]^verdicts[1::2])==truth
        guaranteed = not bool(base.reduce(x^L[0])[0])
        if guaranteed:
            check(hits.all(),"Physical replay disagreed with exact relation")
        result["scores"][label] = int(hits.sum())
        result["guaranteed"][label] = guaranteed
    compare("exact",exact[0])
    if single is not None:
        compare("single",single)
    for j,p in enumerate(proposals):
        if p["status"]=="ready":
            compare(("first","learned")[j],int(p["basis"][0]["taps"],16))
    if model["status"]=="ready":
        cost = result["variants"][-1]["costs"][0]
        rng = Random(f"uniform-{i}-{name}")
        compare("same_cost",sum(1<<k for k in rng.sample(range(len(A)),cost)))
    return result
