"""Learn a rejection rule from abstract planning failures alone.

FRAME: bridge
CONSTRUCTION INPUTS: the stored capacity recurrence and small virtual games with independent predictions
VERIFICATION INPUTS: exhaustive external columns, viable continuations, general proof of the winning expression
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from functools import cache
from itertools import product,combinations_with_replacement
from evidence import check,ident
from capacity_grammar import prices


def reply(credits,predictions,z):
    return tuple(sorted(c-int(a!=z) for c,a in zip(credits,predictions,strict=True)
                        if c or a==z))


@cache
def solves(credits,h):
    # One representative per required result. Permit even experiments
    # that the actual machine may never be able to perform.
    if len(credits)<2:
        return True
    if not h or len(credits)>1<<h:
        return False
    for column in product(range(2),repeat=len(credits)):
        if all(solves(reply(credits,column,z),h-1) for z in (0,1)):
            return True
    return False


def viable(cells,k):
    credits = tuple(c for c,v in cells)
    counts = sum(v==2 for c,v in cells)
    for choice in product((0,1),repeat=counts):
        bits = iter(choice)
        column = tuple(v if v<2 else next(bits) for c,v in cells)
        if all(solves(reply(credits,column,z),k-1) for z in (0,1)):
            return True
    return False


def estimate(cells,unknown,z,values):
    charge = 0
    for credit,prediction in cells:
        same = values[3-credit]
        other = values[4-credit] if credit else 0
        if prediction==2:
            charge += (0,same,other,same if z else other,other if z else same)[unknown]
        else:
            charge += same if prediction==z else other
    return charge


def join(how,a,b):
    return (a,b,min(a,b),max(a,b),(a+b+1)//2,a+b)[how]


def train_gate(reader):
    # 2 marks undecided. Include only roots in which a later failure
    # could be the fault of this choice rather than the initial demand.
    rec = reader[25][5]
    trials = []
    for k in range(1,6):
        for size in range(2,6):
            for cells in combinations_with_replacement(tuple(product(range(3),range(3))),size):
                if not solves(tuple(c for c,v in cells),k):
                    continue
                trials.append((k,cells,viable(cells,k)))
    counts = {}
    for off,depth,unknown in product((0,1,2),(0,1,2),range(5)):
        for k,cells,won in trials:
            val = prices(rec,max(0,k-depth))
            a,b = [estimate(cells,unknown,z,val) for z in (0,1)]
            for how in range(6):
                if join(how,a,b)>1<<max(0,k-off):
                    rule = unknown,how,off,depth
                    entry = counts.setdefault(rule,[0,0,None])
                    entry[int(won)] += 1
                    if won and entry[2] is None:
                        entry[2] = k,cells
    for item in product(range(5),range(6),range(3),range(3)):
        counts.setdefault(item,[0,0,None])
    legal = [(v[0],p) for p,v in counts.items() if v[1]==0]
    score,winner = min(legal,key=lambda x:(-x[0],x[1]))
    print('gate',len(trials),sum(r[2] for r in trials),winner,score,len(legal),flush=True)
    check(score>0,'No predictive expression')
    facts = dict(cases=len(trials),successful=sum(r[2] for r in trials),
                 table=ident(trials),results=sorted(counts.items()),safe=len(legal),
                 best=[c for v,c in legal if v==score],pruned=score)
    return winner,facts
