"""Independent signed balances and directed cuts, with exact small enumeration.

FRAME: readout
OFF-FRAME: independent scalar scoring only after proposal freeze
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from objects import check


def close(n,arcs):
    relation = [1<<i for i in range(n)]
    for a,b in arcs:
        relation[a] |= 1<<b
    for i in range(n):
        bit = 1<<i
        for j in range(n):
            if relation[j]&bit:
                relation[j] |= relation[i]
    sink = 1<<(n-1)
    if relation[0]&sink:
        return None
    must = relation[0]
    can = sum(1<<i for i,x in enumerate(relation) if not x&sink)
    free = must^can
    return (must,can,tuple(x&free for i,x in enumerate(relation) if free>>i&1))


def exact(g):
    n,arcs = g
    if not arcs:
        return 0,close(n,[])
    rows,cols = zip(*arcs,strict=True)
    net = csr_matrix(([1]*len(arcs),(rows,cols)),shape=(n,n),dtype="int64")
    result = maximum_flow(net,0,n-1,method="dinic")
    residual = (net-result.flow).tocoo()
    legal = [(int(a),int(b)) for a,b,x in zip(residual.row,residual.col,residual.data,strict=True) if x]
    check(min(residual.data,default=0)>=0,"Capacity overflow")
    return int(result.flow_value),close(n,legal)


def enumerate_cuts(g):
    n,arcs = g
    values = {z:sum((z>>a&1) and not (z>>b&1) for a,b in arcs)
              for z in range(1,1<<(n-1),2)}
    low = min(values.values())
    best = [x for x in values if values[x]==low]
    def common(sides):
        answer = (1<<n)-1
        for x in sides:
            answer &= x
        return answer
    must = common(best)
    can = 0
    for x in best:
        can |= x
    free = must^can
    implies = tuple(free&common(x for x in best if x>>i&1) for i in range(n) if free>>i&1)
    return low,(must,can,implies)


def validate(g,reply,solution):
    n,arcs = g
    tag,where,marks = reply
    z = int(marks,16)
    check(0<=z<(1<<len(arcs)),"Bad action")
    signed = [0]*n
    residual = []
    for k,(i,j) in enumerate(arcs):
        if z>>k&1:
            signed[i] += 1
            signed[j] -= 1
            residual.append((j,i))
        else:
            residual.append((i,j))
    if any(signed[1:-1]):
        check(tag=="conservation" and 0<where<n-1 and signed[where],"Missed balance failure")
        return False
    family = close(n,residual)
    if family is None:
        check(tag=="open" and where is None,"Missed open walk")
        return False
    check(tag=="closed" and where==family[0] and (signed[0],family)==solution,"False closure")
    return True
