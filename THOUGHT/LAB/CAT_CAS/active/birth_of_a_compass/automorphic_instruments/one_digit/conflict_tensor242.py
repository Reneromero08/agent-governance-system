"""Exact binary network for a finite superposition of candidate triples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mera242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 multiscale representation of possible probe 7 conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard candidates and a constructed finite tensor state
OFF-FRAME: classify possible warnings on saved data under a chosen instrument model
"""
from collections import Counter, defaultdict
from itertools import product
from math import gcd, prod

from peel227 import need


# A basis state is a byte string. Its squared amplitude is its integer
# multiplicity divided by total mass. All amplitudes are nonnegative.
def change(a,b,gate,back=False):
    m,n,op = gate
    if op==0:
        return a,b
    if op==3:
        need(m==n,"Swap needs equal dimensions")
        return b,a
    sign = (1 if op>0 else -1)*(-1 if back else 1)
    if abs(op)==1:
        return a,(b+sign*a)%n
    return (a+sign*b)%m,b


def relabel(state,i,gate):
    def key(s):
        return s[:i]+bytes(change(s[i],s[i+1],gate))+s[i+2:]
    return {key(s):w for s,w in state.items()}


def classes(state,i):
    """One parent per set of child pairs with proportional environment slices."""
    rows = defaultdict(list)
    for s,w in state.items():
        rows[s[i:i+2]].append((s[:i]+s[i+2:],w))
    bins = defaultdict(list)
    for pair,row in sorted(rows.items()):
        factor = gcd(*(w for rest,w in row))
        signature = tuple(sorted((rest,w//factor) for rest,w in row))
        bins[signature].append((pair,factor))
    # Column c has entries sqrt(factor / sum of factors in c).
    # Distinct columns have disjoint supports, so the columns are orthonormal.
    return list(bins.values())


def layer(state,dims,use_gates):
    if len(dims)%2:
        dims = dims+[1]
        state = {s+bytes(1):w for s,w in state.items()}
    gates = {}
    if use_gates:
        for i in range(1,len(dims)-1,2):
            m,n = dims[i:i+2]
            if min(m,n)<2:
                continue
            def cost(table):
                a,b = (len(classes(table,j)) for j in (i-1,i+1))
                return max(a,b),a+b
            best,out,choice = cost(state),state,0
            for op in [1,2]+([-1] if n>2 else [])+([-2] if m>2 else [])+([3] if m==n else []):
                trial = relabel(state,i,(m,n,op))
                score = cost(trial)
                if score<best:
                    best,out,choice = score,trial,op
            if choice:
                gates[i] = (m,n,choice)
                state = out
    tables = [classes(state,i) for i in range(0,len(dims),2)]
    forward = [{pair:j for j,col in enumerate(tab) for pair,w in col} for tab in tables]
    upper = Counter()
    for s,w in state.items():
        key = bytes(f[s[2*k:2*k+2]] for k,f in enumerate(forward))
        upper[key]+=w
    return upper,tables,gates


def build(initial,use_gates=True):
    n = len(next(iter(initial)))
    need(1<n and len(initial)<256 and all(len(s)==n and max(s)<2 and w>0
         for s,w in initial.items()),"Expected 2+ binary sites and <256 occupied strings")
    state,dims,parts = initial,[2]*n,[]
    while len(dims)>1:
        state,tables,gates = layer(state,dims,use_gates)
        parts.append((tables,gates))
        dims = list(map(len,tables))
    need(state=={bytes(1):sum(initial.values())},"Root")
    return parts


def descend(parts,sites,mass):
    """Contract only the causal cone of requested sites, with exact integer weights."""
    positions = sorted(sites)
    steps = []
    width = 0
    for tables,gates in parts:
        middle = set(positions)
        local = {}
        for j,gate in gates.items():
            if j in middle or j+1 in middle:
                middle.update([j,j+1])
                local[j] = gate
        parents = sorted({i//2 for i in middle})
        steps.append((positions,local,parents,tables))
        positions = parents
        width = max(width,len(parents))
    need(positions==[0],"Bad cone")
    state = {bytes(1):mass}
    for out,local,parents,tables in reversed(steps):
        children = Counter()
        for s,w in state.items():
            cols = [tables[j][c] for j,c in zip(parents,s,strict=True)]
            denom = prod(sum(f for _,f in col) for col in cols)
            for branch in product(*cols):
                a = {}
                num = w
                for j,(pair,f) in zip(parents,branch,strict=True):
                    a[2*j],a[2*j+1] = pair
                    num *= f
                for j,gate in local.items():
                    a[j],a[j+1] = change(a[j],a[j+1],gate,True)
                need(num%denom==0,"Nonintegral probability mass")
                children[bytes(a[j] for j in out)] += num//denom
        state = children
    return state,width


def measure(triples,order,gates,local=False):
    initial = {bytes(int(i in t) for i in order):1 for t in triples}
    need(len(initial)==len(triples),"Repeated labels")
    parts = build(initial,gates)
    mass = len(initial)
    need(descend(parts,range(len(order)),mass)[0]==initial,"Wrong decoded support")
    profile = [max(map(len,tabs)) for tabs,_ in parts]
    nnz = sum(len(col) for tabs,_ in parts for tab in tabs for col in tab)
    ops = Counter(op for _,gs in parts for _,_,op in gs.values())
    data = dict(peak=max(profile),profile=profile,gates=sum(ops.values()),swaps=ops[3],entries=nnz)
    if local:
        width = 0
        hits = []
        for j,i in enumerate(order):
            marginal,d = descend(parts,[j],mass)
            count = marginal.get(bytes([1]),0)
            need(count==sum(i in t for t in triples),"Incorrect local answer")
            width = max(width,d)
            if count:
                hits.append(i)
        data.update(width=width,active=sorted(hits))
    return data
