"""Use the decoded rule as a recursion on chronological networks of questions.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from random import Random
from pathlib import Path
import sys
from source59 import HERE,PARENT,seal,pin,require,fetch
from grammar59 import EDGES,compute,expand
from run59 import READER
from depth58 import construct,indices
from compact58 import compact
import unseen


def table(terms):
    # A fresh suffix relation maps an arbitrary positive pin i, negative
    # pin j, and endpoints a,b to a local eight-wire observation.
    # Disconnected dummy nodes occupy positions four and five.
    result = {}
    for old in (0,1):
        for i in range(4):
            allowed = []
            for j in range(4):
                values = {(2,3):old,(0,2):i&1,(0,3):i>>1,
                          (1,2):j&1,(1,3):j>>1}
                mask = sum(values.get(edge,0)<<n for n,edge in enumerate(EDGES))
                if compute(terms,mask):
                    allowed.append(j)
            result[old,i] = tuple(allowed)
    return result


def compile_policy(n,edges,pins,limit,terms,record=False):
    # The compiler executes arbitrary tables. All row unions and control
    # decisions are conditioned on the program, except the free skip.
    cases = table(terms)
    bit = [1<<i for i in range(n)]
    relations = [bit.copy() for d in range(limit+1)]
    layers = [[] for _ in range(limit+1)]
    total = (1<<n)-1
    work = Counter(rows=n*(limit+1),truth=32*(8+len(terms)))
    for t in range(len(edges)-1,-1,-1):
        a,b = edges[t]
        for d in range(limit,0,-1):
            r,s = relations[d-1][a],relations[d-1][b]
            cells = (total^(r|s),r&~s,s&~r,r&s)
            value = int(bool(r&bit[b]))
            work["layers"] += 1
            work["word_units"] += 10*((n+63)//64)
            if record:
                layers[d].append((r,s))
                work["stored"] += 2
            for i,src in enumerate(cells):
                if not src:
                    continue
                dest = 0
                for j in cases[value,i]:
                    dest |= cells[j]
                work["word_units"] += len(cases[value,i])*((n+63)//64)
                if dest:
                    for v in indices(src):
                        relations[d][v] |= dest
                    updates = src.bit_count()
                    work["updates"] += updates
                    work["word_units"] += 5*updates*((n+63)//64)
    u,v = pins
    depth = next((d for d,row in enumerate(relations) if row[u]&bit[v]),None)
    if not record or depth is None:
        return depth,work,None
    # Only two suffix rows per edge and layer are retained. Look up the
    # next question in the order offered, using its actual two branches.
    pending = [(depth,0,u,v,bit[u],bit[v],0)]
    leaves = Counter()
    sites = set()
    while pending:
        d,start,u,v,yes,no,count = pending.pop()
        if yes&no:
            leaves[count] += 1
            continue
        require(d>0 and bit[u]&yes and bit[v]&no,"bad state")
        for t in range(start,len(edges)):
            a,b = edges[t]
            r,s = layers[d][-1-t]
            iu = int(bool(r&bit[u]))+2*int(bool(s&bit[u]))
            iv = int(bool(r&bit[v]))+2*int(bool(s&bit[v]))
            work["seek"] += 1
            if iv in cases[int(bool(r&bit[b])),iu]:
                break
        else:
            raise ValueError("no action")
        require(iu and iv,"missing certificate")
        sites.add(t)
        more = bit[a]|bit[b]
        pending.append((d-1,t+1,u,a if iu&1 else b,yes,no|more,count+1))
        pending.append((d-1,t+1,a if iv&1 else b,v,yes|more,no,count+1))
    require(max(leaves)==depth,"depth")
    return depth,work,dict(leaves=sorted(leaves.items()),asked=len(sites))


def exact(n,edges,pins):
    # Independent reference. Either answer must leave the opponent able
    # to give the same reading on both endpoints to survive a question.
    @lru_cache(None)
    def solve(t,col):
        if t==len(edges):
            return len(edges)+1
        skip = solve(t+1,col)
        a,b = edges[t]
        costs = [0]
        for x in (-1,1):
            y = list(col)
            if y[a] in (0,x) and y[b] in (0,x):
                y[a] = y[b] = x
                costs.append(solve(t+1,tuple(y)))
        return min(skip,1+max(costs))
    col = [0]*n
    col[pins[0]],col[pins[1]] = 1,-1
    answer = solve(0,tuple(col))
    solve.cache_clear()
    return answer if answer<=len(edges) else None


def static(n,edges,pins):
    neighbors = [set() for i in range(n)]
    for a,b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    seen = {pins[0]}
    for d in range(1,n):
        seen |= {v for u in seen for v in neighbors[u]}
        if pins[1] in seen:
            return d


def cases(seed):
    rng = Random(seed)
    gs = unseen.graph_gens(rng,rng.randint(2,10))
    # Use the union of the graph edges that actually occur in the mixed
    # basis. Endpoints, order and missing-edge variant are held outside
    # induction. No oracle answers from the cycle-membership problem.
    codes = sorted({x for row in gs for x in row if x})
    edges = [tuple(indices(x)) for x in codes]
    require(all(len(e)==2 for e in edges),"not edges")
    rng.shuffle(edges)
    left,right = rng.sample(range(7),2)
    yield "plain",edges,(left,right)
    yield "cut",[e for e in edges if set(e)!={left,right}],(left,right)
    yield "reverse",list(reversed(edges)),(left,right)
    yield "severed",[e for e in edges if left not in e],(left,right)


def run(mode):
    from nineteenth59 import load
    k,*_,tag = load()
    require(tag==READER,"reader")
    terms = expand(k)
    totals = Counter()
    work = Counter()
    trials = []
    school,sha = fetch("school59")
    early = tuple(sorted(t for _,t,_ in school["study"]["path"][:-1]))
    # Rotate the identities of the eight wires. No data influence this choice.
    shuffled = tuple(((x<<1)&255)|(x>>7) for x in terms)
    for seed in range(5951100,5951228):
        for name,edges,pins in cases(seed):
            d,cost,cert = compile_policy(7,edges,pins,6,terms,True)
            w = static(7,edges,pins)
            truth = exact(7,edges,pins)
            require(d==truth and (w is None)==(d is None) and (w is None or d<=w),"network")
            methods = []
            for fn in (early,shuffled):
                z = compile_policy(7,edges,pins,6,fn)[0]
                methods.append(z)
            totals.update(n=1,solved=int(d is not None),deeper=int(bool(d and d>2)),
                        gain=int(bool(w and d<w)),early_wrong=int(methods[0]!=d),
                        shuffle_wrong=int(methods[1]!=d),fixed=w or 0,adaptive=d or 0,
                        refused=int(d is None))
            trials.append([seed,name,pins,edges,d,w,methods,cert])
            work.update(cost)
    large = []
    for name,(h,j,dates),budget in (("compact",compact(),9),("old",construct(10,"balanced"),10),
                                    ("wide",construct(12,"balanced"),12)):
        edges = [(t%h,h+t%j) for t in sorted(dates)]
        d,w,cert = compile_policy(h+j,edges,(0,h+1),budget,terms,True)
        distance = static(h+j,edges,(0,h+1))
        require(d==budget and distance==len(edges) and cert["asked"]==distance and
                sum(n for _,n in cert["leaves"])==len(edges)+1,"lift")
        require(compile_policy(h+j,[(0,h+1),*edges],(0,h+1),1,terms)[0]==1,"shortcut")
        large.append(dict(name=name,widths=[h,j],depth=d,fixed=distance,cert=cert,
                          cost=w,last=max(dates)))
        print(name,d,distance,cert,w,flush=True)
    print("graph",dict(totals),flush=True)
    seal("network59",dict(trials=trials,totals=totals,cost=work,large=large,reader=tag,
         code=[pin(HERE/"network59.py"),pin(Path(unseen.__file__)),pin(PARENT/"depth58.py"),
               pin(PARENT/"compact58.py")],school=sha),mode)


if __name__=="__main__":
    run(sys.argv[1])
