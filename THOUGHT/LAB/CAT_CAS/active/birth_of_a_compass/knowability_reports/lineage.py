"""Store frontier comparisons separately from executable priorities.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lineage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing causal transfer of generated search rules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic planning in three finite domains, no hardware claim
"""
from collections import Counter
from dataclasses import dataclass
from heapq import heappush,heappop
from operator import add,sub,mul

CAP = 384
AXES = ('depth','distance','wrong','peak','shift','delta','progress','moves')
ROOT = ('distance',)
PRIMITIVES = tuple((x,) for x in AXES)
OPS = {'+':add,'-':sub,'*':mul,'min':min,'max':max}


def size(expr):
    return 1 if len(expr)==1 else 1+size(expr[1])+size(expr[2])


def contains(expr,p):
    return expr==p or (len(expr)>1 and (contains(expr[1],p) or contains(expr[2],p)))


def value(expr,obs):
    if len(expr)==1:
        return 0 if expr==('fifo',) else obs[AXES.index(expr[0])]
    return OPS[expr[0]](value(expr[1],obs),value(expr[2],obs))


def features(state,goal,parent,depth):
    dif = [abs(a-b) for a,b in zip(state,goal,strict=True)]
    before = [abs(a-b) for a,b in zip(parent,goal,strict=True)]
    step = [abs(a-b) for a,b in zip(parent,state,strict=True)]
    return (depth,sum(dif),sum(d>0 for d in dif),max(dif),sum(step),
            sum(dif)-sum(before),sum(d<b for d,b in zip(dif,before)),sum(d>0 for d in step))


@dataclass(frozen=True)
class Memory:
    facts: tuple = ()
    library: tuple = PRIMITIVES
    active: tuple = ROOT


@dataclass(frozen=True)
class Search:
    path: tuple
    expansions: tuple
    facts: tuple
    work: dict


def search(start,goal,n_actions,query,rule,sign=1):
    work = Counter()
    points,parents,obs,born = [],[],[],[]
    queue,expanded = [],[]
    seen = set()

    def admit(s,u,action):
        depth = obs[u][0]+1 if u>=0 else 0
        vec = features(s,goal,points[u] if u>=0 else start,depth)
        heappush(queue,(sign*value(rule,vec),len(points)))
        work['score_nodes'] += size(rule)
        work['feature_rows'] += 1
        points.append(s)
        parents.append((u,action))
        obs.append(vec)
        born.append(len(expanded))
        seen.add(s)

    admit(start,-1,-1)
    while queue and work['queries']<CAP:
        _,u = heappop(queue)
        expanded.append(u)
        for a in range(n_actions):
            if work['queries']>=CAP:
                break
            v = query(points[u],a)
            work['queries'] += 1
            if v==goal:
                path = [a]
                facts = []
                index = {x:i for i,x in enumerate(expanded)}
                while u:
                    # Only a choice actually delayed while reachable can
                    # contribute. Keep the insertion order for equal scores.
                    for earlier in expanded[born[u]:index[u]]:
                        facts.append((obs[u],obs[earlier],u<earlier))
                    u,action = parents[u]
                    path.append(action)
                work['contrasts'] = len(facts)
                if len(facts)>8:
                    facts = [facts[i*(len(facts)-1)//7] for i in range(8)]
                return Search(tuple(reversed(path)),tuple(points[x] for x in expanded),
                              tuple(facts),dict(work))
            if v not in seen:
                admit(v,u,a)
    return Search((),tuple(points[x] for x in expanded),(),dict(work))


def update(mem,observations,primitive_only=False):
    if not observations:
        return mem,{}
    facts = mem.facts+observations
    costs = Counter()
    values = {}
    for j,atom in enumerate(PRIMITIVES):
        values[atom] = tuple((u[j],v[j]) for u,v,_ in facts)

    def vector(p):
        if p not in values:
            op = OPS[p[0]]
            l,r = vector(p[1]),vector(p[2])
            costs['arithmetic'] += 2*len(facts)
            values[p] = tuple((op(x,u),op(y,v)) for (x,y),(u,v) in zip(l,r,strict=True))
        return values[p]

    loss = {}
    def assess(p):
        if p in loss:
            return
        rows = vector(p)
        loss[p] = sum(x>y or (x==y and not early)
                      for (x,y),(_,_,early) in zip(rows,facts,strict=True))
        costs['comparisons'] += len(rows)

    for p in mem.library:
        assess(p)
    if not primitive_only and loss[mem.active]:
        # Generate using the entire available library in every branch.
        # Swapping the active priority alone does not remove a candidate.
        for p in mem.library:
            if size(p)+2>31:
                continue
            for q in PRIMITIVES:
                for op in OPS:
                    if op!='-' and len(p)==1 and p>q:
                        continue
                    assess((op,p,q))
    best = min(loss,key=lambda p:(loss[p],size(p),p))
    costs.update(old=loss[mem.active],best=loss[best],candidates=len(loss),
                 peak_scalar_slots=len(values)*len(facts)*2)
    if loss[best]>=loss[mem.active]:
        best = mem.active
    library = mem.library if best in mem.library else mem.library+(best,)
    return Memory(facts,library,best),dict(costs)
