"""Use failed conservation or closure to refine a family of explanations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from collections import Counter
from functools import lru_cache

from objects import LANGUAGE,check,cost,level,represent,search,symbols

ALL = (1<<1024)-1
ON = [sum(1<<m for m in range(1024) if m>>s&1) for s in range(10)]


def decode(tags,mask):
    return tuple(mask>>tag&1 for tag in tags)


def inspect(g,flags):
    n,arcs = g
    divergence = [0]*n
    directions = [0]*n
    for (a,b),on in zip(arcs,flags,strict=True):
        check(on in (0,1),"Invalid choice")
        divergence[a] += on
        divergence[b] -= on
        if on:
            a,b = b,a
        directions[a] |= 1<<b
    for i in range(1,n-1):
        if divergence[i]:
            return "conservation",i
    seen = todo = 1
    while todo:
        bit = todo & -todo
        todo ^= bit
        new = directions[bit.bit_length()-1]&~seen
        seen |= new
        todo |= new
    if seen>>(n-1)&1:
        return "open",None
    return "closed",seen


def diagnostic(g):
    # Can *any* policy constant on equal records pass?
    n,arcs = g
    groups = {}
    tags = tuple(groups.setdefault(x,len(groups)) for x in arcs)
    check(len(groups)<len(arcs),"Diagnostic requires a collision")
    causes = Counter()
    for m in range(1<<len(groups)):
        reason,_ = inspect(g,decode(tags,m))
        causes[reason] += 1
        if reason=="closed":
            return None
    return dict(input=g,partition=tags,trials=dict(causes))


def mark(g,program,code,parity=False):
    index,mask = program
    view = represent(g,index)
    assignment,calls,spans = search(view[0],code,parity)
    tags = symbols(view,assignment)
    flags = decode(tags,mask)
    return flags,inspect(g,flags),tags


def choose(bits):
    best = None
    while bits:
        b = bits & -bits
        bits ^= b
        mask = b.bit_length()-1
        key = mask.bit_count(),mask
        best = key if best is None or key<best else best
    return best


def filter_masks(g,tags,live,metrics):
    # Test a concrete assignment once for ALL truth tables
    # that label the present observations in the same way.
    parts = [live]
    for tag in set(tags):
        parts = [x for p in parts for x in (p&ON[tag],p&~ON[tag]) if x]
    kept = 0
    for part in parts:
        representative = (part&-part).bit_length()-1
        status,_ = inspect(g,decode(tags,representative))
        metrics[status] += 1
        if status=="closed":
            kept |= part
    return kept


def induce(retained,fresh,prior,code):
    failure = []
    if prior is not None:
        for i,g in enumerate(retained+fresh):
            flags,(reason,where),tags = mark(g,prior,code)
            if reason!="closed":
                check(i>=len(retained),"Lost a retained skill")
                failure.append(dict(case=i-len(retained),reason=reason,where=where,
                                    symbols=tags,marks=flags))
        if not failure:
            return dict(adopt=False,program=prior,failed=[],stages=[])
    log = dict(failed=failure,adopt=False,program=prior,stages=[],alias=None)
    population = retained+fresh
    @lru_cache(None)
    def match(rows):
        return search(rows,code)[0]
    applications = Counter()
    for stage in (1,2,3):
        if stage==3:
            candidates = sorted((g for g in population if len(g[1])!=len(set(g[1]))),
                                key=lambda g:len(set(g[1])))
            for g in candidates:
                reason = diagnostic(g)
                if reason is not None:
                    log["alias"] = reason
                    break
            if log["alias"] is None:
                break
        live = {i:ALL for i in range(len(LANGUAGE)) if level(i)==stage}
        stage_record = dict(level=stage,initial=len(live)*1024,remaining=[])
        log["stages"].append(stage_record)
        for k,g in enumerate(population):
            next_live = {}
            for i,bits in live.items():
                view = represent(g,i)
                assignment = match(view[0])
                tags = symbols(view,assignment)
                applications["programs"] += bits.bit_count()
                bits = filter_masks(g,tags,bits,applications)
                if bits:
                    next_live[i] = bits
            live = next_live
            stage_record["remaining"].append(sum(x.bit_count() for x in live.values()))
            if not live:
                stage_record["exhausted_at"] = k
                break
        if live:
            winners = []
            for i,bits in live.items():
                size,mask = choose(bits)
                winners.append((*cost(i),size,i,mask))
            *_,i,mask = min(winners)
            for g in population:
                check(mark(g,[i,mask],code,True)[1][0]=="closed","Bad surviving program")
            log.update(adopt=True,program=[i,mask],form=LANGUAGE[i],
                       version_space=[[j,hex(bits)] for j,bits in live.items()])
            break
    log["work"] = dict(applications,searches=match.cache_info().misses,
                       reused=match.cache_info().hits)
    return log
