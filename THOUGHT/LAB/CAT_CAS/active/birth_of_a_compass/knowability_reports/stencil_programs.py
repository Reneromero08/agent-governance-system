"""Assemble the learned programs and independent analytic competitors.

FRAME: readout
OFF-FRAME: one-bit measurement design for unknown equality partitions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_stencil.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discoveries to measure before the task is known
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software measurement on archived fragments
"""
from functools import lru_cache
from stencil import PIN,PLAN,ROOT,KIND,open_record,graph,analytic,brute,digest

RULES = 'edcdf47f008b8ebcb56957735cab5d7fd3d3d12095539a230a721b378e357f74'
MODES = ('learned','individual','graph','registered','short')
data = open_record((ROOT/'stencil_rules.holo').read_bytes(),RULES,KIND)
assert data['plan']==PIN==digest(PLAN.read_bytes())
TILES = tuple((r['k'],r['d'],tuple(r['program'])) for r in data['library'] if r['arity']==3)


def basic(old,new):
    k,d = len(old),len(new)
    p = min(k//2,(k+d)//3)
    left,right = old[:p],old[p:2*p]
    other = new+old[2*p:]
    return tuple((u,other[i]) for line in (left,right) for i,u in enumerate(line))+tuple(
        (x,) for x in other[p:])


def cycle(old,new,m,short=False):
    # Each row gets its own known representative. The unresolved
    # edge columns form a matching and are not used again.
    u = len(new)
    assert 0<=u<=m//2 and len(old)+u==2*m-short
    rows = [[x] for x in old[:m]]
    free = iter(old[m:])
    for i in range(m-int(short)):
        ref = new[i//2] if i%2==0 and i//2<u else next(free)
        rows[i].append(ref)
        rows[(i+1)%m].append(ref)
    return tuple(map(tuple,rows))


def ranked(prog):
    return len(prog),sum(map(len,prog))


@lru_cache(None)
def tile(k,d):
    if k+d==0:
        return 0,0,()
    choices = []
    for i,(a,b,p) in enumerate(TILES):
        if a<=k and b<=d:
            cost,wire,rest = tile(k-a,d-b)
            choices.append((cost+len(p),wire+sum(mask.bit_count() for mask in p),(i,)+rest))
    return min(choices)


@lru_cache(None)
def competitor(k,d,extra):
    # Shortened cycles are kept out of the registered arm.
    base = []
    g = graph(k,d)
    base.append((g,k+d+(k+d-g),0,0))
    for m in range(3,(k+d)//2+1):
        for u in range(max(0,2*m-k),min(d,m//2)+1):
            rest = k+d-2*m
            r = graph(k-2*m+u,d-u)
            base.append((m+r,3*m+2*rest-r,m,u))
    best = min(base)
    assert best[0]==analytic(k,d)[0]
    if extra:
        for u in range(2):
            if k>=5-u and d>=u:
                cost,wires,_,_ = competitor(k-5+u,d-u,True)
                best = min(best,(3+cost,7+wires,-1,u))
    return best


@lru_cache(None)
def program(mode,k,d):
    old = tuple(range(k))
    new = tuple(range(k,k+d))
    if mode=='individual':
        return tuple((x,) for x in old+new)
    if mode=='graph':
        return basic(old,new)
    if mode=='learned':
        out = []
        cost,wires,tiles = tile(k,d)
        for i in tiles:
            a,b,ops = TILES[i]
            refs = old[:a]+new[:b]
            out.extend(tuple(x for j,x in enumerate(refs) if op>>j&1) for op in ops)
            old,new = old[a:],new[b:]
        assert not old and not new and ranked(out)==(cost,wires)
        return tuple(out)
    assert mode in ('registered','short')
    out = []
    while old or new:
        cost,wires,m,u = competitor(len(old),len(new),mode=='short')
        if m==0:
            out.extend(basic(old,new))
            break
        a = (5 if m==-1 else 2*m)-u
        out.extend(cycle(old[:a],new[:u],3 if m==-1 else m,m==-1))
        old,new = old[a:],new[u:]
    assert ranked(out)==competitor(k,d,mode=='short')[:2]
    return tuple(out)


def verify_short():
    for u in (0,1):
        p = cycle(tuple(range(5-u)),tuple(range(5-u,5)),3,True)
        masks = [sum(1<<x for x in r) for r in p]
        brute(dict(k=5-u,d=u,arity=3,program=masks,
                   obligations=next(x['obligations'] for x in data['library']
                                    if (x['k'],x['d'])==(5-u,u))))
    for a,b,p in TILES:
        length = len(program('short',a,b))
        assert length==len(p)
    # Universal code conditions, including unresolved sites in a batch.
    for k in range(20):
        for d in range(6):
            for mode in MODES:
                rows = program(mode,k,d)
                codes = [sum(1<<j for j,q in enumerate(rows) if i in q) for i in range(k+d)]
                hits = {}
                for i in range(-1,k):
                    for z in range(1<<d):
                        mask = 0 if i<0 else codes[i]
                        subset = z<<k
                        if i>=0:
                            subset |= 1<<i
                        for t in range(d):
                            if z>>t&1:
                                mask |= codes[k+t]
                        for same in hits.get(mask,()):
                            assert subset&same
                        hits.setdefault(mask,[]).append(subset)
    return len(TILES)


if __name__=='__main__':
    print(verify_short(),'tiles matched')
