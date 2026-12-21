"""Independent structure, minimax and counterexample checks.

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B audit_cedar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
from cedar import acquire,forest,price
from cedar_induce import response,worlds


def borrow(value):
    loan = bytearray([173])
    move = 2+value
    loan[0] ^= move
    answer = (loan[0]^173)-2
    loan[0] ^= move
    assert loan==bytes([173]) and value==answer
    return answer


def literal(tree,x):
    if isinstance(tree,int):
        return int(bool(tree&x))
    op,a,b = tree
    return min(literal(a,x),literal(b,x)) if op=='and' else max(literal(a,x),literal(b,x))


def variables(m):
    return [1<<i for i in range(m.bit_length()) if (1<<i)&m]


def signature(tree):
    if isinstance(tree,int):
        assert tree>0 and not tree&(tree-1)
        return tree,set()
    op,l,r = tree
    a,p = signature(l)
    b,q = signature(r)
    assert not a&b and op in ('and','or')
    if op=='and':
        p.update(i|j for i in variables(a) for j in variables(b))
    return a|b,p|q


def combine(op,trees):
    out,*rest = trees
    for t in rest:
        out = [op,out,t]
    return out


def reconstruct(node):
    m,used,parts = node
    assert m and m&used==m
    blocks = {i:i for i in variables(m)}
    for group,child in sorted(parts,key=lambda row:row[0].bit_count()):
        assert group and group!=m and group&m==group
        members = [b for b in blocks if b&group]
        assert sum(members)==group
        base = combine('and',[blocks.pop(b) for b in members])
        blocks[group] = ['or',base,reconstruct(child)]
    out = combine('and',list(blocks.values()))
    assert signature(out)[0]==used
    return out


def certify(tree,program,code):
    assert tuple(code['role'])==(0,1,0,14) and code['reuse'][1]==234
    expanded = combine('or',[reconstruct(p) for p in program])
    assert signature(tree)==signature(expanded)


def optimal(n,tabs):
    splits = [sum(response(t,q)<<j for j,t in enumerate(tabs))
              for q in range(1,(1<<n)-1)]
    @cache
    def can(s,k):
        size = s.bit_count()
        if size<2:
            return True
        if size>1<<k:
            return False
        cuts = {s&mask for mask in splits}-{0,s}
        for a in sorted(cuts,key=lambda a:abs(2*a.bit_count()-size)):
            if can(a,k-1) and can(s^a,k-1):
                return True
        return False
    d = (len(tabs)-1).bit_length()
    while not can((1<<len(tabs))-1,d):
        d += 1
    return d


def minimum_cost(n,r):
    k,s = divmod(n-1,r)
    def c(j):
        return 1<<(j-1) if j else 0
    return (r-s)*c(k)+s*c(k+1)


def forced(n):
    return next(r for r in range(1,n+1) if minimum_cost(n,r)<=price(n))


def census(code):
    rows = []
    for n in range(1,6):
        tabs = worlds(n)
        fixed = (1<<n)-2
        for q in range(1,fixed+1):
            assert any(t^(1<<q) in tabs for t in tabs)
        costs = []
        for t,tree in tabs.items():
            a = acquire(n,lambda x:borrow(response(t,x)),code)
            assert a['status']=='complete'
            certify(tree,a['program'],code)
            for x in range(1<<n):
                assert forest(a['program'],x,code)==response(t,x)==literal(tree,x)
            costs.append(a['stats']['calls'])
        rows.append([n,len(tabs),max(costs),optimal(n,tabs) if n<=4 else None,fixed])
    return rows


def outside(code):
    # A switch appearing in two different terms violates the promise.
    seen = {}
    def read(x):
        seen[x] = borrow(int(x.bit_count()>=2))
        return seen[x]
    a = acquire(3,read,code)
    assert a['status']=='complete'
    errors = [x for x in range(8) if forest(a['program'],x,code)!=int(x.bit_count()>=2)]
    return dict(observed=list(seen.items()),errors=errors,program=a['program'])
