"""Independent worklist, extremal maps, transcript deletion and forced-prefix twins.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_briar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import reduce
from operator import and_,or_


def ends(u,log,x):
    a = b = x
    while True:
        c = reduce(or_,(y for q,y in log if q&a==q),a)
        d = reduce(and_,(y for q,y in log if q&b==b),u)
        if a==c and b==d:
            return a,b
        a,b = c,d


def direct(u,log,x,read):
    calls = []
    while True:
        a,b = ends(u,log,x)
        if a==b:
            return a,calls
        y = read(a)
        log.append([a,y])
        calls.append([a,b,(a^b).bit_count(),a,y])


def settle(rules,x):
    # Asynchronous, reverse order, consuming fired rules.
    pending = list(rules)
    while True:
        for j in reversed(range(len(pending))):
            guard,y = pending[j]
            if guard&x==guard:
                x |= y
                pending.pop(j)
                break
        else:
            return x


def necessity(u,rows,seeds):
    # Delete one receipt with the rest of the entire site, future included.
    necessary = []
    for i in range(len(rows)):
        shorter = rows[:i]+rows[i+1:]
        for j,s in enumerate(seeds):
            a,b = ends(u,shorter,s)
            if a!=b:
                necessary.append([i,j,a,b])
                break
    return necessary


def branch(pairs,x):
    for need,bad in pairs:
        if x&bad:
            return (1<<(2*len(pairs)))-1
        if not x&need:
            return x|need
    return x


def force(pairs,rows):
    u = (1<<(2*len(pairs)))-1
    assert sum(a+b for a,b in pairs)==u
    chain = [0]
    for a,_ in pairs:
        chain.append(chain[-1]|a)
    assert rows==[[q,branch(pairs,q)] for q in chain]
    for i,q in enumerate(chain):
        alt = q if i<len(pairs) else u
        assert branch(pairs,q)!=alt
        if len(pairs)<=4:
            def twin(z):
                return alt if z==q else branch(pairs,z)
            for mask in range(u+1):
                for f in (twin,lambda x:branch(pairs,x)):
                    assert not mask&~f(mask)
                    assert all(not f(mask)&~f(mask|1<<j) for j in range(2*len(pairs)))
            x = 0
            for _ in range(len(pairs)+1):
                x = twin(x)
            assert x!=chain[-1]
    return chain[-1]


def budget(d,r):
    # Need a terminal query as well as learning d choices.
    k,t = divmod(d+1,r)
    def c(i):
        return 1<<(i-1) if i else 0
    return (r-t)*c(k)+t*c(k+1)


def parallel(pairs,width):
    # Try a complete subtree in each batch from the known prefix.
    # Receives pair handles, with no information on the orientation.
    from itertools import product
    u = (1<<(2*len(pairs)))-1
    public = [sorted(p) for p in pairs]
    count = rounds = x = depth = 0
    while depth<=len(pairs):
        length = min(width,len(pairs)+1-depth)
        batch = [x|sum(sel) for k in range(length)
                 for sel in product(*public[depth:depth+k])]
        table = {q:branch(pairs,q) for q in batch}
        count += len(table)
        rounds += 1
        for _ in range(length):
            assert x in table and table[x]!=u
            x = table[x]
            depth += 1
    return rounds,count,x
