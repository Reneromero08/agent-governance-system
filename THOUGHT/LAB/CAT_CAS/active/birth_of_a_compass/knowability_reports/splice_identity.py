"""Independent associative completion using only products of singles.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_splice.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing composition costs and generating safe order changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from itertools import product

from splice import Span,apply


def complete(singles,observations):
    # Only products whose two operands are primitive may enter this proof.
    inputs = {tuple(t):(1,*x) for t,x in singles}
    pairs = {(tuple(a),tuple(b)):(1,*z) for a,b,x,y,z in observations
             if len(a)==len(b)==1}
    base = []
    span = Span()
    for key,x in inputs.items():
        if span.add(x):
            base.append(key)
    m = len(base)
    assert m*m==len(pairs)
    # Choose complementary basis vectors from already measured outputs.
    vectors = [inputs[t] for t in base]
    for z in pairs.values():
        if span.add(z):
            vectors.append(z)
    n = len(vectors)
    assert n==len(vectors[0])
    axes = Span()
    for j,x in enumerate(vectors):
        axes.add(x,[int(i==j) for i in range(n)])
    def coordinates(x):
        return [sum(x[i]*axes.rows[i][n+j] for i in range(n)) for j in range(n)]
    system = Span()
    for (x,y),z in pairs.items():
        idx = n*base.index(x)+base.index(y)
        system.add([int(i==idx) for i in range(n*n)],z)
    ranks = [len(system.rows)]
    while True:
        known = {divmod(i,n):row[n*n:] for i,row in system.rows.items()
                 if sum(v!=0 for v in row[:n*n])==1}
        for i,j,k in product(range(n),repeat=3):
            if (i,j) not in known or (j,k) not in known:
                continue
            eq = [0]*(n*n)
            for b,v in enumerate(coordinates(known[i,j])):
                eq[b*n+k] += v
            for b,v in enumerate(coordinates(known[j,k])):
                eq[i*n+b] -= v
            if any(eq):
                system.add(eq,[0]*n)
        if ranks[-1]==len(system.rows):
            break
        ranks.append(len(system.rows))
    assert ranks[0]==m*m
    if ranks[-1]<n*n:
        return ranks,None
    # Decode in ordinary record coordinates for comparison with the fitted law.
    def multiply(x,y):
        coeff = [u*v for u in coordinates(x) for v in coordinates(y)]
        return tuple(sum(c*system.rows[i][n*n+j] for i,c in enumerate(coeff)) for j in range(n))
    for x,y,z in product(vectors,repeat=3):
        assert multiply(multiply(x,y),z)==multiply(x,multiply(y,z))
    return ranks,multiply


def inspect(result):
    observations = result['observations']
    terms = result['terms']
    alt_misses = 0
    for a,b,x,y,z in observations:
        assert apply(terms,x,y)==tuple(z)
        # A second affine-bilinear completion adds r_y - 1 to read count.
        altered = z[3]+y[3]-1
        if len(a)==len(b)==1:
            assert altered==z[3]
        alt_misses += int(altered!=z[3])
    assert alt_misses
    ranks,law = complete(result['singles'],observations)
    # Verify the ambient bilinear identity by testing a homogeneous basis.
    rows = [(1,)+(0,)*4]+[(1,)+tuple(int(i==j) for i in range(4)) for j in range(4)]
    def fitted(u,v):
        return (1,)+apply(terms,u[1:],v[1:])
    for u,v,w in product(rows,repeat=3):
        assert fitted(fitted(u,v),w)==fitted(u,fitted(v,w))
        if law:
            assert law(u,v)==fitted(u,v)
    return dict(ranks=ranks,full=bool(law),alternate_misses=alt_misses)
