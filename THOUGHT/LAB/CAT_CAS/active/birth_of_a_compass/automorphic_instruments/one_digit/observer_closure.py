"""Exact controls for the proposed independent observer test. Standard library only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observer_closure.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether shared prime products force the same observable algebra
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact adversarial finite model with no new spectral bands
OFF-FRAME: signed linear response and a positive inner product are extra access
"""
from fractions import Fraction as F
from itertools import product
from math import prod


def check(pred, message):
    if not pred:
        raise ValueError(message)


def multiply(a, b):
    return tuple(tuple(sum(x*y for x,y in zip(row,col,strict=True))
                       for col in zip(*b,strict=True)) for row in a)


def diag(a,b):
    return ((a,0),(0,b))


def difference(a,b):
    return tuple(tuple(x-y for x,y in zip(u,v,strict=True))
                 for u,v in zip(a,b,strict=True))


def inverse(a):
    (x,y),(z,w) = a
    det = x*w-z*y
    return ((F(w,det),F(-y,det)),(F(-z,det),F(x,det)))


def trace(a):
    return a[0][0]+a[1][1]


def main():
    # Four conjugate pairs (adjacent indices). Branch one exchanges
    # the two labels in each pair. All scalar weights are in quarters.
    base = (2,6,3,-2,-3,5,-5,4)
    n = len(base)
    bits = list(product((-1,1),repeat=n))
    # In each observed branch, the probe is constant over its fiber.
    # Independent hidden signs perturb commuting diagonal operators.
    weights = [[tuple(base[i^k]+s[i] for i in range(n)) for s in bits]
               for k in (0,1)]
    observed = [diag(F(base[i],4),F(base[i^1],4)) for i in range(n)]
    identity = diag(1,1)
    zero = diag(0,0)
    L,R = ((2,-1),(1,1)),((1,2),(-1,1))

    def frame(m):
        return multiply(multiply(L,m),R)

    ref = frame(identity)
    inv = inverse(ref)

    def compose(a,b):
        return multiply(multiply(a,inv),b)

    def moment(indices):
        # Average products over hidden states, independently of predictions.
        return diag(*(F(sum(prod(row[i] for i in indices) for row in world),
                        len(world)*4**len(indices)) for world in weights))

    passed = 0
    for mask in range(1<<n):
        ids = [i for i in range(n) if mask>>i&1]
        predicted = ref
        for i in ids:
            predicted = compose(predicted,frame(observed[i]))
        check(predicted==frame(moment(ids)), "squarefree composite")
        passed += len(ids)>=2
    for i,m in enumerate(observed):
        # T_(p^2) = T_p^2 - I. In this frame the leakage matrix is
        # L (I/16) R, not I/16 itself.
        power = frame(difference(moment([i,i]),identity))
        predicted = difference(compose(frame(m),frame(m)),ref)
        check(difference(power,predicted)==frame(diag(F(1,16),F(1,16))), "leak")
        check(difference(power,predicted)!=zero, "singular control")

    # Reversing just one pair preserves both spectra, changes joint trace.
    p,q = observed[0],observed[2]
    def joint(x,y):
        return trace(multiply(compose(frame(x),frame(y)),inv))
    good = joint(p,q)
    wrong = joint(p,observed[3])
    check(good==joint(observed[1],observed[3]), "global swap")
    check((good,wrong)==(F(-3,8),F(7,8)), "pair alignment")

    # Keep the two marginal spectra fixed. On the odd/even plane,
    # the response to each conjugate difference is the same partner
    # times a signed split. Only the interference sign is transmitted.
    sums = trace(p)*trace(q)
    size = abs((p[0][0]-p[1][1])*(q[0][0]-q[1][1]))
    for i,j in product((0,1),(2,3)):
        x,y = observed[i],observed[j]
        u,v = x[0][0]-x[1][1],y[0][0]-y[1][1]
        contrast = (u+v)**2-(u-v)**2
        check(contrast!=0,"unresolved bit")
        bit = 1 if contrast>0 else -1
        check((sums+bit*size)/2==joint(x,y),"one-bit prediction")
        check(abs(good-wrong)==size,"target separation")

    # No repeated eigenvalues needed to fool a full two-prime test.
    xp,xq = set(),set()
    for k in (0,1):
        a,b = p[k][k],q[k][k]
        xy = [(a+F(s+2*t,16),b+F(2*s-t,16))
              for s,t in product((-1,1),repeat=2)]
        xp.update(x for x,y in xy)
        xq.update(y for x,y in xy)
        check(sum(x for x,y in xy)==4*a and sum(y for x,y in xy)==4*b,
              "wrong compressed weights")
        check(sum(x*y for x,y in xy)==4*a*b,"mixed product")
        check(sum((x-a)**2 for x,y in xy)==4*F(5,256) and
              sum((y-b)**2 for x,y in xy)==4*F(5,256),"two variances")
    check(len(xp)==len(xq)==8,"repeated eigenvalues")

    # Four prime pairs. An anchor and three relative signs predict
    # the other three edges. Check against direct joint moments, even
    # in the hidden world. The diagonal completes the Gram challenge.
    labels = list(range(0,n,2))
    totals = [trace(observed[i]) for i in labels]
    splits = [observed[i][0][0]-observed[i][1][1] for i in labels]
    sizes = [abs(d) for d in splits]
    def orient(u,v):
        delta = (u+v)**2-(u-v)**2
        check(delta!=0,"zero split")
        return 1 if delta>0 else -1

    def infer(bits):
        return [sizes[0]]+[s*z for s,z in zip(bits,sizes[1:],strict=True)]

    signs = [orient(splits[0],z) for z in splits[1:]]
    guess = infer(signs)
    check(len({tuple(ds[i]*ds[j] for i in range(4) for j in range(i))
               for row in product((-1,1),repeat=3) for ds in [infer(row)]})==8,
          "eight distinguishable joint patterns")
    held = 0
    for i,a in enumerate(labels):
        for j,b in enumerate(labels):
            K = 2*trace(moment([a,b]))-totals[i]*totals[j]
            check(K-guess[i]*guess[j]==(F(1,4) if i==j else 0),
                  "hidden world diagonal defect")
            if i>j>0:
                held += 1
    check(held==3,"reserved edges")

    # Oblique readout: nodes -1,0,1 and signed weights interpolate
    # evaluation at -1/2 up to degree two only. Hence even the square
    # check is insufficient without a positive Gram measurement.
    def oblique(k):
        return sum(F(a,8)*t**k for a,t in zip((3,6,-1),(-1,0,1),strict=True))
    check(oblique(0)==1 and oblique(2)==oblique(1)**2,"oblique control")
    check(oblique(3)!=oblique(1)**3,"cubic control")
    check(passed==247,"coverage")
    print(passed,"squarefree composites pass,",n,"squares reject, leakage 1/16 per branch")
    print("Joint trace:",good,"versus",wrong,"under one local swap")
    print("One-bit prediction passes all four labelings. Separation:",size)
    print("Simple spectra: 8 distinct values each. Both variances: 5/256")
    print("Three anchor bits predict",held,"reserved edges. Hidden K defect: I/4")
    print("Oblique square passes. Cubic:",oblique(3),"versus",oblique(1)**3)


if __name__=="__main__":
    main()
