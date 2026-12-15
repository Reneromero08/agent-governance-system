"""Test proposed signed quotients. Exhibit an alternative in one free cell.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product


def check(ok):
    if not ok:
        raise ValueError("invalid signed constraint")


def factors(c,p):
    """Signed divisor folds consistent with all fixed cells. Zero denotes free."""
    d = len(c)
    check(d>0 and p in (-1,1) and all(x in (-1,0,1) for x in c))
    out = []
    for h in range(1,d//2+1):
        if d%h:
            continue
        k = d//h
        for q in (1,-1):
            if q**k!=p:
                continue
            small = [0]*h
            for i,x in enumerate(c):
                if not x:
                    continue
                y = x*(q if (i//h)%2 else 1)
                if small[i%h] not in (0,y):
                    break
                small[i%h] = y
            else:
                out.append((h,q,small))
    return out


def adverse(c,p,h,q,small,offset=None):
    """One exact quotient and a larger rival that agrees on every receipt."""
    d = len(c)
    check(0<h<d and d%h==0 and q in (-1,1) and q**(d//h)==p)
    check(len(small)==h and all(x in (-1,1) for x in small))
    good = [small[j%h]*q**(j//h%2) for j in range(d)]
    check(all(x in (0,y) for x,y in zip(c,good,strict=True)))
    if offset is None:
        offset = next((i for i,x in enumerate(c) if not x),-1)
    check(0<=offset<d and c[offset]==0)
    other = good.copy()
    other[offset] *= -1
    return good,other


def brute(c,p):
    d = len(c)
    expected = []
    for h in range(1,d):
        if d%h:
            continue
        for q in (1,-1):
            matches = []
            for small in product((-1,1),repeat=h):
                x = [small[i%h]*q**(i//h%2) for i in range(2*d)]
                if (all(x[i]==p*x[i+d] for i in range(d)) and
                    all(v==0 or x[i]==v for i,v in enumerate(c))):
                    matches.append(small)
            if matches:
                forced = [r[0] if len(set(r))==1 else 0 for r in zip(*matches,strict=True)]
                expected.append((h,q,forced))
    return expected


def test():
    count = twins = 0
    check(factors([1,0,-1,0],1)==[(2,-1,[1,0])])
    check(factors([1,0],-1)==[])
    check(adverse([0,-1,0],-1,1,-1,[1])==([1,-1,1],[-1,-1,1]))
    for d in range(1,9):
        for c in product((-1,0,1),repeat=d):
            for p in (1,-1):
                answers = factors(c,p)
                check(answers==brute(c,p))
                count += 1
                for h,q,small in answers:
                    if 0 in small:
                        continue
                    for j,x in enumerate(c):
                        if x:
                            continue
                        one,two = adverse(c,p,h,q,small,j)
                        check([i for i in range(d) if one[i]!=two[i]]==[j])
                        check(all(z==0 or z==a==b for z,a,b in zip(c,one,two,strict=True)))
                        check((h,q,small) in factors(one,p) and (h,q,small) not in factors(two,p))
                        twins += 1
    print("partial clocks",count,"rivals",twins)


if __name__=="__main__":
    test()
