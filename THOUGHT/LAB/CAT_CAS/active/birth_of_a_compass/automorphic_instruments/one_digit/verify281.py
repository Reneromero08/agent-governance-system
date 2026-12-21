"""Arithmetic mixture detector with shared raw-coordinate failures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify281.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish two reachable directions from a shared coefficient fault
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: resolves mixture evidence on known coefficient intervals
"""
from functools import lru_cache
from itertools import combinations

from verify280 import PR, S, NEW, key, xy, modes, difference, panel
from infer279 import check, pin, save

COLS = modes(36)
C = len(COLS)
N = 3*C
E = S//10000


def build():
    # Induce the support hypergraph from the arithmetic before reading any wave.
    from collections import Counter
    entries = []
    for p in PR:
        for m in COLS:
            row = Counter()
            for q,s in ((p,1),(p.conjugate(),-1)):
                row[tuple(sorted(map(abs,xy(m*q)),reverse=True))] += s
                # Exact integer division in the Gaussian lattice.
                u,v = xy(m*q.conjugate())
                d = int((q*q.conjugate()).real)
                if u%d==0 and v%d==0:
                    row[tuple(sorted((abs(u//d),abs(v//d)),reverse=True))] += s
            entries.append({k:v for k,v in row.items() if v})
    raw = sorted(set().union(*entries))
    layout = [[(raw.index(k),w) for k,w in row.items()] for row in entries]
    foot = [sum(1<<j for j,w in r) for r in layout]
    minors = []
    small = 0
    for p,q in combinations(range(3),2):
        for u,v in combinations(range(C),2):
            a,b,c,d = p*C+u,p*C+v,q*C+u,q*C+v
            if COLS[u] in PR and COLS[v] in PR:
                small |= 1<<len(minors)
            minors.append((a,b,c,d,foot[a]|foot[b]|foot[c]|foot[d]))
    return raw,layout,minors,small


RAW,MAP,MINORS,SQUARE = build()
ALL = (1<<len(MINORS))-1
TOUCH = [sum(1<<i for i,m in enumerate(MINORS) if m[4]>>j&1) for j in range(len(RAW))]
UNIT = RAW.index((1,0))


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


@lru_cache(maxsize=16384)
def cost(mask):
    # Exact minimum number of raw slots hitting every active minor, capped at 3.
    if mask==0:
        return 0
    first = (mask & -mask).bit_length()-1
    for j in bits(MINORS[first][4]):
        if not mask & ~TOUCH[j]:
            return 1
    for j in bits(MINORS[first][4]):
        rest = mask & ~TOUCH[j]
        nextbit = (rest & -rest).bit_length()-1
        for k in bits(MINORS[nextbit][4]):
            if not rest & ~TOUCH[k]:
                return 2
    return 3


def matrix(raw,error):
    out = []
    for row in MAP:
        lo = hi = 0
        for j,w in row:
            a,b = raw[j]
            if w<0:
                a,b = b,a
            lo += w*a-abs(w)*error
            hi += w*b+abs(w)*error
        out.append((lo,hi))
    return out


def product(x,y):
    a,b = x
    c,d = y
    t = (a*c,a*d,b*c,b*d)
    return min(t),max(t)


def cross(x,y,m):
    a,b,c,d,_ = m
    p,q = product(x[a],y[d])
    r,s = product(x[b],y[c])
    return p-s,q-r


def active(x):
    mask = 0
    for j,m in enumerate(MINORS):
        a,b = cross(x,x,m)
        if a>0 or b<0:
            mask |= 1<<j
    return mask


def band(x,y,n):
    # Endpoints have weights 1/n and (n-1)/n. Denominators are positive.
    def point(i):
        return [((n-i)*a+i*c,(n-i)*b+i*d) for (a,b),(c,d) in zip(x,y,strict=True)]
    l = point(1)
    if n==2:
        return active(l)
    r = point(n-1)
    candidates = active(l)&active(r)
    mask = 0
    for j in bits(candidates):
        m = MINORS[j]
        a,b = cross(l,l,m)
        c,d = cross(r,r,m)
        p,q = cross(l,r,m)
        u,v = cross(r,l,m)
        if min(a,c,p+u)>0 or max(b,d,q+v)<0:
            mask |= 1<<j
    return mask


def signature(record):
    # Reader sees only the 46 numbers. Quarter ticks avoid rounding.
    m = active(matrix([(x,x) for x in record],4*E))
    return cost(m),m


def inject(record,slot):
    initial = tuple(record)
    try:
        record[slot] += 4*S*(9 if slot%2==0 else -9)
        return signature(record)
    finally:
        record[slot] = initial[slot]
        check(tuple(record)==initial,"restoration")


def catalogue(x,y,bank):
    # Minimum number of disjoint raw-coordinate intervals from a possible single.
    mixed = [(l+u-4*E,r+v+4*E) for (l,r),(u,v) in zip(x,y,strict=True)]
    return min((sum(hi<2*a or 2*b<lo for (lo,hi),(a,b) in zip(mixed,z,strict=True)),k)
               for k,z in enumerate(bank))


def wedge(x,y):
    # The anchor column and row are nonzero in both pure rectangles.
    # Separate one row ratio and one column ratio by cross multiplication.
    def apart(j):
        a,b = product(x[0],y[j])
        c,d = product(y[0],x[j])
        return b<c or d<a
    return [any(apart(j) for j in (C,2*C)),any(apart(j) for j in range(1,C))]


def read():
    sources = panel()
    bank = []
    for i in range(76):
        _,ev = sources[i]
        raw = [(int(ev[k][0]*S),int(ev[k][1]*S)) for k in RAW]
        check(all((a<=b and (a,b)==(ev[k][0]*S,ev[k][1]*S))
                  for k,(a,b) in zip(RAW,raw,strict=True)),"exact ticks")
        direct = matrix(raw,0)
        for j,(p,m) in enumerate((p,m) for p in PR for m in COLS):
            def at(z):
                return ev[tuple(sorted(map(abs,xy(z)),reverse=True))]
            check(direct[j]==tuple(t*S for t in difference(at,p,m)),"arithmetic")
        check(direct[0][0]>0,"anchor positivity")
        bank.append(raw)
    return bank


def summary(rows):
    def count(k):
        return sum(r[k] for r in rows)
    hist = {k:[sum(r[k]==n for r in rows) for n in range(4)]
            for k in ("perfect","square","equal","quarter","tenth","hundredth","actual")}
    return dict(total=len(rows),hist=hist,naive=count("naive"),
                independent=count("independent"),lookup=sum(r["catalogue"][0]>=3 for r in rows),
                min_lookup=min(r["catalogue"][0] for r in rows),
                occupied=sum(r["equal"]==3 for r in rows if r["pair"][1]<12))


def run():
    bank = read()
    true = [matrix(raw,0) for raw in bank]
    dual = [matrix(raw,2*E) for raw in bank]
    pure = []
    for i,raw in enumerate(bank):
        center = [2*(a+b) for a,b in raw]
        quiet,mask = signature(center)
        check(quiet==0 and not active(true[i]),"single rank null")
        for j in range(len(RAW)):
            price,hit = inject(center,j)
            check(price<=1 and not hit & ~TOUCH[j],"false mixture flag")
            pure.append([i,j,hit.bit_count()])
    pairs = []
    for n,(i,j) in enumerate(combinations(range(76),2)):
        x,y = dual[i],dual[j]
        m = band(x,y,2)
        case = [a+b+c+d for (a,b),(c,d) in zip(bank[i],bank[j],strict=True)]
        fault = n%len(RAW)
        seen,hit = inject(case,fault)
        check(not m & ~TOUCH[fault] & ~hit,"witness vanished")
        check(seen>=cost(m)-1,"loss of more than one")
        pairs.append(dict(pair=[i,j],catalogue=catalogue(bank[i],bank[j],bank),
                          independent=all(wedge(true[i],true[j])),perfect=cost(band(true[i],true[j],2)),
                          square=cost(m&SQUARE),naive=bool(m),equal=cost(m),mask=hex(m),
                          quarter=cost(band(x,y,4)),tenth=cost(band(x,y,10)),
                          hundredth=cost(band(x,y,100)),actual=seen))
    return dict(inputs={p:pin(p) for p in [*NEW,"PLAN281.md","verify280.py","verify281.py"]},
                slots=RAW,footprints=[hex(m[4]) for m in MINORS],pairs=pairs,
                faults=pure,counts=summary(pairs),enclosed=summary([r for r in pairs if r["pair"][1]<12]),
                false_one_minor=sum(n>0 for i,j,n in pure),worst=max(n for i,j,n in pure))


if __name__=="__main__":
    obj = run()
    print({k:obj[k] for k in ("counts","enclosed","false_one_minor","worst")})
    save("score281.json",obj)
