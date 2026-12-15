"""Check every split direction, formal log cancellation and the cost of hidden common shifts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh atlas256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from math import ceil, isqrt, prod
from pathlib import Path
from random import Random

from frontier255 import support, D
from thin256 import allowed, factor
from transfer252 import angle
from curiosity251 import learn
from peel227 import digest,lock,mode,need,save,encoded

MAX = 68**2
EPS = F(3,100)


def norms():
    return sorted({a*a+b*b for a in range(2,69) for b in range(1,a) if a*a+b*b<=MAX})


def split():
    z = {a*a+b*b:(a,b) for a in range(2,69) for b in range(1,a)
         if a*a+b*b<=MAX and len(factor(a*a+b*b))==1}
    ps = [i for i in range(5,MAX+1,4) if all(i%d for d in range(2,isqrt(i)+1))]
    need(sorted(z)==ps and z[5]==(2,1),"Independent prime list")
    return {p:z[p] for p in ps}


def separate(n):
    fs = factor(n)
    fixed = Counter(q for q in fs if q%4!=1)
    need(all(q==2 or k%2==0 for q,k in fixed.items()),"Impossible inert power")
    return [q**k for q,k in sorted(fixed.items())],prod(q for q in fs if q%4==1)


def algebra():
    # Product of arbitrary scalar local power sequences with an arbitrary
    # split-only polynomial. The leading term is normalized to one.
    rr = support()
    basis = {F(n,5) for n in norms()}
    plain = {r for r in basis if all(t%4==1 for t in factor(r.numerator))}
    scalars = sorted({q for r in basis for q in separate(int(5*r))[0]})
    need(all(F(q) in basis for q in scalars),"Scalar basis")
    for r in basis:
        f,z = separate(int(5*r))
        need(F(z,5) in plain and prod(f)*F(z,5)==r,"Atom factorization")
    # Check that the Cartesian factorization includes every product
    # within the cutoff. This also checks completeness in reverse.
    fixed = {1}
    for p in sorted(set(factor(q)[0] for q in scalars)):
        power = [q for q in scalars if factor(q)[0]==p]
        fixed |= {r*q for r in fixed for q in power if r*q<=D}
    need({r*f for f in fixed for r in plain if r*f<=D}==basis,"Missing products")
    free = {F(1)}
    while True:
        more = {r*v for r in free for v in plain if r*v<=D}-free
        if not more:
            break
        free |= more
    retained = {r for r in rr if allowed(r)}
    need(retained==free|set(scalars),"Log support formula")
    selected = [r for r in rr if r<=64]
    need(len(selected)==154 and sum(allowed(r) for r in selected)==88,"Study dictionary")
    lookup = {r:i for i,r in enumerate(rr)}
    links = []
    for x in sorted(basis-{1}):
        for v in rr:
            if v*x>D:
                break
            links.append((lookup[x],lookup[v],lookup[x*v]))
    def log_coeff(values):
        # Multiply log(1+u) by lcm(1,...,9) before summing.
        need(min(basis-{1})==2 and 2**9<=D<2**10,"Formal length")
        v = [1]+[0]*(len(rr)-1)
        g = [0]*len(rr)
        for j in range(1,10):
            a = [0]*len(rr)
            for i,k,l in links:
                a[l] += values[i]*v[k]
            v = a
            for k,t in enumerate(a):
                g[k] += (-1)**(j+1)*(2520//j)*t
        return g
    checks = []
    for seed in range(8):
        rng = Random(25600+seed)
        s = {r:rng.randrange(-4,5) for r in sorted(plain)}
        s[1] = 1
        q = {r:rng.randrange(-3,4) for r in scalars}
        a = [0]*len(rr)
        for x in sorted(basis-{1}):
            f,z = separate(int(x*5))
            a[lookup[x]] = s[F(z,5)]*prod(q[t] for t in f)
        h = log_coeff(a)
        need(all(h[i]==0 for i,r in enumerate(rr) if not allowed(r)),"Fixed factor left")
        v = log_coeff([a[i] if r in plain else 0 for i,r in enumerate(rr)])
        need(all(v[i]==h[i] for i,r in enumerate(rr) if r in free),"Split log changed")
        checks.append(digest(encoded(h)))
    return dict(ratios=len(rr),retained=len(retained),removed=len(rr)-len(retained),
                atoms=len(basis),split_atoms=len(plain),scalar_powers=len(scalars),
                edges=len(links),trials=checks)


def classes():
    z = split()
    anchor = angle(z[5],64)
    c,s = anchor
    learned = learn(64)
    need(learned[1]==(1,2*c,0) and learned[2]==(2,2*c*c-1,3-8*c*c),"Anchor identities")
    need(c*s*(2*c*c-1)!=0,"Anchor")
    modes = set(norms())
    rows = {}
    for p,pi in z.items():
        if p==5:
            continue
        d,e = angle(pi,64)
        need(d*e!=0,"Missing angular factor")
        products = [m for m in range(1,MAX//p+1) if m*p in modes]
        if 5*p<=MAX:
            need(5 in products,"Missing mixed term")
            x,y = pi
            pairs = [(2*x-y,x+2*y),(2*x+y,x-2*y)]
            unique = {tuple(sorted(map(abs,q),reverse=True)) for q in pairs}
            need(len(unique)==2 and all(i>j>0 and i*i+j*j==5*p for i,j in unique),"Products")
            rows[p] = dict(direction=pi,mode="both",mixed=sorted(unique))
        else:
            need(products==[i for i in (1,2,4) if i*p<=MAX] and p*p>MAX,"Extra linkage")
            for m in products:
                f,v = separate(m*p)
                need(v==p and prod(f)==m,"Unexplained angular factor")
            rows[p] = dict(direction=pi,mode="difference",multipliers=products)
    counts = Counter(r["mode"] for r in rows.values())
    need(counts==dict(both=73,difference=233),"Population")
    return rows,counts


def cell(d):
    need(-4<=d<=4,"Signed difference")
    length = 4-abs(d)
    k = max(1,ceil(length/(2*EPS)))
    # k evenly spaced witnesses force k symbols. Equal bins suffice.
    need(length<=2*k*EPS and (k==1 or length>2*(k-1)*EPS),"Packing and cover")
    return -2+abs(d)/2,length,k


def encode(weights):
    message,size = 0,1
    for x,y in weights:
        need(max(abs(x),abs(y))<=2,"Box")
        lo,length,k = cell(x-y)
        j = min(k-1,int(k*((x+y)/2-lo)/length)) if length else 0
        message,size = k*message+j,k*size
    return message,size


def decode(message,differences):
    out = []
    for d in reversed(differences):
        lo,length,k = cell(d)
        message,j = divmod(message,k)
        mid = lo+F(2*j+1,2*k)*length
        out.append((mid+d/2,mid-d/2))
    need(message==0,"Surplus bits")
    return out[::-1]


def side(n):
    rng = Random(256)
    cases = []
    points = [F(t,100) for t in range(-200,201)]
    for t in (-2,0,2):
        cases.append([(F(t),F(t))]*n)
    cases.append([(F(2),F(-2)),(F(-2),F(2)),(F(2),F(-194,100))]+[(F(0),F(0))]*(n-3))
    cases += [[(rng.choice(points),rng.choice(points)) for _ in range(n)] for _ in range(30)]
    bounds = []
    for w in cases:
        msg,k = encode(w)
        need(0<=msg<k,"Rank")
        decoded = decode(msg,[x-y for x,y in w])
        err = max(abs(x-y) for a,b in zip(w,decoded,strict=True) for x,y in zip(a,b,strict=True))
        need(err<=EPS,"Wrong center")
        bounds.append(((k-1).bit_length(),str(err)))
    size = 67**n
    need(F(4,66)>2*EPS and F(4,67)<2*EPS,"Endpoint packing")
    return dict(coordinates=n,symbols=str(size),bits=(size-1).bit_length(),separate=7*n,
                checks=bounds)


if __name__=="__main__":
    write = mode()
    pins = {f:digest(lock(f)) for f in ("thin256.py","frontier255.py","transfer252.py","curiosity251.py")}
    pins["atlas256.py"] = digest(Path(__file__).read_bytes())
    rows,counts = classes()
    record = dict(inputs=pins,counts=counts,rows=rows,log=algebra(),side=side(counts["difference"]))
    print(counts,record["side"]["bits"],record["log"]["retained"],record["log"]["removed"])
    save("atlas256.json",encoded(record),write)
