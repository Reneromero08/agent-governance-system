"""Construct disjoint arithmetic rivals. Release only anonymous signed sums.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from kernel import (N, U, A, R, Q, B, PI, HERE, SHORT, forms, count, prime, check,
                    combine, pair, receipt, real, sys)
from math import isqrt
from hashlib import sha256

sys.path.insert(0,str(HERE.parent/"epstein"))
from panel import catos, derivative, invert


def panel():
    choices = [(t-4,t,t+8) for t in range(U//2+7,U-8,4)
               if all(prime(d) for d in (t-4,t,t+8))]
    check(len(choices)==10 and choices[0][1]==4643 and choices[-1][1]==8171, "scout")
    return choices[0],choices[-1]


def direct(f):
    a,b,c = f
    d = 4*a*c-b*b
    X,Y = isqrt(4*c*N//d),isqrt(4*a*N//d)
    counts = {}
    for y in range(Y+1):
        for x in range(-X if y else 1,X+1):
            n = a*x*x+b*x*y+c*y*y
            if n<=N:
                counts[n] = counts.get(n,0)+1
    return counts


def vertices(f):
    # Independent enumeration, using discriminant cuts within each row.
    a,b,c = f
    d = 4*a*c-b*b
    for y in range(1+isqrt(4*a*N//d)):
        r = isqrt(4*a*N-d*y*y)
        start = -((r+b*y)//(2*a)) if y else 1
        for x in range(start,(r-b*y)//(2*a)+1):
            yield a*x*x+b*x*y+c*y*y,1


def signal(d,oracle):
    fs = forms(d)
    check(prime(d) and d%4==3 and len(fs)>1,"nonreal class group")
    f,g = fs[0],fs[-1]
    u,v = direct(f),direct(g)
    keys = sorted(set(u)|set(v))
    seq = [(n,u.get(n,0)-v.get(n,0)) for n in keys if u.get(n,0)!=v.get(n,0)]
    a = combine(seq)
    b = pair(combine(vertices(f)),combine(vertices(g)))
    check(a==b,"two prefix paths")
    check(all(a[n+1]==count(f,n)-count(g,n) for n in range(1,SHORT+1)), "short")
    odd = range(1,128,2)
    check(invert(derivative(oracle,d),odd)==[u.get(n,0) for n in odd],"CatOS")
    # Independent analytic check of the two anonymous hot readings. For
    # pure inputs only, we know the reciprocal argument at the source.
    checks = []
    for j in (1,2):
        x = R(U)/d
        y = (-j*A*x).exp()
        cold = sum(y**n*a[n+1] for n in range(1,17))
        err = y**17*(17/(1-y)+y/(1-y)**2)
        predicted = x.sqrt()*(cold+R(0,err.upper()))
        measured = 2*PI*a[j-1]/(j*A*R(U).sqrt()*B)
        check(abs(predicted-measured)<R(2)**-200,"reciprocal check")
        checks.append(float(abs(predicted-measured).upper()))
    meta = dict(d=d,mode=g,nonzero=len(seq),sites=sum(u.values())+sum(v.values()),
                reciprocal_error=checks,classes=len(fs),
                prefix_sha256=sha256(str(seq).encode("ascii")).hexdigest())
    return a,meta


def blend(a,b,w):
    return tuple(Q(x)*w+Q(y)*(1-w) for x,y in zip(a,b,strict=True))


def pack(key,readings):
    return dict(key=key,observed=[str(v) for v in readings])


def generate():
    oracle = catos(127)
    released,grading = [],[]
    for block,ds in enumerate(panel()):
        group = [signal(d,oracle) for d in ds]
        a,m,b = [v[0] for v in group]
        w = Q(b[0]-m[0],b[0]-a[0])
        check(0<w<1,"no convex match")
        r = blend(a,b,w)
        tiny = blend(r,m,Q(1,2**384))
        check(m[0]==r[0]==tiny[0],"collision")
        tuples = {}
        for j,(kind,s) in enumerate((("one",m),("two",r),("tiny",tiny))):
            key = sha256(f"theta-protocol-{block}-{j}".encode("ascii")).hexdigest()[:10]
            released.append(pack(key,s))
            tuples[kind] = key
        diff = next((i for i in range(1,SHORT+1) if r[i+1]!=m[i+1]),None)
        grading.append(dict(truth=tuples,fields=[v[1] for v in group],first_diff=diff,
                            prime5_equal=r[6]==m[6],lower_weight=str(w)))
        print(ds,"N",N,"first discrepancy",diff,"lower",float(w),flush=True)
    receipt("observed.json",sorted(released,key=lambda entry:entry["key"]))
    receipt("key.json",grading)


if __name__ == "__main__":
    generate()
