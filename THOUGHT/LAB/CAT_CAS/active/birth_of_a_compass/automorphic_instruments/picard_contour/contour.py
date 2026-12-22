"""Enclose full arcs of two completed angular functions without line data.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error contour.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: argument principle on the certified angular pair
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
from functools import cache
import json
from pathlib import Path
import sys
from flint import arb, acb, ctx

B = Path("../picard_pair").resolve()
sys.path.insert(0,str(B))
from even import M, pin, require, restrict
import pair
import mellin as m

DIV = 4096
Q = 10**6


def up(x):
    return int((x*Q).upper().ceil().unique_fmpz())


def box(z):
    return [[-up(-v),up(v)] for v in (z.real,z.imag)]


def nodes():
    pair.EVEN = B/"even.json"
    m.WAVE = M/"wave.json"
    code = {M/"mellin.py":"385e4488a97c0f724866f6cd05a88c1ecde455d71fdb8252a9b92dc740ce6bd6",
            M/"rebuild.py":"3c369fd31886b0867ed53840c188e5258a8acd60a025a2c75b01dcb474cb3b5f",
            B/"pair.py":"3a6f6b7e112c0645161c0e07d5a996098b99a37a24c3396f4a8a142d8d59654d",
            B/"even.py":"b1e40897f224e9815b0ea3952f29873223ca0614b18168184d990a4e682bca74"}
    restrict({pair.EVEN,m.WAVE,*code})
    for path,digest in code.items():
        pin(path,digest)
    for path in (B/"segment.json",B/"events.json",B/"pair.json",M/"count.json"):
        try:
            path.read_bytes()
        except PermissionError:
            continue
        raise ValueError("line input allowed")
    r,d,odd = m.weights()
    data = pair.load_even()
    require((r-arb(data["center"])).contains(0) and 0<2*d<3,"spectral inputs")
    groups = {}
    for a,b,lo,hi in data["rows"]:
        n = a*a+b*b
        c = arb(lo).union(arb(hi))/data["scale"]
        mult = 1 if b==0 or a==b else 2
        groups[n] = groups.get(n,arb(0))+mult*c*(n*n-8*a*a*b*b)
    require(groups[1]==1 and len(groups)==172 and m.STEP==56,"basis")
    even,odd = m.harmonic(r,groups),m.harmonic(r,odd)
    err = pair.envelope()+2*d*m.quadrature_error()
    h = arb(1)/56
    rows = []
    for j in range(1,225):
        u = h*j
        rows.append((u,h*even(u),2*d*h*odd(u) if j<=168 else arb(0)))
    return h*even(arb(0)),rows,err


def run():
    ctx.prec,ctx.threads = 512,1
    zero,rows,err = nodes()

    @cache
    def vertex(p):
        z = acb(*p)/DIV
        q = (z/56).exp()
        qi = 1/q
        pos = neg = acb(1)
        E,O = acb(zero),acb(0)
        for _,a,b in rows:
            pos,neg = pos*q,neg*qi
            E += a*(pos+neg)
            O += b*(pos-neg)
        return [*p,box(E-acb(0,1)*O),box(E+acb(0,1)*O)]

    @cache
    def curvature(x):
        return 2*sum(u*u*(abs(a)+abs(b))*(u*x/DIV).cosh() for u,a,b in rows)

    arcs = []
    def visit(p,q,depth):
        a,b = vertex(p),vertex(q)
        length2 = sum((v-w)**2 for v,w in zip(p,q))
        fee = up(err+curvature(max(abs(p[0]),abs(q[0])))*length2/(8*DIV**2))
        def safe(k):
            return any(min(l,r)>fee or max(h,s)<-fee
                       for (l,h),(r,s) in zip(a[k],b[k]))
        if safe(2) and safe(3):
            arcs.append([a,fee])
            return
        require(depth<12,f"unresolved {p} {q}")
        mid = tuple((v+w)//2 for v,w in zip(p,q))
        visit(p,mid,depth+1)
        visit(mid,q,depth+1)

    corners = [(x*DIV,y*DIV) for x,y in ((-3,0),(3,0),(3,12),(-3,12),(-3,0))]
    for p,q in zip(corners,corners[1:]):
        visit(p,q,0)
    return dict(divisor=DIV,scale=Q,arcs=arcs)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    old = json.loads(Path("contour.json").read_bytes()) if sys.argv[1:] else None
    result = run()
    if sys.argv[1:]:
        require(result==old,"contour drift")
        print(len(result["arcs"]),"enclosures reproduced")
    else:
        print(json.dumps(result,separators=(",",":")))
