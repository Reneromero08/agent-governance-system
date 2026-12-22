"""Construct the continuation by deleting lattice residues before summation.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error observe.py 3 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite recovery of a common scale from complementary prime erasures
OFF-FRAME: scalar reflection grammar, integer parameter bounds, critical-line access
"""
import sys,json,secrets
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
from itertools import product
from flint import arb,acb,ctx

LIMIT=320
S=10**24
FIELDS=(7,8,11)
ORDERS=(1,3)


def need(x,reason):
    if not x:
        raise ValueError(reason)


def times(p):
    t=arb("0.4")
    step=2*arb.pi()/arb(p).log()
    return [t,t+step,t+2*step,arb("0.85"),arb("1.4"),arb("1.91")]


def lattice(d,r,p):
    b=d%2
    c=(d+b*b)//4
    def norm(i,j):
        return i*i+b*i*j+c*j*j
    keep=[(a,h) for a,h in product(range(p),repeat=2) if norm(a,h)%p]
    # Fourier transform over the two residue coordinates with symplectic pairing.
    dual={(i,j):sum((2*arb(i*h-j*a)/p).cos_pi() for a,h in keep)/p
          for i,j in product(range(p),repeat=2)}
    omega=acb(b,arb(d).sqrt())/2
    out={}
    # N=(i+b*j/2)^2+D*j^2/4. Choose one of z,-z.
    for j in range(15):
        for i in range(-26,27):
            n=norm(i,j)
            if n>LIMIT or (not j and i<=0):
                continue
            value=((i+j*omega)**(2*r)).real/n**r
            row=out.setdefault(n,[arb(0),arb(0)])
            if n%p:
                row[0]+=value
            row[1]+=value*dual[i%p,j%p]
    need(all(x==0 or n%p for n,(x,_) in out.items()),"deletion")
    return out


@lru_cache(None)
def kernel(d,r,p,k):
    t=times(p)[k]
    s=acb(arb("0.5"),t)
    a=s+r
    h=2*arb.pi()/(p*arb(d).sqrt())
    mul=acb(0,2*t*h.log()).exp()
    g=a.gamma()
    n=LIMIT+1
    x=h*n
    ratio=(arb(n+1)/n)**(1+r)*(-h).exp()
    need(x>2*r and ratio<1,"tail")
    rem=2*(p+1)*n*x**r*(-x).exp()/((1-ratio)*abs(g))
    return s,h,mul,g,rem


@lru_cache(None)
def depleted(d,r,p,k,wrong=False):
    s,h,mul,g,rem=kernel(d,r,p,k)
    if wrong:
        mul=mul.conjugate()
    v=acb(0)
    for n,(a,b) in lattice(d,r,p).items():
        w=acb(h*n).gamma_upper(s+r)*acb(n)**(-s)
        v+=a*w+b*mul*w.conjugate()
    err=arb(0,rem.upper())
    return v/g+acb(err,err)


def pack(z):
    def quant(u):
        return int((u.mid()*S).floor().unique_fmpz())
    a,b=quant(z.real),quant(z.imag)
    need(abs(z-acb(a,b)/S)<arb("1e-18"),"disk")
    return [a,b]


def world(d,r,u,v,wrong=False):
    def channel(p,q,other):
        return [pack(depleted(d,r,p,k,wrong)*(1+other*acb(0,-t*arb(q).log()).exp()))
                for k,t in enumerate(times(p))]
    return [channel(3,5,v),channel(5,3,u)]


if __name__=="__main__":
    ctx.prec=224
    roster=list(map(list,product(FIELDS,ORDERS,(-1,0,1),(-1,0,1))))
    key=Path("key.json")
    check=sys.argv[1:]==["--check"]
    if check:
        rows=json.loads(key.read_text())
        need(sorted(rows)==roster,"roster")
    else:
        need(not sys.argv[1:] and not key.exists(),"args or already sealed")
        rows=roster[:]
        secrets.SystemRandom().shuffle(rows)
    packets=[world(*row) for row in rows]
    files={"key":rows}
    for i,p in enumerate((3,5)):
        for name,span in [("clock",slice(0,3)),("local",slice(3,5)),("hold",slice(5,6))]:
            files[name+str(p)]=[v[i][span] for v in packets]
    for name,records in files.items():
        path=Path(name+".json")
        if check:
            need(json.loads(path.read_text())==records,name)
        else:
            with path.open("x") as f:
                f.write(json.dumps(records,separators=(",",":"))+"\n")
        print(name,sha256(path.read_bytes()).hexdigest()[:16])
