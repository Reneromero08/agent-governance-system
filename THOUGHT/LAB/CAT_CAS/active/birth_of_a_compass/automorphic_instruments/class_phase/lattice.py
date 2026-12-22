"""Only allowed residue classes enter either half of the spatial integral.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from common import *
from secrets import SystemRandom
forms={23:[(1,1,6),(2,1,3)],47:[(1,1,12),(2,1,6),(3,1,4)],
       71:[(1,1,18),(2,1,9),(4,3,5),(3,1,6)]}
N=3072
M=256
def lattice(a,b,c):
    d=4*a*c-b*b
    w=isqrt(4*a*N//d)
    for y in range(-w,w+1):
        span=isqrt(4*a*N-d*y*y)
        for x in range(-((span+b*y)//(2*a)),(span-b*y)//(2*a)+1):
            n=a*x*x+b*x*y+c*y*y
            if n:
                need(n<=N,"ellipse")
                yield x,y,n
def spatial(Q,p):
    a,b,c=Q
    lines=[(1,j) for j in range(p)]+[(0,1)]
    allowed=[(x,y) for x,y in lines if (a*x*x+b*x*y+c*y*y)%p]
    S=[[sum(p-1 if (m*x+n*y)%p==0 else -1 for x,y in allowed)
        for n in range(p)] for m in range(p)]
    A=[0]*(N+1)
    B=A.copy()
    for x,y,k in lattice(a,b,c):
        if p==1 or k%p:
            A[k]+=1
        if p==1:
            B[k]+=1
        else:
            # The dual form is [c,-b,a] at (-y,x).
            B[k]+=S[-y%p][x%p]
    return arb_poly(A),arb_poly(B),1 if p==1 else len(allowed)*(p-1)
@lru_cache(None)
def samples(d,p):
    L=[spatial(q,p) for q in forms[d]]
    need(len(set(a[2] for a in L))==1,"constant in dual")
    R=p*arb(d).sqrt()
    out=[]
    for j in range(M+1):
        u=arb(j)/32
        q=(-2*pi*u.exp()/R).exp()
        top=[x(q) for x,y,n in L]
        low=[y(q)/p for x,y,n in L]
        out.append((top,low))
    return out
def series(d,l,p):
    h=2*len(forms[d])-1
    W=[arb(1)/2]+[(2*pi*l*i/h).cos() for i in range(1,len(forms[d]))]
    def mix(z):
        return sum(x*y for x,y in zip(z,W))
    pts=samples(d,p)
    up=[mix(a) for a,b in pts]
    down=[mix(b) for a,b in pts]
    need(up[0].overlaps(down[0]+ball("1e-32")),"meeting")
    return down[:0:-1]+up
def integral(data,d,p,s):
    R=p*arb(d).sqrt()
    z=(s/32).exp()
    # At -j the lower branch is exp(j/32) times its stored value.
    q=arb_poly(data[:M][::-1])
    top=arb_poly(data[M:])
    w=((1-s)/32).exp()
    val=(top(z)+w*q(w))*(-s*R.log()).exp()/32
    rad=ball("1e-27")
    return val+acb(rad,rad)
def packet(d,l,p):
    y=series(d,l,p)
    return [enc(project(integral(y,d,p,acb(".5",arb(j)/4)))) for j in ticks]
def run():
    if sys.argv[1]=="send":
        tasks=[[d,l,p] for d in forms for l in range(1,len(forms[d])) for p in [1]+primes]
        if "--check" in sys.argv:
            key=get("key")
            need(sorted(key)==sorted(tasks),"key")
        else:
            key=tasks
            SystemRandom().shuffle(key)
        out=[packet(*row) for row in key]
        record("key",key)
        record("phases",out)
        print("packets",len(out))
    elif sys.argv[1]=="answer":
        reply=[]
        for (d,l,p),q in zip(get("key"),get("requests"),strict=True):
            if q:
                need(q!=p and q in primes,"mask")
            reply.append(packet(d,l,q)[0] if q else None)
        record("answers",reply)
    else:
        hold={}
        for d,l,p in get("key"):
            tag=str([d,l])
            if tag in hold:
                continue
            y=series(d,l,1)
            out=[]
            for s in (acb(".5","3.7"),acb(6,3)):
                a=integral(y,d,1,s)*(s*(2*pi).log()).exp()/s.gamma()
                out.append(enc(a,10**16))
            hold[tag]=out
        record("validation",hold)
if __name__=="__main__":
    run()
