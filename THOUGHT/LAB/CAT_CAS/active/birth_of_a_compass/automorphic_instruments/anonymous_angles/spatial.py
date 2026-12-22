"""Direct spatial lattice generator. No Euler dictionary or incomplete gamma evaluation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
from collections import defaultdict
from fractions import Fraction as F
ctx.prec=300
N=800
step=32
stop=240
times=[C(".5",".25"),C(".5",".5"),C(".5",1),C(3,".7"),C(".5","1.25"),C(".5","3.5")]
def certify():
    h=R(".49")
    a=R(".9")
    need(2*R.pi()/R(163).sqrt()>h and a.cos()>R(".6"),"range")
    fac=1
    for i in range(1,27):
        fac*=i
    norm=4*R(4).exp()*fac/h**3/R(".3")**27
    alias=2*norm/((2*R.pi()*a*step).exp()-1)
    X=h*(N+1)
    eps=2*(N+1)*X**24*(-X).exp()
    need((R(N+2)/(N+1))**25*(-h/2).exp()<R(".9"),"series tail")
    v=R(stop)/step
    Y=v.exp()
    cut=4*Y**3*(h*Y)**24*(-h*Y).exp()
    need(alias+cut+20*eps<R("1e-30"),"integral")
    L=X/2
    need(10*(N+1)*L**24*(-L).exp()<R("1e-22"),"point")
    return alias
def coefficients(d,orders):
    # One representative per +/- pair. x = 2 Re z, b = 2 Im z/sqrt(d).
    bins={j:defaultdict(F) for j in orders}
    for b in range(isqrt(4*N//d)+1):
        r=isqrt(4*N-d*b*b)
        for x in range(-r,r+1):
            if (x+b)%2 or (b==0 and x<=0):
                continue
            n=(x*x+d*b*b)//4
            m,k=x*x-d*b*b,2*x*b
            u,v=1,0
            for j in range(1,max(orders)+1):
                u,v=u*m-d*v*k,u*k+v*m
                if j in bins:
                    bins[j][n]+=F(u,(4*n)**j)
    return {j:[(n,R(c.numerator)/c.denominator) for n,c in row.items() if c] for j,row in bins.items()}
def read_field(d,pairs):
    js={j for a,b,k in pairs for j in (a,b)}
    Q=coefficients(d,js)
    h=2*R.pi()/R(d).sqrt()
    def waves(y):
        z=h*y
        pre={n:(-z*n).exp() for n in Qn}
        return {j:y.sqrt()*z**j*sum(c*pre[n] for n,c in row) for j,row in H.items()}
    Qn=set(n for row in Q.values() for n,c in row)
    H={j:[(n,c*n**j) for n,c in row] for j,row in Q.items()}
    high,low=waves(R(2)),waves(R(".5"))
    need(all(widen(low[j],R("1e-22")).overlaps(widen(high[j],R("1e-22"))) for j in js),"spatial symmetry")
    sums={j:[C(0) for _ in times] for j in js}
    for l in range(stop+1):
        u=R(l)/step
        signal=waves(u.exp())
        factors=[(((s-R(".5"))*u).exp()+((R(".5")-s)*u).exp())/(step*(1 if l else 2)) for s in times]
        for j in js:
            for i,f in enumerate(factors):
                sums[j][i]+=signal[j]*f
    values={j:[box(v,R("1e-30"))*(s*h.log()).exp()/(s+j).gamma()
               for v,s in zip(row,times)] for j,row in sums.items()}
    for a,b,k in pairs:
        t=[x/y for x,y in zip(values[a],values[b])]
        need(all(z.is_finite() and not z.contains(0) for z in t),"unusable direction")
        if k>=0:
            # Fixed rounding prevents the input widths from encoding weight information.
            scale=10**18
            row=[]
            for z in t[:3]:
                w=z.conjugate()/z
                e=[int((scale*u.mid()+R(".5")).floor().unique_fmpz()) for u in (w.real,w.imag)]
                need(abs(w*scale-C(*e))<1,"direction precision")
                row.append(e)
            directions[k]=row
        else:
            hidden[str(-k-1)]=dict(values=[pack(z) for z in t[3:]],
                    theta=[put(widen(low[j],R("1e-22"))) for j in (a,b)])
print("alias bound",certify().str(6))
key=load("key")
todo=defaultdict(list)
directions=[None]*len(key)
hidden={}
for i,(d,m,h,k) in enumerate(key):
    todo[d].append((m+k*h,m-k*h,i))
    if k==1:
        todo[d].append((m+4*h,m-4*h,-i-1))
for d,pairs in todo.items():
    read_field(d,pairs)
save("directions",dict(scale=10**18,values=directions))
save("hidden",hidden)
print("directions",len(directions),"spatial targets",len(hidden))
