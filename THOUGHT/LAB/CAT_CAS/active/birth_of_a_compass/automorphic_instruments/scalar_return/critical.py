"""Two critical points, with a common primitive completion scale.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
from infer import gram
from winding import Plus
from audit import Space,spectrum
@lru_cache(None)
def kernel(n,j):
    c=2*pi*j/arb(n).sqrt()
    s=acb(1,1)
    return acb(c).gamma_upper(s)/acb(c)**s
def period(n,coeff):
    c=2*pi/arb(n).sqrt()
    z=sum(arb(a)*kernel(n,j)+arb(b)*kernel(n,j).conjugate()
          for j,(a,b) in enumerate(coeff,1))
    m=len(coeff)+1
    q=(-c).exp()
    rad=err(2*q**m/c*(m/(1-q)+q/(1-q)**2))
    return z+acb(rad,rad)
def intervals(z):
    return [[int((x*10**12).lower().floor().unique_fmpz()),
             int((x*10**12).upper().ceil().unique_fmpz())] for x in (z.real,z.imag)]
def summarize(vals):
    gaps=[max(abs((x-y).real).lower(),abs((x-y).imag).lower()) for x,y in combinations(vals,2)]
    return dict(pairs=len(gaps),unresolved=sum(not g>arb(2)/budget for g in gaps),
                margin=int((min(gaps)*10**12).floor().unique_fmpz()))
def vector(vals,B):
    return Mat([[Q(vals[i-1])] for i in B])
def count(n,m,row):
    B,d=m["basis"],m["d"]
    g=gram([Q(0)]+list(map(Q,row)),m["e"])
    R=Mat([[g(i,j) for j in B] for i in B]).inv()
    def coordinates(v):
        return (R*vector(v,B)).entries()
    def mean(x,L):
        return sum((a*M for a,M in zip(x,L)),0*L[0])
    # Reconstruct the regular multiplication matrices from T2 and T3.
    from infer import algebra
    M,_,_=algebra(None,g,B,m["e"])
    def op(j):
        return mean((R*Mat([[g(i,j)] for i in B])).entries(),[M[i] for i in B])
    E=mean(coordinates(m["root"]),[M[i] for i in B])
    ops=[op(j) for j in range(1,41)]
    ref=Space(n)
    T=lru_cache(None)(ref.op)
    U=-ref.fricke()
    direct=list(map(T,range(1,81)))
    def value(Z,F,table):
        prod=F*Z
        return period(n,[(dot(t,Z),dot(t,prod)) for t in table])
    base=value(eye(d),E,ops)
    full=value(eye(d),U,direct)
    need(full.overlaps(base),"base period")
    # Opposite sector. No root-sign assumption in the rank computation.
    W=Plus(n)
    L=[W.action(i) for i in B]
    e=Mat([W.project.tolist()[n]])
    w=e*(W.action(2)-3*eye(d+1))
    span=Mat([(w*t).entries() for t in L])
    need(span.rank()<=m["plus"],"root sign")
    pairs={}
    for _,S in spectrum(T,d):
        key=tuple(str(dot(S,t)) for t in direct[:22])
        c=coordinates(key)
        A=mean(c,[M[i] for i in B])
        guess=(d+trace(A)+trace(E)+trace(A*E))/4
        rank=(span*(eye(d+1)+mean(c,L))).rank()
        need(rank<=guess and guess.q==1,"projected rank")
        pairs[key]=(rank,int(guess),value(A,E,ops),value(S,U,direct))
    pred=[]
    actual=[]
    cases=[]
    for h in m["options"]:
        rank,guess,f,t=pairs[tuple(h["signed"])]
        z=acb(0,-arb(h["r"]).log()).exp()
        predicted=base+z*f
        check=full+z*t
        need(predicted.overlaps(check),"signed period")
        pred.append(predicted)
        actual.append(check)
        cases.append(dict(nonzero=rank,allowed=guess,positive_zero=h["plus"]-rank,
                          predicted=intervals(predicted),check=intervals(check)))
    return dict(n=n,primitive=span.rank(),cases=cases,short=summarize(pred),long=summarize(actual))
if __name__=="__main__":
    rows=[]
    for args in zip(load("key"),load("model"),load("prefix"),strict=True):
        r=count(*args)
        print(r["n"],r["primitive"],r["short"],r["long"],flush=True)
        rows.append(r)
    save("critical",rows)
