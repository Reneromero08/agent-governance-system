"""Compare fixed counts of four, six and eight angular readings at selected heights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sparse232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import numpy as np
from itertools import combinations
from budget229 import representatives
from flint import arb,acb,ctx,arb_mat
from peel227 import HERE,mode,need,digest,encoded,save
from height231 import slope,U,above,below

GRID = (1000000,500000,200000,100000,50000,30300,29000,26445,26000)
BANDS = (8,12,16,24,32,42,48,64,96,128,192,256,512,1024)
TICK = 10**12


def design(n=512):
    p = np.array([complex(a,b) for a,b in representatives(13) if b>0 and a>1])
    r = abs(p)**-6
    w = np.log(abs(p))
    m = 2*np.arange(1,n//2+1)
    P = 4*np.outer(m,np.angle(p))
    c,s = np.cos(P)-1,np.sin(P)
    return p,r,w,m,c,s


def solve(x,idx):
    # x points x primes. idx is batch x sparse support
    M=x[idx,:idx.shape[1]]
    if idx.shape[1]==1:
        t=np.ones(M.shape[:2])
    elif idx.shape[1]==2:
        t=M[:,::-1,1]*[1,-1]
    else:
        t=np.cross(M[:,:,1],M[:,:,2])
    return t/(2*np.sum(M[:,:,0]*t,axis=1)[:,None])

def screen(n,k,Tarr,pivots):
    p,r,w,m,c,s=design(n)
    cs=np.cos(8*np.outer(m,np.angle(p[0:1])))[:,0]-1
    ss=np.sin(8*np.outer(m,np.angle(p[0:1])))[:,0]
    best={t:np.full(1+len(m),np.inf) for t in Tarr}
    ids={t:[None]*(1+len(m)) for t in Tarr}
    for batch in pieces(len(m),k):
        for efix,ofix in pivots:
            a,b=solve(c[:,efix],batch)/r[0],solve(s[:,ofix],batch)/r[0]
            ea=np.einsum("ij,ijk->ik",a,c[batch])*r
            ob=np.einsum("ij,ijk->ik",b,s[batch])*r
            second=np.sum(cs[batch]*a,axis=1)*r[0]**2
            antisym=np.sum(ss[batch]*b,axis=1)*r[0]**2
            for t in Tarr:
                d=np.cos(w*t)
                e=np.sin(w*t)
                tau=1/99999*(abs(a.sum(axis=1))/d[0]+np.sum(np.maximum(abs(a)/d[0],abs(b)/e[0]),axis=1))
                v=tau+4*np.maximum(abs(ea[:,1:]*(d[1:]/d[0])),abs(ob[:,1:]*(e[1:]/e[0]))).sum(axis=1)+.12*np.maximum(abs(second*np.cos(2*t*w[0])/d[0]),abs(antisym*np.sin(2*t*w[0])/e[0]))
                level=batch[:,-1]+1
                np.minimum.at(best[t],level,v)
                for j in np.flatnonzero(v==best[t][level]):
                    ids[t][level[j]]=m[batch[j]].tolist()
    # Keep the cheapest design at each grid limit, including failures.
    out={}
    for t in Tarr:
        out[t]={}
        for limit in BANDS:
            if limit>n:continue
            j=np.argmin(best[t][:limit//2+1])
            out[t][limit]=(float(best[t][j]),sum(([-a,a] for a in ids[t][j]),[0,3]))
    return out


def pieces(length,k):
    from itertools import islice
    it=combinations(range(length),k)
    while chunk:=list(islice(it,8192)):
        yield np.array(chunk)


def features(t,n,H=9):
    p=np.array([complex(a,b) for a,b in representatives(H) if b and a>1])
    m=np.arange(-n,n+1)
    z=np.exp(4j*np.outer(m,np.angle(p)) + (-6+1j*t)*np.log(abs(p)))
    # columns after first two bound the remaining cost from each row
    R=np.column_stack([z.real]+[w*(z[:,:2]**k).real for k,w in [(2,.06),(3,.09)]]+[2*z[:,2:].real,(z[:,2:6]**2).real])
    return R[:,[0,1]+list(range(len(p),R.shape[1]))]

def pairs(A,n,limit):
    # Rank differences for each parity separately, normalize by leverage
    pairs=[]
    for e in (0,1):
        P=[]
        for step in range(2,2*n+1,2):
            D=A[e:len(A)-step:2]-A[e+step::2]
            strength=abs(D[:,0])+abs(D[:,1])
            cost=(abs(D[:,2:]).sum(axis=1)+2/99999)/np.maximum(strength,1e-12)
            if len(cost):
                hits=cost.argsort()[:min(3,len(cost))]
                P.extend((cost[j],2*j+e,2*j+e+step) for j in hits)
        pairs.append(np.array([r[1:] for r in sorted(P)[:limit]]))
    return pairs

def four(n,t):
    A=features(t,n)
    p,r=pairs(A,n,144)
    a,b=A[p[:,0]]-A[p[:,1]],A[r[:,0]]-A[r[:,1]]
    det=abs(a[:,None,0]*b[None,:,1]-a[:,None,1]*b[None,:,0])
    def cost(i):
        l,h=b[None,:,i],-a[:,None,i]
        return (np.abs(l[:,:,None]*a[:,None,2:]+h[:,:,None]*b[None,:,2:]).sum(axis=2)+2/99999*(abs(l)+abs(h)))/np.maximum(det,1e-17)
    scores=np.maximum(cost(0),cost(1))
    i,j=np.unravel_index(scores.argmin(),scores.shape)
    return float(scores[i,j]),np.r_[p[i],r[j]]-n

def survey():
    t = [i/10**6 for i in GRID]
    out = {4:{},6:{},8:{}}
    for a in t:
        out[4][a] = {}
        for n in BANDS:
            val,sites = four(n,a)
            out[4][a][n] = (val,sites.tolist())
    for k,n in ((2,1024),(3,256)):
        out[2*k+2] = screen(n,k,t,[[list(range(k)),list(range(k))]])
    return out

def check(ticks,m):
    # Two free parity offsets, followed by the split pairs by increasing shell.
    # Use exact ball columns for the solve, then commit parity-balanced integer
    # rows. Verification below works directly on these rationals.
    T = arb(ticks)/10**6
    H = 64
    p = [(a,b) for a,b in representatives(H) if b and a>1]
    n = len(m)
    need(len(set(m))==n and set(k%2 for k in m)=={0,1},"Sites")
    def values(a,b):
        r = arb(a*a+b*b)
        v = (acb(a,b)/r.sqrt())**4
        u = acb(0,T*r.log()/2).exp()/r**3
        return [u*v**i for i in m]
    cols = [[arb(int(i%2==e)) for i in m] for e in range(2)]
    cols.extend([v.real for v in values(*point)] for point in p[:n-2])
    R = arb_mat(cols).transpose().inv()
    signed = []
    for j in (2,3):
        w = [int((R[j,k]*TICK+arb(1)/2).floor().unique_fmpz()) for k in range(n)]
        for e in (0,1):
            where = [i for i,h in enumerate(m) if h%2==e]
            w[where[0]] -= sum(w[i] for i in where)
        signed.append(w)
    q = [[arb(v)/TICK for v in row] for row in signed]
    norm = [sum(map(abs,row)) for row in q]
    lip,base = [arb(0),arb(0)],[v/99999 for v in norm]
    pairs = [(i,j) for i,v in enumerate(m) if v%2==0
             for j,w in enumerate(m) if w%2==1]
    drop = [arb(0) for _ in pairs]
    tail = 1/(arb(H)**4*(1-arb(H+1)**-6))
    high = tail
    for j,(a,b) in enumerate(p):
        z = values(a,b)
        r = arb(a*a+b*b)**-3
        for l,row in enumerate(q):
            def coef(k):
                return sum(v*(u**k).real for v,u in zip(row,z,strict=True))
            if j<2:
                base[l] += 2*abs(coef(1)-int(j==l))
                lip[l] += sum(k*abs(coef(k)) for k in range(2,7))
                lip[l] += norm[l]*r**7*(7-6*r)/(1-r)**2
            else:
                base[l] += 2*abs(coef(1))
                if a<=10:
                    base[l] += abs(coef(2))
        if j>=2:
            high += 2*r**3/(3*(1-r)) if a<=10 else r*r/(1-r)
            for k,(u,v) in enumerate(pairs):
                drop[k] += abs(z[u].real-z[v].real)+r*r/(1-r)
    j = min(range(len(pairs)),key=lambda i:drop[i].upper())
    base = max(above(v+high*g) for v,g in zip(base,norm,strict=True))
    lip = max(map(above,lip))
    e = 2*U
    for _ in range(12):
        e = min(4*U,base+(lip*e+U-1)//U)
    cost = above(drop[j]+tail+arb(1)/99999+arb(e)/U*250/124**2)
    s = below(slope(arb(1)/8,(arb(2).log()*T/2).cos()))
    need(s>0,"Slope")
    error = max(e,(cost*U+s-1)//s)
    return dict(m=m,rows=signed,pair=list(pairs[j]),base=base,lip=lip,split=e,
                cost=cost,slope=s,error=error,passed=100*error<3*U)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest((HERE/k).read_bytes()) for k in
           ("sparse232.py","budget229.py","height231.py","peel227.py")}
    results = {}
    for k,arr in survey().items():
        group = {}
        for t,table in arr.items():
            ticks = round(t*10**6)
            pool = sorted(set((tuple(m) for v,m in table.values() if v<.03)),
                          key=lambda m:(max(map(abs,m)),m))
            best = min(table.values())
            if tuple(best[1]) not in pool:
                pool.append(tuple(best[1]))
            trials = [check(ticks,list(m)) for m in pool]
            hits = [max(abs(i) for i in v["m"])*4 for v in trials if v["passed"]]
            print(k,ticks,min(hits,default=None),min(v["error"] for v in trials)/U,flush=True)
            group[ticks] = dict(trials=trials,ceiling=min(hits,default=None),
                                screening=[[n,round(v*TICK),m] for n,(v,m) in table.items()])
        results[k] = group
    save("sparse232.json",encoded(dict(inputs=src,unit=U,tick=TICK,results=results)),write)


if __name__=="__main__":
    run(mode())
