"""Spatial readings without Poisson folding and gas readings without spatial access.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
"""
from data import *
from secrets import SystemRandom

def key():
    rng=SystemRandom()
    A=[]
    B=[]
    for d in [5,7,11]:
        A.append([9*d,list(range(3,9*d//2+1,3))])
        B.extend([[d,list(range(2,d//2+1))],
                  [25*d,[5*j for j in range(1,5*d//2+1) if j%d not in (1,d-1)]],
                  [9*d,[d,2*d,4*d]],[9*d,[d,2*d,3*d]]])
    std=lambda x:sorted((q,sorted(ids)) for q,ids in x)
    if "--check" in sys.argv:
        obj=get("key")
        need(std(A)==std(obj["A"]) and std(B)==std(obj["B"]),"panel")
    else:
        for v in [A,B]:
            rng.shuffle(v)
            for q,ids in v:
                rng.shuffle(ids)
        obj=dict(A=A,B=B,coin=[rng.randrange(2) for _ in A])
    need(len(obj["coin"])==3 and set(obj["coin"])<={0,1},"draw")
    record("key",obj)
    return obj

def sample(d,u):
    y=u.exp()
    a=pi*y/d
    k=1+int((40/y.sqrt()).upper().ceil().unique_fmpz())
    ratio=2*(-a*(2*k+1)).exp()
    if ratio>=1:
        ratio=(1+arb(1)/k)*(-a*(2*k+1)).exp()
    tail=3*k*(-a*k*k).exp()/(1-ratio)
    need(ratio<1 and tail<arb("1e-184"),"tail")
    rows=[arb(0) for i in range(3*d//2)]
    w=(-a).exp()
    step=w*w
    cur=arb(1)
    for n in range(1,k):
        cur*=w
        w*=step
        j=n%(3*d)
        if 0<j<=3*d//2:
            rows[j-1]+=3*n*cur
        elif j:
            rows[3*d-j-1]-=3*n*cur
    out=[]
    for x in rows:
        v=x*10**166
        m=int(v.mid().floor().unique_fmpz())
        need(abs(v-m)+tail*10**166<2,"wave")
        out.append(m)
    return out

def spatial(q,r,test):
    rows=[]
    digest=sha256()
    for i in range(-640,641):
        vals=sample(q//9,arb(i)/64)
        vals=[vals[j//3-1] for j in r]
        digest.update((json.dumps(vals)+"\n").encode())
        rows.append([arb(v,2)/10**166 for v in vals])
    # The observer receives the spatial grid and computes the Mellin averages.
    data=acb_mat(arb_mat(rows)).transpose()
    weights=[]
    for s in points(test):
        b=(s+1)/128
        weights.append([(b*i).exp()/64 for i in range(-640,641)])
    ans=data*acb_mat(weights).transpose()
    err=arb(0,"1e-143")
    return packet([[z+acb(err,err) for z in row] for row in ans.tolist()]),digest.hexdigest()

def gas(q,r,test,same=False):
    ctx.prec=496
    out=[]
    for p in points(test):
        s=p if same else 1-p
        u=(s+1)/2
        factor=acb(q/pi)**u*u.gamma()*acb(q)**(-s)
        out.append([factor*(s.zeta(arb(j)/q)-s.zeta(1-arb(j)/q)) for j in r])
    ctx.prec=672
    return packet(zip(*out))

def emit(test):
    k=get("key") if test else key()
    A,dig=zip(*(spatial(q,r,test) for q,r in k["A"]))
    record("digest"+str(int(test)),list(dig))
    print("spatial grids",len(A),flush=True)
    B=[gas(q,r,test) for q,r in k["B"]]
    if test:
        record("fresh",dict(A=list(A),B=B,same=[gas(q,r,True,True) for q,r in k["B"]]))
    else:
        start=[]
        hidden=[]
        for (q,r),X,b in zip(k["A"],A,k["coin"],strict=True):
            d=q//9
            bank={}
            order=None
            for (n,ids),packet0 in zip(k["B"],B,strict=True):
                if q==n:
                    for i,v in zip(ids,packet0):
                        need(i not in bank or bank[i]==v,"common prefix")
                        bank[i]=v
                    if order is None:
                        order=[i for i in ids if i in [d,2*d]]
            start.append(X+[bank[j] for j in order])
            hidden.append([bank[(3+b)*d],bank[(4-b)*d]])
        record("prefix",start)
        record("hidden",hidden)
        record("training",dict(A=list(A),B=B))
    print("gas panels",len(B),flush=True)

if __name__=="__main__":
    emit(sys.argv[1]=="test")
