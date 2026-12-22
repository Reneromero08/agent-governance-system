"""Open the identities only after sealing both banks of predictions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
def independent(key,y=None,s=None):
    # Enumerate a=4x+b and b directly including BOTH signs.
    c,p,h,slots=key
    D=8*c-1
    ids={tuple(r):i for i,r in enumerate(slots)}
    N=2048 if y is None else 6500
    rows=[C(0) for _ in slots]
    @lru_cache(None)
    def weight(n):
        if y is None:
            return (-s*R(n).log()).exp()
        return (-2*R.pi()*y*n).exp()
    m=isqrt(8*N//D)
    for b in range(-m,m+1):
        t=isqrt(8*N-D*b*b)
        for a in range(-t,t+1):
            if (a-b)%4 or a==b==0:
                continue
            n=(a*a+D*b*b)//8
            j=(a-b)//4
            i=ids[min((j%p,b%p),(-j%p,-b%p))]
            w=C(a,R(D).sqrt()*b)
            rows[i]+=w**(2*h)*weight(n)/8**h
    if y is None:
        v=s.real-h-2
        err=16/(v*R(N)**v)
    else:
        x=2*R.pi()*y.real
        rho=(-x).exp()*(R(N+2)/(N+1))**(h+1)
        need(rho<1,"upper")
        err=16*(N+1)**(h+1)*(-x*(N+1)).exp()/(1-rho)
    fee=R(0,err.upper())
    return [z/(1 if r==[0,0] else R(2).sqrt())+C(fee,fee) for z,r in zip(rows,slots)]
def diff(x,y):
    need(x.overlaps(y),"disjoint balls "+x.str(8)+" "+y.str(8))
    return abs(x-y).upper()
def grade(key,m,t,v,data,obs,lhs,rhs,cross):
    c,p,h,L=key
    k=2*h+1
    N=(8*c-1)*p*p
    inds=range(len(L))
    need(m["N"]==N and m["k"]==k and t["period"]==p,"scale")
    o=L.index([0,0])
    need(o==t["origin"],"origin")
    M=Mat([[R(a) for a in row] for row in m["matrix"]])
    def orbit(x,y):
        return L.index(list(min((x%p,y%p),(-x%p,-y%p))))
    products=0
    for i,(x,y) in enumerate(L):
        need(v["labels"][i]==(2*x*x+x*y+c*y*y)%p,"phase")
        for j,(a,b) in enumerate(L):
            e=R((1 if i==o else 2)*(1 if j==o else 2)).sqrt()/p
            need(M[i,j].overlaps(e*(2*R.pi()*(x*b-a*y)/p).cos()),"operator")
            ids=sorted([orbit(x+a,y+b),orbit(x-a,y-b)])
            need(ids==t["products"][i][j],"column algebra")
            products+=i<=j
    need(all(not z.contains(0) for z in M.entries()),"not dense")
    alt=Mat([[M[(1-i if i<2 else i),(1-j if j<2 else j)] for j in inds] for i in inds])
    stats={}
    tol=R("1e-8")
    def score(name,trials):
        errors=[]
        wrong=[]
        single=[]
        identity=[]
        for truth,one,result in trials:
            swapped=spin(alt,one)
            for a,b,c0,d0 in zip(truth,one,result,swapped,strict=True):
                errors.append(diff(a,c0))
                wrong.append(abs(a-d0).lower())
                identity.append(abs(a-b).lower())
                single.append(min(abs(a-s*z).lower() for z in one for s in (1,-1)))
        stats[name]=dict(n=len(errors),upper=max(errors).str(7),
            within=sum(e<tol for e in errors),wrong_excluded=sum(e>tol for e in wrong),
            identity_excluded=sum(e>tol for e in identity),single_excluded=sum(e>tol for e in single))
    def space():
        for x,f,z in zip(queries(),data["first"],v["other"],strict=True):
            truth=independent(key,y=1/(radial(N)*x))
            yield truth,[w*x**k for w in read(f,50)],[C(*r) for r in z]
    score("spatial",space())
    score("mellin",(([C(*x) for x in gold],[C(*x) for x in pred["scalar"]],
                    [C(*x) for x in pred["mix"]]) for gold,pred in zip(lhs,cross,strict=True)))
    err=[diff(a,C(*b)) for a,b in zip(independent(key,s=C(k+R("3.5"),".5")),rhs[-1],strict=True)]
    stats["gas"]=dict(n=len(err),upper=max(err).str(6),within=sum(e<tol for e in err))
    moved=independent(key,y=1/u()+C(0,1/R(p)))
    hidden=[i for i in inds if i not in t["queries"]]
    errs=[diff(moved[i],C(*v["translated"][i])) for i in hidden]
    changed=[i for i in hidden if v["rival"][i]!=v["labels"][i]]
    stats["translation"]=dict(n=len(errs),upper=max(errs).str(6),within=sum(e<tol for e in errs),
        changed=len(changed),excluded=sum(abs(moved[i]-C(*v["contrast"][i]))>tol for i in changed))
    print(N,products,stats)
    return dict(N=N,products=products,checked_matrix=len(L)**2,**stats)
all_inputs=["keys","mirrors","acts","guess","right","pilots","integral_left","integral_right","cross"]
save("audit",[grade(*args) for args in zip(*map(load,all_inputs),strict=True)])
