"""Anonymous rectangular matrices only. No labels, modulus or point dictionary.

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

def pivots(M):
    a=M.tolist()
    rows=list(range(M.nrows()))
    cols=list(range(M.ncols()))
    us,vs=[],[]
    while rows and cols:
        i,j=max(((i,j) for i in rows for j in cols),key=lambda p:float(abs(a[p[0]][p[1]]).upper()))
        v=a[i][j]
        if abs(v)<eps:
            break
        need(abs(v)>eps,"ambiguous rank")
        us.append(i)
        vs.append(j)
        rows.remove(i)
        cols.remove(j)
        for b in rows:
            t=a[b][j]/v
            for c in cols:
                a[b][c]-=t*a[i][c]
    return us,vs,rows,cols

def challenge(packet):
    M=openmat(packet)
    u,v,rest,free=pivots(M)
    need(not rest and free,"prefix")
    square=restrict(M,u,v)
    t=square.solve(-restrict(M,u,free[:1]))
    w=[arb(0) for j in range(M.ncols())]
    for i,j in enumerate(v):
        w[j]=t[i,0]
    w[free[0]]=arb(1)
    # Commit a single rational unit-length approximation for use on both worlds.
    z=sum(a*a for a in w).sqrt()
    nums=[int(((a/z)*10**80).mid().floor().unique_fmpz()) for a in w]
    x=arb_mat([[arb(t)/10**80] for t in nums])
    need(maximum(M*x)<arb("1e-60"),"prefix response")
    return nums

def compare(A,B):
    M=stack(A,B)
    u,v,rest,_=pivots(M)
    result=dict(rows=u,cols=v,free=rest,widths=[A.nrows(),B.nrows()])
    if not rest:
        return result
    deps=restrict(M,rest,v)*restrict(M,u,v).inv()
    L,R=[],[]
    for i,j in enumerate(rest):
        w=[arb(0) for _ in range(M.nrows())]
        w[j]=arb(1)
        for t,k in enumerate(u):
            w[k]=-deps[i,t]
        a,b=w[:A.nrows()],w[A.nrows():]
        norm=sum(x*x for x in a).sqrt()
        need(norm>0,"normalization")
        L.append([x/norm for x in a])
        R.append([-x/norm for x in b])
    L,R=arb_mat(L),arb_mat(R)
    need(maximum(L*A-R*B)<tol,"relation")
    X,Y=L*L.transpose(),R*R.transpose()
    gain=X[0,0]/Y[0,0]
    need(gain>0 and maximum(X-gain*Y)<tol,"scale")
    result.update(left=boxmat(L),right=boxmat(R),ratio=pack(gain*gain))
    return result

def decide(x):
    a=abs(arb(x))
    if a<arb("1e-34"):
        return True
    need(a>arb("1e-34"),"decision")
    return False

if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="ask":
        protect(["prefix"],"questions")
        record("questions",[challenge(p) for p in get("prefix")])
    elif cmd=="decide":
        protect(["responses"],"calls")
        record("calls",[decide(y) for y in get("responses")])
    elif cmd=="pair":
        protect(["training"],"relations")
        data=get("training")
        X=list(map(openmat,data["A"]))
        Y=list(map(openmat,data["B"]))
        ans=[[compare(x,y) for y in Y] for x in X]
        print([[len(t["free"]) for t in r] for r in ans])
        record("relations",ans)
    else:
        raise ValueError("command")
