"""Recover the dimension and response map using only paired anonymous vectors.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *

def rank(M):
    a=M.tolist()
    rows=list(range(M.nrows()))
    cols=list(range(M.ncols()))
    pivots=[]
    while rows:
        i,j=max(((i,j) for i in rows for j in cols),key=lambda p:float(abs(a[p[0]][p[1]]).upper()))
        t=a[i][j]
        if abs(t)<tiny:
            break
        need(abs(t)>tiny,"ambiguous pivot")
        pivots.append([i,j])
        rows.remove(i)
        cols.remove(j)
        for u in rows:
            f=a[u][j]/t
            for v in cols:
                a[u][v]-=f*a[i][v]
    return pivots

def learn(data):
    x,y=data
    m=len(x[0])
    X=columns(x[:m])
    Z=columns(x[m:])
    I=X.inv()
    need((I*X).contains(arb_mat([[int(i==j) for i in range(m)] for j in range(m)])),"anchor")
    fits=[]
    for k in range(7):
        A=columns(y)
        for j,t in enumerate(grid(m)):
            for i in range(m):
                A[i,j]/=step(t,k)
        Y=take(A.transpose(),range(m)).transpose()
        T=Y*I
        R=take(A.transpose(),range(m,2*m)).transpose()-T*Z
        pivots=rank(R)
        fits.append((len(pivots),k,T,R,pivots))
    counts=[f[0] for f in fits]
    fits.sort(key=lambda f:f[0])
    d,k,T,R,p=fits[0]
    if d==fits[1][0]:
        return dict(ranks=counts,ask=[],abstain=True)
    idx=[i for i,j in p]
    col=[j for i,j in p]
    B=T
    V=None
    if d:
        C=take(R.transpose(),col).transpose()
        square=take(C,idx)
        need(not square.det().contains(0),"minor")
        V=C*square.inv()
        B=T-V*take(T,idx)
        need(maximum(R-V*take(R,idx))<tiny,"projection")
    return dict(ranks=counts,ask=idx,columns=col,k=k,abstain=False,T=boxmat(T),
                B=boxmat(B),V=boxmat(V) if d else [])

def predict(row,offer):
    x,y=offer
    X=columns(x)
    Y=columns(y) if row["ask"] else None
    if Y is not None:
        for j,t in enumerate(new()):
            for i in range(Y.nrows()):
                Y[i,j]/=step(t,row["k"])
    out=infer(row,X,Y)
    control=unpackmat(row["T"])*X
    for j,t in enumerate(new()):
        for i in range(out.nrows()):
            out[i,j]*=step(t,row["k"])
            control[i,j]*=step(t,row["k"])
            X[i,j]*=step(t,row["k"])
    return list(map(boxmat,[out,control,X]))

if __name__=="__main__":
    if sys.argv[1]=="learn":
        protect(["panels"],"law")
        rows=[learn(v) for v in get("panels")]
        record("law",rows)
        print([(len(a[0][0]),r["ranks"]) for a,r in zip(get("panels"),rows)])
    else:
        protect(["law","spatial"],"pred")
        record("pred",[predict(r,o) for r,o in zip(get("law"),get("spatial"),strict=True)])
