"""E24 product forecasts, query design and a uniform information bound.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: anonymous calibration rows, role indices and error budgets.
VERIFICATION INPUTS: none. No coefficient oracle, prime names or pure mode rows.
"""
from math import gcd
from functools import reduce
from flint import ctx,arb,arb_mat,fmpz_mat
from data24 import read,save,pin,need,N,S,TOL,EPS,rounded,dot

ctx.threads=1
ctx.prec=384
Q=2**68


def table(rows):
    return arb_mat([[arb(v,1)/S for v in row] for row in rows])


def pack(row,i=0):
    v=[]
    rad=[]
    for j in range(N):
        z=row[i,j]*S
        a=int((z.mid()+arb(1)/2).floor().unique_fmpz())
        h=int(abs(z-a).abs_upper().ceil().unique_fmpz())+1
        need(abs(z-a)<h,"outward")
        v.append(a)
        rad.append(h)
    return dict(v=v,e=rad)


def ordinary(a):
    return dict(v=a,e=[1]*N)


def overlap(X,Y):
    return all(X[i,j].overlaps(Y[i,j]) for i in range(X.nrows()) for j in range(N))


def certificate(panel):
    A=table(panel["A"][:N])
    B=table(panel["A"][N:])
    Y=table(panel["Y"])
    rows=[]
    controls=[]
    for i,block in enumerate(panel["AX"]):
        D=A.solve(table(block[:N]),algorithm="precond")
        validation=table(block[N:])
        need(overlap(B*D,validation),"incompatible validation block")
        trial=A.solve(table([r[1:]+r[:1] for r in block[:N]]),algorithm="precond")
        mixed=arb_mat([[B[j,k]*arb(panel["X"][i][k],1)/S for k in range(N)]
                       for j in range(B.nrows())])
        controls.append(dict(nonzero=any(panel["X"][i]),shift_reject=not overlap(B*trial,validation),
                             independent_reject=not overlap(mixed,validation)))
        pred=Y*D
        rows.append([pack(pred,j) for j in range(Y.nrows())])
    return rows,controls


def pair(H):
    # Exact integer kernel for the rounded response. The physical radius
    # is larger than the error introduced by either rounded witness.
    mat=fmpz_mat(H)
    Z,m=mat.nullspace()
    need(m==1 and mat.rank()==N-1,"not a one-dimensional gap")
    col=[int(Z[i,0]) for i in range(N)]
    g=reduce(gcd,col)
    d=[v//g for v in col]
    need(sum(d)==0 and all(dot(r,d)==0 for r in H),"witness")
    # Check also the rank of the true 33-row measurement.
    drop=max(range(N),key=lambda j:abs(d[j]))
    A=table([r[:drop]+r[drop+1:] for r in H])
    eye=arb_mat([[int(i==j) for j in range(N-1)] for i in range(N-1)])
    need(A.solve(eye,algorithm="precond")[0,0].is_finite(),"minor")
    return d


def exposure(row,d):
    response=abs(dot(row["v"],d))
    uncertainty=dot(row["e"],list(map(abs,d)))
    return max(0,response-uncertainty)


def decoder(H,probe,future):
    # alpha is a proposal. A direct interval inequality tests the whole simplex.
    matrix=H+[probe]
    a=[r["v"] for r in matrix]
    M=fmpz_mat(a)
    if M.rank()<N:
        return None
    inv=M.inv()
    target=fmpz_mat([r["v"] for r in future])
    coeff=target*inv
    alpha=[[rounded(Q*int(v.p),int(v.q)) for v in r] for r in coeff.tolist()]
    residual=(fmpz_mat(alpha)*M-target*Q).tolist()
    # Maximum error in units of 1/(Q*S), before division or log display.
    err=[]
    for t,row,rr in zip(future,alpha,residual,strict=True):
        cost=EPS*sum(abs(v) for v in row[1:])
        e=max(abs(int(rr[j]))+Q*t["e"][j]+sum(abs(v)*m["e"][j] for v,m in
                                              zip(row,matrix,strict=True)) for j in range(N))
        err.append(e+cost+Q)  # include output rounding
    return dict(weights=alpha,errors=err,certified=sum(e<=TOL*Q for e in err))


def design(p):
    rows,controls=certificate(p)
    d=pair(p["H"])
    mass=sum(max(z,0) for z in d)
    candidates=[r for block in rows for r in block[:12]]
    future=[r for block in rows for r in block[12:]]
    H=[ordinary(h) for h in p["H"]]
    H[0]["e"]=[0]*N
    scores=[exposure(r,d) for r in candidates]
    single=[ordinary(h) for h in p["X"]+p["Y"]]
    best=max(range(len(scores)),key=scores.__getitem__)
    worst=min(range(len(scores)),key=scores.__getitem__)
    direct=max(range(len(single)),key=lambda j:exposure(single[j],d))
    menu={"choice":candidates[best],"weak":candidates[worst],"first":candidates[0],
          "single":single[direct],"alternate":ordinary(p["other"][0]),"next":ordinary(p["other"][-1])}
    results={}
    for key,row in menu.items():
        signal=exposure(row,d)
        results[key]=dict(gap_floor=signal//mass,separates=signal>2*EPS*mass,
                          decoder=decoder(H,row,future))
    return dict(direction=d,mass=mass,rows=rows,best=best,worst=worst,single=direct,
                controls=controls,tests=results,
                gap_floors=[v//mass for v in scores],
                separations=sum(v>2*EPS*mass for v in scores))


def answer(test,H,z):
    if test["decoder"] is None:
        return [None]*32
    return [rounded(dot(a,H+[z]),Q) if e<=TOL*Q else None
            for a,e in zip(test["decoder"]["weights"],test["decoder"]["errors"],strict=True)]


if __name__=="__main__":
    out=[design(p) for p in read("calibration")["panels"]]
    save("forecasts",dict(panels=out,scale=S,precision=Q,reader=pin("reader.py"),
                          calibration=pin("calibration.json"),units=pin("data24.py")))
    for p in out:
        print(p["best"],p["worst"],p["separations"],
              [(k,v["separates"],v["decoder"] and v["decoder"]["certified"]) for k,v in p["tests"].items()])
