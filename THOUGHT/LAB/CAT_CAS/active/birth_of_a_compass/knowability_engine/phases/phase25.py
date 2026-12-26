"""Blind, interval-certified capacity for each phase on mixed wave columns.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: anonymous critical-line quadratures, sampled heights, analytic menu.
VERIFICATION INPUTS: none. No templates, prime coefficients, class sizes, seeds or labels.
"""
from functools import lru_cache
import numpy as np
from scipy.linalg import qr
from flint import acb as C,arb as R,arb_mat as M,ctx
from units25 import S,N,MENU,TRAIN,read,save,pin,need
ctx.threads=1
ctx.prec=320


def pack(x):
    need(x.is_finite(),"infinite enclosure")
    y=x*S
    v=int((y.mid()+R(1)/2).floor().unique_fmpz())
    e=int(abs(y-v).abs_upper().ceil().unique_fmpz())+1
    need(abs(y-v)<e,"roundoff")
    return [v,e]


def unpack(pair):
    return R(*pair)/S


def packed(matrix):
    return [[pack(x) for x in row] for row in matrix.tolist()]


def block(words):
    return M([[unpack(x) for x in line] for line in words])


def number(v):
    return R(v,1)/S


def real_rows(records):
    return [[number(x[k]) for x in row] for row in records for k in (0,1)]


@lru_cache(None)
def phase(g,t,parity=False):
    q=int(g[1:])
    s=C(R(1)/2,t)
    if g.startswith("Q"):
        a=((q-1)//2)%2
        if parity:
            a=1-a
        z=(s+a)/2
        h=C(R(q)/R.pi())**z*z.gamma()
    else:
        h=C(R(q).sqrt()/(2*R.pi()))**s*s.gamma()
    return h/abs(h)


def residual(g,records,times,trial):
    rows=[]
    for i,(row,t) in enumerate(zip(records,times,strict=True)):
        z=phase(g,t,trial=="parity")
        if trial=="quarter":
            z=z*C(0,1)
        if trial=="shift":
            j=(i+1)%N
            row=row[j:]+row[:j]
        rows.append([z.imag*number(x)+z.real*number(y) for x,y in row])
    return rows


def mid(rows):
    return np.array([[float(x.mid()) for x in row] for row in rows])


def pivots(a):
    return qr(a,mode="economic",pivoting=True)[2].tolist()


def identity(n):
    return M([[int(i==j) for j in range(n)] for i in range(n)])


def sub(rows,rs,cs):
    return M([[rows[i][j] for j in cs] for i in rs])


def solve(A,B):
    X=A.solve(B,algorithm="precond")
    need(all(v.is_finite() for line in X.tolist() for v in line),"solve")
    return X


def certify(rows):
    a=mid(rows)
    ss=np.linalg.svd(a,compute_uv=False)
    proposal=int(sum(ss>1e-9))
    tab=dict(proposal=proposal,smallest=float(ss[-1]))
    cols=pivots(a)
    for r in range(proposal,0,-1):
        cc=cols[:r]
        other=cols[r:]
        rr=pivots(a[:,cc].T)[:r]
        square=sub(rows,rr,cc)
        try:
            # A finite enclosure for the inverse proves rank >= r for
            # every exact matrix inside the componentwise measurement box.
            inv=solve(square,identity(r))
        except (ZeroDivisionError,ValueError):
            continue
        tab.update(rank=r,capacity=N-r,pivot_rows=rr,pivot_cols=cc,
                   last_kept=float(ss[r-1]),first_dropped=float(ss[r]) if r<len(ss) else None)
        basis=[]
        if other:
            X=-(inv*sub(rows,rr,other))
            for j,c in enumerate(other):
                v=[R(0)]*N
                v[c]=R(1)
                for k,index in enumerate(cc):
                    v[index]=X[k,j]
                basis.append(v)
        return tab,basis
    tab.update(rank=0,capacity=N)
    return tab,identity(N).tolist()


def count_vectors(caps):
    v=[1]+[0]*N
    for n in caps:
        v=[sum(v[max(0,j-n):j+1]) for j in range(N+1)]
    return v[-1]


def scan(records,trial):
    times=TRAIN
    if trial=="short":
        records,times=records[:15],TRAIN[:15]
    details={}
    vectors={}
    for g in MENU:
        r=residual(g,records,times,trial)
        info,V=certify(r)
        if V:
            vectors[g]=V
        info["pure_columns"]=[j for j in range(N) if all(0 in row[j] for row in r)]
        details[g]=info
    caps=[v["capacity"] for v in details.values()]
    result=dict(capacity=sum(caps),counts=count_vectors(caps),
                survivors={g:len(b) for g,b in vectors.items()},
                one_column=sum(len(v["pure_columns"]) for v in details.values()))
    if trial=="main":
        result["details"]=details
    return result,vectors


def infer(records):
    main,vectors=scan(records,"main")
    controls={t:scan(records,t)[0] for t in ("short","quarter","parity","shift")}
    print("bounds",main["capacity"],main["survivors"],
          [(t,r["capacity"]) for t,r in controls.items()],flush=True)
    # Without saturation, an arbitrary basis for a larger space would be
    # a false precision claim. Keep this failure as an explicit abstention.
    report=dict(main=main,controls=controls,state="unresolved")
    if main["capacity"]!=N:
        return report
    cols=[v for vs in vectors.values() for v in vs]
    K=M(cols).transpose()
    inverse=solve(K,identity(N))
    projections={}
    masses=[]
    j=0
    for g,basis in vectors.items():
        inc=M([[inverse[r,k] for k in range(N)] for r in range(j,j+len(basis))])
        P=M(basis).transpose()*inc
        projections[g]=packed(P)
        masses.append([sum(P[row,col] for row in range(N)) for col in range(N)])
        j+=len(basis)
    base=real_rows(records)
    rr=pivots(mid(base).T)[:N]
    A=sub(base,rr,list(range(N)))
    decoder=solve(A.transpose(),M(masses).transpose()).transpose()
    report.update(state="forced",projections=projections,groups=list(vectors),
                  masses=packed(M(masses)),pivots=rr,decoder=packed(decoder))
    return report


if __name__=="__main__":
    obs=read("observed")
    need(obs["heights"]==TRAIN,"grid")
    results=[infer(r) for r in obs["panels"]]
    save("inferred",dict(panels=results,reader=pin("phase25.py"),data=pin("observed.json"),
                         menu=pin("units25.py")))
