"""Certify the observable rank interval without the mode dictionary.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: anonymous raw packets, panel size, entry radius and promised scalar gap.
VERIFICATION INPUTS: no field key, weights, raw dictionaries, control flags or recipes.
"""
import sys
from hashlib import sha256
from fractions import Fraction as F
from math import isqrt
import numpy as np
from flint import ctx,fmpz_mat
from ledger23 import T,E,read,save,pin,need

ctx.threads=1
B=1<<48


def observed(public):
    m=public["side"]
    need(public["error"]==E and public["scale"]==T,"units")
    for p,info in enumerate(public["panels"]):
        for i,stamp in enumerate(info["digests"]):
            data=sys.stdin.buffer.read(m*m*8)
            need(sha256(data).hexdigest()==stamp,"unsealed packet")
            y=np.frombuffer(data,dtype="<i8").reshape(m,m)
            need(y[0,0]==T and np.max(abs(y))<=T+E,"normalization")
            yield p,i,y
    need(not sys.stdin.buffer.read(1),"extra records")


def norm(X):
    return isqrt(sum(int(x)**2 for line in X.tolist() for x in line))+1


def interval(raw,n,gap):
    m=len(raw)
    # LAPACK proposes a factorization. Exact integers bound its effect.
    a,d,b=np.linalg.svd(raw.astype(float)/T,full_matrices=False)
    U,D,V=[np.rint(t*B).astype(np.int64).tolist() for t in (a,d,b)]
    need(all(x>=y>=0 for x,y in zip(D,D[1:])),"sorted")
    I=fmpz_mat(np.eye(m,dtype=np.int64).tolist())*(B*B)
    left,right=fmpz_mat(U),fmpz_mat(V)
    g=max(norm(left.transpose()*left-I),norm(right*right.transpose()-I))
    need(g<B*B,"orthogonality")
    proj=left*fmpz_mat([[x*v for v in row] for x,row in zip(D,V,strict=True)])
    err=norm(proj-fmpz_mat(raw.tolist())*(B**3//T))
    # Singular values of the exact observation are inside these bounds.
    lo=[F((B*B-g)*s-err,B**3) for s in D]
    hi=[F((B*B+g)*s+err,B**3) for s in D]
    radius=F(m*E,T)
    r=sum(v>radius for v in lo)
    upper=min(n,sum(v+radius>=gap for v in hi))
    status="invalid" if upper<max(1,r) else ("resolved" if upper==r else "ambiguous")
    return dict(lower=r,upper_promised=upper,status=status,gram=g,residual=err,
                detected=str(lo[r-1]) if r else None,
                next_upper=str(hi[r]) if r<m else None)


def run():
    public=read("public")
    seen={}
    out=[]
    for p,i,y in observed(public):
        meta=public["panels"][p]
        digest=meta["digests"][i]
        if digest not in seen:
            seen[digest]=interval(y,meta["n"],F(meta["gap"]))
        out.append(seen[digest])
    save("calls",dict(rows=out,contract=pin("public.json"),reader=pin("observer.py")))
    print(len(out),len(seen),pin("calls.json"))


if __name__=="__main__":
    run()
